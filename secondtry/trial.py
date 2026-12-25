"""Runs the same scenes with different ideas about when to try again. Every robot gets the same total time.

    python -m secondtry.trial --task transfer_cube --episodes 500
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .act import Policy
from .arena import DONE, Arena
from .hands import CLOSED, OPEN, Hands

ATTEMPT = 400  # steps the policy was trained and scored on (8 s)
BUDGET = 3 * ATTEMPT  # total time, including every trip back to the start (24 s)
RELEASE, RETURN = 15, 50  # steps to open the hands, then to go back to the start pose
CALM = 50  # steps a hand-over must last before the robot stops (1 s), so that the empty hand can move away
SETTLED = 25  # the cube must be held during the last 0.5 s
VARY = 0.03  # a new try starts from slightly different joint angles (rad), or the policy repeats its mistake


class Robot:
    """One scene, one strategy. `when` says what triggers a second try."""

    def __init__(self, task, when, seed):
        self.arena, self.when, self.seed = Arena(task), when, seed
        self.vary = 0.0 if when == "gripper, same motion" else VARY
        self.dice = np.random.default_rng(seed)
        self.arena.reset(seed)
        self.start = self.arena.joints.copy()
        self.hands, self.plan, self.at = Hands(), None, 0
        self.age, self.finished, self.calm, self.gone = 0, False, 0, 0
        self.path, self.tries, self.reasons, self.rewards, self.ends = [], 1, [], [], []

    @property
    def wants_plan(self):
        return not self.finished and not self.path and (self.plan is None or self.at == len(self.plan))

    def give(self, plan):
        self.plan, self.at = plan, 0

    def step(self):
        if self.finished:
            action = self.last
        elif self.path:
            action = self.path.pop(0)
            if not self.path:
                self.plan, self.age = None, 0
                self.hands.reset()
        else:
            action, self.at, self.age = self.plan[self.at], self.at + 1, self.age + 1
        acting = not self.path and self.plan is not None
        self.last = action
        self.rewards.append(self.arena.step(action))
        if len(self.rewards) > BUDGET - SETTLED:
            self.ends.append(self.arena.finished())
        if acting:
            self.judge(self.hands.feel(action, self.arena.joints), action)

    def judge(self, event, action):
        if self.when == "never":
            return
        if self.when.endswith("referee"):  # the simulator says whether the task is done
            done = self.arena.finished()
            event = event if self.when.startswith("gripper") else None
            if self.finished:
                self.gone = 0 if done else self.gone + 1
                event = "dropped" if self.gone >= SETTLED else None
        else:
            done = self.hands.left.holds and action[13] > OPEN and action[6] < CLOSED
        self.calm = self.calm + 1 if done else 0
        if event:  # also after the robot stopped: a cube can slip out later
            self.finished = False
            self.go_home(event)
        elif self.calm >= CALM:
            self.finished = True
        elif not self.finished and not self.calm and self.age >= ATTEMPT:
            self.go_home("time")

    def go_home(self, reason):
        here = self.last.copy()
        here[[6, 13]] = 1.0
        there = self.start + self.vary * self.dice.normal(size=14)
        there[[6, 13]] = self.start[[6, 13]]
        way = np.linspace(0, 1, RETURN)[:, None]
        self.path = [here] * RELEASE + list(here * (1 - way) + there * way)
        self.reasons.append(reason)
        self.tries, self.calm, self.gone = self.tries + 1, 0, 0

    def report(self):
        good = np.array(self.rewards) == DONE
        return dict(seed=self.seed, when=self.when, ever=good.any(), kept=min(self.ends) == 1, first=int(good.argmax()) if good.any() else -1,
                    tries=self.tries, reasons=" ".join(self.reasons), claims_done=self.finished)


def ready(task):
    global POLICY
    torch.set_num_threads(1)
    POLICY = Policy(task)


def live(job):
    robot = Robot(*job)
    while len(robot.rewards) < BUDGET:
        if robot.wants_plan:
            robot.give(POLICY(robot.arena.picture(), robot.arena.joints))
        robot.step()
    return robot.report()


def run(task, whens, seeds, workers):
    jobs, rows, clock = [(task, when, seed) for seed in seeds for when in whens], [], time.time()
    with ProcessPoolExecutor(workers, initializer=ready, initargs=(task,)) as pool:
        for row in pool.map(live, jobs):
            rows.append(row)
            if len(rows) % 200 == 0:
                print(f"{len(rows)} of {len(jobs)}, {time.time() - clock:.0f} s", flush=True)
    return pd.DataFrame(rows).sort_values(["when", "seed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="transfer_cube")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--first-seed", type=int, default=5000)
    p.add_argument("--when", nargs="+", default=["never", "timer and referee", "gripper", "gripper, same motion"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    table = run(a.task, a.when, range(a.first_seed, a.first_seed + a.episodes), a.workers)
    out = Path(a.out or f"results/{a.task}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.groupby("when")[["ever", "kept", "tries", "claims_done"]].mean().round(3))
