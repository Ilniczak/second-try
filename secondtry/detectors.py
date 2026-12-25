"""Which signal notices a failure? The gripper against a published idea: the policy disagreeing with itself.

The policy runs alone, without any retry. Every 0.5 s it also makes a fresh plan that is not carried out. If that plan
differs a lot from the one in progress, the policy is unsure. Rewind-IL (arXiv 2604.16683) builds its alarm on this
difference. This is my own short version of the idea, not the authors' code.

    python -m secondtry.detectors --episodes 500
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import trial
from .arena import DONE, Arena
from .hands import Hands

LOOK = 25  # steps between two extra plans


def watch(job):
    task, seed = job
    arena, hands, policy = Arena(task), Hands(), trial.POLICY
    arena.reset(seed)
    spread = policy.stats["action.std"].numpy()
    first, felt, kind, doubt, plan = -1, -1, "", [], None
    for step in range(trial.ATTEMPT):
        at = step % 100
        if at % LOOK == 0:
            fresh = policy(arena.picture(), arena.joints)
            if at:
                doubt.append((step, float((((fresh[: 100 - at] - plan[at:]) / spread) ** 2).mean())))
            else:
                plan = fresh
        reward = arena.step(plan[at])
        event = hands.feel(plan[at], arena.joints)
        if event and felt < 0:
            felt, kind = step, event
        if reward == DONE:
            first = step
            break
    return dict(seed=seed, success=first >= 0, first=first, felt=felt, kind=kind, doubt=" ".join(f"{s}:{d:.4f}" for s, d in doubt))


def highest(row):
    return max((float(x.split(":")[1]) for x in str(row.doubt).split()), default=0.0)


def summary(table, calibration):
    """Share of failures caught and of successes disturbed, for both signals."""
    lost, won = table[~table.success], table[table.success]
    out = [dict(signal="gripper", limit="fixed", caught=(lost.felt >= 0).mean(), false=(won.felt >= 0).mean())]
    doubt = table.apply(highest, axis=1)
    good = calibration[calibration.success].head(10).apply(highest, axis=1).max()
    limits = {"highest value in 10 good runs": good}
    options = np.unique(doubt)
    balance = [((doubt[~table.success] > x).mean() + (doubt[table.success] <= x).mean()) / 2 for x in options]
    limits["best possible, chosen after seeing the answers"] = options[int(np.argmax(balance))]
    for name, limit in limits.items():
        out.append(dict(signal="plan disagreement", limit=name, caught=(doubt[~table.success] > limit).mean(), false=(doubt[table.success] > limit).mean()))
    return pd.DataFrame(out).round(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="transfer_cube")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--first-seed", type=int, default=5000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    seeds = [*range(1000, 1020), *range(a.first_seed, a.first_seed + a.episodes)]  # the first 20 only set the limit
    with ProcessPoolExecutor(a.workers, initializer=trial.ready, initargs=(a.task,)) as pool:
        table = pd.DataFrame(pool.map(watch, [(a.task, s) for s in seeds]))
    table.to_csv(f"results/detectors_{a.task}.csv", index=False)
    tested = table[table.seed >= a.first_seed]
    print(f"{tested.success.mean():.1%} of {len(tested)} runs succeed")
    print(summary(tested, table[table.seed < a.first_seed]).to_string(index=False))
