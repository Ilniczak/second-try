"""Step 3. Counts the holds in every downloaded dataset. Writes results/real_datasets.csv and results/real_empty.csv.

    python -m secondtry.real.census
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .holds import episode, travel
from .pull import CACHE

USUAL = 0.8  # a dataset counts as a grasping task when at least this share of its episodes holds something
FEW = 10  # datasets with fewer episodes are left out
MOST = 100  # episodes read from one dataset, spread evenly, so that a few huge ones do not decide the result


def read(path):
    data = np.load(path)
    about, rows = json.loads(str(data["about"])), []
    state, action, number, moved = data["state"], data["action"], data["episode"], data["moved"]
    scales = [travel(state[:, g], action[:, g]) for g in range(state.shape[1])]
    order = np.argsort(number, kind="stable")
    names, first = np.unique(number[order], return_index=True)
    parts = np.split(order, first[1:])
    size = np.median([moved[part].sum() for part in parts]) or 1.0
    for i in np.unique(np.linspace(0, len(names) - 1, min(len(names), MOST)).astype(int)):
        e, me = names[i], parts[i]
        lines = [episode(state[me, g], action[me, g], scales[g], about["fps"], moved[me]) for g in range(state.shape[1]) if scales[g][1] > 0]
        if not lines:
            continue
        rows.append(dict(dataset=path.stem.replace("__", "/", 1), episode=int(e), seconds=len(me) / about["fps"], frames=len(me),
                         holds=sum(x["holds"] for x in lines), held=sum(x["held"] for x in lines), dropped=sum(x["dropped"] for x in lines), stops=sum(x["stops"] for x in lines), closes=sum(x["closes"] for x in lines),
                         gripper_moved=max(x["moved_range"] for x in lines), gripper_told=max(x["told_range"] for x in lines),
                         arm_moved=float(moved[me].sum() / size), robot=about["robot"], version=about["version"], total=about["total"]))
    return rows


def why(row):
    if row.holds:
        return ""
    if row.seconds < 1:
        return "shorter than a second"
    if row.gripper_moved < 0.05 and row.arm_moved < 0.05:
        return "robot never moves"
    if row.gripper_moved < 0.05:
        return "gripper never moves"
    if row.stops:
        return "unclear, fingers stop half way"
    return "unclear, fingers close fully" if row.closes else "ends before any grasp"


def main():
    paths = sorted(p for p in (CACHE / "signals").glob("*.npz") if not p.name.endswith(".half.npz"))
    with ProcessPoolExecutor(2) as pool:
        table = pd.DataFrame([row for rows in pool.map(read, paths, chunksize=8) for row in rows])
    table["kind"] = "demonstration"
    table.loc[table.dataset.str.contains("eval|rollout|inference|policy", case=False), "kind"] = "robot policy"
    simulated = "sim|mujoco|isaac|gym|genesis|synthetic|render"
    table.loc[table.dataset.str.contains(simulated, case=False) | table.robot.str.contains(simulated, case=False), "kind"] = "simulation"
    share = table.groupby("dataset").holds.agg(share=lambda h: (h > 0).mean(), sampled="size")
    table = table.join(share, on="dataset")
    table["why"] = table.apply(why, axis=1)
    table["counted"] = (table.share >= USUAL) & (table.sampled >= FEW) & (table.kind == "demonstration")
    table.round(3).to_csv(CACHE / "episodes.csv", index=False)
    Path("results").mkdir(exist_ok=True)
    people = table[(table.kind == "demonstration") & (table.sampled >= FEW)]
    sets = people.groupby("dataset").agg(robot=("robot", "first"), version=("version", "first"), episodes=("total", "first"), sampled=("episode", "size"),
                                         with_a_hold=("share", "first"), holds=("holds", "sum"), dropped=("dropped", "sum"), hours=("seconds", lambda s: s.sum() / 3600))
    sets.round(3).to_csv("results/real_datasets.csv")
    print(table.groupby("kind").agg(datasets=("dataset", "nunique"), episodes=("episode", "size")))
    print(f"\n{len(sets)} datasets recorded by people with {FEW} or more episodes: {len(people)} episodes, {sets.hours.sum():.0f} hours")
    print(f"a hold is felt in {(people.holds > 0).mean():.1%} of the episodes; the middle dataset: {sets.with_a_hold.median():.0%}")
    print(f"datasets with a hold in at least 95% of the episodes: {(sets.with_a_hold >= 0.95).mean():.0%}, in at least 80%: {(sets.with_a_hold >= USUAL).mean():.0%}, in none: {(sets.with_a_hold == 0).mean():.0%}")
    good = table[table.counted]
    bad = good[(good.why != "") & ~good.why.str.startswith("unclear")]
    bad[["dataset", "episode", "seconds", "why"]].round(1).to_csv("results/real_empty.csv", index=False)
    print(f"\ngrasping demonstrations: {good.dataset.nunique()} datasets, {len(good)} episodes, {len(bad)} empty ({len(bad) / max(1, len(good)):.1%}) in {bad.dataset.nunique()} datasets")
    print(good[good.why != ""].why.value_counts().to_string())


if __name__ == "__main__":
    main()
