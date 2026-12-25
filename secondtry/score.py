"""Reads results/<task>.csv and prints every number used in the README.

    python -m secondtry.score
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["never", "timer and referee", "gripper, same motion", "gripper", "gripper and referee"]


def interval(hits, n, z=1.96):
    """95% Wilson interval of a share."""
    p, d = hits / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return middle - half, middle + half


def paired(a, b):
    """Scenes only b wins, scenes only a wins, and the chance of a split this uneven if both were equal (exact McNemar)."""
    gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
    n, k = gained + lost, min(gained, lost)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return gained, lost, p


def summary(table):
    rows = []
    n = table.seed.nunique()
    for when, runs in table.groupby("when"):
        runs = runs.set_index("seed").sort_index()
        low, high = interval(runs.kept.sum(), n)
        rows.append(dict(when=when, scenes=n, holds_at_the_end=runs.kept.mean(), low=low, high=high, reached_once=runs.ever.mean(),
                         more_than_one_try=(runs.tries > 1).mean(), tries=runs.tries.mean(),
                         false_done=(runs.claims_done & ~runs.kept).sum(), says_not_done=(~runs.claims_done).sum(),
                         median_step_done=runs["first"][runs["first"] >= 0].median()))
    return pd.DataFrame(rows).set_index("when").reindex([w for w in ORDER if w in table.when.unique()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("results"))
    a = p.parse_args()
    for path in sorted(p for p in a.folder.glob("*.csv") if not p.stem.startswith("real_")):
        table = pd.read_csv(path)
        if path.stem.startswith("detectors"):
            from .detectors import summary as signals

            tested = table[table.seed >= 5000]
            print(f"\n{path.stem}: {len(tested)} runs, {(~tested.success).sum()} fail")
            print(signals(tested, table[table.seed < 5000]).to_string(index=False))
            continue
        print(f"\n{path.stem}\n{summary(table).round(3).T.to_string()}")
        kept = table.pivot(index="seed", columns="when", values="kept").astype(bool)
        for one, two in [("never", w) for w in ORDER[1:]] + [("timer and referee", "gripper"), ("gripper, same motion", "gripper")]:
            if one in kept and two in kept:
                gained, lost, chance = paired(kept[one], kept[two])
                print(f"  '{two}' against '{one}': wins {gained} more scenes, loses {lost}, p = {chance:.1e}")
