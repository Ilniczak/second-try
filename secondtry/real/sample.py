"""Step 4. Draws random episodes for checking by eye: pictures before, during and after the longest hold the detector reports.

    python -m secondtry.real.sample --count 40
"""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from .holds import holds, travel
from .look import frames
from .pull import CACHE, HUB, get


def picture(job):
    number, dataset, episode = job
    data = np.load(CACHE / "signals" / f"{dataset.replace('/', '__', 1)}.npz")
    me, fps, best = data["episode"] == episode, json.loads(str(data["about"]))["fps"], None
    for g in range(data["state"].shape[1]):
        scale = travel(data["state"][:, g], data["action"][:, g])
        for hold in holds(data["state"][me, g], data["action"][me, g], scale, fps, data["moved"][me]) if scale[1] > 0 else []:
            best = hold if best is None or hold[1] - hold[0] > best[1] - best[0] else best
    length = me.sum() / fps
    if best:
        a, b = best[0] / fps, best[1] / fps
        seconds = [max(0, a - 1), a + 0.25 * (b - a), a + 0.5 * (b - a), a + 0.9 * (b - a), min(length - 0.1, b + 0.8)]
        text = f"holds {b - a:.1f} s\nopening {best[2]:.2f}"
    else:
        seconds, text = list(np.linspace(0.05, 0.95, 5) * length), "NO HOLD"
    row = dict(number=number, dataset=dataset, episode=episode, detector="hold" if best else "no hold")
    try:
        base = f"{HUB}/datasets/{dataset}/resolve/main/"
        info, meta = json.loads(get(base + "meta/info.json")), None
        if info["codebase_version"].startswith("v3"):
            meta = pq.read_table(io.BytesIO(get(base + "meta/episodes/chunk-000/file-000.parquet"))).to_pandas()
            meta = meta[meta.episode_index == episode].iloc[0]
        keys = [k for k, f in info["features"].items() if f.get("dtype") == "video"][:2]
        strip = Image.new("RGB", (190 + 5 * 176 * 2, 140), "white")
        ImageDraw.Draw(strip).text((4, 16), f"{number}\n{dataset[:30]}\nepisode {episode}\n{text}", fill="black")
        for q, key in enumerate(keys):
            for n, shot in enumerate(frames(base, info, episode, meta, key, seconds)):
                strip.paste(Image.fromarray(shot).resize((172, 130)), (190 + (5 * q + n) * 176, 4))
        return row, strip
    except Exception as e:  # deleted or private videos
        return {**row, "detector": f"no video: {type(e).__name__}"}, None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, default=Path("sample"))
    a = p.parse_args()
    table = pd.read_csv(CACHE / "episodes.csv")
    table = table[(table.kind == "demonstration") & (table.sampled >= 10) & (table.seconds > 1)]
    dice = np.random.default_rng(a.seed)
    names = dice.permutation(sorted(table.dataset.unique()))[: a.count]
    jobs = [(i, name, int(dice.choice(table[table.dataset == name].episode.values))) for i, name in enumerate(names)]
    with ThreadPoolExecutor(6) as pool:
        done = list(pool.map(picture, jobs))
    a.out.mkdir(exist_ok=True)
    pd.DataFrame([row for row, _ in done]).to_csv(a.out / "episodes.csv", index=False)
    strips = [s for _, s in done if s]
    for k in range(0, len(strips), 10):
        part = strips[k : k + 10]
        sheet = Image.new("RGB", (part[0].width, 140 * len(part)), "white")
        for i, strip in enumerate(part):
            sheet.paste(strip, (0, 140 * i))
        sheet.save(a.out / f"sheet{k // 10}.png")
    print(len(strips), "of", len(jobs), "drawn")
