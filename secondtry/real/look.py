"""Shows an episode: six pictures from the camera above the two gripper signals.

    python -m secondtry.real.look lerobot/svla_so100_stacking 39
"""

import argparse
import io
import json

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from .pull import HUB, get, grippers


def tables(base, info, episode):
    """(state, action, video start) of one episode."""
    if info["codebase_version"].startswith("v3"):
        meta = None
        for chunk in range(100):
            for file in range(info.get("chunks_size", 1000)):
                try:
                    meta = pq.read_table(io.BytesIO(get(f"{base}meta/episodes/chunk-{chunk:03d}/file-{file:03d}.parquet"))).to_pandas()
                except OSError:
                    raise SystemExit(f"episode {episode} not found")
                meta = meta[meta.episode_index == episode]
                if len(meta):
                    break
            if len(meta):
                break
        row = meta.iloc[0]
        name = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
    else:
        row, name = None, info["data_path"].format(episode_chunk=episode // info.get("chunks_size", 1000), episode_index=episode)
    table = pq.read_table(io.BytesIO(get(base + name)), columns=["observation.state", "action", "episode_index"]).to_pandas()
    table = table[table.episode_index == episode]
    return np.stack(table["observation.state"]), np.stack(table["action"]), row


def frames(base, info, episode, row, key, seconds):
    if row is not None:
        name = info["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"])
        start = row[f"videos/{key}/from_timestamp"]
    else:
        name, start = info["video_path"].format(episode_chunk=episode // info.get("chunks_size", 1000), video_key=key, episode_index=episode), 0.0
    out = []
    with av.open(base + name, timeout=60) as video:
        stream = video.streams.video[0]
        for second in seconds:
            video.seek(int((start + second) / stream.time_base), stream=stream)
            picture = None
            for picture in video.decode(stream):
                if picture.time >= start + second - 1e-3:
                    break
            out.append(picture.to_ndarray(format="rgb24"))
    return out


def show(dataset, episode, out, camera=None, count=6):
    base = f"{HUB}/datasets/{dataset}/resolve/main/"
    info = json.loads(get(base + "meta/info.json"))
    state, action, row = tables(base, info, episode)
    keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    key = next((k for k in keys if camera and camera in k), keys[0])
    seconds = (np.arange(count) + 0.5) / count * (len(state) - 1) / info["fps"]
    pictures = frames(base, info, episode, row, key, seconds)
    figure = plt.figure(figsize=(12, 3.6), layout="constrained")
    grid = figure.add_gridspec(2, count, height_ratios=[1.3, 1])
    for i, (picture, second) in enumerate(zip(pictures, seconds)):
        ax = figure.add_subplot(grid[0, i])
        ax.imshow(picture)
        ax.set_title(f"{second:.1f} s", fontsize=9, color="#666")
        ax.axis("off")
    ax, time = figure.add_subplot(grid[1, :]), np.arange(len(state)) / info["fps"]
    for column, target, name in grippers(info["features"]):
        ax.plot(time, action[:, target], color="#EB6834", lw=1.6, label="told")
        ax.plot(time, state[:, column], color="#2A78D6", lw=1.6, label="did")
    ax.set_xlabel("seconds")
    ax.set_ylabel("gripper")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"{dataset}, episode {episode}, {key.split('.')[-1]}", x=0.01, ha="left", fontsize=11)
    figure.savefig(out, dpi=100)
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("episode", type=int)
    p.add_argument("--camera")
    p.add_argument("--out", default="episode.png")
    a = p.parse_args()
    show(a.dataset, a.episode, a.out, a.camera)
    print("saved", a.out)
