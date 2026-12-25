"""Step 1. Download what the grippers were told and what they did, for many public datasets. No video.

    python -m secondtry.real.pull --search so100 so101 --limit 1000
"""

import argparse
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HUB = "https://huggingface.co"
CACHE = Path(os.environ.get("SECONDTRY_CACHE", "cache"))
SAMPLE = 20  # episodes taken from a dataset that keeps one file per episode


SPARE = 600  # requests per five minutes left to everything else on this computer
resume = [0.0]
lock = threading.Lock()


def slow_down(header):
    """The Hub says how many requests are left and when the count starts again: "resolvers";r=2411;t=112"""
    left, reset = re.search(r"r=(\d+)", header or ""), re.search(r"t=(\d+)", header or "")
    if left and reset and "resolvers" in header and int(left[1]) < SPARE:
        with lock:
            resume[0] = max(resume[0], time.time() + int(reset[1]) + 1)


class Watch(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        slow_down(headers.get("RateLimit"))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


opener = urllib.request.build_opener(Watch)


def get(url, patience=(5, 20, 60, 120, 240)):
    for wait in (*patience, None):
        time.sleep(max(0.0, resume[0] - time.time()))
        try:
            with opener.open(url, timeout=60) as reply:
                slow_down(reply.headers.get("RateLimit"))
                return reply.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or wait is None:
                raise
        except (OSError, TimeoutError):
            if wait is None:
                raise
        time.sleep(wait)


def names_of(feature):
    names = feature.get("names")
    while isinstance(names, dict):
        names = next(iter(names.values()), None)
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    return [str(n) for n in names] if isinstance(names, list) else []


def grippers(features):
    """[(column in state, column in action, name)] for every gripper that has both."""
    if "action" not in features or "observation.state" not in features:
        return []
    state, action = names_of(features["observation.state"]), names_of(features["action"])
    pairs = [(state.index(n), action.index(n), n) for n in state if "gripper" in n.lower() and n in action]
    size = features["observation.state"]["shape"][0], features["action"]["shape"][0]
    if not pairs and size == (6, 6):  # SO-100, SO-101 and Koch arms: the gripper is the sixth motor
        pairs = [(5, 5, "gripper")]
    return pairs


def pull(dataset):
    """Returns a short status. Saves cache/signals/<dataset>.npz."""
    path = CACHE / "signals" / f"{dataset.replace('/', '__')}.npz"
    if path.exists():
        return "cached"
    base = f"{HUB}/datasets/{urllib.parse.quote(dataset)}/resolve/main/"
    try:
        info = json.loads(get(base + "meta/info.json"))
        pairs = grippers(info["features"])
        if not pairs:
            return "no gripper"
        total, version = info["total_episodes"], info["codebase_version"]
        if version.startswith("v3"):
            files = [info["data_path"].format(chunk_index=0, file_index=0)]
        elif version.startswith("v2"):
            chosen = np.unique(np.linspace(0, total - 1, min(total, SAMPLE)).astype(int))
            files = [info["data_path"].format(episode_chunk=e // info.get("chunks_size", 1000), episode_index=e) for e in chosen]
        else:
            return "old version"
        parts = []
        for name in files:
            table = pq.read_table(io.BytesIO(get(base + name)), columns=["observation.state", "action", "episode_index", "frame_index"])
            state, action = np.stack(table["observation.state"].to_numpy()), np.stack(table["action"].to_numpy())
            rest = [i for i in range(state.shape[1]) if i not in {p[0] for p in pairs}]
            parts.append((state[:, [p[0] for p in pairs]], action[:, [p[1] for p in pairs]], table["episode_index"].to_numpy(), table["frame_index"].to_numpy(), state[:, rest]))
        state, action, episode, frame, arm = (np.concatenate(x) for x in zip(*parts))
        moved = np.zeros(len(arm), np.float32)
        moved[1:] = np.abs(np.diff(arm.astype(np.float32), axis=0)).sum(1) * (np.diff(episode) == 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        about = dict(version=version, fps=info["fps"], total=total, robot=str(info.get("robot_type")), names=[p[2] for p in pairs],
                     videos=[k for k, f in info["features"].items() if f.get("dtype") == "video"])
        half = path.with_suffix(".half.npz")  # renamed when complete, so a stopped download leaves no broken file
        np.savez_compressed(half, state=state.astype(np.float32), action=action.astype(np.float32), episode=episode.astype(np.int32),
                            frame=frame.astype(np.int32), moved=moved, about=json.dumps(about))
        half.rename(path)
        return "saved"
    except urllib.error.HTTPError as e:
        return f"http {e.code}"
    except Exception as e:  # one odd dataset must not stop the rest
        return f"{type(e).__name__}"


def listing(words, limit):
    found = {}
    for word in words:
        query = urllib.parse.urlencode(dict(filter="LeRobot", search=word, limit=limit, sort="downloads"))
        for item in json.loads(get(f"{HUB}/api/datasets?{query}")):
            found.setdefault(item["id"], item.get("downloads", 0))
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search", nargs="+", default=["so100", "so101", "koch", "aloha"])
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    found = listing(a.search, a.limit)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(len(found), "datasets", flush=True)
    with ThreadPoolExecutor(a.workers) as pool, open(CACHE / "status.csv", "a") as log:
        for i, (name, status) in enumerate(zip(found, pool.map(pull, found)), 1):
            log.write(f"{name},{found[name]},{status}\n")
            log.flush()
            if i % 100 == 0:
                print(i, "done", flush=True)
