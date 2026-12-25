"""Makes media/second-try.mp4 and the gif in the README from the scenes in results/transfer_cube.csv.

    python -m secondtry.film
"""

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import imageio_ffmpeg
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from . import trial

W, H, FPS = 1280, 720, 30
FAST = 2  # the film runs at twice the real speed
PAGE, INK, MUTED, LINE, BLUE, ORANGE = "#111111", "#f4f4f2", "#a3a3a0", "#333331", "#3987E5", "#D95926"
SAYS = {"missed": "Felt nothing between the fingers. Trying again.", "dropped": "Felt the cube slip out. Trying again.", "time": "Took too long. Trying again."}


def font(size, bold=False):
    name = font_manager.findfont(font_manager.FontProperties(family=["Helvetica Neue", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal"))
    return ImageFont.truetype(name, size)


def shoot(job):
    """Plays one scene. Returns its pictures and, for each, what the robot feels and says."""
    when, seed, width, height = job
    robot, pictures, notes = trial.Robot("transfer_cube", when, seed), [], []
    while len(robot.rewards) < trial.BUDGET:
        if robot.wants_plan:
            robot.give(trial.POLICY(robot.arena.picture(), robot.arena.joints))
        robot.step()
        if int(len(robot.rewards) * FPS / 50 / FAST) > len(pictures):
            pictures.append(robot.arena.picture(height, width, "angle").copy())
            says = "Holding the cube. Done." if robot.finished else SAYS[robot.reasons[-1]] if robot.path else ""
            notes.append((float(robot.last[13]), float(robot.arena.joints[13]), says, robot.arena.finished()))
    return pictures, notes


def gauge(draw, x, y, width, told, did):
    """Two bars: how far the right hand was told to open and how far it is open."""
    small = font(17)
    for i, (label, value, color) in enumerate([("told to open", told, ORANGE), ("is open", did, BLUE)]):
        row = y + 26 * i
        draw.text((x, row), label, font=small, fill=MUTED)
        draw.rounded_rectangle((x + 120, row + 5, x + width, row + 15), 5, fill=LINE)
        draw.rounded_rectangle((x + 120, row + 5, x + 120 + max(10, (width - 120) * min(1, max(0, value))), row + 15), 5, fill=color)


def duel(plain, checked):
    for (a, note_a), (b, note_b) in zip(zip(*plain), zip(*checked)):
        page = Image.new("RGB", (W, H), PAGE)
        draw = ImageDraw.Draw(page)
        draw.text((40, 28), "Same robot, same trained policy, same scene.", font=font(30, True), fill=INK)
        for x, title, picture, note in [(40, "As published", a, note_a), (660, "With a check on its own gripper", b, note_b)]:
            draw.text((x, 92), title, font=font(21), fill=INK)
            page.paste(Image.fromarray(picture), (x, 128))
            draw.text((x, 562), "Right gripper", font=font(17, True), fill=INK)
            gauge(draw, x, 590, 580, note[0], note[1])
            if x > 40 and note[2]:
                draw.text((x, 655), note[2], font=font(22, True), fill=INK)
        yield page


def crowd(plain, checked, seeds, wins):
    for k in range(len(plain[0][0])):
        page = Image.new("RGB", (W, H), PAGE)
        draw = ImageDraw.Draw(page)
        draw.text((40, 14), f"The first {len(seeds)} scenes where the published robot failed", font=font(28, True), fill=INK)
        for x, title, runs in [(40, f"As published: {wins[0]:.0f}% of 500 new scenes", plain), (660, f"With the check: {wins[1]:.0f}% of 500 new scenes", checked)]:
            draw.text((x, 56), title, font=font(20), fill=INK)
            for i, (pictures, notes) in enumerate(runs):
                left, top = x + 196 * (i % 3), 86 + 149 * (i // 3)
                page.paste(Image.fromarray(pictures[k]), (left, top))
                if notes[k][3]:
                    draw.rectangle((left, top, left + 187, top + 140), outline=BLUE, width=3)
        draw.text((40, H - 18), "Blue frame: the left hand holds the cube in the air. Every robot gets 24 seconds. MuJoCo, twice the real speed.", font=font(14), fill=MUTED, anchor="ls")
        yield page


def write(pages, path):
    program = imageio_ffmpeg.get_ffmpeg_exe()
    pipe = subprocess.Popen([program, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for page in pages:
        pipe.stdin.write(page.tobytes())
    for _ in range(FPS):  # the last picture stays for a second
        pipe.stdin.write(page.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("ffmpeg failed")
    subprocess.run([program, "-y", "-loglevel", "error", "-i", str(path), "-vf",
                    "fps=10,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(path.with_suffix(".gif"))], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, help="scene for the first part, by default the first one that one more try repaired")
    a = p.parse_args()
    kept = pd.read_csv("results/transfer_cube.csv").pivot(index="seed", columns="when", values=["kept", "tries"])
    failed = [int(s) for s in kept.index if not kept.kept["never"][s]][:12]
    star = a.seed or next(s for s in failed if kept.kept["gripper"][s] and kept.tries["gripper"][s] == 2)
    jobs = [(when, star, 580, 420) for when in ("never", "gripper")] + [(when, s, 188, 141) for when in ("never", "gripper") for s in failed]
    with ProcessPoolExecutor(3, initializer=trial.ready, initargs=("transfer_cube",)) as pool:
        shots = list(pool.map(shoot, jobs))
    wins = [100 * kept.kept[w].astype(float).mean() for w in ("never", "gripper")]
    Path("media").mkdir(exist_ok=True)
    last = min(len(shots[0][0]), next((i for i, n in enumerate(shots[1][1]) if n[2].startswith("Holding")), 10**6) + 2 * FPS)
    first = [(pictures[:last], notes[:last]) for pictures, notes in shots[:2]]
    n = len(failed)
    write(chain(duel(*first), crowd(shots[2 : 2 + n], shots[2 + n :], failed, wins)), Path("media/second-try.mp4"))
    print("scene", star, "and", failed)
