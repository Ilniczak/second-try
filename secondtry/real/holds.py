"""Step 2. Reads grasps from two numbers per frame: what the gripper was told and where it got to.

A hand that closes on an object stops early and stays there while the command goes on. That standstill is a hold.
Nothing here is learned, and every threshold is a share of the gripper's own travel in the same dataset.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GAP = 0.012  # how far short of the command the fingers must stop, at the very least
NOISE = 4  # and how many times further than when they stand open and empty
ABOVE = 0.03  # how far from fully closed they must be
STILL = 0.02  # how much they may creep while holding
CARRY = 0.02  # share of the arm's movement in the episode that must happen during the hold
LONG = 0.2  # seconds of standstill that count as a hold
SHUT = 0.02  # fingers closer than this to the closed end have nothing between them, unless it is thinner than that


def travel(state, action):
    """(closed end, length of travel, direction, gap that counts) of one gripper over a whole dataset."""
    low, high = np.percentile(state, 1), np.percentile(state, 99)
    if high <= low:
        return low, 0.0, 1, 1.0
    still = np.abs(np.gradient(state)) < 0.002 * (high - low)
    gap = (state - action)[still] / (high - low)
    sign = 1 if gap[gap > 0.05].sum() >= -gap[gap < -0.05].sum() else -1
    if sign < 0:
        state, action, low, high = -state, -action, -high, -low
    if low - np.percentile(action, 1) > 0.1 * (high - low):  # never seen fully closed, so trust the command
        low = np.percentile(action, 1)
    span = high - low
    wide = still & (state > low + 0.6 * span)
    rest = (state - action)[wide] / span if wide.sum() > 50 else np.zeros(1)
    limit = float(np.clip(np.median(rest) + NOISE * 1.48 * np.median(np.abs(rest - np.median(rest))), GAP, 0.06))
    return sign * low, span, sign, limit


def runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edge[::2], edge[1::2]))


def holds(state, action, scale, fps, moved=None):
    """[(first frame, last frame, opening 0-1, "released" | "dropped" | "end")] in one episode.

    moved: how much the arm moved in each frame. A shut gripper on a resting arm is not a hold.
    """
    closed, span, sign, limit = scale
    opening, told = sign * (state - closed) / span, sign * (action - closed) / span
    wide = max(2, round(0.2 * fps))
    creep = np.ptp(sliding_window_view(np.pad(opening, wide // 2, mode="edge"), 2 * (wide // 2) + 1), axis=1)
    found = []
    for a, b in runs((opening - told > limit) & (opening > ABOVE) & (creep < STILL)):
        if b - a < LONG * fps or found and a < found[-1][1]:
            continue
        width = float(np.median(opening[a:b]))
        while b < len(opening) and abs(opening[b] - width) < STILL:  # the operator may relax the command, the object is still there
            b += 1
        found.append((a, b, width))
    out = []
    for a, b, width in found:
        if moved is not None and moved[a:b].sum() < CARRY * moved.sum():
            continue
        after = slice(b, min(len(opening), b + round(0.5 * fps)))
        if b >= len(opening) - 2:
            how = "end"
        elif opening[after].min() < width - 0.03 and told[max(0, b - wide) : after.stop].max() < width:
            how = "dropped"  # the fingers fell shut although nobody told them to open
        else:
            how = "released"
        out.append((int(a), int(b), round(width, 3), how))
    return out


def stops(opening, fps):
    """How often the fingers close from wide open and halt before they are shut, whatever the command says.

    Some operators close the gripper exactly to the width of the object. Then nothing shows in the command, and the
    halt may be a hold or only a pause. These episodes are "unclear" and never reported as empty.
    """
    wide, count, high = max(2, round(LONG * fps)), 0, opening[0]
    creep = np.ptp(sliding_window_view(opening, min(wide, len(opening))), axis=1)
    for a, b in runs(creep < STILL / 2):
        level = float(np.median(opening[a:b]))
        high = max(high, opening[: a + 1][-round(3 * fps) :].max())
        count += level > SHUT and high - level > 0.05
        high = level
    return count


def closes(opening, fps):
    """How often the fingers go from open to fully closed and stay there. The object may be too thin to feel."""
    wide, count, high = max(2, round(LONG * fps)), 0, opening[0]
    for a, b in runs(opening <= SHUT):
        high = opening[: a + 1].max()
        count += b - a >= wide and high > 0.1 and a > 0
    return count


def episode(state, action, scale, fps, moved=None):
    """One line about one gripper in one episode."""
    closed, span, sign, _ = scale
    opening, told = sign * (state - closed) / span, sign * (action - closed) / span
    found = holds(state, action, scale, fps, moved)
    return dict(frames=len(state), holds=len(found), held=sum(b - a for a, b, *_ in found) / fps, dropped=sum(h[3] == "dropped" for h in found), stops=stops(opening, fps), closes=closes(opening, fps),
                told_range=float(np.ptp(told)), moved_range=float(np.ptp(opening)), lowest=float(opening.min()), highest=float(opening.max()))
