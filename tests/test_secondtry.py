"""Fast checks without the simulator or the network."""

import numpy as np
import pandas as pd
import pytest

from secondtry.hands import SURE, Hand, Hands
from secondtry.score import interval, paired, summary


def feel(hand, told, did, steps):
    return [hand.feel(told, did) for _ in range(steps)]


def test_a_hand_that_closes_on_nothing_says_missed():
    hand = Hand()
    feel(hand, 1.0, 1.0, 5)
    assert "missed" in feel(hand, 0.0, 0.0, SURE + 2)


def test_a_hand_that_stops_on_the_cube_says_nothing():
    hand = Hand()
    feel(hand, 1.0, 1.0, 5)
    assert not any(feel(hand, 0.1, 0.6, 100))


def test_a_cube_that_slips_out_says_dropped():
    hand = Hand()
    feel(hand, 1.0, 1.0, 5)
    feel(hand, 0.1, 0.6, 50)
    assert "dropped" in feel(hand, 0.1, 0.1, SURE + 2)


def test_opening_on_purpose_is_not_a_drop():
    hand = Hand()
    feel(hand, 1.0, 1.0, 5)
    feel(hand, 0.1, 0.6, 50)
    assert not any(feel(hand, 1.0, 1.0, 50))


def test_a_hand_that_never_closes_says_nothing():
    assert not any(feel(Hand(), 1.0, 1.0, 200))


def test_joint_6_is_the_left_hand_and_13_the_right():
    hands, still = Hands(), np.ones(14)
    for _ in range(5):
        hands.feel(still, still)
    shut = still.copy()
    shut[13] = 0.0
    assert "missed" in [hands.feel(shut, shut) for _ in range(SURE + 2)]


def test_interval_contains_the_share_and_shrinks():
    low, high = interval(83, 100)
    wide = high - low
    assert low < 0.83 < high
    assert np.diff(interval(830, 1000))[0] < wide


def test_paired_counts_only_the_scenes_that_differ():
    a = pd.Series([True, True, False, False, False, False, False, False])
    b = pd.Series([True, False, True, True, True, True, True, True])
    gained, lost, p = paired(a, b)
    assert (gained, lost) == (6, 1)
    assert p == pytest.approx(2 * (1 + 7) / 128)


def test_summary_counts_a_false_done():
    table = pd.DataFrame([dict(seed=s, when="gripper", ever=True, kept=s > 0, first=200, tries=1, reasons="", claims_done=True) for s in range(4)])
    row = summary(table).loc["gripper"]
    assert row.false_done == 1 and row.holds_at_the_end == 0.75
