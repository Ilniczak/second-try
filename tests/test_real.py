"""The hold detector for real robots, on signals made by hand."""

import numpy as np

from secondtry.real.holds import episode, holds, travel

FPS = 30


def recording(object_width, squeeze=True):
    """Told and measured gripper: rest, open, close on something this wide, carry, release, shut."""
    told = np.r_[np.zeros(30), np.linspace(0, 100, 15), np.full(30, 100.0), np.linspace(100, 0 if squeeze else object_width, 15),
                 np.full(60, 0.0 if squeeze else object_width), np.linspace(0, 100, 15), np.full(20, 100.0), np.linspace(100, 0, 15), np.zeros(30)]
    did = told.copy()
    did[75:150] = np.maximum(told[75:150], object_width)
    return did, told


def read(did, told, moved=None):
    return holds(did, told, travel(did, told), FPS, moved)


def test_an_object_shows_as_one_hold_of_its_width():
    found = read(*recording(40))
    assert len(found) == 1
    assert abs(found[0][2] - 0.4) < 0.03 and found[0][3] == "released"


def test_closing_on_nothing_is_no_hold():
    did, told = recording(0)
    assert not read(did, told)
    assert episode(did, told, travel(did, told), FPS)["closes"] >= 1


def test_a_gripper_that_counts_the_other_way_round():
    did, told = recording(40)
    assert len(read(-did, -told)) == 1


def test_an_operator_who_stops_at_the_width_is_unclear_not_empty():
    did, told = recording(40, squeeze=False)
    assert not read(did, told)
    assert episode(did, told, travel(did, told), FPS)["stops"] >= 1


def test_a_shut_hand_on_a_resting_arm_is_not_a_hold():
    did, told = recording(40)
    moved = np.zeros(len(did))
    moved[:80] = 1.0
    assert not read(did, told, moved)
    assert len(read(did, told, np.ones(len(did)))) == 1


def test_an_object_that_slips_out_is_dropped():
    did, told = recording(40)
    did[110:135] = told[110:135]
    assert read(did, told)[0][3] == "dropped"
