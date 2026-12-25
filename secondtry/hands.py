"""Tells from the gripper alone whether a hand holds something. No camera, no learning.

A hand that closes on nothing reaches the position it was told to reach. A hand that closes on an object stops early.
The gap between the command and the measured opening is the sense of touch every robot already has.
"""

import numpy as np

CLOSED, OPEN = 0.35, 0.60  # commands below and above these count as "close" and "open"
FULL, EMPTY = 0.20, 0.10  # a gap above FULL means an object, below EMPTY means nothing
SURE = 10  # steps in a row before the hand believes it (0.2 s)


class Hand:
    def __init__(self):
        self.reset()

    def reset(self):
        self.holds, self.armed, self.full, self.empty = False, False, 0, 0

    def feel(self, command, opening):
        """Returns "missed", "dropped" or None."""
        gap = opening - command
        self.full = self.full + 1 if command < CLOSED and gap > FULL else 0
        self.empty = self.empty + 1 if command < CLOSED and gap < EMPTY else 0
        if command > OPEN:  # the policy let go, or is getting ready for a grasp
            self.holds, self.armed = False, True
        if self.full >= SURE:
            self.holds, self.armed = True, False
        if self.empty >= SURE:
            event = "dropped" if self.holds else "missed" if self.armed else None
            self.holds, self.armed = False, False
            return event
        return None


class Hands:
    """Both hands of the ALOHA robot. Joint 6 is the left gripper, joint 13 the right one."""

    def __init__(self):
        self.left, self.right = Hand(), Hand()

    def reset(self):
        self.left.reset(), self.right.reset()

    def feel(self, action, joints):
        action, joints = np.asarray(action), np.asarray(joints)
        left = self.left.feel(action[6], joints[6])
        right = self.right.feel(action[13], joints[13])
        return left or right
