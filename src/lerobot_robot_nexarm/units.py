"""Conversion between NexArm raw servo counts and SO-100 style units.

SmolVLA was pretrained on SO-100 data: six values per arm, the five arm joints in degrees
around the middle of their range and the gripper as 0 (closed) .. 100 (open). The NexArm has
the same joint layout, so its raw counts are converted to that convention here. Leader and
follower both speak these units, so datasets and policies never see raw counts.

The conversion is a fixed property of the embodiment (not a per-device calibration):
raw 2048 is the factory middle of every NexArm joint.
"""

from __future__ import annotations

from collections.abc import Sequence

from .protocol import JOINT_NAMES, N_JOINTS, POS_MAX, POS_MIN

ZERO_RAW = 2048
DEG_PER_COUNT = 360.0 / 4096.0

# +1 keeps the servo's own direction, -1 flips it. Chosen so that each joint moves in the same
# direction as the matching SO-100 joint for a positive change (see docs/joint_conventions.md).
JOINT_SIGN = {
    "shoulder_pan": 1,
    "shoulder_lift": -1,  # SO-100: positive = upper arm leans forward; the NexArm servo counts down
    "elbow_flex": -1,  # SO-100: positive = elbow folded; the NexArm servo counts down when folding
    "wrist_flex": 1,
    "wrist_roll": 1,
}

# Follower gripper travel, as used by the vendor's leader->follower mapping.
GRIPPER_CLOSED_RAW = 1195
GRIPPER_OPEN_RAW = 2833

EDGE_KEEPOUT = 10  # never command closer than this to 0 / 4095
GRIPPER_INDEX = N_JOINTS - 1


def raw_to_units(raw: Sequence[float]) -> list[float]:
    out = []
    for i, name in enumerate(JOINT_NAMES):
        if i == GRIPPER_INDEX:
            out.append(100.0 * (raw[i] - GRIPPER_CLOSED_RAW) / (GRIPPER_OPEN_RAW - GRIPPER_CLOSED_RAW))
        else:
            out.append(JOINT_SIGN[name] * (raw[i] - ZERO_RAW) * DEG_PER_COUNT)
    return out


def units_to_raw(values: Sequence[float]) -> list[float]:
    """Inverse of :func:`raw_to_units`, clamped to the range the servos accept."""
    out = []
    for i, name in enumerate(JOINT_NAMES):
        if i == GRIPPER_INDEX:
            raw = GRIPPER_CLOSED_RAW + values[i] / 100.0 * (GRIPPER_OPEN_RAW - GRIPPER_CLOSED_RAW)
            lo, hi = sorted((GRIPPER_CLOSED_RAW, GRIPPER_OPEN_RAW))
        else:
            raw = ZERO_RAW + JOINT_SIGN[name] * values[i] / DEG_PER_COUNT
            lo, hi = POS_MIN + EDGE_KEEPOUT, POS_MAX - EDGE_KEEPOUT
        out.append(max(lo, min(hi, raw)))
    return out


def leader_to_follower_raw(leader_raw: Sequence[int], offsets: Sequence[int] = (0,) * N_JOINTS) -> list[int]:
    """Vendor mapping from leader counts to follower counts.

    The leader servos count turns, so a reading can be a multiple of 4096 off; it is folded
    into one turn first. Joint 2 is mounted mirrored and the gripper trigger is rescaled.
    ``offsets`` (follower counts) correct small assembly differences between the two arms.
    """
    out = []
    for i, value in enumerate(leader_raw):
        p = int(value) % 4096
        if i == 1:
            p = 4096 - p
        elif i == GRIPPER_INDEX:
            p = max(GRIPPER_CLOSED_RAW, min(GRIPPER_OPEN_RAW, GRIPPER_OPEN_RAW + (p - 2048) * 4))
        out.append(max(POS_MIN, min(POS_MAX, p + int(offsets[i]))))
    return out


class GlitchFilter:
    """Drops single-tick outliers from a stream of raw readings.

    A jump larger than ``max_jump`` counts in one tick is only believed after it has been seen
    ``confirm`` ticks in a row. With ``reject_edges`` readings at 0 / 4095 are never believed
    (the follower returns those on a dropped packet).
    """

    def __init__(self, reject_edges: bool, max_jump: int = 500, confirm: int = 3, edge_margin: int = 5):
        self.reject_edges = reject_edges
        self.max_jump = max_jump
        self.confirm = confirm
        self.edge_margin = edge_margin
        self.last: list[int] | None = None
        self._pending = [0] * N_JOINTS
        self.glitches = 0

    def reset(self, positions: Sequence[int] | None = None) -> None:
        self.last = list(positions) if positions is not None else None
        self._pending = [0] * N_JOINTS

    def is_edge(self, value: int) -> bool:
        return value <= POS_MIN + self.edge_margin or value >= POS_MAX - self.edge_margin

    def __call__(self, raw: Sequence[int]) -> list[int]:
        if self.last is None:
            self.last = list(raw)
            return list(raw)
        out = list(self.last)
        for j, v in enumerate(raw):
            edge = self.reject_edges and self.is_edge(v)
            if edge or abs(v - self.last[j]) > self.max_jump:
                self._pending[j] += 1
                self.glitches += 1
                if self._pending[j] >= self.confirm and not edge:
                    out[j] = v
                    self._pending[j] = 0
            else:
                out[j] = v
                self._pending[j] = 0
        self.last = out
        return list(out)
