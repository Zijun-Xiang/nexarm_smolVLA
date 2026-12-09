"""Skills: what the planner can ask the arm to do.

The planner only ever talks to the `Skills` interface. `CodedSkills` implements it with the
calibration, inverse kinematics and the motion primitives in arm.py. A learned policy can
implement the same interface later (route A): its `pick` would run SmolVLA with an instruction
such as "pick up the pink cube" built from `Target.description`, and its `place` likewise, so
the planner and the comparison between the two routes stay the same.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np

from .arm import GRIPPER_OPEN, Arm, MotionError
from .calibration import SceneCalibration, background_path
from .kinematics import Unreachable, forward, inverse, roll_for_yaw
from .perception import Camera, Cube, DetectParams, annotate, detect_cubes

log = logging.getLogger(__name__)

APPROACH_HEIGHT = 0.07  # above the grasp height, metres


@dataclass
class Target:
    """What a skill acts on. Coded skills use the measured position; a policy would use the words."""

    description: str  # e.g. "the pink cube near the middle of the mat"
    cube: Cube | None = None
    xy: tuple[float, float] | None = None  # metres, arm frame
    yaw: float | None = None  # cube edge direction, degrees, arm frame
    stack_height: int = 1  # place: cubes already at this spot (0 = the bare mat); pick: the cube's level


@dataclass
class SkillResult:
    ok: bool
    message: str
    data: dict = field(default_factory=dict)


@dataclass
class Observation:
    image: np.ndarray  # raw top-camera picture
    annotated: np.ndarray  # with the cube numbers drawn on it
    cubes: list[Cube]
    targets: dict[int, Target]  # by cube number
    wrist: np.ndarray | None = None


class Skills(Protocol):
    def observe(self) -> Observation: ...
    def pick(self, target: Target) -> SkillResult: ...
    def place(self, target: Target) -> SkillResult: ...
    def home(self) -> SkillResult: ...


class CodedSkills:
    def __init__(self, arm: Arm | None, top: Camera, cal: SceneCalibration, wrist: Camera | None = None):
        self.arm = arm
        self.top = top
        self.wrist = wrist
        self.cal = cal
        self.detect = DetectParams(workspace=[tuple(p) for p in cal.workspace]) if cal.workspace else DetectParams()
        bg = background_path()
        if bg.exists():
            self.detect.background = cv2.imread(str(bg))
        self.holding = False
        self.parked = False

    # ---------------------------------------------------------------- observe
    def observe(self) -> Observation:
        if self.arm is not None and not self.parked:
            self.arm.park()
            self.parked = True
        img = self.top.latest(settle=0.3)
        cubes = detect_cubes(img, self.detect)
        targets = {}
        for c in cubes:
            x, y = self.cal.pixel_to_xy(c.u, c.v)
            targets[c.id] = Target(
                description=f"the {c.color} cube (number {c.id})", cube=c, xy=(x, y), yaw=self.cal.yaw_of_box(c.box)
            )
        wrist = self.wrist.latest() if self.wrist is not None else None
        return Observation(img, annotate(img, cubes), cubes, targets, wrist)

    def reachable(self, t: Target) -> bool:
        try:
            x, y = t.xy
            inverse(x, y, self.cal.grasp_z(x, y) + APPROACH_HEIGHT, geo=self.cal.geo)
            inverse(x, y, self.cal.grasp_z(x, y), geo=self.cal.geo)
            return True
        except Unreachable:
            return False

    def _roll(self, t: Target, pan: float) -> float:
        if self.cal.roll_fitted and t.yaw is not None:
            return roll_for_yaw(t.yaw, pan, self.cal.geo, self.cal.roll_zero, self.cal.roll_sign)
        return self.cal.roll_zero

    # ---------------------------------------------------------------- pick
    def pick(self, target: Target) -> SkillResult:
        arm = self._need_arm()
        if self.holding:
            return SkillResult(False, "Already holding a cube: place it first.")
        x, y = target.xy
        # The cube's level: 1 on the mat, 2 on top of another cube, ...
        z = self.cal.grasp_z(x, y) + (target.stack_height - 1) * self.cal.cube_size
        try:
            above = arm.ik(x, y, z + APPROACH_HEIGHT, 0.0, GRIPPER_OPEN)
            roll = self._roll(target, above["shoulder_pan"])
            above["wrist_roll"] = roll
            arm.ik(x, y, z, roll, GRIPPER_OPEN)  # check the bottom is reachable before moving
        except Unreachable as e:
            return SkillResult(False, f"Cannot reach {target.description}: {e}")
        self.parked = False
        try:
            arm.move_joints(above, speed=45)
            _, touched = arm.move_line((x, y, z), roll, GRIPPER_OPEN, speed=0.03, guard_deg=3.0)
            holding, opening = arm.grasp()
            arm.move_line((x, y, z + APPROACH_HEIGHT), roll, arm.cmd["gripper"], speed=0.04)
            if holding:
                # Still there after lifting? A cube that slipped out lets the fingers close.
                g = arm.hold(0.3)["gripper"]
                holding = g > 6.0 and g > opening - 12
            self.holding = holding
        except MotionError as e:
            return SkillResult(False, f"Motion stopped: {e}")
        data = {"x_mm": round(x * 1000), "y_mm": round(y * 1000), "touched_early": touched}
        if not holding:
            arm.set_gripper(GRIPPER_OPEN)
            return SkillResult(False, "The gripper closed on nothing: the cube was missed.", data)
        return SkillResult(True, f"Holding {target.description}.", data)

    # ---------------------------------------------------------------- place
    def place(self, target: Target) -> SkillResult:
        arm = self._need_arm()
        if not self.holding:
            return SkillResult(False, "Not holding a cube.")
        x, y = target.xy
        z = self.cal.grasp_z(x, y) + target.stack_height * self.cal.cube_size
        g_hold = arm.cmd["gripper"]
        try:
            above = arm.ik(x, y, z + APPROACH_HEIGHT, 0.0, g_hold)
            roll = self._roll(target, above["shoulder_pan"])
            above["wrist_roll"] = roll
            arm.ik(x, y, z, roll, g_hold)
        except Unreachable as e:
            return SkillResult(False, f"Cannot reach {target.description}: {e}")
        self.parked = False
        z_mat = self.cal.grasp_z(x, y)
        try:
            arm.move_joints(above, speed=35)
            # Go down until the held cube touches what is below it, a little past the expected
            # height. If nothing is there yet (the stack is shorter than thought: a cube fell),
            # keep feeling down to the mat. Releasing right on contact never drops the cube.
            _, touched = arm.move_line((x, y, z - 0.004), roll, g_hold, speed=0.025, guard_deg=3.0)
            if not touched and z - 0.004 > z_mat + 0.003:
                _, touched = arm.move_line((x, y, z_mat - 0.002), roll, g_hold, speed=0.025, guard_deg=3.0)
            z_now = forward(arm.cmd, self.cal.geo).z - (0.004 if touched else 0.0)  # a touch backs off 4 mm
            below = max(0, round((z_now - z_mat) / self.cal.cube_size))  # cubes under the placed one
            arm.set_gripper(GRIPPER_OPEN, seconds=0.6)
            self.holding = False
            arm.move_line((x, y, z + APPROACH_HEIGHT), roll, GRIPPER_OPEN, speed=0.04)
        except MotionError as e:
            return SkillResult(False, f"Motion stopped: {e}")
        note = "" if below == target.stack_height else \
            f" It touched down {below} cube(s) high, not {target.stack_height} as expected."
        return SkillResult(True, f"Released the cube on {target.description}.{note}",
                           {"x_mm": round(x * 1000), "y_mm": round(y * 1000), "touched": touched,
                            "cubes_below": below})

    def home(self) -> SkillResult:
        arm = self._need_arm()
        arm.park()
        self.parked = True
        return SkillResult(True, "Arm parked.")

    def _need_arm(self) -> Arm:
        if self.arm is None:
            raise RuntimeError("No arm connected (dry run)")
        return self.arm


class DryRunSkills(CodedSkills):
    """Same planning interface without moving anything: skills only report what they would do."""

    def __init__(self, top: Camera, cal: SceneCalibration, wrist: Camera | None = None):
        super().__init__(None, top, cal, wrist)

    def pick(self, target: Target) -> SkillResult:
        if self.holding:
            return SkillResult(False, "Already holding a cube: place it first.")
        self.holding = True
        time.sleep(0.2)
        return SkillResult(True, f"(dry run) would pick {target.description} at {np.round(target.xy, 3).tolist()} m")

    def place(self, target: Target) -> SkillResult:
        if not self.holding:
            return SkillResult(False, "Not holding a cube.")
        self.holding = False
        return SkillResult(True, f"(dry run) would place on {target.description} (stack of {target.stack_height})")

    def home(self) -> SkillResult:
        return SkillResult(True, "(dry run) parked")
