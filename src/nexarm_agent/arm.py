"""Motion primitives for the follower on top of the LeRobot driver.

Everything here streams joint targets at 30 Hz through ``NexArmFollower.send_action``, so the
driver's protections (rate limit, joint ranges, stall guard) stay in force. On top of that:

* moves are smooth (minimum-jerk) and slow by default;
* straight-line moves of the gripper (for going down to a cube and back up) re-solve the inverse
  kinematics on every tick;
* a guarded descent stops as soon as a joint lags behind its command, which is what happens when
  the gripper touches the table or a cube. Pressing on, the shoulder servo would trip its
  overload protection;
* the gripper closes until it stops on the cube and then squeezes only a little.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig

from .kinematics import JOINT_LIMITS, JOINTS, ArmGeometry, Unreachable, forward, inverse

log = logging.getLogger(__name__)

FPS = 30
# Start pose of the demonstrations (median of their first frames): folded, out of the top
# camera's view of the mat.
PARK = {"shoulder_pan": -34.8, "shoulder_lift": -42.5, "elbow_flex": 37.4, "wrist_flex": 65.2,
        "wrist_roll": -91.1, "gripper": 15.0}
GRIPPER_OPEN = 90.0


class MotionError(RuntimeError):
    pass


class Arm:
    # Motion style. The defaults are slow and smooth (minimum-jerk). `fast()` multiplies every
    # speed and uses constant-speed profiles, closer to how a person teleoperates.
    speed_scale = 1.0
    smooth = True

    def __init__(self, port: str, geo: ArmGeometry | None = None, on_tick: Callable[[dict, dict], None] | None = None):
        self.robot = NexArmFollower(NexArmFollowerConfig(port=port, id="nexarm_agent"))
        self.geo = geo or ArmGeometry()
        self.on_tick = on_tick  # called with (observation, action) every tick, e.g. for recording
        self.cmd: dict[str, float] = {}

    def fast(self, scale: float = 2.5) -> None:
        self.speed_scale = scale
        self.smooth = False

    def _profile(self, t: float) -> float:
        return _min_jerk(t) if self.smooth else t

    # ---------------------------------------------------------------- basics
    def connect(self) -> None:
        self.robot.connect()
        self.cmd = self.read()

    def disconnect(self) -> None:
        self.robot.disconnect()

    def read(self) -> dict[str, float]:
        obs = self.robot.get_observation()
        return {j: float(obs[f"{j}.pos"]) for j in JOINTS}

    def _tick(self, target: dict[str, float]) -> dict[str, float]:
        t0 = time.perf_counter()
        obs = self.robot.get_observation()
        action = {f"{j}.pos": float(target[j]) for j in JOINTS}
        self.robot.send_action(action)
        self.cmd = dict(target)
        if self.on_tick is not None:
            self.on_tick(obs, action)
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
        return {j: float(obs[f"{j}.pos"]) for j in JOINTS}

    def hold(self, seconds: float) -> dict[str, float]:
        state = self.read()
        for _ in range(max(1, int(seconds * FPS))):
            state = self._tick(self.cmd)
        return state

    # ---------------------------------------------------------------- joint moves
    def move_joints(self, target: dict[str, float], speed: float = 40.0, settle: float = 0.4,
                    tol: float = 4.0, check: tuple[str, ...] | None = None) -> dict[str, float]:
        """Smooth move to the joint target. ``speed`` is the peak speed of the joint that moves most."""
        start = dict(self.cmd)
        # Targets inside the range the planner may use (a joint can rest outside it, e.g. a wrist
        # roll turned past 120 degrees by hand; it is brought back in).
        target = {j: min(max(float(target.get(j, start[j])), JOINT_LIMITS[j][0]), JOINT_LIMITS[j][1]) for j in JOINTS}
        span = max(abs(target[j] - start[j]) for j in JOINTS if j != "gripper")
        speed *= self.speed_scale
        if self.smooth:
            duration = max(0.4, 1.875 * span / speed)  # min-jerk peak speed is 1.875 x the average
        else:
            duration = max(0.15, span / speed)
            settle *= 0.3
        n = max(1, int(duration * FPS))
        state = start
        for i in range(1, n + 1):
            s = self._profile(i / n)
            state = self._tick({j: start[j] + (target[j] - start[j]) * s for j in JOINTS})
        t_end = time.perf_counter() + settle + 1.5
        while time.perf_counter() < t_end:
            state = self._tick(target)
            if _err(state, target) < tol and time.perf_counter() > t_end - 1.5:
                break
        worst = max(check or [j for j in JOINTS if j != "gripper"], key=lambda j: abs(state[j] - target[j]))
        if abs(state[worst] - target[worst]) > 3 * tol:
            raise MotionError(
                f"{worst} did not reach its target ({state[worst]:.1f} vs {target[worst]:.1f}). "
                "Is it blocked, or has the servo gone limp (power-cycle the 12 V)?"
            )
        return state

    def park(self) -> None:
        self.move_joints({**PARK, "gripper": self.cmd.get("gripper", PARK["gripper"])}, speed=45)

    # ---------------------------------------------------------------- cartesian moves
    def pose(self) -> tuple[float, float, float]:
        p = forward(self.read(), self.geo)
        return p.x, p.y, p.z

    def ik(self, x: float, y: float, z: float, roll: float, gripper: float, pitch: float = 180.0) -> dict[str, float]:
        return inverse(x, y, z, pitch=pitch, roll=roll, gripper=gripper, geo=self.geo)

    def move_to(self, x: float, y: float, z: float, roll: float, gripper: float, speed: float = 40.0) -> dict:
        """Joint-space move to a gripper position (pointing down)."""
        return self.move_joints(self.ik(x, y, z, roll, gripper), speed=speed)

    def move_line(self, xyz_to: tuple[float, float, float], roll: float, gripper: float, speed: float = 0.03,
                  guard_deg: float | None = None) -> tuple[dict, bool]:
        """Straight line of the grasp point to ``xyz_to`` (m/s). With ``guard_deg`` stop early when
        shoulder, elbow or wrist lag behind their command by more than that: contact.
        Returns (state, touched)."""
        x0, y0, z0 = forward(self.cmd, self.geo).x, forward(self.cmd, self.geo).y, forward(self.cmd, self.geo).z
        x1, y1, z1 = xyz_to
        dist = math.dist((x0, y0, z0), (x1, y1, z1))
        n = max(2, int(dist / (speed * self.speed_scale) * FPS))
        state = self.read()
        lag_ticks = 0
        for i in range(1, n + 1):
            s = self._profile(i / n)
            tgt = self.ik(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, z0 + (z1 - z0) * s, roll, gripper)
            state = self._tick(tgt)
            if guard_deg is not None:
                lag = max(abs(state[j] - self.cmd[j]) for j in ("shoulder_lift", "elbow_flex", "wrist_flex"))
                lag_ticks = lag_ticks + 1 if lag > guard_deg else 0
                if lag_ticks >= 3:
                    # Stop where the arm really is, a little above, so nothing keeps pressing.
                    p = forward(state, self.geo)
                    back = self.ik(p.x, p.y, p.z + 0.004, roll, gripper)
                    for _ in range(int(0.3 * FPS)):
                        state = self._tick(back)
                    return state, True
        for _ in range(int((0.3 if self.smooth else 0.1) * FPS)):
            state = self._tick(self.cmd)
        return state, False

    # ---------------------------------------------------------------- gripper
    def set_gripper(self, value: float, seconds: float = 0.6) -> float:
        seconds /= self.speed_scale
        tgt = dict(self.cmd)
        tgt["gripper"] = value
        state = self.read()
        for _ in range(int(seconds * FPS)):
            state = self._tick(tgt)
        return state["gripper"]

    def grasp(self, squeeze: float = 8.0, speed: float = 60.0) -> tuple[bool, float]:
        """Close until the fingers stop on something, then squeeze lightly. Returns (holding, opening).

        Always closes at the same gentle speed, also in fast mode: closing faster than the servo can
        follow looks exactly like fingers stopped by a cube.
        """
        tgt = dict(self.cmd)
        g = tgt["gripper"]
        state = self.read()
        stopped_at = None
        while g > 0:
            g = max(0.0, g - speed / FPS)
            tgt["gripper"] = g
            state = self._tick(tgt)
            if state["gripper"] - g > 12:  # the fingers no longer follow: on the cube, or just late?
                for _ in range(int(0.25 * FPS)):
                    state = self._tick(tgt)
                if state["gripper"] - g > 6:  # still held open: something is between the fingers
                    stopped_at = state["gripper"]
                    break
        if stopped_at is None:
            state = self.hold(0.3)
            return state["gripper"] > 6.0, state["gripper"]
        tgt["gripper"] = max(0.0, stopped_at - squeeze)
        for _ in range(int(0.4 * FPS)):
            state = self._tick(tgt)
        return True, state["gripper"]

    # ---------------------------------------------------------------- checks
    def check_shoulder(self) -> None:
        """Nudge shoulder_lift a few degrees and back: a limp servo (overload trip) shows up here."""
        start = dict(self.cmd)
        for delta in (-6.0, 0.0):
            tgt = {**start, "shoulder_lift": start["shoulder_lift"] + delta}
            try:
                self.move_joints(tgt, speed=20, tol=2.5, check=("shoulder_lift",))
            except MotionError as e:
                raise MotionError(
                    "shoulder_lift does not follow. Switch the follower's 12 V off for 5 s and on again, "
                    "then start again."
                ) from e


def _min_jerk(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _err(a: dict, b: dict) -> float:
    return max(abs(a[j] - b[j]) for j in JOINTS if j != "gripper")


__all__ = ["Arm", "MotionError", "PARK", "GRIPPER_OPEN", "Unreachable"]
