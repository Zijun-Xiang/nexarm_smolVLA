"""NexArm follower arm as a LeRobot robot, in SO-100 style units."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from functools import cached_property

from lerobot.cameras import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.motors import MotorCalibration
from lerobot.robots import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_nexarm_follower import NexArmFollowerConfig
from .protocol import JOINT_NAMES, N_JOINTS, POS_MAX, POS_MIN, NexArmBus
from .units import (
    DEG_PER_COUNT,
    GRIPPER_INDEX,
    ZERO_RAW,
    GlitchFilter,
    raw_limits,
    raw_to_units,
    units_to_raw,
)

logger = logging.getLogger(__name__)

CAUGHT_UP_COUNTS = 35  # ~3 degrees
MAX_READ_GAP_S = 1.0  # longer than this without a position reply is an error

# Stall guard. A servo that pushes against something for a few seconds trips its own overload
# protection and then stays limp until the arm is power-cycled, so pushing is stopped early.
STALL_FRESH_S = 0.25  # the guard only trusts a position reading this recent
STALL_ERR_COUNTS = 120  # command this far (~10 deg) from the measured position ...
STALL_MOVE_COUNTS = 15  # ... while the joint moves less than this ...
STALL_TIME_S = 1.0  # ... for this long: stop pushing
STALL_REJOIN_COUNTS = 150  # the joint follows again once the target is back within this (~13 deg)


class NexArmFollower(Robot):
    """Hiwonder NexArm follower. Observations and actions use ``<joint>.pos`` keys like the SO-100."""

    config_class = NexArmFollowerConfig
    name = "nexarm_follower"
    supports_position_hold = True

    def __init__(self, config: NexArmFollowerConfig):
        super().__init__(config)
        self.config = config
        self.bus = NexArmBus(config.port, config.baudrate)
        self.cameras = make_cameras_from_configs(config.cameras)
        self._filter = GlitchFilter(reject_edges=True)
        self._cmd: list[float] | None = None  # last commanded raw position
        self._caught_up = False
        self._last_send_t: float | None = None
        self._last_read_t = 0.0
        self.read_misses = 0
        self._stall_since: list[float | None] = [None] * N_JOINTS
        self._stall_ref = [0.0] * N_JOINTS
        self.stalled = [False] * N_JOINTS

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {key: (cam.height, cam.width, 3) for key, cam in self.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return bool(self.calibration)

    # ------------------------------------------------------------------ connection
    def _stable_read(self) -> list[int]:
        """Three readings that agree, before anything is commanded."""
        reads: list[list[int]] = []
        for _ in range(15):
            with contextlib.suppress(TimeoutError):
                p = self.bus.read_positions(retries=1)
                if not any(self._filter.is_edge(v) for v in p):
                    reads.append(p)
                    last3 = reads[-3:]
                    if len(last3) == 3 and all(
                        abs(last3[i][j] - last3[2][j]) <= 25 for i in range(2) for j in range(N_JOINTS)
                    ):
                        return last3[2]
            time.sleep(0.03)
        raise ConnectionError(
            f"The follower on {self.config.port} gave no stable position readings in bridge mode. "
            "Is its 12 V supply switched on?"
        )

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        # A follower outside bridge mode answers the firmware request and no position request; the
        # leader does the opposite. A follower that is still in bridge mode looks like a leader, so
        # this can only warn.
        if self.bus.firmware_version() is None:
            logger.warning(
                f"{self.config.port} did not identify itself as a follower board (normal if it is still in "
                "bridge mode). Make sure this is the follower's port and not the leader's."
            )
        self.bus.set_bridge_mode(True)
        try:
            hold = self._stable_read()
        except Exception:
            self.bus.set_bridge_mode(False)
            self.bus.disconnect()
            raise
        if not self.calibration:
            self._set_default_calibration()
        self.configure()
        # Hold exactly where the arm already is.
        self.bus.write_positions(hold)
        self.bus.set_torque(True)
        self.bus.write_positions(hold)
        self._filter.reset(hold)
        self._last_read_t = time.monotonic()
        self.read_misses = 0
        self._cmd = [float(p) for p in hold]
        self._caught_up = False
        self._last_send_t = None
        self._stall_since = [None] * N_JOINTS
        self.stalled = [False] * N_JOINTS
        for cam in self.cameras.values():
            cam.connect()
        logger.info(f"{self} connected, holding {hold}.")

    def configure(self) -> None:
        self.bus.set_motion_params(self.config.motion_acc, self.config.motion_speed)
        time.sleep(0.02)

    # ------------------------------------------------------------------ calibration
    def _set_default_calibration(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            lo, hi = raw_limits(i)
            self.calibration[name] = MotorCalibration(
                id=i + 1, drive_mode=0, homing_offset=ZERO_RAW, range_min=lo, range_max=hi
            )

    def calibrate(self) -> None:
        """Record the range each joint may be commanded to (raw counts) by moving the arm by hand.

        The unit conversion itself is fixed (see units.py); this only narrows the allowed range.
        """
        input(
            "\nThe follower will go limp. Hold the arm, then press ENTER. "
            "Move every joint through the range you want to allow, then press ENTER again."
        )
        self.bus.set_torque(False)
        lows = [POS_MAX] * N_JOINTS
        highs = [POS_MIN] * N_JOINTS
        done = threading.Event()
        threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
        last = None
        while not done.is_set():
            with contextlib.suppress(TimeoutError):
                last = self._filter(self.bus.read_positions(retries=1))
                lows = [min(a, b) for a, b in zip(lows, last, strict=True)]
                highs = [max(a, b) for a, b in zip(highs, last, strict=True)]
                print("  ".join(f"{n[:9]}:{lo}-{hi}" for n, lo, hi in zip(JOINT_NAMES, lows, highs, strict=True)), end="\r")
            time.sleep(0.03)
        if last is not None:
            self.bus.write_positions(last)
            self.bus.set_torque(True)
            self._cmd = [float(p) for p in last]
        for i, name in enumerate(JOINT_NAMES):
            self.calibration[name] = MotorCalibration(
                id=i + 1, drive_mode=0, homing_offset=ZERO_RAW, range_min=int(lows[i]), range_max=int(highs[i])
            )
        self._save_calibration()
        print(f"\nCalibration saved to {self.calibration_fpath}")

    # ------------------------------------------------------------------ control
    def _read_raw(self) -> list[int]:
        """Filtered raw positions. The board skips a reply now and then: a short gap is bridged with
        the last reading so that one lost packet does not end a recording."""
        try:
            raw = self.bus.read_positions(retries=2, timeout=0.04)
        except TimeoutError:
            self.read_misses += 1
            if self._filter.last is None or time.monotonic() - self._last_read_t > MAX_READ_GAP_S:
                raise
            if self.read_misses in (1, 10, 100):
                logger.warning(f"{self}: position reply missed ({self.read_misses} so far), reusing the last one.")
            return list(self._filter.last)
        now = time.monotonic()
        if now - self._last_read_t > STALL_FRESH_S and not any(self._filter.is_edge(v) for v in raw):
            # After a pause in reading the arm may really be somewhere else: the jump filter, which
            # compares with the previous tick, would hold the old value back.
            self._filter.reset(raw)
        self._last_read_t = now
        return self._filter(raw)

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        units = raw_to_units(self._read_raw())
        obs: RobotObservation = {f"{name}.pos": float(units[i]) for i, name in enumerate(JOINT_NAMES)}
        for key, cam in self.cameras.items():
            obs[key] = cam.read_latest()
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Move towards the given joint targets. Returns the command actually sent (rate limited)."""
        assert self._cmd is not None
        current_units = raw_to_units(self._cmd)
        values = [float(action.get(f"{name}.pos", current_units[i])) for i, name in enumerate(JOINT_NAMES)]
        target = units_to_raw(values)
        for i, name in enumerate(JOINT_NAMES):
            cal = self.calibration.get(name)
            if cal is not None:
                target[i] = max(cal.range_min, min(cal.range_max, target[i]))

        now = time.perf_counter()
        dt = 1 / 30 if self._last_send_t is None else max(0.005, min(0.1, now - self._last_send_t))
        self._last_send_t = now
        speed = self.config.max_speed_deg_s if self._caught_up else self.config.catch_up_speed_deg_s
        step = speed / DEG_PER_COUNT * dt
        self._cmd = [c + max(-step, min(step, t - c)) for c, t in zip(self._cmd, target, strict=True)]
        self._stall_guard(target, now)
        if not self._caught_up and all(
            abs(t - c) <= CAUGHT_UP_COUNTS for c, t in zip(self._cmd, target, strict=True)
        ):
            self._caught_up = True

        self.bus.write_positions([int(round(c)) for c in self._cmd])
        sent = raw_to_units(self._cmd)
        return {f"{name}.pos": float(sent[i]) for i, name in enumerate(JOINT_NAMES)}

    def _stall_guard(self, target: list[float], now: float) -> None:
        """Stop pushing a joint that does not move (blocked, or its servo has gone limp)."""
        actual = self._filter.last
        if actual is None or self._cmd is None:
            return
        if time.monotonic() - self._last_read_t > STALL_FRESH_S:
            # Nobody has read the positions lately (a caller that only sends): nothing to judge by.
            self._stall_since = [None] * N_JOINTS
            return
        for j in range(GRIPPER_INDEX):  # not the gripper: it has to keep squeezing
            if self.stalled[j]:
                if abs(target[j] - actual[j]) <= STALL_REJOIN_COUNTS:
                    self.stalled[j] = False
                    self._stall_since[j] = None
                else:
                    self._cmd[j] = float(actual[j])
                continue
            if abs(self._cmd[j] - actual[j]) <= STALL_ERR_COUNTS:
                self._stall_since[j] = None
            elif self._stall_since[j] is None or abs(actual[j] - self._stall_ref[j]) > STALL_MOVE_COUNTS:
                self._stall_since[j] = now
                self._stall_ref[j] = actual[j]
            elif now - self._stall_since[j] > STALL_TIME_S:
                self.stalled[j] = True
                self._cmd[j] = float(actual[j])
                logger.warning(
                    f"{self}: {JOINT_NAMES[j]} is not following (blocked, or the servo is limp). Stopped pushing; "
                    "it follows again when the leader comes back to it. A limp servo needs a power cycle."
                )

    def hold(self) -> None:
        """Stop where the arm is."""
        with contextlib.suppress(Exception):
            p = self._read_raw()
            self.bus.write_positions(p)
            self._cmd = [float(v) for v in p]

    def disconnect(self) -> None:
        for cam in self.cameras.values():
            with contextlib.suppress(Exception):
                cam.disconnect()
        if self.bus.is_connected:
            with contextlib.suppress(Exception):
                self.hold()
                if self.config.disable_torque_on_disconnect:
                    time.sleep(0.4)
                    self.bus.set_torque(False)
            with contextlib.suppress(Exception):
                self.bus.set_bridge_mode(False)
            self.bus.disconnect()
        logger.info(f"{self} disconnected ({self.read_misses} position replies missed).")
