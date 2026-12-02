"""NexArm leader arm as a LeRobot teleoperator, in the follower's SO-100 style units."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any

from lerobot.lerobot_types import RobotAction
from lerobot.motors import MotorCalibration
from lerobot.teleoperators import Teleoperator
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_nexarm_leader import NexArmLeaderConfig
from .protocol import JOINT_NAMES, POS_MAX, POS_MIN, NexArmBus
from .units import GlitchFilter, leader_to_follower_raw, raw_to_units

logger = logging.getLogger(__name__)


class NexArmLeader(Teleoperator):
    """Hand-moved NexArm leader. ``get_action`` returns follower joint targets.

    The calibration file holds one offset per joint (``homing_offset``, in follower counts)
    that is added after the vendor leader->follower mapping. All zero by default.
    """

    config_class = NexArmLeaderConfig
    name = "nexarm_leader"

    def __init__(self, config: NexArmLeaderConfig):
        super().__init__(config)
        self.config = config
        self.bus = NexArmBus(config.port, config.baudrate)
        self._filter = GlitchFilter(reject_edges=False)
        # The leader board takes ~15 ms to answer, so it is polled in the background and
        # get_action returns the newest reading without blocking the control loop.
        self._latest: list[int] | None = None
        self._latest_t = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if self.bus.firmware_version() is not None:
            self.bus.disconnect()
            raise ConnectionError(
                f"{self.config.port} answers like the follower board, not the leader. Swap the two ports."
            )
        self.configure()
        self._filter.reset()
        self._latest = self._filter([v % 4096 for v in self.bus.read_positions()])  # fails early if silent
        self._latest_t = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="nexarm_leader_poll", daemon=True)
        self._thread.start()
        logger.info(f"{self} connected.")

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self.bus.read_positions(retries=1)
            except TimeoutError:
                continue
            except Exception:  # port closed or unplugged: get_action reports the stale reading
                time.sleep(0.05)
                continue
            self._latest = self._filter([v % 4096 for v in raw])
            self._latest_t = time.monotonic()

    def configure(self) -> None:
        self.bus.set_torque(False)  # the leader is moved by hand

    def calibrate(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.calibration.setdefault(
                name,
                MotorCalibration(id=i + 1, drive_mode=0, homing_offset=0, range_min=POS_MIN, range_max=POS_MAX),
            )
        self._save_calibration()
        print(f"Leader offsets saved to {self.calibration_fpath} (edit homing_offset to change them).")

    @property
    def offsets(self) -> list[int]:
        return [self.calibration[n].homing_offset if n in self.calibration else 0 for n in JOINT_NAMES]

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        if self._latest is None or time.monotonic() - self._latest_t > 0.5:
            raise TimeoutError(f"The leader on {self.config.port} stopped answering.")
        mapped = leader_to_follower_raw(self._latest, self.offsets)
        units = raw_to_units(mapped)
        return {f"{name}.pos": float(units[i]) for i, name in enumerate(JOINT_NAMES)}

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            with contextlib.suppress(Exception):
                self._thread.join(timeout=1.0)
            self._thread = None
        self.bus.disconnect()
        logger.info(f"{self} disconnected.")
