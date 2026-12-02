"""Serial protocol of the Hiwonder NexArm controller boards.

Frame: FF FF | id | len | cmd | args... | checksum, 1 Mbps over a CH340 USB serial port.
The command set and the leader->follower mapping follow Hiwonder's own LeRobot fork
(github.com/Hiwonder-official/lerobot-nexarm, src/lerobot/motors/nexarm/nexarm.py, Apache-2.0).
"""

from __future__ import annotations

import contextlib
import logging
import struct
import threading
import time

import serial

logger = logging.getLogger(__name__)

SYSTEM_ID = 0xFF
CMD_FW_VERSION = 1  # only the follower answers
CMD_SET_MOTION = 56  # acceleration + speed limit used in bridge mode
CMD_LEROBOT_MODE = 68  # 1 = enter bridge mode, 0 = leave (follower only)
CMD_READ_POS = 96  # reply: 6 x int16 little-endian
CMD_WRITE_POS = 97  # 6 x int16 little-endian, no reply
CMD_TORQUE = 98  # 1 = torque on, 0 = torque off (all six servos)

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
N_JOINTS = len(JOINT_NAMES)
POS_MIN, POS_MAX = 0, 4095  # one turn = 4096 counts
CORRUPT_MARGIN = 5  # readings this close to 0 / 4095 are dropped packets
DEFAULT_BAUDRATE = 1_000_000


def build_frame(device_id: int, cmd: int, args: bytes = b"") -> bytes:
    body = bytes([device_id & 0xFF, (len(args) + 2) & 0xFF, cmd & 0xFF]) + args
    return b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])


def extract_frames(buf: bytearray) -> list[tuple[int, int, bytes]]:
    """Pull every complete frame out of ``buf`` (consumed in place) as (id, cmd, args).

    Accepts the correct checksum and the short one the leader firmware sends
    (it only sums id + len + cmd).
    """
    out = []
    while True:
        i = buf.find(b"\xff\xff")
        if i < 0:
            if buf[-1:] == b"\xff":
                del buf[:-1]
            else:
                buf.clear()
            return out
        if i:
            del buf[:i]
        if len(buf) < 4:
            return out
        length = buf[3]
        total = 4 + length
        if length < 2 or length > 64:
            del buf[:1]
            continue
        if len(buf) < total:
            return out
        full = (~sum(buf[2 : total - 1])) & 0xFF
        short = (~sum(buf[2:5])) & 0xFF
        if buf[total - 1] in (full, short):
            out.append((buf[2], buf[4], bytes(buf[5 : total - 1])))
            del buf[:total]
        else:
            del buf[:1]


class NexArmBus:
    """Thread-safe access to one NexArm controller board (leader or follower)."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE, reply_timeout: float = 0.15):
        self.port = port
        self.baudrate = baudrate
        self.reply_timeout = reply_timeout
        self._serial: serial.Serial | None = None
        self._lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    def connect(self) -> None:
        if self.is_connected:
            return
        self._serial = serial.Serial(self.port, self.baudrate, timeout=0.05, write_timeout=0.05)
        time.sleep(0.1)
        self._serial.reset_input_buffer()

    def disconnect(self) -> None:
        if self._serial is not None:
            with contextlib.suppress(Exception):
                self._serial.close()
            self._serial = None

    def _request(
        self, cmd: int, args: bytes = b"", expect: int | None = None, timeout: float | None = None
    ) -> bytes | None:
        """Send one frame. With ``expect`` set, wait for a reply to that command and return its args."""
        if self._serial is None:
            raise ConnectionError(f"{self.port} is not open")
        with self._lock:
            if expect is not None:
                self._serial.reset_input_buffer()
            self._serial.write(build_frame(SYSTEM_ID, cmd, args))
            if expect is None:
                return None
            buf = bytearray()
            deadline = time.monotonic() + (self.reply_timeout if timeout is None else timeout)
            while time.monotonic() < deadline:
                n = self._serial.in_waiting
                if n:
                    buf.extend(self._serial.read(n))
                    for _id, rcmd, rargs in extract_frames(buf):
                        if rcmd == expect:
                            return rargs
                else:
                    time.sleep(0.0005)
            return None

    def read_positions(self, retries: int = 3, timeout: float | None = None) -> list[int]:
        """Raw positions (0..4095) of the six servos."""
        for _ in range(retries):
            args = self._request(CMD_READ_POS, expect=CMD_READ_POS, timeout=timeout)
            if args is not None and len(args) >= 2 * N_JOINTS:
                return [struct.unpack_from("<h", args, 2 * i)[0] for i in range(N_JOINTS)]
            time.sleep(0.005)
        raise TimeoutError(f"No position reply from NexArm on {self.port}")

    def write_positions(self, positions: list[int]) -> None:
        args = b"".join(struct.pack("<h", max(POS_MIN, min(POS_MAX, int(p)))) for p in positions)
        self._request(CMD_WRITE_POS, args)

    def set_torque(self, enable: bool) -> None:
        self._request(CMD_TORQUE, bytes([1 if enable else 0]))
        time.sleep(0.02)

    def set_bridge_mode(self, enable: bool) -> None:
        """Follower only: let the PC command the servos directly."""
        self._request(CMD_LEROBOT_MODE, bytes([1 if enable else 0]))
        time.sleep(0.1)

    def set_motion_params(self, acc: int, speed: int) -> None:
        """acc 0..254 (0 = no ramp), speed 0..3400 counts/s (0 = no limit)."""
        acc = max(0, min(254, int(acc)))
        speed = max(0, min(3400, int(speed)))
        self._request(CMD_SET_MOTION, bytes([acc, speed & 0xFF, (speed >> 8) & 0xFF]))

    def firmware_version(self) -> bytes | None:
        """Only the follower board answers this, which tells the two boards apart."""
        return self._request(CMD_FW_VERSION, expect=CMD_FW_VERSION)
