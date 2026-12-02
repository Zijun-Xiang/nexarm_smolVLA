"""Read-only check of the NexArm serial ports. Sends no torque or motion command.

Prints, for every CH340 port, whether it answers the firmware-version request
(only the follower does) and the six raw joint positions.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from serial.tools import list_ports  # noqa: E402

from lerobot_robot_nexarm import protocol  # noqa: E402

for info in sorted(list_ports.comports(), key=lambda p: p.device):
    if "CH340" not in (info.description or "") and (info.vid, info.pid) != (0x1A86, 0x7523):
        continue
    bus = protocol.NexArmBus(info.device)
    try:
        bus.connect()
        fw = bus.firmware_version()
        try:
            pos = bus.read_positions()
        except TimeoutError:
            pos = None
        samples = []
        if pos is not None:
            t0 = time.perf_counter()
            for _ in range(30):
                samples.append(bus.read_positions())
            hz = 30 / (time.perf_counter() - t0)
        role = "follower" if fw is not None else ("leader" if pos is not None else "unknown")
        print(f"{info.device}: role={role} fw={fw.hex() if fw else None} positions={pos}"
              + (f" read_rate={hz:.0f}Hz" if samples else ""))
    except Exception as e:  # noqa: BLE001
        print(f"{info.device}: ERROR {type(e).__name__}: {e}")
    finally:
        bus.disconnect()
