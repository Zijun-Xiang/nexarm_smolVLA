"""Move each follower joint a little and photograph it, to check the joint directions.

For every test the follower moves one joint by a small amount, both cameras take a picture before
and after, and the joint moves back. The pictures (before | after, top row = overhead camera,
bottom row = wrist camera) are written to scratch/signs/. Compare them with the SO-100 convention
in docs/joint_conventions.md. Keep hands away from the arm while this runs.

    python scripts/check_signs.py COM21 <top index> <wrist index>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig
from lerobot_robot_nexarm.protocol import JOINT_NAMES

# joint, change in units (degrees; gripper in percent)
TESTS = [
    ("shoulder_pan", +15.0),
    ("shoulder_lift", +12.0),
    ("elbow_flex", +12.0),
    ("wrist_flex", -20.0),
    ("wrist_roll", +25.0),
    ("gripper", -60.0),
]


def grab(cap: cv2.VideoCapture) -> np.ndarray:
    frame = None
    for _ in range(6):  # drop buffered frames
        ok, f = cap.read()
        if ok:
            frame = f
    if frame is None:
        raise RuntimeError("camera gave no frame")
    return frame


def main() -> None:
    port, top_i, wrist_i = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = Path(__file__).resolve().parents[1] / "scratch" / "signs"
    out.mkdir(parents=True, exist_ok=True)
    caps = []
    for i in (top_i, wrist_i):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        caps.append(cap)
    robot = NexArmFollower(NexArmFollowerConfig(port=port, id="check_signs"))
    robot.connect()

    def state() -> dict[str, float]:
        return {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}

    def go(target: dict[str, float], seconds: float) -> None:
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            robot.send_action(target)
            time.sleep(1 / 30)

    def label(img: np.ndarray, text: str) -> np.ndarray:
        img = img.copy()
        cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return img

    try:
        base = state()
        print("start  " + " ".join(f"{base[f'{n}.pos']:7.1f}" for n in JOINT_NAMES), flush=True)
        for joint, delta in TESTS:
            key = f"{joint}.pos"
            before = [grab(c) for c in caps]
            target = dict(base)
            target[key] += delta
            go(target, 2.0)
            reached = state()
            after = [grab(c) for c in caps]
            go(base, 2.0)
            moved = reached[key] - base[key]
            print(f"{joint:14s} asked {delta:+6.1f}  moved {moved:+6.1f}", flush=True)
            rows = [
                np.hstack([label(b, f"{joint} before ({base[key]:.0f})"), label(a, f"after {delta:+.0f} ({reached[key]:.0f})")])
                for b, a in zip(before, after, strict=True)
            ]
            cv2.imwrite(str(out / f"{joint}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    finally:
        robot.disconnect()
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
