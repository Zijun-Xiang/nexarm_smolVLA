"""Shared start-up for the agent scripts: cameras, calibration, arm."""

from __future__ import annotations

import argparse
import unicodedata
import logging
from contextlib import contextmanager

from .arm import Arm
from .calibration import DEFAULT_PATH, SceneCalibration
from .perception import Camera, ImageCamera, find_camera_index


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", help="follower serial port, e.g. COM22")
    p.add_argument("--top", default="pid_9221", help="top camera: USB id piece (see find_cameras.py) or index")
    p.add_argument("--wrist", default="", help="wrist camera USB id piece or index (optional)")
    p.add_argument("--image", default="", help="use this picture instead of the top camera (dry runs)")
    p.add_argument("--calibration", default=str(DEFAULT_PATH))


def open_camera(spec: str):
    if not spec:
        return None
    index = int(spec) if spec.isdigit() else find_camera_index(spec)
    return Camera(index)


def load_calibration(path: str) -> SceneCalibration:
    try:
        return SceneCalibration.load(path)
    except FileNotFoundError:
        raise SystemExit(f"No calibration at {path}. Run scripts\\agent.ps1 calibrate first.") from None


@contextmanager
def opened(args, need_arm: bool = True, need_calibration: bool = True):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cal = load_calibration(args.calibration) if need_calibration else SceneCalibration()
    top = ImageCamera(args.image) if args.image else open_camera(args.top)
    wrist = open_camera(args.wrist) if args.wrist and not args.image else None
    arm = None
    try:
        if need_arm:
            if not args.port:
                raise SystemExit("--port is needed to move the arm")
            arm = Arm(args.port, cal.geo)
            arm.connect()
        yield cal, top, wrist, arm
    finally:
        if arm is not None:
            arm.disconnect()
        for cam in (top, wrist):
            if cam is not None:
                cam.close()


def confirm_at_desk() -> None:
    # The question ends with a newline: a window that copies the output to a log file (Tee-Object)
    # only shows complete lines, so a prompt without one would stay invisible.
    print("\nThe follower is about to move. Are you at the desk, with a hand near its 12 V switch, and is no other "
          "program using the arm? Type y and Enter:", flush=True)
    ans = input("> ")
    # Also accept a full-width "ｙ" (typed with a Chinese input method on) and "yes" / "是".
    if unicodedata.normalize("NFKC", ans).strip().lower() not in ("y", "yes", "是"):
        raise SystemExit("Not started.")
