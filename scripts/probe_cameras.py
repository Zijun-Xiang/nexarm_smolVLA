"""List the cameras OpenCV can open and save one frame from each to scratch/cam_<index>.jpg."""

import sys
import time
from pathlib import Path

import cv2

out = Path(__file__).resolve().parents[1] / "scratch"
out.mkdir(exist_ok=True)
names = []
try:
    from pygrabber.dshow_graph import FilterGraph  # optional, gives the device names in index order

    names = FilterGraph().get_input_devices()
except Exception:  # noqa: BLE001
    pass
print("DirectShow names:", names)
max_index = int(sys.argv[1]) if len(sys.argv) > 1 else 6
for i in range(max_index):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"camera {i}: not available")
        continue
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    frame = None
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < 2.0:
        ok, f = cap.read()
        if ok:
            frame = f
            n += 1
    if frame is None:
        print(f"camera {i}: opened but no frames")
    else:
        h, w = frame.shape[:2]
        cv2.imwrite(str(out / f"cam_{i}.jpg"), frame)
        print(f"camera {i}: {w}x{h}, measured {n / 2.0:.1f} fps, reported fps {cap.get(cv2.CAP_PROP_FPS):.0f}")
    cap.release()
