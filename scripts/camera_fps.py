"""Measure the real frame rate of one camera for several backend / format combinations.

    python scripts/camera_fps.py 1 [width height]
"""

import sys
import time

import cv2

index = int(sys.argv[1])
width, height = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (640, 480)
for backend_name, backend in (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)):
    for fourcc in ("MJPG", "YUY2", None):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            print(f"{backend_name} {fourcc}: cannot open")
            continue
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end:
            cap.read()
        n, t0, mean = 0, time.perf_counter(), 0.0
        while time.perf_counter() - t0 < 3.0:
            ok, frame = cap.read()
            if ok:
                n += 1
                mean = float(frame.mean())
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        got = "".join(chr((fcc >> 8 * k) & 0xFF) for k in range(4)) if fcc > 0 else "?"
        print(
            f"{backend_name} req={fourcc}: {int(cap.get(3))}x{int(cap.get(4))} format={got!r} "
            f"{n / 3.0:.1f} fps, exposure={cap.get(cv2.CAP_PROP_EXPOSURE)}, "
            f"auto_exposure={cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, brightness_mean={mean:.0f}"
        )
        cap.release()
