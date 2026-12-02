"""Summarise one recorded episode: joint ranges, camera frame rate, and the frames where each
joint is at its minimum and maximum (saved to scratch/<name>_ep<E>_<joint>_{min,max}_{top,wrist}.jpg).

    python scripts/inspect_episode.py nexarm_signtest [episode] [--frames]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets import LeRobotDataset

name = sys.argv[1]
ep = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
save_frames = "--frames" in sys.argv
root = Path(__file__).resolve().parents[1]
ds = LeRobotDataset(f"local/{name}", root=root / "data" / name, episodes=[ep])
names = ds.meta.features["observation.state"]["names"]
state = np.stack([ds[i]["observation.state"].numpy() for i in range(len(ds))])
action = np.stack([ds[i]["action"].numpy() for i in range(len(ds))])
print(f"{name} episode {ep}: {len(ds)} frames at {ds.fps} fps = {len(ds) / ds.fps:.1f} s, cameras {ds.meta.camera_keys}")
print(f"{'joint':16s} {'state min':>9s} {'max':>7s} {'first':>7s} {'last':>7s}   mean |action-state|")
for j, n in enumerate(names):
    print(f"{n:16s} {state[:, j].min():9.1f} {state[:, j].max():7.1f} {state[0, j]:7.1f} {state[-1, j]:7.1f}"
          f"   {np.abs(action[:, j] - state[:, j]).mean():6.2f}")


def frame(i, cam):
    img = (ds[int(i)][cam].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# How many distinct images each camera really delivered (cameras slower than the loop repeat frames).
step = max(1, len(ds) // 150)
for cam in ds.meta.camera_keys:
    prev, changes, n = None, 0, 0
    for i in range(0, len(ds), step):
        small = cv2.resize(frame(i, cam), (64, 48)).astype(np.int16)
        if prev is not None:
            n += 1
            changes += int(np.abs(small - prev).mean() > 0.3)
        prev = small
    print(f"{cam}: {changes}/{n} sampled frames differ from the previous sample (step {step})")

if save_frames:
    out = root / "scratch"
    out.mkdir(exist_ok=True)
    for j, n in enumerate(names):
        if state[:, j].max() - state[:, j].min() < 8:
            continue
        for tag, i in (("min", state[:, j].argmin()), ("max", state[:, j].argmax())):
            for cam in ds.meta.camera_keys:
                short = cam.split(".")[-1]
                cv2.imwrite(str(out / f"{name}_ep{ep}_{n.replace('.pos', '')}_{tag}_{short}.jpg"), frame(i, cam))
            print(f"saved {n} {tag} at frame {i}: state {np.round(state[i], 1)}")
