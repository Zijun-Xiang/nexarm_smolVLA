"""Dump a few frames and the matching joint states of an SO-100 pretraining-style episode.

Used once to read off the SO-100 sign conventions (docs/joint_conventions.md):
    python scripts/so100_reference.py [episode] [n_frames]
Writes scratch/so100_ep<E>_<frame>_{top,wrist}.jpg and prints the state at those frames.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets import LeRobotDataset

ep = int(sys.argv[1]) if len(sys.argv) > 1 else 0
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
out = Path(__file__).resolve().parents[1] / "scratch"
out.mkdir(exist_ok=True)
ds = LeRobotDataset("lerobot/svla_so100_pickplace", episodes=[ep])
print("features:", {k: v.get("names") for k, v in ds.meta.features.items() if k in ("observation.state", "action")})
print("fps", ds.fps, "frames", len(ds))
stats = ds.meta.stats
for key in ("observation.state", "action"):
    print(key, "mean", np.round(stats[key]["mean"], 1), "std", np.round(stats[key]["std"], 1),
          "min", np.round(stats[key]["min"], 1), "max", np.round(stats[key]["max"], 1))
states = np.stack([ds[i]["observation.state"].numpy() for i in range(0, len(ds), 5)])
print("episode min", np.round(states.min(0), 1))
print("episode max", np.round(states.max(0), 1))
for i in np.linspace(0, len(ds) - 1, n).astype(int):
    item = ds[int(i)]
    print(f"frame {i:4d} state", np.round(item["observation.state"].numpy(), 1), "action", np.round(item["action"].numpy(), 1))
    for cam in ("top", "wrist"):
        img = (item[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(out / f"so100_ep{ep}_{i:04d}_{cam}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
