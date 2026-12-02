"""Per-episode summary of a recorded dataset (joint data only, no video decoding).

    python scripts/dataset_summary.py <name>
"""

import sys
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

name = sys.argv[1]
root = Path(__file__).resolve().parents[1] / "data" / name
ds = LeRobotDataset(f"local/{name}", root=root)
hf = ds.hf_dataset.with_format("numpy")
state, action, ep = np.array(hf["observation.state"]), np.array(hf["action"]), np.array(hf["episode_index"])
names = ds.meta.features["action"]["names"]
print(f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, {ds.meta.total_frames / ds.fps / 60:.1f} min")
print("state min ", np.round(state.min(0), 1))
print("state max ", np.round(state.max(0), 1))
print("action min", np.round(action.min(0), 1))
print("action max", np.round(action.max(0), 1))
print("joints    ", names)
print("ep  secs  max|a-s| per joint                      grip min/max  still tail s")
for e in np.unique(ep):
    m = ep == e
    s, a = state[m], action[m]
    err = np.abs(a - s).max(0)
    moving = np.abs(np.diff(a, axis=0)).max(1) > 0.3
    tail = (len(a) - 1 - np.nonzero(moving)[0].max()) / ds.fps if moving.any() else len(a) / ds.fps
    flag = "  <-- check" if err[:5].max() > 25 or tail > 5 or s[:, 5].min() > 40 else ""
    print(f"{e:2d} {len(s) / ds.fps:5.1f}  {np.round(err, 0)}  {s[:, 5].min():5.1f}/{s[:, 5].max():5.1f}  {tail:4.1f}{flag}")
