"""Run a trained policy on recorded frames (no robot) and compare its action chunk with the demo.

    python scripts/offline_check.py <policy dir> <dataset name> [episode ...]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

policy_dir, name = sys.argv[1], sys.argv[2]
episodes = [int(e) for e in sys.argv[3:]] or [0, 25, 49]
root = Path(__file__).resolve().parents[1] / "data" / name
ds = LeRobotDataset(f"local/{name}", root=root)
policy = SmolVLAPolicy.from_pretrained(policy_dir).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=policy_dir)
rename = {"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}
ep_index = np.array(ds.hf_dataset["episode_index"])
actions = np.array(ds.hf_dataset["action"])
np.set_printoptions(linewidth=200, suppress=True, precision=1)
for e in episodes:
    idx = np.nonzero(ep_index == e)[0]
    for frac in (0.0, 0.3, 0.6):
        i = int(idx[0] + frac * len(idx))
        item = ds[i]
        batch = {rename.get(k, k): (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in item.items() if k.startswith("observation.")}
        batch["task"] = [item["task"]]
        t0 = time.perf_counter()
        with torch.no_grad():
            chunk = policy.predict_action_chunk(pre(batch))
        chunk = post(chunk)
        dt = time.perf_counter() - t0
        pred = chunk[0].float().cpu().numpy()
        n = min(len(pred), idx[-1] - i + 1)
        err = np.abs(pred[:n] - actions[i : i + n]).mean(0)
        print(f"ep {e} frame {i - idx[0]:4d}: {dt * 1000:5.0f} ms, mean |pred - demo| over {n} steps = {err}", flush=True)
