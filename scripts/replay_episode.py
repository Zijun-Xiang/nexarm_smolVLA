"""Replay the recorded actions of one demonstration on the follower (no policy, no cameras).

If the cubes are placed as in the first frame of that episode and the replay grasps and stacks
them, the arm, its calibration and the action units are fine and a failing policy is a
perception / policy problem. If the replay misses, the hardware differs from recording time.
The first top-camera frame is saved to scratch/replay_ep<N>_start.jpg to place the cubes by.

    python scripts/replay_episode.py <port> <dataset name> <episode> [--show-only]
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets import LeRobotDataset

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig
from lerobot_robot_nexarm.protocol import JOINT_NAMES

port, name, episode = sys.argv[1], sys.argv[2], int(sys.argv[3])
root = Path(__file__).resolve().parents[1]
ds = LeRobotDataset(f"local/{name}", root=root / "data" / name)
hf = ds.hf_dataset.with_format("numpy")
idx = np.nonzero(np.array(hf["episode_index"]) == episode)[0]
actions = np.array(hf["action"])[idx]
top = (ds[int(idx[0])]["observation.images.top"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
out = root / "scratch" / f"replay_ep{episode}_start.jpg"
cv2.imwrite(str(out), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
print(f"episode {episode}: {len(actions)} frames, start picture {out}")
if "--show-only" in sys.argv:
    raise SystemExit

robot = NexArmFollower(NexArmFollowerConfig(port=port, id="replay"))
robot.connect()
as_action = lambda a: {f"{n}.pos": float(a[i]) for i, n in enumerate(JOINT_NAMES)}
try:
    t_end = time.perf_counter() + 8.0
    while time.perf_counter() < t_end:  # slow glide to the first pose
        obs = robot.get_observation()
        robot.send_action(as_action(actions[0]))
        if max(abs(obs[f"{n}.pos"] - actions[0][i]) for i, n in enumerate(JOINT_NAMES)) < 2.0:
            break
        time.sleep(1 / 30)
    time.sleep(1.0)
    t0 = time.perf_counter()
    for k, a in enumerate(actions):
        robot.get_observation()
        robot.send_action(as_action(a))
        time.sleep(max(0.0, t0 + (k + 1) / ds.fps - time.perf_counter()))
    print("replay finished")
finally:
    robot.disconnect()
