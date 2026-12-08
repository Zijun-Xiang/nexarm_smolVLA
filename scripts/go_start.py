"""Glide the follower slowly to the typical start pose of the recorded demonstrations.

    python scripts/go_start.py <port> <dataset name>
"""

import sys
import time
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig
from lerobot_robot_nexarm.protocol import JOINT_NAMES

port, name = sys.argv[1], sys.argv[2]
ds = LeRobotDataset(f"local/{name}", root=Path(__file__).resolve().parents[1] / "data" / name)
hf = ds.hf_dataset.with_format("numpy")
state, frame = np.array(hf["observation.state"]), np.array(hf["frame_index"])
start = np.median(state[frame == 0], axis=0)
print("start pose", np.round(start, 1))
robot = NexArmFollower(NexArmFollowerConfig(port=port, id="go_start"))
robot.connect()
target = {f"{n}.pos": float(start[i]) for i, n in enumerate(JOINT_NAMES)}
try:
    t_end = time.perf_counter() + 8.0
    while time.perf_counter() < t_end:
        obs = robot.get_observation()
        robot.send_action(target)
        if max(abs(obs[k] - v) for k, v in target.items()) < 2.0:
            break
        time.sleep(1 / 30)
    print("reached", [round(obs[f"{n}.pos"], 1) for n in JOINT_NAMES])
finally:
    robot.disconnect()
