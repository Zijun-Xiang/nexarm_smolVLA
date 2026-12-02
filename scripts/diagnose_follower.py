"""Check that the follower holds and follows: hold 3 s, nudge two joints by a few degrees, go back,
then keep reading after the disconnect to see what the firmware does on its own.

    python scripts/diagnose_follower.py --port COM21 [--joint shoulder_pan --deg 5]
"""

import argparse
import time

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig
from lerobot_robot_nexarm.protocol import JOINT_NAMES, NexArmBus

p = argparse.ArgumentParser()
p.add_argument("--port", default="COM21")
p.add_argument("--joint", default="shoulder_pan")
p.add_argument("--deg", type=float, default=5.0)
args = p.parse_args()


def fmt(obs):
    return " ".join(f"{obs[f'{n}.pos']:7.1f}" for n in JOINT_NAMES)


robot = NexArmFollower(NexArmFollowerConfig(port=args.port, id="diagnose"))
robot.connect()
print("joints:      " + " ".join(f"{n[:7]:>7s}" for n in JOINT_NAMES))
start = robot.get_observation()
print("start        " + fmt(start))
base = {k: v for k, v in start.items() if k.endswith(".pos")}


def run(target, seconds, label):
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        robot.send_action(target)
        time.sleep(1 / 30)
    print(f"{label:12s} " + fmt(robot.get_observation()))


run(base, 3.0, "held 3 s")
nudged = dict(base)
nudged[f"{args.joint}.pos"] += args.deg
nudged["gripper.pos"] += 10 if base["gripper.pos"] < 50 else -10
run(nudged, 2.0, f"+{args.deg:g} {args.joint[:6]}")
run(base, 2.0, "back")
robot.disconnect()

bus = NexArmBus(args.port)
bus.connect()
for t in (0.2, 1, 2, 4):
    time.sleep(t if t < 1 else 1)
    try:
        print(f"after disconnect raw {bus.read_positions(retries=2)}")
    except TimeoutError:
        print("after disconnect: no position reply")
bus.disconnect()
