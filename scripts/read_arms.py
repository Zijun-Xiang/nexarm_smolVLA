"""Read both arms without commanding any torque or motion and print the joints in SO-100 style units.

    python scripts/read_arms.py --leader-port COM20 --follower-port COM21 [--seconds 5]

The follower is put into bridge mode only for the duration of the reads.
"""

import argparse
import time

from lerobot_robot_nexarm.protocol import JOINT_NAMES, NexArmBus
from lerobot_robot_nexarm.units import leader_to_follower_raw, raw_to_units

p = argparse.ArgumentParser()
p.add_argument("--leader-port", default="COM20")
p.add_argument("--follower-port", default="COM21")
p.add_argument("--seconds", type=float, default=0.0, help="keep printing for this long")
args = p.parse_args()

leader, follower = NexArmBus(args.leader_port), NexArmBus(args.follower_port)
leader.connect()
follower.connect()
follower.set_bridge_mode(True)
try:
    end = time.monotonic() + args.seconds
    while True:
        lr = leader.read_positions()
        try:
            fr = follower.read_positions()
        except TimeoutError:
            fr = None
        target = leader_to_follower_raw(lr)
        print("joint          leader_raw  ->target  follower_raw   target_units  follower_units")
        fu = raw_to_units(fr) if fr else [float("nan")] * 6
        for i, n in enumerate(JOINT_NAMES):
            print(f"{n:14s} {lr[i]:10d} {target[i]:9d} {fr[i] if fr else -1:13d} {raw_to_units(target)[i]:14.1f} {fu[i]:15.1f}")
        if time.monotonic() >= end:
            break
        time.sleep(0.5)
finally:
    follower.set_bridge_mode(False)
    leader.disconnect()
    follower.disconnect()
