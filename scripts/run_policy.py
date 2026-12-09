"""Run a trained SmolVLA policy on the follower with the cameras set up as when the data was collected.

lerobot-rollout opens the cameras with auto exposure and auto white balance. Route B's episodes
were recorded with the top camera's exposure and white balance locked and a fixed digital gain
that brings it to the teleoperated demos' brightness (perception.Camera); the wrist camera stayed
on auto, as in the demos. This runs the policy on exactly those pictures.

    python scripts/run_policy.py --policy models/smolvla_nexarm_stack_mix --port COM18 --wrist "a&721b338"
        [--cubes 3] [--seconds 60] [--action-steps 25] [--record rollout_name]

Ctrl+C stops the policy; the arm then holds where it is.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nexarm_agent.arm import FPS, GRIPPER_OPEN, Arm  # noqa: E402
from nexarm_agent.kinematics import JOINT_LIMITS, JOINTS  # noqa: E402
from nexarm_agent.perception import Camera, find_camera_index  # noqa: E402
from nexarm_agent.session import confirm_at_desk  # noqa: E402

TASKS = {2: "Stack the cubes on top of each other.", 3: "Stack the three cubes on top of each other."}
RENAME = {"top": "observation.images.camera1", "wrist": "observation.images.camera2"}


def image(cam: Camera) -> torch.Tensor:
    rgb = cv2.cvtColor(cam.current(), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--wrist", required=True)
    ap.add_argument("--cubes", type=int, default=2, choices=[2, 3])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--action-steps", type=int, default=0, help="steps of each chunk to execute (0 = as trained)")
    ap.add_argument("--record", default="", help="also save the run to data/<name>")
    args = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    if args.action_steps:
        policy.config.n_action_steps = args.action_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy)
    task = TASKS[args.cubes]
    print(f"Policy {args.policy}: {task}  (executes {policy.config.n_action_steps} of {policy.config.chunk_size} steps per look)")

    top = Camera(find_camera_index(args.top))  # locked, as when route B recorded
    wrist = Camera(find_camera_index(args.wrist), lock_exposure=False)  # auto, as in the demos
    print("Top camera:", top.locked)
    cams = {"top": top, "wrist": wrist}

    rec = None
    if args.record:
        from nexarm_agent.recorder import EpisodeRecorder

        rec = EpisodeRecorder(args.record, cams, task=task)
    confirm_at_desk()
    arm = Arm(args.port, on_tick=rec.on_tick if rec else None)
    arm.connect()
    home = dict(arm.cmd)
    try:
        arm.check_shoulder()
        # Start where route B's episodes start: parked beside the mat with the gripper open.
        arm.park()
        arm.set_gripper(GRIPPER_OPEN)
        policy.reset()
        if rec:
            rec.start()
        t_end = time.time() + args.seconds
        slow = 0
        while time.time() < t_end:
            t0 = time.perf_counter()
            state = arm.read()
            batch = {
                "observation.state": torch.tensor([[state[j] for j in JOINTS]], dtype=torch.float32),
                **{RENAME[k]: image(c) for k, c in cams.items()},
                "task": [task],
            }
            with torch.no_grad():
                action = post(policy.select_action(pre(batch)))
            a = action[0].float().cpu().numpy()
            target = {j: float(np.clip(a[i], *JOINT_LIMITS[j])) for i, j in enumerate(JOINTS)}
            arm._tick(target)
            if time.perf_counter() - t0 > 2 / FPS:
                slow += 1
        print(f"Done ({slow} slow ticks: the policy thinking).")
        if rec:
            rec.save()
            print(f"Saved to data/{args.record}")
    except KeyboardInterrupt:
        print("Stopped.")
        if rec:
            rec.discard()
    finally:
        arm.hold(0.5)
        if input("Move the arm back to where it started? Type y and Enter (anything else leaves it): ").strip().lower() in ("y", "yes"):
            arm.park()
        arm.disconnect()
        top.close()
        wrist.close()


if __name__ == "__main__":
    main()
