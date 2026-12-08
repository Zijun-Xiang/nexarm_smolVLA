"""Collect stacking episodes with route B (Claude + coded skills) into a LeRobot dataset.

    python scripts/collect_routeb.py --port COM18 --wrist "a&721b338" --episodes 70

Each episode: the arm starts parked with two separate cubes on the mat, Claude stacks them
(recorded at 30 Hz, both cameras, same format as data/nexarm_stack_cubes), the arm parks and the
episode is saved if the stack succeeded. Then, without recording, the arm unstacks the cubes and
puts both at new random spots and angles, so the next episode starts from a different scene.
Failed episodes are thrown away. Ctrl+C stops after closing the dataset properly.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexarm_agent.arm import GRIPPER_OPEN, Arm  # noqa: E402
from nexarm_agent.planner import Planner  # noqa: E402
from nexarm_agent.perception import Camera, find_camera_index  # noqa: E402
from nexarm_agent.recorder import EpisodeRecorder  # noqa: E402
from nexarm_agent.session import confirm_at_desk, load_calibration  # noqa: E402
from nexarm_agent.skills import CodedSkills, SkillResult, Target  # noqa: E402
from nexarm_agent.calibration import DEFAULT_PATH  # noqa: E402

PLANNER_TASK = "Stack two cubes: pick up one cube and put it on top of another cube."
# Where reset puts cubes (arm frame, metres): the part of the mat the calibration covered.
SPOT_X = (0.14, 0.25)
SPOT_Y = (0.03, 0.14)
MIN_GAP = 0.07  # centre to centre, so the fingers never touch the other cube


class TrackingSkills(CodedSkills):
    """Coded skills that remember the last successful place (the reset needs the stack's spot)."""

    last_place: Target | None = None

    def place(self, target: Target) -> SkillResult:
        r = super().place(target)
        if r.ok:
            self.last_place = target
        return r


def free_spot(skills: CodedSkills, avoid: list, rng: np.random.Generator) -> tuple[float, float]:
    poly = np.float32(skills.cal.workspace) if skills.cal.workspace else None
    for i in range(600):
        gap = MIN_GAP if i < 300 else 0.75 * MIN_GAP  # crowded: accept a little closer
        xy = (float(rng.uniform(*SPOT_X)), float(rng.uniform(*SPOT_Y)))
        if any(np.hypot(xy[0] - a[0], xy[1] - a[1]) < gap for a in avoid):
            continue
        if poly is not None and cv2.pointPolygonTest(poly, tuple(map(float, skills.cal.xy_to_pixel(*xy))), False) < 0:
            continue
        if skills.reachable(Target("spot", xy=xy)):
            return xy
    raise RuntimeError("no free spot found")


def move_cube(skills: TrackingSkills, src: Target, avoid: list, rng) -> tuple[float, float] | None:
    r = skills.pick(src)
    print("   ", r.message)
    if not r.ok:
        return None
    dst = free_spot(skills, avoid, rng)
    r = skills.place(Target("a free spot", xy=dst, yaw=float(rng.uniform(-45, 45)), stack_height=0))
    print("   ", r.message)
    return dst if r.ok else None


def reset(skills: TrackingSkills, rng) -> bool:
    """Unstack and scatter the two cubes. True if the scene is ready for the next episode."""
    stack = skills.last_place
    if skills.holding:
        dst = free_spot(skills, [stack.xy] if stack else [], rng)
        skills.place(Target("a free spot", xy=dst, stack_height=0))
    if stack is None:
        return False
    top = Target("the top cube", xy=stack.xy, yaw=stack.yaw, stack_height=stack.stack_height + 1)
    first = move_cube(skills, top, [stack.xy], rng)
    if first is None:
        return False
    bottom = Target("the bottom cube", xy=stack.xy, yaw=stack.yaw, stack_height=1)
    move_cube(skills, bottom, [first], rng)  # its own spot is free once it is lifted; a bonus anyway
    skills.home()
    return True


def two_cubes(skills: CodedSkills) -> bool:
    obs = skills.observe()
    ok = len(obs.cubes) == 2 and all(skills.reachable(t) for t in obs.targets.values())
    if not ok:
        print(f"    the camera sees {len(obs.cubes)} cubes: {[c.color for c in obs.cubes]}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--wrist", required=True, help="wrist camera USB id piece (station.ps1 WristCameraId)")
    ap.add_argument("--episodes", type=int, default=70, help="successful episodes to add")
    ap.add_argument("--name", default="nexarm_stack_routeb")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fast", type=float, default=0.0,
                    help="speed multiplier with constant-speed moves instead of slow smooth ones (e.g. 2.5)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cal = load_calibration(str(DEFAULT_PATH))
    top = Camera(find_camera_index(args.top))  # exposure locked at the demos' brightness
    wrist = Camera(find_camera_index(args.wrist), lock_exposure=False)  # like the demos: auto
    print("Top camera:", top.locked)
    rec = EpisodeRecorder(args.name, {"top": top, "wrist": wrist})
    print(f"Dataset data/{args.name}: {rec.episodes} episodes so far")
    confirm_at_desk()
    arm = Arm(args.port, cal.geo, on_tick=rec.on_tick)
    arm.connect()
    if args.fast:
        arm.fast(args.fast)
        print(f"Fast moves: x{args.fast}, no smoothing")
    skills = TrackingSkills(arm, top, cal, wrist)
    log = Path(rec.root).parent / f"{args.name}_runs.jsonl"
    saved = tried = 0
    try:
        arm.check_shoulder()
        while saved < args.episodes:
            while not two_cubes(skills):
                print(">>> Put exactly two cubes apart on the mat (inside the orange area), then press Enter:", flush=True)
                input("> ")
            tried += 1
            print(f"\n=== episode {tried} (saved {saved}/{args.episodes}) ===")
            skills.last_place = None
            t0 = time.time()
            rec.start()
            planner = Planner(skills, PLANNER_TASK, confirm=False, effort=args.effort)
            try:
                result = planner.run()
                if not skills.holding:
                    skills.home()  # the demos end parked too
            except Exception as e:  # noqa: BLE001
                result = {"success": False, "summary": f"{type(e).__name__}: {e}"}
            ok = bool(result.get("success")) and skills.last_place is not None and not skills.holding
            if ok:
                rec.save()
                saved += 1
            else:
                rec.discard()
            print(f"    {'SAVED' if ok else 'thrown away'}: {result.get('summary', '')}")
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "saved": ok, "frames": rec.frames,
                                    "seconds": round(time.time() - t0), "run_dir": str(planner.run_dir),
                                    "summary": result.get("summary", "")}, ensure_ascii=False) + "\n")
            if saved < args.episodes:
                print("    resetting the scene (not recorded)")
                try:
                    ok_reset = reset(skills, rng)
                except Exception as e:  # noqa: BLE001  (the person fixes the scene by hand then)
                    print(f"    reset failed: {type(e).__name__}: {e}")
                    ok_reset = False
                if not ok_reset:
                    if skills.holding and skills.last_place is not None:
                        # Put the held cube down gently where the stack was (that spot is empty now
                        # or holds the other cube, which the next check will notice).
                        with contextlib.suppress(Exception):
                            skills.place(Target("its old spot", xy=skills.last_place.xy, stack_height=0))
                    if skills.holding:
                        arm.set_gripper(GRIPPER_OPEN)
                        skills.holding = False
                    skills.home()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        rec.close()
        try:
            skills.home()
        finally:
            arm.disconnect()
            top.close()
            wrist.close()
    print(f"\nSaved {saved} of {tried} episodes to data/{args.name} ({rec.episodes} in total).")


if __name__ == "__main__":
    main()
