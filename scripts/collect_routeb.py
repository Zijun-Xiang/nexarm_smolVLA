"""Collect stacking episodes with route B (Claude + coded skills) into a LeRobot dataset.

    python scripts/collect_routeb.py --port COM18 --wrist "a&721b338" --episodes 70

Each episode: the arm starts parked with two (--cubes 3 / 4: three / four) separate cubes on the mat, Claude stacks them
(recorded at 30 Hz, both cameras, same format as data/nexarm_stack_cubes), the arm parks and the
episode is saved if the stack succeeded. Then, without recording, the arm unstacks the cubes and
puts them at new random spots and angles, so the next episode starts from a different scene.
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
from nexarm_agent.perception import Camera, Cube, annotate, find_camera_index  # noqa: E402
from nexarm_agent.recorder import EpisodeRecorder  # noqa: E402
from nexarm_agent.session import confirm_at_desk, load_calibration  # noqa: E402
from nexarm_agent.skills import CodedSkills, SkillResult, Target  # noqa: E402
from nexarm_agent.calibration import DEFAULT_PATH  # noqa: E402
from nexarm_agent.kinematics import Unreachable, inverse  # noqa: E402

PLANNER_TASKS = {
    2: "Stack two cubes: pick up one cube and put it on top of another cube.",
    3: "Stack all three cubes into one tower: put one cube on top of another, then put the third "
       "cube on top of that two-cube stack.",
    4: "Stack all four cubes into one tower: put one cube on top of another, then the third cube on "
       "top of that stack, then the fourth cube on top of the three-cube stack.",
}
DATASET_TASKS = {
    2: "Stack the cubes on top of each other.",  # the same words as data/nexarm_stack_cubes
    3: "Stack the three cubes on top of each other.",
    4: "Stack the four cubes on top of each other.",
}
DATASET_NAMES = {2: "nexarm_stack_routeb", 3: "nexarm_stack3_routeb", 4: "nexarm_stack4_routeb"}
# Where reset puts cubes (arm frame, metres): the mat inside the work area that the arm reaches,
# also with a four-cube tower on top. The reset knows exactly where it put each cube, so the camera
# only has to find them roughly, also where the calibration spots did not go.
SPOT_X = (0.10, 0.30)
SPOT_Y = (0.035, 0.25)
EDGE_PX = 12  # keep this far inside the work area outline (pixels)
TOWER = 4  # cubes a spot must have room for above it
MIN_GAP = 0.07  # centre to centre, so the fingers never touch the other cube
MIN_SPOT_GAP = 0.045  # never closer than this (a 25 mm cube plus room for a finger on each side)
SAME_SPOT = 0.035  # a detection this close to a cube the arm put down is that cube (or stack)


class TrackingSkills(CodedSkills):
    """Coded skills that remember where the arm itself put cubes.

    `stack` is where the arm put its last cube, with stack_height = how many cubes stand there,
    measured by touch when placing (the height cannot be seen from above). `known` are the cubes the
    reset put on the mat, at the exact position and angle the gripper left them. The camera only
    finds cubes roughly (a tall stack looks shifted, and the angle of a blob is noisy), so a detected
    cube close to a known one takes the known position and angle: picks then grip it square, and
    the cubes of a tower line up edge to edge.
    """

    stack: Target | None = None
    known: list[Target] = []
    picks = 0  # picks in this episode: a clean run needs exactly one per moved cube

    def _dist(self, a, b) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def observe(self):
        obs = super().observe()
        # Cubes the reset placed: known pose instead of the camera's estimate.
        for t in obs.targets.values():
            k = min(self.known, key=lambda k: self._dist(k.xy, t.xy), default=None)
            if k is not None and self._dist(k.xy, t.xy) < SAME_SPOT:
                t.xy, t.yaw = k.xy, k.yaw
        s = self.stack
        if s is None:
            return obs
        # The stack: only the blob nearest to it (a cube that fell off next to it is not the stack).
        near = min(obs.targets, key=lambda i: self._dist(obs.targets[i].xy, s.xy), default=None)
        if near is not None and self._dist(obs.targets[near].xy, s.xy) < SAME_SPOT:
            t = obs.targets[near]
            t.xy, t.yaw, t.stack_height = s.xy, s.yaw, s.stack_height
            return obs
        # A stack the detector missed (its colours mix, or its top glares): add it, so it has a number.
        u, v = (float(c) for c in self.cal.xy_to_pixel(*s.xy))
        n = max(obs.targets, default=0) + 1
        h = 12.0
        cube = Cube(n, u, v, 0.0, (s.yaw or 0.0) % 90.0, "stack",
                    (0, 0, 0), [[u - h, v - h], [u + h, v - h], [u + h, v + h], [u - h, v + h]])
        obs.cubes.append(cube)
        obs.targets[n] = Target(f"the stack the arm built (number {n})", cube, s.xy, s.yaw, s.stack_height)
        obs.annotated = annotate(obs.image, obs.cubes)
        return obs

    def pick(self, target: Target) -> SkillResult:
        s = self.stack
        # Only the target the last look marked as the stack is taken from the top of the stack.
        on = s is not None and target.stack_height > 1 and self._dist(target.xy, s.xy) < 1e-6
        if not on:
            target = Target(target.description, target.cube, target.xy, target.yaw, 1)
        self.picks += 1
        r = super().pick(target)
        if r.ok:
            self.known = [k for k in self.known if self._dist(k.xy, target.xy) > 0.005]
            if on:
                left = s.stack_height - 1
                self.stack = Target("the stack", None, s.xy, s.yaw, left) if left >= 2 else None
        return r

    def place(self, target: Target) -> SkillResult:
        s = self.stack
        if s is not None and self._dist(target.xy, s.xy) < SAME_SPOT:
            target = Target(target.description, target.cube, s.xy, s.yaw, s.stack_height)
        r = super().place(target)
        if r.ok:
            height = r.data.get("cubes_below", target.stack_height) + 1  # measured by touch
            self.stack = Target("the stack", None, target.xy, target.yaw, height)
            self.known = [k for k in self.known if self._dist(k.xy, target.xy) > 0.005]
            r.message += f" That stack now has {height} cubes."
        return r


def tower_fits(skills: CodedSkills, xy) -> bool:
    """Reachable on the mat and at the top of a TOWER-cube stack, with room to approach from above."""
    try:
        for level in (0, TOWER - 1):
            z = skills.cal.grasp_z(*xy) + level * skills.cal.cube_size
            inverse(xy[0], xy[1], z, geo=skills.cal.geo)
            inverse(xy[0], xy[1], z + 0.07, geo=skills.cal.geo)
        return True
    except Unreachable:
        return False


def free_spot(skills: CodedSkills, avoid: list, rng: np.random.Generator) -> tuple[float, float]:
    poly = np.float32(skills.cal.workspace) if skills.cal.workspace else None
    best, best_gap = None, 0.0
    for i in range(900):
        gap = MIN_GAP * (1.0 if i < 300 else 0.85 if i < 600 else 0.7)  # crowded: accept a little closer
        xy = (float(rng.uniform(*SPOT_X)), float(rng.uniform(*SPOT_Y)))
        room = min((float(np.hypot(xy[0] - a[0], xy[1] - a[1])) for a in avoid), default=1.0)
        if room < gap and room <= best_gap:
            continue
        if poly is not None and cv2.pointPolygonTest(
                poly, tuple(map(float, skills.cal.xy_to_pixel(*xy))), True) < EDGE_PX:
            continue
        if not tower_fits(skills, xy):
            continue
        if room >= gap:
            return xy
        best, best_gap = xy, room
    if best is not None and best_gap >= MIN_SPOT_GAP:  # four cubes on a small patch: the roomiest spot
        return best
    raise RuntimeError("no free spot found")


def move_cube(skills: TrackingSkills, src: Target, avoid: list, rng) -> Target | None:
    """Move one cube to a free spot; returns where it was put (position and angle)."""
    r = CodedSkills.pick(skills, src)
    print("   ", r.message)
    if not r.ok:
        return None
    dst = Target("a cube the reset placed", xy=free_spot(skills, avoid, rng), yaw=float(rng.uniform(-45, 45)),
                 stack_height=0)
    r = CodedSkills.place(skills, dst)
    print("   ", r.message)
    return dst if r.ok else None


def reset(skills: TrackingSkills, rng) -> bool:
    """Take the stack apart top-down and scatter its cubes. True if the scene is ready again."""
    # The reset moves cubes at levels it knows itself, so it uses the plain skills (no tracking).
    stack = skills.stack
    if skills.holding:
        dst = free_spot(skills, [stack.xy] if stack else [], rng)
        CodedSkills.place(skills, Target("a free spot", xy=dst, stack_height=0))
    if stack is None:
        return False
    # Cubes left lying around (a failed run) keep their spots: stay clear of them.
    loose = [t for t in skills.observe().targets.values() if skills._dist(t.xy, stack.xy) >= SAME_SPOT]
    skills.stack = None
    placed: list[Target] = []
    for level in range(stack.stack_height, 0, -1):
        cube = Target("the top cube", xy=stack.xy, yaw=stack.yaw, stack_height=level)
        avoid = [t.xy for t in loose + placed] + ([stack.xy] if level > 1 else [])  # bottom cube frees its spot
        dst = move_cube(skills, cube, avoid, rng)
        if dst is None:
            skills.known = []
            return False
        placed.append(dst)
    # Loose cubes keep their camera pose; the ones the reset put down are known exactly.
    skills.known = [Target(k.description, None, k.xy, k.yaw, 1) for k in placed]
    skills.home()
    return True


def enough_cubes(skills: CodedSkills, n: int) -> bool:
    obs = skills.observe()
    ok = len(obs.cubes) == n and all(skills.reachable(t) for t in obs.targets.values())
    if not ok:
        out = Path(__file__).resolve().parents[1] / "outputs" / "cube_check.jpg"
        cv2.imwrite(str(out), obs.annotated)
        print(f"    the camera sees {len(obs.cubes)} cubes: {[c.color for c in obs.cubes]} (picture: {out})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--wrist", required=True, help="wrist camera USB id piece (station.ps1 WristCameraId)")
    ap.add_argument("--episodes", type=int, default=70, help="successful episodes to add")
    ap.add_argument("--name", default=None, help="dataset name (default: by the number of cubes)")
    ap.add_argument("--cubes", type=int, default=2, choices=[2, 3, 4], help="cubes to stack")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fast", type=float, default=0.0,
                    help="speed multiplier with constant-speed moves instead of slow smooth ones (e.g. 2.5)")
    args = ap.parse_args()
    args.name = args.name or DATASET_NAMES[args.cubes]

    rng = np.random.default_rng(args.seed)
    cal = load_calibration(str(DEFAULT_PATH))
    top = Camera(find_camera_index(args.top))  # exposure locked at the demos' brightness
    wrist = Camera(find_camera_index(args.wrist), lock_exposure=False)  # like the demos: auto
    print("Top camera:", top.locked)
    rec = EpisodeRecorder(args.name, {"top": top, "wrist": wrist}, task=DATASET_TASKS[args.cubes])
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
            while not enough_cubes(skills, args.cubes):
                skills.known = []  # the person moves cubes by hand now: only the camera knows where
                print(f">>> Put exactly {args.cubes} cubes apart on the mat (inside the orange area), then press Enter:", flush=True)
                input("> ")
            tried += 1
            print(f"\n=== episode {tried} (saved {saved}/{args.episodes}) ===")
            skills.stack = None
            skills.picks = 0
            t0 = time.time()
            rec.start()
            planner = Planner(skills, PLANNER_TASKS[args.cubes], confirm=False, effort=args.effort)
            try:
                result = planner.run()
                if not skills.holding:
                    skills.home()  # the demos end parked too
            except Exception as e:  # noqa: BLE001
                result = {"success": False, "summary": f"{type(e).__name__}: {e}"}
            # Only clean runs become demonstrations: one pick per moved cube. A retry means a cube
            # slipped or was knocked, and then the camera cannot tell for sure how the tower ended.
            clean = skills.picks == args.cubes - 1
            ok = (bool(result.get("success")) and not skills.holding and clean
                  and skills.stack is not None and skills.stack.stack_height == args.cubes)
            if result.get("success") and not clean:
                result["summary"] = f"(not clean: {skills.picks} picks) " + result.get("summary", "")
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
                    if skills.holding:
                        # Put the held cube down gently on a free spot; the person fixes the rest.
                        with contextlib.suppress(Exception):
                            CodedSkills.place(skills, Target("a free spot", xy=free_spot(skills, [], rng), stack_height=0))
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
