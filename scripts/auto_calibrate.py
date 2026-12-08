"""Scene calibration without the leader arm: the follower places a cube itself.

    python scripts/auto_calibrate.py --port COM18 [--top pid_9221]

The person puts one cube between the open fingers once (and takes every other cube off the mat).
Then, for each spot of a grid in front of the arm, the follower
  1. lowers the cube onto the mat (slowly, stopping when it touches),
  2. lets go, lifts and moves out of the camera's view,
  3. the top camera finds the cube: that pixel belongs to the joint pose at which it was released,
  4. goes back down to the same pose, grasps the cube again and goes on to the next spot.
The pairs give the same calibration as the taught one (src/nexarm_agent/calibration.py).
If a re-grasp fails the person is asked to put the cube back between the fingers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexarm_agent.arm import GRIPPER_OPEN, Arm  # noqa: E402
from nexarm_agent.calibration import DEFAULT_PATH, Sample, SceneCalibration, background_path  # noqa: E402
from nexarm_agent.kinematics import JOINTS, ArmGeometry, Unreachable, forward  # noqa: E402
from nexarm_agent.perception import Cube, annotate, change_mask, cube_like, match_exposure  # noqa: E402
from nexarm_agent.session import confirm_at_desk, open_camera  # noqa: E402

# Where the demonstrations put the cubes (arm frame, metres): x forward, y to the arm's left.
GRID = [(x, y) for x in (0.13, 0.19, 0.25) for y in (-0.04, 0.05, 0.14)]
NOMINAL_Z = 0.0125  # grasp point over the mat when a 2.5 cm cube stands on it (from the demos)
ROLL = -75.0  # wrist roll used for every spot (typical of the demonstrations)


GEO = ArmGeometry()
VIEW_DIR = Path(__file__).resolve().parents[1] / "outputs" / "autocal"


def show(img, text, name="latest"):
    """Save the view to outputs/autocal/<name>.jpg (this OpenCV build cannot open windows)."""
    view = img.copy()
    cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(VIEW_DIR / f"{name}.jpg"), view)
    cv2.imwrite(str(VIEW_DIR / "latest.jpg"), view)


def detect_new(img, ref, expect=None) -> list:
    """Cube-shaped blobs that are in `img` but not in the reference picture, best first.

    Exposure drift, shadows and glare are removed first (perception.change_mask). The moved gripper
    and the towel can still change pixels, so a blob only counts when it is cube sized and square,
    and the candidates are ranked by how much bluer the spot became (the calibration cube is the
    blue one). With `expect` (a predicted pixel) the candidates near it come first, nearest first.
    """
    lab_u8 = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    lab0_u8 = cv2.cvtColor(cv2.GaussianBlur(match_exposure(ref, img), (5, 5), 0), cv2.COLOR_BGR2LAB)
    mask = change_mask(img, ref)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    for c in contours:
        if not cube_like(c):
            continue
        area = cv2.contourArea(c)
        rect = cv2.minAreaRect(c)
        blob = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        blue_gain = cv2.mean(lab0_u8, mask=blob)[2] - cv2.mean(lab_u8, mask=blob)[2]
        m = cv2.moments(c)
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        key = (0.0, -blue_gain)
        if expect is not None:
            dist = float(np.hypot(u - expect[0], v - expect[1]))
            key = (0.0, dist) if dist <= 60 else (1.0, -blue_gain)  # a bad guess must not hide the cube
        scored.append((key, u, v, area, rect))
    scored.sort(key=lambda t: t[0])
    return [Cube(i + 1, u, v, area, rect[2] % 90.0, "?", (0, 0, 0), cv2.boxPoints(rect).tolist())
            for i, (_, u, v, area, rect) in enumerate(scored)]


def predict_pixel(samples, x, y):
    """Where the cube should appear, from the spots seen so far (affine fit; None until it can tell)."""
    if len(samples) < 3:
        return None
    src = np.float32([[forward(s.joints, GEO).x, forward(s.joints, GEO).y] for s in samples])
    # Points on one line (e.g. the first row of the grid) cannot predict anything off that line.
    if np.linalg.svd(src - src.mean(axis=0), compute_uv=False)[-1] < 0.02:
        return None
    dst = np.float32([[s.u, s.v] for s in samples])
    a, _ = cv2.estimateAffine2D(src, dst)
    if a is None:
        return None
    return a @ np.array([x, y, 1.0])


def load_cube(arm: Arm, first: bool = False) -> None:
    if first and arm.read()["gripper"] > 20:
        # A cube may already be between the fingers: try closing on it before opening anything.
        holding, opening = arm.grasp()
        if holding and opening > 20:
            print(f"    holding the cube (gripper at {opening:.0f})")
            return
    input("\n>>> The gripper will open. Hold one cube between the fingers, then press Enter: ")
    arm.set_gripper(GRIPPER_OPEN, seconds=1.0)
    input(">>> Cube between the open fingers? Press Enter and the gripper closes on it: ")
    holding, opening = arm.grasp()
    if not holding:
        raise SystemExit("The gripper closed on nothing. Start again and hold the cube between the fingers.")
    print(f"    holding the cube (gripper at {opening:.0f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--refit", action="store_true", help="fit again from the last run's saved pictures")
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--cube-size", type=float, default=0.025)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    args = ap.parse_args()
    if args.refit:
        return refit(args)
    if not args.port:
        ap.error("--port is needed (or --refit)")

    cam = open_camera(args.top)
    print("Take every cube off the mat except the one in the gripper.")
    confirm_at_desk()
    cal = SceneCalibration()
    cal.cube_size = args.cube_size
    arm = Arm(args.port, cal.geo)
    arm.connect()
    samples: list[Sample] = []
    try:
        arm.check_shoulder()
        load_cube(arm, first=True)
        arm.park()
        ref = cam.latest(settle=0.5)  # the empty mat, arm parked
        show(ref, "reference: empty mat", "reference")
        cv2.imwrite(str(VIEW_DIR / "reference_raw.png"), ref)
        (VIEW_DIR / "samples.jsonl").unlink(missing_ok=True)
        for i, (x, y) in enumerate(GRID, start=1):
            try:
                above = arm.ik(x, y, NOMINAL_Z + 0.07, ROLL, arm.cmd["gripper"])
                arm.ik(x, y, NOMINAL_Z - 0.010, ROLL, arm.cmd["gripper"])
            except Unreachable as e:
                print(f"spot {i} ({x}, {y}) skipped: {e}")
                continue
            print(f"\nspot {i}/{len(GRID)}: x={x * 1000:.0f} y={y * 1000:.0f} mm")
            g_hold = arm.cmd["gripper"]
            arm.move_joints(above, speed=40)
            # Down to 10 mm below the expected height, stopping when the cube touches the mat.
            state, touched = arm.move_line((x, y, NOMINAL_Z - 0.010), ROLL, g_hold, speed=0.025, guard_deg=3.0)
            release = arm.read()
            z = forward(release, cal.geo).z
            print(f"    put down at z={z * 1000:.1f} mm ({'touched the mat' if touched else 'no contact felt'})")
            arm.set_gripper(GRIPPER_OPEN)
            arm.move_line((x, y, z + 0.07), ROLL, GRIPPER_OPEN, speed=0.04)
            arm.park()
            img = cam.latest(settle=0.4)
            cv2.imwrite(str(VIEW_DIR / f"spot{i}_raw.png"), img)
            p_rel = forward(release, cal.geo)
            found = detect_new(img, ref, predict_pixel(samples, p_rel.x, p_rel.y))
            with open(VIEW_DIR / "samples.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"spot": i, "joints": {j: float(release[j]) for j in JOINTS},
                                    "found": [[c.u, c.v] for c in found]}) + "\n")
            if not found:
                show(img, f"spot {i}: cube not found", f"spot{i}")
                print("    the camera did not find the cube here; spot not used")
            else:
                c = found[0]
                found = [c]
                samples.append(Sample(c.u, c.v, c.box, [release[j] for j in JOINTS]))
                show(annotate(img, found), f"spot {i}: cube at pixel ({c.u:.0f}, {c.v:.0f})  [{len(samples)} points]", f"spot{i}")
                print(f"    cube seen at pixel ({c.u:.0f}, {c.v:.0f})")
            # Pick it up again from where it was released.
            p = forward(release, cal.geo)
            arm.move_joints(arm.ik(p.x, p.y, p.z + 0.07, ROLL, GRIPPER_OPEN), speed=40)
            arm.move_line((p.x, p.y, p.z), ROLL, GRIPPER_OPEN, speed=0.025, guard_deg=3.0)
            holding, _ = arm.grasp()
            arm.move_line((x, y, z + 0.07), ROLL, arm.cmd["gripper"], speed=0.04)
            if not holding or arm.hold(0.3)["gripper"] < 6:
                print("    did not get the cube back")
                load_cube(arm)
        # Put the cube down where the last spot was and park.
        arm.set_gripper(GRIPPER_OPEN)
        arm.park()
    finally:
        arm.disconnect()
    finish(cal, samples, Path(args.out), cam.latest(), ref)
    cam.close()


def finish(cal: SceneCalibration, samples: list, out: Path, img, background) -> None:
    """Fit the calibration to the spots seen, save it (with the empty-scene picture) and draw the result."""
    if len(samples) < 4:
        raise SystemExit(f"Only {len(samples)} spots were seen by the camera: nothing saved.")
    report = cal.fit(samples)
    hull = cv2.convexHull(np.float32([[s.u, s.v] for s in samples]))[:, 0]
    centre = hull.mean(axis=0)
    cal.workspace = [[int(v) for v in centre + 1.35 * (p - centre)] for p in hull]
    cal.save(out)
    cv2.imwrite(str(background_path(out)), background)
    print("\nSaved", out)
    for k, v in report.items():
        print(f"  {k}: {v}")
    img = img.copy()
    cv2.polylines(img, [np.int32(cal.workspace)], True, (0, 160, 255), 2)
    for s in samples:
        q = forward(s.joints, cal.geo)
        u2, v2 = cal.xy_to_pixel(q.x, q.y)
        cv2.circle(img, (int(s.u), int(s.v)), 5, (0, 255, 0), 2)
        cv2.line(img, (int(s.u), int(s.v)), (int(u2), int(v2)), (0, 0, 255), 2)
    show(img, "green: where the cube was seen, red: fit error, orange: work area", "result")
    print(f"Picture of the result: {VIEW_DIR / 'result.jpg'}")


def refit(args) -> None:
    """Redo the fit from the pictures and joint readings the last run saved (no arm, no camera)."""
    ref = cv2.imread(str(VIEW_DIR / "reference_raw.png"))
    cal = SceneCalibration()
    cal.cube_size = args.cube_size
    samples = []
    for line in (VIEW_DIR / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        img = cv2.imread(str(VIEW_DIR / f"spot{rec['spot']}_raw.png"))
        joints = [rec["joints"][j] for j in JOINTS]
        p = forward(joints, cal.geo)
        found = detect_new(img, ref, predict_pixel(samples, p.x, p.y))
        if not found:
            print(f"spot {rec['spot']}: cube not found")
            continue
        c = found[0]
        samples.append(Sample(c.u, c.v, c.box, joints))
        show(annotate(img, [c]), f"spot {rec['spot']}: cube at pixel ({c.u:.0f}, {c.v:.0f})", f"spot{rec['spot']}")
        print(f"spot {rec['spot']}: cube at pixel ({c.u:.0f}, {c.v:.0f})")
    finish(cal, samples, Path(args.out), ref, ref)

if __name__ == "__main__":
    main()
