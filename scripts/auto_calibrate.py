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
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexarm_agent.arm import GRIPPER_OPEN, Arm  # noqa: E402
from nexarm_agent.calibration import DEFAULT_PATH, Sample, SceneCalibration  # noqa: E402
from nexarm_agent.kinematics import JOINTS, Unreachable, forward  # noqa: E402
from nexarm_agent.perception import Cube, annotate  # noqa: E402
from nexarm_agent.session import confirm_at_desk, open_camera  # noqa: E402

# Where the demonstrations put the cubes (arm frame, metres): x forward, y to the arm's left.
GRID = [(x, y) for x in (0.13, 0.19, 0.25) for y in (-0.04, 0.05, 0.14)]
NOMINAL_Z = 0.0125  # grasp point over the mat when a 2.5 cm cube stands on it (from the demos)
ROLL = -75.0  # wrist roll used for every spot (typical of the demonstrations)


VIEW_DIR = Path(__file__).resolve().parents[1] / "outputs" / "autocal"


def show(img, text, name="latest"):
    """Save the view to outputs/autocal/<name>.jpg (this OpenCV build cannot open windows)."""
    view = img.copy()
    cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(VIEW_DIR / f"{name}.jpg"), view)
    cv2.imwrite(str(VIEW_DIR / "latest.jpg"), view)


def detect_new(img, ref) -> list:
    """Cubes that are in `img` but not in the reference picture of the empty mat (same arm pose)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab0 = cv2.cvtColor(cv2.GaussianBlur(ref, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lighter = lab[..., 0] - lab0[..., 0] > 25
    chroma = np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=2) > 15
    mask = (lighter | chroma).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if not 150 <= area <= 5000:
            continue
        m = cv2.moments(c)
        rect = cv2.minAreaRect(c)
        found.append(Cube(len(found) + 1, m["m10"] / m["m00"], m["m01"] / m["m00"], area, rect[2] % 90.0, "?",
                          (0, 0, 0), cv2.boxPoints(rect).tolist()))
    return found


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
    ap.add_argument("--port", required=True)
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--cube-size", type=float, default=0.025)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    args = ap.parse_args()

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
        for i, (x, y) in enumerate(GRID, start=1):
            try:
                above = arm.ik(x, y, NOMINAL_Z + 0.07, ROLL, arm.cmd["gripper"])
                arm.ik(x, y, NOMINAL_Z - 0.006, ROLL, arm.cmd["gripper"])
            except Unreachable as e:
                print(f"spot {i} ({x}, {y}) skipped: {e}")
                continue
            print(f"\nspot {i}/{len(GRID)}: x={x * 1000:.0f} y={y * 1000:.0f} mm")
            g_hold = arm.cmd["gripper"]
            arm.move_joints(above, speed=40)
            # Down to 6 mm below the expected height, stopping when the cube touches the mat.
            state, touched = arm.move_line((x, y, NOMINAL_Z - 0.006), ROLL, g_hold, speed=0.025, guard_deg=3.0)
            release = arm.read()
            z = forward(release, cal.geo).z
            print(f"    put down at z={z * 1000:.1f} mm ({'touched the mat' if touched else 'no contact felt'})")
            arm.set_gripper(GRIPPER_OPEN)
            arm.move_line((x, y, z + 0.07), ROLL, GRIPPER_OPEN, speed=0.04)
            arm.park()
            img = cam.latest(settle=0.4)
            found = detect_new(img, ref)
            if len(found) != 1:
                show(annotate(img, found), f"spot {i}: found {len(found)} cubes", f"spot{i}")
                print(f"    the camera found {len(found)} cubes here; spot not used")
            else:
                c = found[0]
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
    if len(samples) < 4:
        cam.close()
        raise SystemExit(f"Only {len(samples)} spots were seen by the camera: nothing saved.")
    report = cal.fit(samples)
    hull = cv2.convexHull(np.float32([[s.u, s.v] for s in samples]))[:, 0]
    centre = hull.mean(axis=0)
    cal.workspace = [[int(v) for v in centre + 1.35 * (p - centre)] for p in hull]
    cal.save(Path(args.out))
    print("\nSaved", args.out)
    for k, v in report.items():
        print(f"  {k}: {v}")
    img = cam.latest()
    cv2.polylines(img, [np.int32(cal.workspace)], True, (0, 160, 255), 2)
    for s in samples:
        q = forward(s.joints, cal.geo)
        u2, v2 = cal.xy_to_pixel(q.x, q.y)
        cv2.circle(img, (int(s.u), int(s.v)), 5, (0, 255, 0), 2)
        cv2.line(img, (int(s.u), int(s.v)), (int(u2), int(v2)), (0, 0, 255), 2)
    show(img, "green: where the cube was seen, red: fit error, orange: work area", "result")
    print(f"Picture of the result: {VIEW_DIR / 'result.jpg'}")
    cam.close()


if __name__ == "__main__":
    main()
