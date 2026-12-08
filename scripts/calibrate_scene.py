"""Teach the scene calibration with the leader arm (see src/nexarm_agent/calibration.py).

    python scripts/calibrate_scene.py --port COM22 --leader COM20 [--top pid_9221] [--points 8]

1. A picture of the mat opens. Click the corners of the area the arm should work in (the mat,
   without the arm bases), then press Enter. Enter without clicking keeps the previous area.
2. Repeat for 6 to 10 spots spread over that area (near and far, left and right):
   a. Put ONE cube on the mat, keep the arm out of the picture, press SPACE (the cube is found).
   b. With the leader, grasp the cube like in the demonstrations: gripper pointing straight down,
      fingers around the middle of the cube, closed on it. Press SPACE (the follower's joints
      are saved). Open the gripper and move the arm away.
   u undoes the last point, Esc finishes (at least 4 points; 8 is better).
3. The fit is printed and saved to configs/scene_calibration.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig, NexArmLeader, NexArmLeaderConfig  # noqa: E402
from nexarm_agent.calibration import DEFAULT_PATH, Sample, SceneCalibration  # noqa: E402
from nexarm_agent.kinematics import JOINTS, forward  # noqa: E402
from nexarm_agent.perception import DetectParams, annotate, detect_cubes  # noqa: E402
from nexarm_agent.session import confirm_at_desk, open_camera  # noqa: E402

WIN = "scene calibration"


def pick_workspace(cam, current: list | None) -> list | None:
    pts: list[tuple[int, int]] = []
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, lambda ev, x, y, *_: pts.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        img = cam.latest()
        poly = pts if pts else (current or DetectParams().workspace)
        cv2.polylines(img, [np.int32(poly)], True, (0, 255, 0) if pts else (0, 160, 255), 2)
        text = "Click the work area corners, Enter = done, r = restart" if pts else "Enter = keep this area, or click corners"
        cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k in (13, 10):
            return [list(p) for p in pts] if len(pts) >= 3 else current


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="follower port")
    ap.add_argument("--leader", required=True, help="leader port")
    ap.add_argument("--top", default="pid_9221")
    ap.add_argument("--points", type=int, default=8)
    ap.add_argument("--cube-size", type=float, default=0.025, help="cube edge in metres")
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    args = ap.parse_args()

    cal = SceneCalibration.load(args.out) if Path(args.out).exists() else SceneCalibration()
    cal.cube_size = args.cube_size
    cam = open_camera(args.top)
    cal.workspace = pick_workspace(cam, cal.workspace)
    params = DetectParams(workspace=[tuple(p) for p in cal.workspace]) if cal.workspace else DetectParams()

    confirm_at_desk()
    follower = NexArmFollower(NexArmFollowerConfig(port=args.port, id="nexarm_follower_1"))
    leader = NexArmLeader(NexArmLeaderConfig(port=args.leader, id="nexarm_leader_1"))
    follower.connect()
    leader.connect()
    samples: list[Sample] = []
    pending = None  # (u, v, box) of the cube waiting to be grasped
    message = "Put ONE cube on the mat, arm out of view, then SPACE"
    try:
        while True:
            follower.send_action(leader.get_action())
            obs = follower.get_observation()
            joints = [float(obs[f"{j}.pos"]) for j in JOINTS]
            img = cam.latest()
            cubes = detect_cubes(img, params) if pending is None else []
            view = annotate(img, cubes)
            cv2.polylines(view, [np.int32(params.workspace)], True, (0, 160, 255), 1)
            for i, s in enumerate(samples):
                cv2.circle(view, (int(s.u), int(s.v)), 5, (0, 255, 0), 2)
                cv2.putText(view, f"P{i + 1}", (int(s.u) + 6, int(s.v) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if pending is not None:
                cv2.drawMarker(view, (int(pending[0]), int(pending[1])), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            p = forward(joints)
            cv2.putText(view, f"{len(samples)} points | {message}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(view, f"grasp point x={p.x * 1000:.0f} y={p.y * 1000:.0f} z={p.z * 1000:.0f} mm  pitch {p.pitch:.0f}"
                        f"  gripper {joints[5]:.0f}", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WIN, view)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == ord("u") and samples:
                samples.pop()
                pending = None
                message = "Last point removed. Put ONE cube down, then SPACE"
            if k == ord(" "):
                if pending is None:
                    if len(cubes) != 1:
                        message = f"Found {len(cubes)} cubes, need exactly 1 (arm out of view?)"
                    else:
                        c = cubes[0]
                        pending = (c.u, c.v, c.box)
                        message = "Now grasp it with the leader (gripper down, closed on it), then SPACE"
                else:
                    if abs(p.pitch - 180) > 25:
                        message = f"Gripper is tilted ({p.pitch:.0f} deg): point it straight down, then SPACE"
                        continue
                    samples.append(Sample(pending[0], pending[1], pending[2], joints))
                    pending = None
                    print(f"point {len(samples)}: pixel ({samples[-1].u:.0f}, {samples[-1].v:.0f}) "
                          f"grasp ({p.x * 1000:.0f}, {p.y * 1000:.0f}, {p.z * 1000:.0f}) mm, joints {np.round(joints, 1)}")
                    message = "Saved. Open, move away, put the cube elsewhere, then SPACE (Esc = finish)"
                    if len(samples) >= args.points:
                        message = f"{len(samples)} points: Esc to finish, or add more"
    finally:
        leader.disconnect()
        follower.disconnect()
    if len(samples) < 4:
        cv2.destroyAllWindows()
        raise SystemExit("Fewer than 4 points: nothing saved.")
    report = cal.fit(samples)
    cal.save(Path(args.out))
    print("\nSaved", args.out)
    for k, v in report.items():
        print(f"  {k}: {v}")
    loo = report["xy_leave_one_out_mm"]
    if loo and max(loo) > 10:
        print("\nSome points are off by more than 1 cm. Check them (bad grasp?), press u, or teach more points.")
    # Show where the calibration puts each taught point.
    img = cam.latest()
    for s in samples:
        x, y = cal.pixel_to_xy(s.u, s.v)
        q = forward(s.joints, cal.geo)
        u2, v2 = cal.xy_to_pixel(q.x, q.y)
        cv2.circle(img, (int(s.u), int(s.v)), 5, (0, 255, 0), 2)
        cv2.line(img, (int(s.u), int(s.v)), (int(u2), int(v2)), (0, 0, 255), 2)
    cv2.putText(img, "green: taught cubes, red: error of the fit. Any key closes.", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imshow(WIN, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cam.close()


if __name__ == "__main__":
    main()
