"""Try the coded skills by hand, without Claude. Good for checking the calibration.

    python scripts/agent_skills.py --port COM22 [--top pid_9221]

Commands (type and Enter):
    look               new picture; saved to outputs/agent_runs/manual_look.jpg and shown
    hover N            move 3 cm above cube N with the gripper open, and stay there
    pick N             grasp cube N and lift it
    place N [H]        put the held cube on cube N (H = cubes in that stack, default 1)
    open               open the gripper
    park               back to the start pose
    q                  quit (the arm holds its pose)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexarm_agent.arm import GRIPPER_OPEN  # noqa: E402
from nexarm_agent.session import add_args, confirm_at_desk, opened  # noqa: E402
from nexarm_agent.skills import CodedSkills, Target  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "agent_runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args()
    confirm_at_desk()
    with opened(args) as (cal, top, wrist, arm):
        arm.check_shoulder()
        skills = CodedSkills(arm, top, cal, wrist)
        obs = None
        OUT.mkdir(parents=True, exist_ok=True)
        while True:
            cmd = input("\nskills> ").strip().split()
            if not cmd:
                continue
            try:
                if cmd[0] == "q":
                    break
                if cmd[0] == "look":
                    obs = skills.observe()
                    cv2.imwrite(str(OUT / "manual_look.jpg"), obs.annotated)
                    for c in obs.cubes:
                        t = obs.targets[c.id]
                        print(f"  {c.id}: {c.color:7s} x={t.xy[0] * 1000:4.0f} y={t.xy[1] * 1000:4.0f} mm  "
                              f"yaw {t.yaw:4.0f}  reachable {skills.reachable(t)}")
                    cv2.imshow("look", obs.annotated)
                    cv2.waitKey(500)
                elif cmd[0] in ("hover", "pick", "place"):
                    if obs is None:
                        print("look first")
                        continue
                    t = obs.targets[int(cmd[1])]
                    if cmd[0] == "hover":
                        x, y = t.xy
                        above = arm.ik(x, y, cal.grasp_z(x, y) + 0.03, 0.0, GRIPPER_OPEN)
                        above["wrist_roll"] = skills._roll(t, above["shoulder_pan"])
                        skills.parked = False
                        arm.move_joints(above, speed=35)
                        print("  hovering 3 cm above it: the cube should be centred between the fingers")
                    elif cmd[0] == "pick":
                        print(" ", skills.pick(t))
                        obs = None
                    else:
                        h = int(cmd[2]) if len(cmd) > 2 else 1
                        print(" ", skills.place(Target(t.description, t.cube, t.xy, t.yaw, h)))
                        obs = None
                elif cmd[0] == "open":
                    arm.set_gripper(GRIPPER_OPEN)
                    skills.holding = False
                elif cmd[0] == "park":
                    print(" ", skills.home())
                else:
                    print(__doc__)
            except (KeyError, IndexError, ValueError) as e:
                print("  ?", e)
            except Exception as e:  # noqa: BLE001
                print(f"  {type(e).__name__}: {e}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
