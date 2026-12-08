"""Run the agentic stacking system: Claude plans from the top camera, coded skills move the arm.

    python scripts/agent_stack.py --port COM22                         ask before every move
    python scripts/agent_stack.py --port COM22 --auto                  no questions
    python scripts/agent_stack.py --dry-run [--image picture.jpg]      no arm: skills only report

Needs the ANTHROPIC_API_KEY environment variable. Each run is saved to outputs/agent_runs/<time>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexarm_agent.planner import Planner  # noqa: E402
from nexarm_agent.session import add_args, confirm_at_desk, opened  # noqa: E402
from nexarm_agent.skills import CodedSkills, DryRunSkills  # noqa: E402

DEFAULT_TASK = "Stack two cubes: pick up one cube and put it on top of another cube."


def main() -> None:
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--auto", action="store_true", help="do not ask before each pick / place")
    ap.add_argument("--dry-run", action="store_true", help="do not connect the arm")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args()
    if not args.dry_run:
        confirm_at_desk()
    with opened(args, need_arm=not args.dry_run) as (cal, top, wrist, arm):
        if arm is not None:
            arm.check_shoulder()
            skills = CodedSkills(arm, top, cal, wrist)
        else:
            skills = DryRunSkills(top, cal, wrist)
        planner = Planner(skills, args.task, confirm=not args.auto and not args.dry_run,
                          max_steps=args.max_steps, effort=args.effort)
        print(f"Task: {args.task}\nRun folder: {planner.run_dir}")
        try:
            result = planner.run()
        except KeyboardInterrupt:
            result = {"success": False, "summary": "Stopped by the operator."}
        if arm is not None:
            try:
                if skills.holding:
                    arm.set_gripper(90)
                skills.home()
            except Exception as e:  # noqa: BLE001
                print("Could not park:", e)
    print("\nResult:", json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
