"""High-level planner: Claude looks at the top camera and calls the skills as tools.

The loop is the plain Messages API tool-use loop, run on the laptop, because the tools drive the
arm and the cameras here. Claude sees the top-camera picture with a number on every cube found
by the detector, decides which cube goes where, calls `pick` / `place_on`, and looks again to
check the result before going on or retrying.

Every request, picture and result of a run is saved to outputs/agent_runs/<time>/.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from pathlib import Path

import anthropic
import cv2

from .skills import Observation, Skills, Target

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
ROOT = Path(__file__).resolve().parents[2]

SYSTEM = """You control a small robot arm (Hiwonder NexArm) that stands at the top left of a black mat, \
seen by a camera looking down at the mat from in front of the arm. Your job is the task the user gives, \
usually stacking cubes.

You act only through tools:
- look: a fresh picture of the mat from the top camera. Every cube the detector found has a yellow \
number next to it. Cubes that touch each other or are stacked may share one number. Numbers change \
from one look to the next, so always use the numbers of your latest look. A stack the arm built \
itself is listed with cubes_in_stack (its height cannot be seen from above).
- pick: grasp the cube with the given number and lift it. The arm can hold one cube at a time.
- place_on: put the held cube on top of the cube or stack with the given number. Say how many cubes \
that stack already has (1 for a single cube on the mat).
- finish: end the run with your verdict.

How to work:
1. Look first. Describe the cubes you see briefly and decide the plan (which cube on which). Prefer \
cubes that stand alone, away from other cubes and from the edges of the mat, and close to the arm.
2. After every pick and every place, look again and check what really happened. A pick reports \
whether the gripper is holding something. After a place, check in the picture that the cube sits on \
the target: one blob where there were two, the colour of the placed cube on top.
3. If something failed (missed grasp, cube fell off, cube knocked over), say what you think went \
wrong and try again, at most 3 times per step. A cube that was pushed somewhere has a new position: \
use the new look.
4. When the task is done and checked in a picture, or it cannot be done, call finish. If the last \
picture leaves any doubt (a cube may have slipped off, the stack looks shorter or offset), report \
success false: a wrong success is worse than a lost run.

Be brief in your text: one or two sentences before each tool call."""

TOOLS = [
    {
        "name": "look",
        "description": "Move the arm out of the camera's view and return a fresh top-camera picture with the "
        "detected cubes numbered, plus a list of the cubes (number, position on the mat in mm "
        "in the arm's frame: x forward from the arm, y to the arm's left, whether the arm can reach it).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "pick",
        "description": "Grasp the cube with this number (from the latest look) from above and lift it 7 cm. "
        "Returns whether the gripper is holding a cube afterwards.",
        "input_schema": {
            "type": "object",
            "properties": {
                "cube": {"type": "integer", "description": "Cube number from the latest look."},
                "description": {"type": "string", "description": "Short words for this cube as you see it, "
                                "e.g. 'the pink cube in the middle'. A learned policy would get these words."},
                "reason": {"type": "string", "description": "One short sentence: why this cube."},
            },
            "required": ["cube", "description", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "place_on",
        "description": "Put the held cube down on top of the cube (or stack) with this number from the latest "
        "look and open the gripper.",
        "input_schema": {
            "type": "object",
            "properties": {
                "cube": {"type": "integer", "description": "Number of the cube or stack to put it on."},
                "description": {"type": "string", "description": "Short words for this cube as you see it, "
                                "e.g. 'the pink cube in the middle'. A learned policy would get these words."},
                "stack_height": {
                    "type": "integer",
                    "description": "How many cubes that stack already has: 1 for a single cube on the mat.",
                },
                "reason": {"type": "string", "description": "One short sentence."},
            },
            "required": ["cube", "description", "stack_height", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "finish",
        "description": "End the run.",
        "input_schema": {
            "type": "object",
            "properties": {
                "success": {"type": "boolean", "description": "True only if the task is done, as seen in the latest look."},
                "summary": {"type": "string", "description": "What was done and what went wrong, two or three sentences."},
            },
            "required": ["success", "summary"],
            "additionalProperties": False,
        },
    },
]


def _jpeg_b64(img, width: int = 640) -> str:
    if img.shape[1] != width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.standard_b64encode(buf.tobytes()).decode()


class Planner:
    def __init__(self, skills: Skills, task: str, confirm: bool = True, max_steps: int = 30,
                 effort: str = "medium", run_dir: Path | None = None):
        self.skills = skills
        self.task = task
        self.confirm = confirm
        self.max_steps = max_steps
        self.effort = effort
        self.client = anthropic.Anthropic()
        self.run_dir = run_dir or ROOT / "outputs" / "agent_runs" / time.strftime("%Y%m%d_%H%M%S")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.obs: Observation | None = None
        self.n_look = 0
        self.events: list[dict] = []
        self.result: dict | None = None

    # ---------------------------------------------------------------- tools
    def _look(self) -> list[dict]:
        self.obs = self.skills.observe()
        self.n_look += 1
        cv2.imwrite(str(self.run_dir / f"look_{self.n_look:02d}.jpg"), self.obs.annotated)
        cubes = []
        for c in self.obs.cubes:
            t = self.obs.targets[c.id]
            reach = getattr(self.skills, "reachable", lambda _t: True)(t)
            cube = {"number": c.id, "x_mm": round(t.xy[0] * 1000),
                    "y_mm": round(t.xy[1] * 1000), "reachable": reach, "blob_area_px": round(c.area)}
            if t.stack_height > 1:  # a stack the arm built itself, so its height is known
                cube["cubes_in_stack"] = t.stack_height
            cubes.append(cube)
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(self.obs.annotated)}},
            {"type": "text", "text": json.dumps({"cubes": cubes}, ensure_ascii=False)},
        ]
        return content

    def _target(self, number: int, description: str = "", stack_height: int = 1) -> Target:
        if self.obs is None or number not in self.obs.targets:
            raise KeyError(f"No cube number {number} in the latest look. Call look and use its numbers.")
        t = self.obs.targets[number]
        return Target(description or t.description, t.cube, t.xy, t.yaw, stack_height)

    def _ask(self, what: str) -> bool:
        if not self.confirm:
            return True
        ans = input(f"\n>>> {what}\n    Enter = do it, s = skip (tell Claude no), q = stop the run: ").strip().lower()
        if ans == "q":
            raise KeyboardInterrupt
        return ans != "s"

    def run_tool(self, name: str, args: dict) -> tuple[list[dict] | str, bool]:
        """Returns (tool result content, is_error)."""
        try:
            if name == "look":
                return self._look(), False
            if name == "pick":
                t = self._target(int(args["cube"]), args.get("description", ""))
                t.stack_height = self.obs.targets[int(args["cube"])].stack_height  # a known stack: its top
                if not self._ask(f"pick cube {args['cube']} at {[round(v * 1000) for v in t.xy]} mm ({args.get('reason', '')})"):
                    return "The operator declined this action.", True
                r = self.skills.pick(t)
                # The numbers of the latest look stay valid for place_on: the other cubes have not
                # moved. (A new look renumbers them, and then its numbers count.)
                return json.dumps({"ok": r.ok, "message": r.message, **r.data}), not r.ok
            if name == "place_on":
                t = self._target(int(args["cube"]), args.get("description", ""), int(args.get("stack_height", 1)))
                if not self._ask(f"place on cube {args['cube']} (stack of {t.stack_height}) ({args.get('reason', '')})"):
                    return "The operator declined this action.", True
                r = self.skills.place(t)
                self.obs = None
                return json.dumps({"ok": r.ok, "message": r.message, **r.data}), not r.ok
            if name == "finish":
                self.result = {"success": bool(args["success"]), "summary": args["summary"]}
                return "Run ended.", False
            return f"Unknown tool {name}", True
        except KeyError as e:
            return str(e.args[0]), True
        except KeyboardInterrupt:
            raise
        except Exception as e:  # a skill failed in a way it did not report: tell Claude, keep the run
            log.exception("tool %s failed", name)
            return f"{type(e).__name__}: {e}", True

    # ---------------------------------------------------------------- loop
    def run(self) -> dict:
        messages: list = [{"role": "user", "content": f"Task: {self.task}"}]
        t0 = time.time()
        usage = {"input": 0, "output": 0}
        for step in range(self.max_steps):
            response = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                tools=TOOLS,
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                # If Claude declines a request, the server retries it on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=messages,
            )
            usage["input"] += response.usage.input_tokens
            usage["output"] += response.usage.output_tokens
            # Keep the assistant turn exactly as returned (thinking blocks included).
            messages.append({"role": "assistant", "content": response.content})
            for b in response.content:
                if b.type == "text" and b.text.strip():
                    print(f"\nClaude: {b.text.strip()}")
            self._log(step, response)
            if response.stop_reason == "refusal":
                self.result = {"success": False, "summary": "The model declined the request."}
                break
            if response.stop_reason == "pause_turn":
                continue
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                break
            results = []
            for call in calls:
                print(f"  -> {call.name} {json.dumps(call.input, ensure_ascii=False)}")
                content, is_error = self.run_tool(call.name, call.input)
                shown = content if isinstance(content, str) else content[-1]["text"]
                print(f"  <- {shown[:300]}")
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
            if self.result is not None:
                break
        else:
            self.result = {"success": False, "summary": f"Stopped after {self.max_steps} steps."}
        if self.result is None:
            self.result = {"success": False, "summary": "Claude stopped without calling finish."}
        self.result.update({"seconds": round(time.time() - t0), "looks": self.n_look, "tokens": usage})
        (self.run_dir / "result.json").write_text(json.dumps(self.result, indent=1, ensure_ascii=False), encoding="utf-8")
        return self.result

    def _log(self, step: int, response) -> None:
        rec = {"step": step, "stop_reason": response.stop_reason, "content": []}
        for b in response.content:
            if b.type == "text":
                rec["content"].append({"text": b.text})
            elif b.type == "tool_use":
                rec["content"].append({"tool": b.name, "input": b.input})
        with open(self.run_dir / "transcript.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
