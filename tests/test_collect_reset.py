"""The reset between recorded episodes: unstack the cubes and put them at new spots."""

import importlib.util
from pathlib import Path

import numpy as np

from nexarm_agent.kinematics import forward
from nexarm_agent.skills import Target
from test_agent_offline import FakeFollower, make_arm, make_cal

spec = importlib.util.spec_from_file_location(
    "collect_routeb", Path(__file__).resolve().parents[1] / "scripts" / "collect_routeb.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


class Top:
    def latest(self, settle=0.0):
        return np.zeros((480, 640, 3), np.uint8)


def test_reset_unstacks_and_scatters(monkeypatch):
    cal = make_cal()
    stack = (0.18, 0.08)
    fake = FakeFollower(z_floor=0.0, cube_at=stack)
    arm = make_arm(monkeypatch, fake)
    skills = collect.TrackingSkills(arm, Top(), cal)
    skills.detect.background = None
    skills.stack = Target("the stack", xy=stack, yaw=10.0, stack_height=2)
    places = []
    real_place = collect.CodedSkills.place
    monkeypatch.setattr(collect.CodedSkills, "place", lambda self, t: (places.append(t), real_place(self, t))[1])
    assert collect.reset(skills, np.random.default_rng(0))
    assert len(places) == 2 and all(p.stack_height == 0 for p in places)
    a, b = places[0].xy, places[1].xy
    for p in (a, b):
        assert collect.SPOT_X[0] <= p[0] <= collect.SPOT_X[1] and collect.SPOT_Y[0] <= p[1] <= collect.SPOT_Y[1]
    assert np.hypot(a[0] - b[0], a[1] - b[1]) >= collect.MIN_GAP
    assert np.hypot(a[0] - stack[0], a[1] - stack[1]) >= collect.MIN_GAP
    assert skills.parked and not skills.holding
    assert forward(fake.q).z > 0.05  # parked, well above the mat


def test_free_spot_keeps_its_distance():
    from nexarm_agent.skills import CodedSkills
    skills = CodedSkills(None, Top(), make_cal())
    rng = np.random.default_rng(1)
    avoid = [(0.18, 0.08)]
    for _ in range(20):
        x, y = collect.free_spot(skills, avoid, rng)
        assert np.hypot(x - 0.18, y - 0.08) >= collect.MIN_GAP


def test_reset_takes_three_cubes_apart(monkeypatch):
    cal = make_cal()
    stack = (0.19, 0.09)
    fake = FakeFollower(z_floor=0.0, cube_at=stack)
    fake.cube_top = 0.2  # a cube is felt at every level of the stack
    arm = make_arm(monkeypatch, fake)
    skills = collect.TrackingSkills(arm, Top(), cal)
    skills.detect.background = None
    skills.stack = Target("the stack", xy=stack, yaw=0.0, stack_height=3)
    picks, places = [], []
    real_pick, real_place = collect.CodedSkills.pick, collect.CodedSkills.place
    monkeypatch.setattr(collect.CodedSkills, "pick", lambda self, t: (picks.append(t), real_pick(self, t))[1])
    monkeypatch.setattr(collect.CodedSkills, "place", lambda self, t: (places.append(t), real_place(self, t))[1])
    assert collect.reset(skills, np.random.default_rng(3))
    assert [p.stack_height for p in picks] == [3, 2, 1]  # top cube first
    assert len(places) == 3 and all(p.stack_height == 0 for p in places)
    spots = [p.xy for p in places]
    for i, a in enumerate(spots):
        for b in spots[i + 1:]:
            assert np.hypot(a[0] - b[0], a[1] - b[1]) >= 0.7 * collect.MIN_GAP
    assert skills.stack is None and skills.parked


def test_tracking_uses_the_known_stack(monkeypatch):
    """A place on the arm's own stack goes to its known spot and height, and counts the cubes."""
    cal = make_cal()
    skills = collect.TrackingSkills(None, Top(), cal)
    seen = []
    monkeypatch.setattr(collect.CodedSkills, "place",
                        lambda self, t: (seen.append(t), collect.SkillResult(True, "ok"))[1])
    monkeypatch.setattr(collect.CodedSkills, "pick",
                        lambda self, t: (seen.append(t), collect.SkillResult(True, "ok"))[1])
    skills.place(Target("cube 1", xy=(0.18, 0.08), yaw=5.0, stack_height=1))
    assert skills.stack.stack_height == 2
    # The camera sees the stack 1 cm off and Claude says height 1: the known values win.
    r = skills.place(Target("cube 2", xy=(0.19, 0.08), yaw=30.0, stack_height=1))
    assert seen[-1].xy == (0.18, 0.08) and seen[-1].stack_height == 2 and seen[-1].yaw == 5.0
    assert skills.stack.stack_height == 3 and "3 cubes" in r.message
    # A cube lying next to the stack is picked from the mat, not at the stack's height.
    skills.pick(Target("fallen cube", xy=(0.20, 0.08), stack_height=1))
    assert seen[-1].stack_height == 1 and skills.stack.stack_height == 3
    # The target the look marked as the stack (its known spot, stack_height > 1) is its top cube.
    skills.pick(Target("top", xy=(0.18, 0.08), stack_height=3))
    assert seen[-1].stack_height == 3 and skills.stack.stack_height == 2
    skills.place(Target("elsewhere", xy=(0.24, 0.12), stack_height=0))
    assert skills.stack.xy == (0.24, 0.12) and skills.stack.stack_height == 1


def test_reset_takes_four_cubes_apart(monkeypatch):
    cal = make_cal()
    stack = (0.20, 0.08)
    fake = FakeFollower(z_floor=0.0, cube_at=stack)
    fake.cube_top = 0.2
    arm = make_arm(monkeypatch, fake)
    skills = collect.TrackingSkills(arm, Top(), cal)
    skills.detect.background = None
    skills.stack = Target("the stack", xy=stack, yaw=0.0, stack_height=4)
    places = []
    real_place = collect.CodedSkills.place
    monkeypatch.setattr(collect.CodedSkills, "place", lambda self, t: (places.append(t), real_place(self, t))[1])
    for seed in range(5):  # the patch is small for four cubes: it must work every time
        places.clear()
        skills.stack = Target("the stack", xy=stack, yaw=0.0, stack_height=4)
        assert collect.reset(skills, np.random.default_rng(seed))
        spots = [p.xy for p in places]
        assert len(spots) == 4
        for i, a in enumerate(spots):
            for b in spots[i + 1:]:
                assert np.hypot(a[0] - b[0], a[1] - b[1]) >= collect.MIN_SPOT_GAP


def test_place_feels_the_real_height(monkeypatch):
    """Expecting a stack of 2 where only 1 cube stands (one fell): the cube goes down to it."""
    cal = make_cal()
    x, y = 0.18, 0.06
    one_cube = cal.grasp_z(x, y) + cal.cube_size  # the top of a single cube
    fake = FakeFollower(z_floor=one_cube - 0.002)
    arm = make_arm(monkeypatch, fake)
    skills = collect.TrackingSkills(arm, Top(), cal)
    skills.holding = True
    skills.stack = Target("the stack", xy=(x, y), yaw=0.0, stack_height=2)
    r = skills.place(Target("the stack", xy=(x, y), yaw=0.0, stack_height=2))
    assert r.ok and r.data["touched"] and r.data["cubes_below"] == 1, r.message
    assert skills.stack.stack_height == 2  # one under it plus the one just placed


def test_observe_uses_the_poses_the_reset_left(monkeypatch):
    cal = make_cal()
    skills = collect.TrackingSkills(None, Top(), cal)
    from nexarm_agent.skills import Observation
    seen = Target("the red cube", xy=(0.162, 0.071), yaw=31.0)
    far = Target("the blue cube", xy=(0.24, 0.13), yaw=5.0)
    monkeypatch.setattr(collect.CodedSkills, "observe",
                        lambda self: Observation(None, None, [], {1: seen, 2: far}))
    skills.known = [Target("placed", xy=(0.16, 0.07), yaw=12.0)]
    obs = skills.observe()
    assert obs.targets[1].xy == (0.16, 0.07) and obs.targets[1].yaw == 12.0
    assert obs.targets[2].xy == (0.24, 0.13) and obs.targets[2].yaw == 5.0
