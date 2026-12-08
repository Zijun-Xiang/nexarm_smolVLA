"""The reset between recorded episodes: unstack the two cubes and put them at new spots."""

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
    skills.last_place = Target("the blue cube", xy=stack, yaw=10.0, stack_height=1)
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
