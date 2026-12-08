"""The agent's motion and skill code against a simulated follower (no hardware)."""

import numpy as np

from nexarm_agent import arm as arm_mod
from nexarm_agent.arm import PARK, Arm
from nexarm_agent.calibration import Sample, SceneCalibration
from nexarm_agent.kinematics import JOINTS, forward, inverse
from nexarm_agent.skills import CodedSkills, Target


class FakeFollower:
    """Follows commands at once, except that the grasp point cannot go below the table (z_floor)
    and the gripper stops at `cube_width` when a cube is between the fingers."""

    def __init__(self, z_floor=0.0, cube_at=None, cube_width=60.0):
        self.q = dict(PARK)
        self.z_floor = z_floor
        self.cube_at = cube_at
        self.cube_width = cube_width
        self.touches = 0
        self.cube_top = 0.04  # the fingers feel the cube below this height (raise it for a stack)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_observation(self):
        return {f"{j}.pos": v for j, v in self.q.items()}

    def send_action(self, action):
        new = {j: action[f"{j}.pos"] for j in JOINTS}
        p = forward(new)
        if p.z >= self.z_floor:
            self.q.update({j: new[j] for j in JOINTS if j != "gripper"})
        else:
            self.touches += 1  # blocked: the arm joints stay where they were
        g = new["gripper"]
        here = forward(self.q)
        near_cube = self.cube_at is not None and np.hypot(here.x - self.cube_at[0], here.y - self.cube_at[1]) < 0.01 \
            and here.z < self.cube_top
        if near_cube:
            g = max(g, self.cube_width)
        self.q["gripper"] = g
        return action


def make_arm(monkeypatch, fake):
    monkeypatch.setattr(arm_mod.time, "sleep", lambda s: None)
    a = Arm.__new__(Arm)
    a.robot = fake
    a.geo = SceneCalibration().geo
    a.on_tick = None
    a.cmd = dict(fake.q)
    return a


def make_cal():
    cal = SceneCalibration()
    # A synthetic camera: pixel = 1000 * (y, x) + offset (any homography will do here).
    samples = []
    for x, y in [(0.12, 0.10), (0.20, 0.10), (0.20, -0.05), (0.12, -0.05), (0.16, 0.02), (0.25, 0.05)]:
        j = inverse(x, y, 0.013, roll=-80.0, gripper=60.0)
        u, v = 300 + 1000 * y, 100 + 1000 * x
        box = [[u - 12, v - 12], [u + 12, v - 12], [u + 12, v + 12], [u - 12, v + 12]]
        samples.append(Sample(u, v, box, [j[k] for k in JOINTS]))
    cal.fit(samples)
    return cal


def test_calibration_recovers_the_synthetic_camera():
    cal = make_cal()
    x, y = cal.pixel_to_xy(300 + 1000 * 0.03, 100 + 1000 * 0.18)
    assert abs(x - 0.18) < 1e-3 and abs(y - 0.03) < 1e-3
    assert abs(cal.grasp_z(0.18, 0.03) - 0.013) < 1e-3


def test_pick_and_place_with_contact(monkeypatch):
    cal = make_cal()
    fake = FakeFollower(z_floor=0.028, cube_at=(0.16, 0.05))  # table 15 mm higher than calibrated
    a = make_arm(monkeypatch, fake)
    skills = CodedSkills(a, top=None, cal=cal)
    r = skills.pick(Target("cube", xy=(0.16, 0.05), yaw=0.0))
    assert r.ok, r.message
    assert r.data["touched_early"]  # the guarded descent noticed the table
    assert skills.holding
    assert fake.touches < 10  # and did not keep pressing
    fake.cube_at = None
    fake.cube_width = 0
    r = skills.place(Target("other cube", xy=(0.20, -0.02), yaw=0.0, stack_height=1))
    assert r.ok, r.message
    assert not skills.holding
    assert a.cmd["gripper"] > 80


def test_pick_reports_a_miss(monkeypatch):
    cal = make_cal()
    fake = FakeFollower(z_floor=-1.0, cube_at=None)
    a = make_arm(monkeypatch, fake)
    skills = CodedSkills(a, top=None, cal=cal)
    r = skills.pick(Target("cube", xy=(0.16, 0.05), yaw=0.0))
    assert not r.ok
    assert not skills.holding


class SlowGripper(FakeFollower):
    """A gripper servo that moves at most 2.5 units per tick, so fast closing commands outrun it."""

    def send_action(self, action):
        before = self.q["gripper"]
        super().send_action(action)
        self.q["gripper"] = before + float(np.clip(self.q["gripper"] - before, -2.5, 2.5))
        return action


def test_fast_mode_does_not_mistake_a_slow_gripper_for_a_cube(monkeypatch):
    fake = SlowGripper(cube_at=None)
    fake.q["gripper"] = 90.0
    arm = make_arm(monkeypatch, fake)
    arm.cmd["gripper"] = 90.0
    arm.fast(2.0)
    holding, _ = arm.grasp()
    assert not holding


def test_fast_mode_still_feels_the_cube(monkeypatch):
    cal = make_cal()
    x, y = 0.18, 0.05
    fake = SlowGripper(cube_at=(x, y), cube_width=60.0)
    arm = make_arm(monkeypatch, fake)
    arm.fast(2.0)
    skills = CodedSkills(arm, None, cal)
    assert skills.pick(Target("cube", xy=(x, y), yaw=0.0)).ok
