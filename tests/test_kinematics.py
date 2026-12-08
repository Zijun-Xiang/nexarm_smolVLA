import math

import pytest

from nexarm_agent.kinematics import ArmGeometry, Unreachable, forward, inverse


@pytest.mark.parametrize(
    "x,y,z",
    [(0.15, 0.05, 0.02), (0.20, -0.10, 0.03), (0.12, 0.12, 0.10), (0.25, 0.0, 0.05), (0.10, 0.0, 0.15)],
)
def test_inverse_then_forward_returns_the_point(x, y, z):
    units = inverse(x, y, z)
    p = forward(units)
    assert math.isclose(p.x, x, abs_tol=1e-6)
    assert math.isclose(p.y, y, abs_tol=1e-6)
    assert math.isclose(p.z, z, abs_tol=1e-6)
    assert math.isclose(p.pitch, 180.0, abs_tol=1e-6)


def test_positive_pan_turns_to_the_robots_right():
    p = forward([30, 0, 0, 0, 0, 0])
    assert p.y < 0


def test_out_of_reach_raises():
    with pytest.raises(Unreachable):
        inverse(0.6, 0.0, 0.02)


def test_demonstration_grasp_is_near_the_table():
    # Episode 4 of the demonstrations, frame 325: the gripper is closing on a cube on the mat.
    p = forward([-46.0, 38.6, 25.8, 31.3, -84.6, 88.3], ArmGeometry())
    assert 0.0 < p.z < 0.03  # grasp point at about half a cube's height
    assert abs(p.pitch - 180) < 5  # pointing straight down
