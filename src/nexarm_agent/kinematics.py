"""Forward and inverse kinematics of the NexArm follower, in the units of the driver.

Geometry comes from Hiwonder's own URDF (github.com/Hiwonder/NexArm,
src/simulations/nexarm_description/urdf/nexarm.urdf). The URDF zero pose is the CAD pose, which
is not the servo middle: the firmware (Robot_Arm.c, quoted in nexarm_qt/ui/arm_3d_widget.py)
puts the elbow's zero at raw 1198 and the wrist's at raw 1238. Converted to the driver's units
(degrees around raw 2048, signs from units.py) that gives the offsets below.

The base pan and wrist roll servos turn 240 degrees over 4096 counts (firmware ratio 0.0586
deg/count), while units.py counts every joint as 360/4096 deg. So one driver "degree" of pan is
really 2/3 of a degree. `PAN_SCALE` holds that factor; the scene calibration can refine it.

Frames: the base frame has x pointing forward from the robot, y to the robot's left, z up, the
origin on the table under the pan axis. All lengths are in metres. Angles in this module are in
degrees unless a name ends in `_rad`.

Arm plane: after the pan, shoulder_lift, elbow_flex and wrist_flex all turn about the same
horizontal axis. An angle "from vertical" theta describes a link pointing up (0), forward (90)
or down (180). A positive joint angle tilts the links after it forward / down.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

# Offsets from the URDF, joint to joint, in the arm plane: (forward, up).
SHOULDER = (0.00042, 0.071 + 0.0394)  # pan axis base -> shoulder axis
UPPER_ARM = (0.0348, 0.2254)  # shoulder -> elbow, at the CAD pose
FOREARM = (0.0273, -0.1424)  # elbow -> wrist, at the CAD pose (folded down)
# wrist axis -> wrist roll joint (0.0498) -> gripper body (0.0350) -> fingertips (~0.046).
# The grasp point sits about 1.5 cm behind the tips, so that the fingers close around the
# middle of a cube.
TOOL_LENGTH = 0.0498 + 0.0350 + 0.046 - 0.015


@dataclass
class ArmGeometry:
    """Kinematic parameters. Defaults are the vendor's; scene calibration may refine them."""

    shoulder: tuple[float, float] = SHOULDER
    upper_arm: tuple[float, float] = UPPER_ARM
    forearm: tuple[float, float] = FOREARM
    tool_length: float = TOOL_LENGTH
    # driver units -> URDF joint angle (degrees): q = units + offset (pan: q = units * scale)
    pan_scale: float = 2.0 / 3.0
    lift_offset: float = 0.0
    elbow_offset: float = -(2048 - 1198) * 360 / 4096  # -74.7
    wrist_offset: float = (2048 - 1238) * 360 / 4096  # +71.2
    roll_scale: float = 2.0 / 3.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ArmGeometry:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("shoulder", "upper_arm", "forearm"):
            if k in known:
                known[k] = tuple(known[k])
        return cls(**known)


def _theta(v: tuple[float, float]) -> float:
    """Angle from vertical (degrees) of a (forward, up) vector."""
    return math.degrees(math.atan2(v[0], v[1]))


def _len(v: tuple[float, float]) -> float:
    return math.hypot(v[0], v[1])


@dataclass
class Pose:
    """Grasp point position (m, base frame) and tool pitch (degrees from vertical; 180 = down)."""

    x: float
    y: float
    z: float
    pitch: float = 180.0
    extra: dict = field(default_factory=dict)


def forward(units: dict[str, float] | list[float], geo: ArmGeometry | None = None) -> Pose:
    """Grasp point of the gripper for the given joint values (driver units)."""
    geo = geo or ArmGeometry()
    u = _as_list(units)
    pan = math.radians(u[0] * geo.pan_scale)
    q2 = u[1] + geo.lift_offset
    q3 = u[2] + geo.elbow_offset
    q4 = u[3] + geo.wrist_offset
    r, z = geo.shoulder
    t1 = q2 + _theta(geo.upper_arm)
    t2 = q2 + q3 + _theta(geo.forearm)
    t3 = q2 + q3 + q4 + 90.0  # the tool points along +x of the wrist at the CAD pose
    for length, theta in ((_len(geo.upper_arm), t1), (_len(geo.forearm), t2), (geo.tool_length, t3)):
        r += length * math.sin(math.radians(theta))
        z += length * math.cos(math.radians(theta))
    # Positive pan turns the arm to its right, i.e. towards -y.
    return Pose(x=r * math.cos(pan), y=-r * math.sin(pan), z=z, pitch=t3)


class Unreachable(ValueError):
    pass


def inverse(
    x: float,
    y: float,
    z: float,
    pitch: float = 180.0,
    roll: float = 0.0,
    gripper: float = 0.0,
    geo: ArmGeometry | None = None,
) -> dict[str, float]:
    """Joint values (driver units) that put the grasp point at (x, y, z) with the given pitch.

    ``roll`` is the wrist roll in driver units and ``gripper`` 0..100; both are passed through.
    Raises Unreachable when the point is out of reach or outside the joint limits.
    """
    geo = geo or ArmGeometry()
    pan_true = math.degrees(math.atan2(-y, x))
    r = math.hypot(x, y)
    # Wrist axis = grasp point moved back along the tool.
    wr = r - geo.tool_length * math.sin(math.radians(pitch))
    wz = z - geo.tool_length * math.cos(math.radians(pitch))
    dr, dz = wr - geo.shoulder[0], wz - geo.shoulder[1]
    rho = math.hypot(dr, dz)
    l1, l2 = _len(geo.upper_arm), _len(geo.forearm)
    c = (rho**2 - l1**2 - l2**2) / (2 * l1 * l2)
    if not -1.0 <= c <= 1.0:
        raise Unreachable(f"({x:.3f}, {y:.3f}, {z:.3f}) is {'too far' if c > 1 else 'too close'} for the arm")
    delta = math.degrees(math.acos(c))  # angle between the link directions; elbow-up branch
    phi = math.degrees(math.atan2(dr, dz))
    t1 = phi - math.degrees(math.atan2(l2 * math.sin(math.radians(delta)), l1 + l2 * math.cos(math.radians(delta))))
    q2 = t1 - _theta(geo.upper_arm)
    q3 = (t1 + delta) - _theta(geo.forearm) - q2
    q4 = pitch - 90.0 - q2 - q3
    units = {
        "shoulder_pan": pan_true / geo.pan_scale,
        "shoulder_lift": q2 - geo.lift_offset,
        "elbow_flex": q3 - geo.elbow_offset,
        "wrist_flex": _wrap(q4 - geo.wrist_offset),
        "wrist_roll": roll,
        "gripper": gripper,
    }
    check_limits(units)
    return units


# Joint ranges the planner may use, in driver units. Narrower than the hardware where the arm
# would hit itself or the table; elbow and roll limits come from units.py.
JOINT_LIMITS = {
    "shoulder_pan": (-170.0, 170.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-68.0, 120.0),
    "wrist_flex": (-110.0, 110.0),
    "wrist_roll": (-119.0, 119.0),
    "gripper": (0.0, 100.0),
}
JOINTS = list(JOINT_LIMITS)


def check_limits(units: dict[str, float]) -> None:
    for name, (lo, hi) in JOINT_LIMITS.items():
        v = units[name]
        if not lo <= v <= hi:
            raise Unreachable(f"{name} would be {v:.1f}, outside {lo:.0f}..{hi:.0f}")


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _as_list(units) -> list[float]:
    if isinstance(units, dict):
        return [float(units[k] if k in units else units[f"{k}.pos"]) for k in JOINTS]
    return [float(v) for v in units]


def roll_for_yaw(yaw_deg: float, pan_units: float, geo: ArmGeometry, roll_zero: float, roll_sign: float) -> float:
    """Wrist roll (driver units) that lines the fingers up with a cube of the given yaw.

    ``yaw_deg`` is the cube's edge direction in the base frame. A cube looks the same every 90
    degrees, so the solution closest to ``roll_zero`` (and inside the limits) is taken.
    ``roll_zero`` / ``roll_sign`` come from the scene calibration.
    """
    pan_true = pan_units * geo.pan_scale
    # Relative to the arm's own heading, the cube's edges are at yaw + pan (pan turns to -y).
    rel = yaw_deg + pan_true
    best = None
    for k in range(-4, 5):
        cand = roll_zero + roll_sign * (rel + 90.0 * k) / geo.roll_scale
        if JOINT_LIMITS["wrist_roll"][0] <= cand <= JOINT_LIMITS["wrist_roll"][1]:
            if best is None or abs(cand - roll_zero) < abs(best - roll_zero):
                best = cand
    return roll_zero if best is None else best
