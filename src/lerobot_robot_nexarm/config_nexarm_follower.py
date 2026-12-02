from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("nexarm_follower")
@dataclass
class NexArmFollowerConfig(RobotConfig):
    # Serial port of the follower controller board, e.g. "COM21".
    port: str
    baudrate: int = 1_000_000

    # Firmware motion profile (vendor defaults): acceleration 0..254, speed 0..3400 counts/s.
    motion_acc: int = 100
    motion_speed: int = 2000

    # Command rate limit applied in send_action, in degrees per second (the gripper uses the
    # same number of counts per second). It only bites on jumps: a hand-moved leader is slower.
    max_speed_deg_s: float = 240.0
    # Until the first command has been reached the arm moves at this slower speed, so that it
    # glides to the leader's (or the policy's) pose instead of jumping there.
    catch_up_speed_deg_s: float = 30.0

    # False keeps the arm holding its pose when the program ends. True lets it go limp (it drops).
    disable_torque_on_disconnect: bool = False

    cameras: dict[str, CameraConfig] = field(default_factory=dict)
