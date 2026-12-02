from dataclasses import dataclass

from lerobot.teleoperators import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("nexarm_leader")
@dataclass
class NexArmLeaderConfig(TeleoperatorConfig):
    # Serial port of the leader controller board, e.g. "COM20".
    port: str
    baudrate: int = 1_000_000
