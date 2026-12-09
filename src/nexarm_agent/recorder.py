"""Record route B's own runs as LeRobot episodes, in the same format as the teleoperated demos.

Every control tick of `Arm` (30 Hz) becomes one frame: the joint readings as
``observation.state``, the joint targets sent to the arm as ``action``, and the newest picture
of each camera. Ticks only happen while the arm moves or holds, so the seconds in which Claude
is thinking are simply not in the episode (the arm stands still then anyway).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .arm import JOINTS

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "data" / "nexarm_stack_cubes"  # the teleoperated demos: same features and fps
DEFAULT_TASK = "Stack the cubes on top of each other."


def _features_from(template: Path) -> tuple[dict, int, str]:
    info = json.loads((template / "meta" / "info.json").read_text(encoding="utf-8"))
    skip = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    features = {k: v for k, v in info["features"].items() if k not in skip}
    return features, int(info["fps"]), info.get("robot_type", "nexarm_follower")


class EpisodeRecorder:
    """Pass `recorder.on_tick` to `Arm`; call `start`, then `save` or `discard` for each episode."""

    def __init__(self, name: str, cameras: dict, task: str = DEFAULT_TASK, template: Path = TEMPLATE):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.name = name
        self.root = ROOT / "data" / name
        self.cameras = cameras  # {"top": Camera, "wrist": Camera}
        self.task = task
        self.recording = False
        self.frames = 0
        if (self.root / "meta" / "info.json").exists():
            self._resume()
        else:
            features, fps, robot_type = _features_from(template)
            self.ds = LeRobotDataset.create(f"local/{name}", fps, features, root=self.root, robot_type=robot_type,
                                            use_videos=True, streaming_encoding=True, encoder_threads=2)
        missing = {k.split(".")[-1] for k in self.ds.meta.video_keys} - set(cameras)
        if missing:
            raise ValueError(f"The dataset needs cameras {sorted(missing)}")

    def _resume(self) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.ds = LeRobotDataset.resume(f"local/{self.name}", root=self.root, streaming_encoding=True,
                                        encoder_threads=2)

    @property
    def episodes(self) -> int:
        return self.ds.meta.total_episodes

    def start(self) -> None:
        self.frames = 0
        self.recording = True

    def on_tick(self, obs: dict, action: dict) -> None:
        if not self.recording:
            return
        frame = {
            "observation.state": np.array([obs[f"{j}.pos"] for j in JOINTS], np.float32),
            "action": np.array([action[f"{j}.pos"] for j in JOINTS], np.float32),
            "task": self.task,
        }
        for name, cam in self.cameras.items():
            frame[f"observation.images.{name}"] = cv2.cvtColor(cam.current(), cv2.COLOR_BGR2RGB)
        self.ds.add_frame(frame)
        self.frames += 1

    def save(self) -> None:
        self.recording = False
        if self.frames:
            self.ds.save_episode()
            # Close the files after every episode and reopen for the next one. Parquet files only
            # become readable when closed, so a window closed mid-run (no Ctrl+C) used to lose the
            # whole dataset; now it loses at most the episode being recorded.
            self.ds.finalize()
            self._resume()

    def discard(self) -> None:
        self.recording = False
        if self.ds.has_pending_frames():
            self.ds.clear_episode_buffer()

    def close(self) -> None:
        self.discard()
        self.ds.finalize()
