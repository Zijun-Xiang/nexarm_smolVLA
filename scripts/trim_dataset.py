"""Copy a recorded dataset without the idle start of every episode.

An episode starts when the recording starts, but the operator needs a moment before moving. Those
frames teach the policy to wait, so they are cut: each episode is kept from shortly before the
commanded pose first leaves its initial value.

    python scripts/trim_dataset.py <name> <new name> [--lead 0.3] [--dry-run]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset

MOVE_DEG = 1.5  # the leader has left its start pose once a joint is this far from the first frame
GRIPPER_SCALE = 3.0  # gripper units per "degree" for that test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("new_name")
    parser.add_argument("--lead", type=float, default=0.3, help="seconds kept before the first movement")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data = Path(__file__).resolve().parents[1] / "data"
    src = LeRobotDataset(f"local/{args.name}", root=data / args.name)
    hf = src.hf_dataset.with_format("numpy")
    action, episode = np.array(hf["action"]), np.array(hf["episode_index"])
    tasks = hf["task_index"]

    starts = {}
    for e in np.unique(episode):
        idx = np.nonzero(episode == e)[0]
        dev = np.abs(action[idx] - action[idx[0]])
        dev[:, -1] /= GRIPPER_SCALE
        moved = np.nonzero(dev.max(1) > MOVE_DEG)[0]
        first = int(moved[0]) if len(moved) else 0
        starts[int(e)] = (int(idx[0]), max(0, first - round(args.lead * src.fps)), len(idx))
    cut = sum(s for _, s, _ in starts.values())
    total = sum(n for _, _, n in starts.values())
    print(f"cutting {cut} of {total} frames ({cut / src.fps:.0f} s), {cut / len(starts) / src.fps:.1f} s per episode on average")
    if args.dry_run:
        return

    out_root = data / args.new_name
    if out_root.exists():
        shutil.rmtree(out_root)
    features = {k: v for k, v in src.meta.features.items() if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    dst = LeRobotDataset.create(
        f"local/{args.new_name}", fps=src.fps, features=features, root=out_root, robot_type=src.meta.robot_type,
        use_videos=True, image_writer_threads=4,
    )
    cameras = src.meta.camera_keys
    for e, (first_index, skip, n) in starts.items():
        for i in range(first_index + skip, first_index + n):
            item = src[i]
            frame = {"task": item["task"]}
            for key in features:
                value = item[key].numpy()
                if key in cameras:
                    value = (value.transpose(1, 2, 0) * 255).round().astype(np.uint8)
                frame[key] = value
            dst.add_frame(frame)
        dst.save_episode()
        print(f"episode {e}: kept {n - skip} of {n} frames", flush=True)
    dst.finalize()
    print(f"written {out_root}: {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames")


if __name__ == "__main__":  # video encoding starts worker processes, which re-import this file on Windows
    main()
