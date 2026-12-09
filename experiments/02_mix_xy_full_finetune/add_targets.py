"""Make a copy of a dataset whose state also says where the cube to pick is and where it goes.

The positions come from the arm's own motion, not from the pictures: where the gripper closes is
where the cube was, where it opens again is where the cube was put (forward kinematics of the
recorded joint angles). That works for the teleoperated demos too, whose camera stood elsewhere.

``observation.state`` grows from 6 to 11 numbers: the joints, then pick x, pick y, place x,
place y, place z (metres, arm base frame) of the pick-and-place the frame belongs to. After the
last release the last target stays. When the policy runs, the cube detector supplies the same
five numbers (scripts/run_policy.py --targets).

    python experiments/02_mix_xy_full_finetune/add_targets.py nexarm_stack_mix nexarm_stack_mix_xy [--repo-id user/name]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nexarm_agent.calibration import SceneCalibration  # noqa: E402
from nexarm_agent.kinematics import JOINTS, forward  # noqa: E402

TARGET_NAMES = ["pick.x", "pick.y", "place.x", "place.y", "place.z"]
MIN_HOLD = 15  # frames a cube must stay in the gripper to count as a pick
MIN_CARRY = 0.02  # metres between pick and place; shorter is a regrasp on the spot


def pick_places(state: np.ndarray, action: np.ndarray, geo) -> list[tuple[int, int, tuple[float, ...]]]:
    """(close frame, open frame, (pick x, pick y, place x, place y, place z)) for each carry."""
    grip = action[:, 5]
    closed = grip < (grip.min() + grip.max()) / 2
    edges = np.nonzero(np.diff(closed.astype(int)))[0] + 1
    out = []
    for a, b in zip(edges, edges[1:]):
        if not closed[a] or b - a < MIN_HOLD:
            continue
        p, q = forward(dict(zip(JOINTS, state[a])), geo), forward(dict(zip(JOINTS, state[b])), geo)
        if np.hypot(q.x - p.x, q.y - p.y) < MIN_CARRY:
            continue
        out.append((int(a), int(b), (p.x, p.y, q.x, q.y, q.z)))
    return out


def targets(state: np.ndarray, action: np.ndarray, geo) -> np.ndarray:
    """One row of five numbers per frame."""
    carries = pick_places(state, action, geo)
    out = np.zeros((len(state), 5), np.float32)
    start = 0
    for _, release, t in carries:
        out[start : release + 1] = t
        start = release + 1
    if carries:
        out[start:] = carries[-1][2]
    return out


def stats(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)]),
            "q01": q[0], "q10": q[1], "q50": q[2], "q90": q[3], "q99": q[4]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    src, dst = ROOT / "data" / args.src, ROOT / "data" / args.dst
    if dst.exists():
        raise SystemExit(f"{dst} already exists")
    geo = SceneCalibration.load().geo
    shutil.copytree(src, dst)

    none = []
    all_states = []
    per_episode: dict[int, np.ndarray] = {}
    for f in sorted((dst / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        ep = t["episode_index"].to_numpy()
        state = np.stack(t["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
        action = np.stack(t["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
        new = np.zeros((len(state), 11), np.float32)
        new[:, :6] = state
        for e in np.unique(ep):
            m = ep == e
            tg = targets(state[m], action[m], geo)
            if not tg.any():
                none.append(int(e))
            new[m, 6:] = tg
            per_episode[int(e)] = new[m]
        all_states.append(new)
        col = pa.array(list(new), type=pa.list_(pa.float32()))
        t = t.set_column(t.schema.get_field_index("observation.state"), "observation.state", col)
        pq.write_table(t, f)

    info_path = dst / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    feat = info["features"]["observation.state"]
    feat["shape"] = [11]
    feat["names"] = feat["names"] + TARGET_NAMES
    info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")

    stats_path = dst / "meta" / "stats.json"
    all_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    all_stats["observation.state"] = {k: v.tolist() for k, v in stats(np.concatenate(all_states)).items()}
    stats_path.write_text(json.dumps(all_stats, indent=4), encoding="utf-8")

    for f in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        eps = t["episode_index"].to_pylist()
        cols = {k: [] for k in stats(np.zeros((2, 11)))}
        for e in eps:
            for k, v in stats(per_episode[e]).items():
                cols[k].append(v.tolist())
        for k, rows in cols.items():
            name = f"stats/observation.state/{k}"
            typ = pa.list_(pa.int64()) if k == "count" else pa.list_(pa.float64())
            t = t.set_column(t.schema.get_field_index(name), name, pa.array(rows, type=typ))
        pq.write_table(t, f)

    print(f"Wrote {dst}: {len(per_episode)} episodes, state has 11 numbers.")
    if none:
        print(f"No pick-and-place found in episodes {none}: their targets are zero.")


if __name__ == "__main__":
    main()
