"""Rescue a LeRobot dataset whose recording was killed before it was finalized.

    python scripts/recover_dataset.py data/nexarm_stack3_routeb_broken data/nexarm_stack3_routeb_recovered

When the collect window is closed without Ctrl+C, the parquet files never get their footer, so
nothing can read them, although every row group and every video frame is on disk. This script
reads the data parquet page by page without the footer (Thrift page headers, snappy pages,
dictionary or plain values), cuts it into episodes, takes the matching frames from the videos
(episodes follow each other in the video files) and writes a fresh dataset with LeRobot, which
recomputes all the metadata and statistics.

--check only reads and reports, without writing anything.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Columns of the data parquet, in file order: (name, numpy type, values per row, max rep, max def)
COLUMNS = [
    ("action", np.float32, 6, 1, 3),
    ("observation.state", np.float32, 6, 1, 3),
    ("timestamp", np.float32, 1, 0, 1),
    ("frame_index", np.int64, 1, 0, 1),
    ("episode_index", np.int64, 1, 0, 1),
    ("index", np.int64, 1, 0, 1),
    ("task_index", np.int64, 1, 0, 1),
]


# ------------------------------------------------------------------ Thrift compact protocol
class Reader:
    def __init__(self, buf: bytes, pos: int = 0):
        self.b, self.p = buf, pos

    def byte(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def varint(self) -> int:
        shift = out = 0
        while True:
            v = self.byte()
            out |= (v & 0x7F) << shift
            if not v & 0x80:
                return out
            shift += 7

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, t: int):
        if t in (1, 2):
            return t == 1
        if t == 3:
            return self.byte()
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            self.p += 8
            return None
        if t == 8:
            n = self.varint()
            self.p += n
            return None
        if t in (9, 10):
            h = self.byte()
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self.varint()
            return [self.value(et) for _ in range(n)]
        if t == 12:
            return self.struct()
        raise ValueError(f"thrift type {t}")

    def struct(self) -> dict:
        out, fid = {}, 0
        while True:
            h = self.byte()
            if h == 0:
                return out
            delta, t = h >> 4, h & 0x0F
            fid = fid + delta if delta else self.zigzag()
            out[fid] = self.value(t)


# ------------------------------------------------------------------ parquet values
def rle_hybrid(buf: bytes, bit_width: int, count: int) -> np.ndarray:
    """RLE / bit-packed hybrid (parquet levels and dictionary indices)."""
    r, out = Reader(buf), []
    n = 0
    while n < count and r.p < len(buf):
        h = r.varint()
        if h & 1:  # bit-packed groups of 8
            groups = h >> 1
            nbytes = groups * bit_width
            bits = np.unpackbits(np.frombuffer(buf[r.p:r.p + nbytes], np.uint8), bitorder="little")
            r.p += nbytes
            vals = bits.reshape(-1, bit_width).dot(1 << np.arange(bit_width)) if bit_width else np.zeros(groups * 8, int)
            out.append(vals)
            n += len(vals)
        else:
            run = h >> 1
            width = (bit_width + 7) // 8
            v = int.from_bytes(buf[r.p:r.p + width], "little")
            r.p += width
            out.append(np.full(run, v))
            n += run
    return np.concatenate(out)[:count] if out else np.zeros(0, int)


def read_column_chunks(path: Path):
    """Yield (column number, values) for every complete column chunk in the file."""
    buf = path.read_bytes()
    assert buf[:4] == b"PAR1", "not a parquet file"
    pos, col, values, dictionary = 4, -1, [], None
    while pos < len(buf):
        r = Reader(buf, pos)
        try:
            h = r.struct()
        except IndexError:
            break
        size = h[3]
        body = buf[r.p:r.p + size]
        if len(body) < size:
            break  # cut off: the writer was killed in the middle of this page
        pos = r.p + size
        page = pa.decompress(body, decompressed_size=h[2], codec="snappy").to_pybytes()
        name, dtype, _, max_rep, max_def = COLUMNS[(col + 1) % len(COLUMNS)] if h[1] == 2 else COLUMNS[col]
        if h[1] == 2:  # dictionary page: a new column chunk starts
            if col >= 0 and values:
                yield col, np.concatenate(values)
            col = (col + 1) % len(COLUMNS)
            n = h[7][1]
            dictionary = np.frombuffer(page, dtype=dtype, count=n)
            values = []
            continue
        if h[1] != 0:
            raise ValueError(f"page type {h[1]} not handled")
        n, encoding = h[5][1], h[5][2]
        p = 0
        for max_level in (max_rep, max_def):
            if max_level:
                (length,) = struct.unpack_from("<i", page, p)
                p += 4 + length
        data = page[p:]
        if encoding in (8, 2):  # RLE_DICTIONARY / PLAIN_DICTIONARY
            idx = rle_hybrid(data[1:], data[0], n)
            values.append(dictionary[idx])
        elif encoding == 0:  # PLAIN (the dictionary got too big)
            values.append(np.frombuffer(data, dtype=dtype, count=n))
        else:
            raise ValueError(f"encoding {encoding} not handled")
    if col >= 0 and values:
        yield col, np.concatenate(values)


def read_rows(path: Path) -> dict[str, np.ndarray]:
    cols: dict[str, list] = {c[0]: [] for c in COLUMNS}
    chunks = list(read_column_chunks(path))
    full = len(chunks) // len(COLUMNS) * len(COLUMNS)  # whole row groups only
    for col, vals in chunks[:full]:
        name, _, width, _, _ = COLUMNS[col]
        cols[name].append(vals.reshape(-1, width) if width > 1 else vals)
    return {k: np.concatenate(v) for k, v in cols.items()}


# ------------------------------------------------------------------ videos
def video_frames(paths: list[Path]):
    import av

    for p in paths:
        with av.open(str(p)) as c:
            for f in c.decode(video=0):
                yield f.to_ndarray(format="rgb24")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path, nargs="?")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    info = json.loads((args.src / "meta" / "info.json").read_text(encoding="utf-8"))
    files = sorted((args.src / "data").rglob("*.parquet"))
    rows: dict[str, list] = {}
    for f in files:
        for k, v in read_rows(f).items():
            rows.setdefault(k, []).append(v)
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    eps = rows["episode_index"]
    ids, starts, counts = np.unique(eps, return_index=True, return_counts=True)
    print(f"{len(eps)} frames, {len(ids)} episodes: {dict(zip(ids.tolist(), counts.tolist()))}")
    assert np.all(np.diff(rows["index"]) == 1), "frames out of order"
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    vids = {k: sorted((args.src / "videos" / k).rglob("*.mp4")) for k in cams}
    if args.check or args.dst is None:
        import av
        for k, ps in vids.items():
            n = sum(av.open(str(p)).streams.video[0].frames for p in ps)
            print(f"{k}: {n} video frames ({'matches' if n == len(eps) else 'DOES NOT match'} the data)")
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tasks = {0: "Stack the cubes on top of each other."}
    tp = args.src / "meta" / "tasks.parquet"
    if tp.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(tp).to_pandas()
        tasks = {int(i): str(name) for name, i in zip(t.index, t["task_index"])}
    skip = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    features = {k: v for k, v in info["features"].items() if k not in skip}
    ds = LeRobotDataset.create(args.dst.name, info["fps"], features, root=args.dst, robot_type=info.get("robot_type"),
                               use_videos=True, streaming_encoding=True, encoder_threads=2)
    streams = {k: video_frames(ps) for k, ps in vids.items()}
    for e, s, n in zip(ids, starts, counts):
        for i in range(s, s + n):
            frame = {"observation.state": rows["observation.state"][i], "action": rows["action"][i],
                     "task": tasks[int(rows["task_index"][i])]}
            for k, it in streams.items():
                frame[k] = next(it)
            ds.add_frame(frame)
        ds.save_episode()
        print(f"episode {e}: {n} frames", flush=True)
    ds.finalize()
    print(f"Wrote {len(ids)} episodes to {args.dst}")


if __name__ == "__main__":
    main()
