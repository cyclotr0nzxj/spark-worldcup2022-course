"""Recover on-ball spans discarded by the original clip-level possession-event flag."""

from __future__ import annotations

import io
import json
import os
import tarfile
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from v2_engine.action_lab import checksum, dump, root

RAW = [
    "frameNum",
    "period",
    "tracking_valid",
    "game_event_type",
    "game_event_id",
    "team_id",
    "player_id",
    "possession_event_type",
    "possession_event_id",
]
SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("period", pa.int16()),
        ("first", pa.int32()),
        ("last", pa.int32()),
        ("kind", pa.string()),
        ("event", pa.int64()),
        ("team", pa.string()),
        ("player", pa.string()),
        ("code", pa.string()),
        ("action_id", pa.int64()),
        ("sample_id", pa.string()),
    ]
)


def spans(data, game, sample):
    previous = None
    start = last = -2
    for frame, period, valid, kind, event, team, player, code, action in zip(*(data[k] for k in RAW)):
        if not valid or period not in (1, 2) or frame is None or not (kind or code):
            continue
        value = (period, kind or "", event, team or "", player or "", code or "", action)
        if previous != value or frame != last + 1:
            if previous is not None:
                yield (game, previous[0], start, last, *previous[1:], sample)
            start = frame
            previous = value
        last = frame
    if previous is not None:
        yield (game, previous[0], start, last, *previous[1:], sample)


def read_shard(folder, shard, split):
    t = pq.read_table(
        folder / "metadata.parquet",
        filters=[("shard_name", "=", shard.name)],
        columns=["sample_id", "sample_index", "sample_payload"],
    )
    keys = {
        r["sample_index"]: (str(json.loads(r["sample_payload"])["metadata"]["game_id"]), r["sample_id"])
        for r in t.to_pylist()
    }
    assert len(keys) == len(t)
    rows = []
    with tarfile.open(shard, "r:") as archive:
        for member in archive:
            prefix, _, ext = member.name.partition(".")
            if ext != "0.parquet" or not prefix.isdigit():
                continue
            game, sample = keys.pop(int(prefix))
            with archive.extractfile(member) as stream, pq.ParquetFile(io.BytesIO(stream.read())) as pf:
                fields = pf.read(columns=RAW, use_threads=False).to_pydict()
            assert len(fields["tracking_valid"]) == 144 and sample.startswith(split + "_")
            rows.extend(spans(fields, game, sample))
    if keys:
        raise ValueError(f"missing {len(keys)} clips from {shard}")
    return pa.Table.from_arrays(list(zip(*rows)), schema=SCHEMA), len(t)


def extract():
    dest = root() / "parquet" / "onball"
    dest.mkdir(exist_ok=True)
    summary = {}
    for split in ("valid", "train", "test"):
        folder = Path(os.getenv("TRACKING_" + split.upper(), os.environ["TRACKING_FULL"])) / split
        meta = pq.read_table(folder / "metadata.parquet", columns=["shard_name"])
        for name in sorted(set(meta["shard_name"].to_pylist())):
            begin = time.monotonic()
            shard = folder / "shards" / name
            tag = split + "_" + shard.stem
            file = dest / (tag + ".parquet")
            cache = dest / ("_" + tag + ".json")
            digest = checksum(shard)
            if cache.exists() and file.is_file():
                item = json.loads(cache.read_text())
                if item["sha256"] == digest and item["output"] == checksum(file):
                    summary[tag] = item
                    continue
            tab, count = read_shard(folder, shard, split)
            pq.write_table(tab, file, compression="zstd")
            summary[tag] = {
                "n": count,
                "spans": len(tab),
                "sha256": digest,
                "output": checksum(file),
                "kinds": dict(Counter(tab["kind"].to_pylist())),
                "seconds": time.monotonic() - begin,
            }
            cache.write_text(json.dumps(summary[tag]))
            print(tag, summary[tag], flush=True)
    assert sum(x["n"] for x in summary.values()) == 87939
    dump("raw_events", summary)


if __name__ == "__main__":
    extract()
