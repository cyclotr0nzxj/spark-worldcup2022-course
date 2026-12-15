"""Emit compact source-frame evidence, using only positions visible in GAR.

All calculations here are local to a clip. The time-union step in possession.py
collapses duplicate source frames before identifying intervals or counting events.
"""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from v2_engine.core import contiguous_frames, direct_speed
from v2_lakehouse.compact import SLOTS, VISIBLE, unpack

# Signed shirt numbers (positive home, negative away) identify a player within a match.
FRAME = np.dtype(
    [
        ("frame", "<i4"),
        ("ms", "<f8"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("source", "i1"),
        ("touch", "i1"),
        ("player", "<i2"),
        ("opponent", "<i2"),
        ("distance", "<f4"),
        ("closing", "<f4"),
        ("exposed", "i1"),
        ("flags", "u1"),
    ]
)
KINDS = (
    "Through",
    "Around",
    "Over",
    "run_in_behind",
    "box_crash",
    "wide_overlap",
    "half_space",
    "underlap",
    "dropping_off",
)
HEADER = pa.schema(
    [
        ("split", pa.string()),
        ("sample_id", pa.string()),
        ("game_id", pa.string()),
        ("period", pa.int32()),
        ("action", pa.string()),
        ("home", pa.string()),
        ("away", pa.string()),
        ("side", pa.int32()),
        ("direction", pa.int32()),
        ("match_ms", pa.int64()),
        ("position_ms", pa.int64()),
        ("available_ms", pa.int64()),
        ("anchor", pa.int32()),
        ("jerseys", pa.string()),
        ("local_speed", pa.float64()),
        ("trace", pa.binary()),
    ]
)
PARAMS = ((1.75, 3.0, 2.5), (2.0, 3.5, 2.0), (2.25, 4.0, 1.5))
LAG = 12


def shirt_number(key):
    number = int(key)
    if not 0 < number < 128:
        raise ValueError("Nonstandard shirt number")
    return number


def evaluate(row):
    a = unpack(row)
    home = [shirt_number(s) for s in row["home_jerseys"]]
    away = [-shirt_number(s) for s in row["away_jerseys"]]
    jerseys = np.asarray(home + away, dtype="i2")
    frames = np.zeros(SLOTS, dtype=FRAME)
    times = a["video_ms"]
    valid = (a["period_slots"] == row["period"]) & (a["frame_num"] >= 0) & np.isfinite(times)
    frames["ms"] = times
    frames["frame"] = np.where(valid, a["frame_num"], -1)
    ball = a["ball_xyz"]
    frames["x"], frames["y"] = ball[:, 0], ball[:, 1]
    frames["source"] = a["ball_source"]
    frames["touch"] = np.choose(a["touch_side"], (0, 1, -1))
    frames["distance"] = np.nan
    frames["closing"] = np.nan
    side = {"home": 1, "away": -1}[row["team_side"]]
    old_speed = None
    anchor = row["anchor"]
    if anchor is None or np.isnan(anchor):
        anchor = -1
    else:
        anchor = int(anchor)
    contiguous = contiguous_frames(a)
    if row["action"] in ("PASS", "CROSS") and anchor >= 0:
        after = np.flatnonzero((times - times[anchor] >= 395) & (times - times[anchor] <= 430))
        if len(after) and contiguous[anchor : after[0]].all():
            v = direct_speed(ball, times, a["ball_source"], anchor, after[0])
            if v is not None and np.isfinite(v):
                # NumPy 1.x promotes a float32 delta times a Python int to
                # float64. Make those semantics explicit under NumPy 2 as well.
                delta = float(ball[after[0], 0] - ball[anchor, 0])
                duration = float(times[after[0]] - times[anchor])
                old_speed = (delta * 1000.0 / duration) * int(row["attack_dir"])
    if home and away:
        position = a["positions"]
        seen = (a["visibility"] == VISIBLE) & np.isfinite(position).all(axis=2)
        d2 = np.square(position - ball[:, None, :2]).sum(axis=2)
        d2[~seen] = np.inf
        carrier = np.argmin(d2, axis=1)
        idx = np.arange(SLOTS)
        signs = np.sign(jerseys)
        opposition = signs[None, :] != signs[carrier, None]
        closest = d2[idx, carrier]
        rival = np.where(opposition, d2, np.inf).min(axis=1)
        # Ignore contested loose balls. Explicitly incompatible touches cannot act as evidence.
        known = (
            valid
            & (frames["source"] > 0)
            & (closest <= 1.6**2)
            & (np.sqrt(rival) >= np.sqrt(closest) + 0.25)
            & (ball[:, 2] <= 1.5)
            & ((frames["touch"] == 0) | (frames["touch"] == signs[carrier]))
        )
        frames["player"] = np.where(known, jerseys[carrier], 0)
        eligible = opposition & seen
        frames["exposed"] = known & (eligible.sum(axis=1) >= 3)
        # Instantaneous pressure can be a marker already close, or a defender actively
        # moving within challenge range. The carrier's own velocity cannot cause a rush.
        relative = position[idx, carrier, None, :] - position
        radius = np.sqrt(np.square(relative).sum(axis=2))
        radius[~eligible] = np.inf
        same = (a["sources"][1:] == a["sources"][:-1]) & contiguous[:, None] & seen[1:] & seen[:-1]
        eligible_history = np.lib.stride_tricks.sliding_window_view(same, LAG, axis=0).all(axis=2)
        dt = (times[LAG:] - times[:-LAG]) / 1000.0
        with np.errstate(divide="ignore", invalid="ignore"):
            velocity = (position[LAG:] - position[:-LAG]) / dt[:, None, None]
            projected = (velocity * relative[LAG:]).sum(axis=2) / np.maximum(0.01, radius[LAG:])
            legal = eligible_history & (np.square(velocity).sum(axis=2) <= 12**2)
        approach = np.full_like(radius, -np.inf)
        approach[LAG:] = np.where(legal, projected, -np.inf)
        for i, (near, limit, speed) in enumerate(PARAMS):
            pressure = (radius <= near) | ((radius <= limit) & (approach >= speed))
            frames["flags"] |= (pressure.any(axis=1) & (frames["exposed"] == 1)).astype("u1") << i
            if i == 1:
                order = np.argmin(np.where(pressure, radius, radius + 10), axis=1)
                frames["opponent"] = np.where(frames["exposed"], jerseys[order], 0)
                frames["distance"] = np.where(frames["exposed"], radius[idx, order], np.nan)
                comp = approach[idx, order]
                frames["closing"] = np.where(np.isfinite(comp) & (frames["exposed"] > 0), comp, np.nan)
    return {
        "split": row["split"],
        "sample_id": row["sample_id"],
        "game_id": row["game_id"],
        "period": int(row["period"]),
        "action": row["action"],
        "home": row["home_team_id"],
        "away": row["away_team_id"],
        "side": side,
        "direction": int(row["home_attack_dir"]),
        "match_ms": int(row["match_ms"]),
        "position_ms": int(row["position_ms"]),
        "available_ms": int(row["last_available_ms"]),
        "anchor": anchor,
        "jerseys": ",".join(map(str, jerseys)),
        "local_speed": old_speed,
        "trace": frames.tobytes(),
    }


def arrow_batches(iterator):
    for batch in iterator:
        yield pa.RecordBatch.from_pylist([evaluate(row) for row in batch.to_pylist()], schema=HEADER)


def pandas_batches(iterator):
    import pandas as pd

    for batch in iterator:
        yield pd.DataFrame([evaluate(row) for row in batch.to_dict("records")])


def reference(once=False):
    """Bounded memory offline control, separate from the Spark batch path."""
    from v2_engine.action_lab import clips_path, root

    path = root() / "scratch" / ("sample" if once else "reference")
    path.mkdir(exist_ok=True)
    start = time.monotonic()
    for i, file in enumerate(sorted(clips_path().glob("part*parquet"))):
        output = path / file.name
        if output.exists():
            continue
        with pq.ParquetWriter(output.with_suffix(".part"), HEADER, compression="zstd") as writer:
            for batch in pq.ParquetFile(file).iter_batches(48, use_threads=False):
                rows = [
                    evaluate(row)
                    for row in batch.to_pylist()
                    if row["period"] in (1, 2) and (not once or row["game_id"] == "10517")
                ]
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=HEADER))
        output.with_suffix(".part").replace(output)
        print(
            i,
            file.name[:10],
            pq.ParquetFile(output).metadata.num_rows,
            round(time.monotonic() - start, 1),
            flush=True,
        )
