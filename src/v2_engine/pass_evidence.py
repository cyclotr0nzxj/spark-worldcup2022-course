"""Independent coverage checks for the reconstructed targets and motion probes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from v2_engine.action_lab import clips_path
from v2_lakehouse.compact import VISIBLE


def subwindows():
    """Get contiguous clock coverage without reopening player coordinates."""
    by_half = defaultdict(dict)
    columns = ["sample_id", "game_id", "period", "frame_num", "period_slots", "video_ms"]
    for file in sorted(clips_path().glob("*.parquet")):
        data = pq.read_table(file, columns=columns, use_threads=False)
        for r in data.to_pylist():
            if r["period"] not in (1, 2):
                continue
            f = np.frombuffer(r["frame_num"], "<i8")
            ms = np.frombuffer(r["video_ms"], "<f8")
            ok = (np.frombuffer(r["period_slots"], "u1") == r["period"]) & (f >= 0)
            if not ok.any():
                continue
            f, ms = f[ok], ms[ok]
            gap = np.flatnonzero((np.diff(f) != 1) | (np.diff(ms) < 15) | (np.diff(ms) > 60)) + 1
            start = np.r_[0, gap]
            finish = np.r_[gap, len(f)] - 1
            by_half[r["game_id"], r["period"]][r["sample_id"]] = [
                (int(f[a]), int(f[b])) for a, b in zip(start, finish, strict=True)
            ]
    return by_half


def sustained_runs(rows, known):
    """Short trailing speed and a sustained movement test on the same ten options."""
    if not rows:
        return []
    n = len(rows)

    def stack(key, dtype, *shape):
        return np.frombuffer(b"".join(r[key] for r in rows), dtype).reshape(n, 144, *shape)

    t = stack("video_ms", "<f8")
    frames = stack("frame_num", "<i8")
    phase = stack("period_slots", "u1")
    team = np.asarray([r["team_side"] == "away" for r in rows])
    shirts = np.asarray([list(map(int, r[r["team_side"] + "_jerseys"])) for r in rows])
    passer = np.asarray([known[r["sample_id"]] for r in rows])
    sample = np.arange(n)
    options = np.where(shirts != passer[:, None])[1].reshape(n, 10) + team[:, None] * 11

    def attacking(data):
        return data[sample[:, None], :, options].swapaxes(1, 2)

    points = attacking(stack("positions", "<f4", 22, 2))
    roles = attacking(stack("roles", "u1", 22))
    vis = attacking(stack("visibility", "u1", 22))
    sources = attacking(stack("sources", "u1", 22))
    ball = stack("ball_xyz", "<f4", 3)[:, :, :2]
    ball_source = stack("ball_source", "u1")
    dt = np.diff(t, axis=1)
    valid = (np.diff(frames, axis=1) == 1) & (dt >= 15) & (dt <= 60)
    valid &= phase[:, 1:] == np.array([r["period"] for r in rows])[:, None]
    valid &= (ball_source[:, 1:] == ball_source[:, :-1]) & (ball_source[:, 1:] > 0)
    valid_slots = np.concatenate([np.ones((n, 1), bool), valid], axis=1)
    ok = (vis == VISIBLE) & (roles == 1) & (sources > 0) & valid_slots[:, :, None]
    ok[:, 1:] &= sources[:, 1:] == sources[:, :-1]
    ok &= np.sum((points - ball[:, :, None]) ** 2, axis=-1) > 1.5**2
    # Require direct observations throughout each 0.2s speed estimate. A
    # sustained segment needs at least 500 ms of consecutive such estimates.
    c = np.cumsum(~ok, axis=1, dtype=np.int16)
    c = np.concatenate([np.zeros((n, 1, 10), np.int16), c], axis=1)
    direct = c[:, 7:] == c[:, :-7]
    duration = (t[:, 6:] - t[:, :-6]) / 1000
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.linalg.norm(points[:, 6:] - points[:, :-6], axis=-1) / duration[:, :, None]
    direct &= (duration[:, :, None] > 0.18) & (duration[:, :, None] < 0.23) & (speed <= 12)
    lead = np.asarray([int(r["anchor"]) - 6 for r in rows])
    records = [{"sample_id": r["sample_id"]} for r in rows]
    end_times = t[:, 6:]
    history = np.arange(6, 144)[None, :] <= lead[:, None]
    for threshold in (2, 3.5, 5):
        yes = direct & (speed >= threshold)
        acc = np.cumsum(yes, axis=1, dtype=np.int16)
        acc = np.concatenate([np.zeros((n, 1, 10), np.int16), acc], axis=1)
        half = (acc[:, 16:] - acc[:, :-16] == 16) & (
            (end_times[:, 15:] - end_times[:, :-15]) >= 500
        )[:, :, None]
        variants = {
            "pre_instant": yes[sample, lead - 6],
            "pre_half": (half & history[:, 15:, None]).any(axis=1),
            "whole_instant": yes.any(axis=1),
            "whole_half": half.any(axis=1),
        }
        for variant, flags in variants.items():
            for record, num in zip(records, flags.sum(axis=1), strict=True):
                record[f"{variant}_{threshold}"] = int(num)
    return records
