"""Identify a possible passer from recent positions without using the release event."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from v2_engine.action_lab import clips_path
from v2_engine.pass_features import snapshot
from v2_engine.pass_replay import (
    FIELDS,
    PERIOD_MS,
    forecast,
)

LEAD = 6
HORIZON_MS = LEAD * PERIOD_MS
RADIUS, MARGIN, HEIGHT = 1.8, 0.35, 2.4


def roster_numbers(roster):
    return [int(n) for n in roster["home_jerseys"]] + [-int(n) for n in roster["away_jerseys"]]


def near_ball(points, ball, clock, numbers):
    """Use only the last 0.2s. Sign distinguishes the two teams, even for identical numbers."""
    dt = float(clock[-1] - clock[-7])
    if not 90 <= dt <= 360:
        raise ValueError("Unusable tracking clock")
    now = np.asarray(points[-1], float) - np.asarray(ball[-1], float)[:2]
    then = np.asarray(points[-7], float) - np.asarray(ball[-7], float)[:2]
    projected = now + (now - then) * (HORIZON_MS / dt)
    dist = np.linalg.norm(projected, axis=1)
    if not np.isfinite(dist).all() or len(dist) != 22:
        raise ValueError("Missing positions")
    i, second = np.argsort(dist, kind="stable")[:2]
    height = float(ball[-1][2])
    gap = float(dist[second] - dist[i])
    if not np.isfinite(height) or height > HEIGHT:
        reason = "high"
    elif dist[i] > RADIUS:
        reason = "far"
    elif gap < MARGIN:
        reason = "crowded"
    else:
        reason = "ok"
    return {
        "nearest": numbers[int(np.argmin(np.sum(now**2, axis=1)))],
        "projected": numbers[i],
        "gated": numbers[i] if reason == "ok" else 0,
        "metres": float(dist[i]),
        "gap": gap,
        "height": height,
        "reason": reason,
    }


def past_array(row, ix, field, dtype, *shape):
    return np.frombuffer(row[field], dtype).reshape(-1, *shape)[ix - 9 : ix + 1].copy()


def estimate_samples(target):
    """The evaluation harness selects cutoff frames. No event fields enter near_ball."""
    from pyarrow import dataset as ds

    games = target.game_id.unique().tolist()
    assert len(games) == 10
    cols = [
        "sample_id",
        "frame_num",
        "positions",
        "ball_xyz",
        "video_ms",
        "home_jerseys",
        "away_jerseys",
        "team_side",
    ]
    scans = ds.dataset(clips_path(), format="parquet").scanner(
        columns=cols,
        filter=ds.field("game_id").isin(games),
        batch_size=64,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )
    cutoffs = target.frame.to_dict()
    results = []
    for chunk in scans.to_batches():
        for row in chunk.to_pylist():
            key = row["sample_id"]
            if key not in cutoffs:
                continue
            frames = np.frombuffer(row["frame_num"], "<i8")
            (ix,) = np.flatnonzero(frames == cutoffs[key])
            assert ix >= 9 and np.all(np.diff(frames[ix - 9 : ix + 1]) == 1)

            result = near_ball(
                past_array(row, ix, "positions", "<f4", 22, 2),
                past_array(row, ix, "ball_xyz", "<f4", 3),
                past_array(row, ix, "video_ms", "<f8"),
                roster_numbers(row),
            )
            # Record side only for comparing to the withheld actor, after inference.
            results.append(
                dict(sample_id=key, sign=1 if row["team_side"] == "home" else -1, **result)
            )
    return pd.DataFrame(results).set_index("sample_id").sort_index()


class ContactStream:
    """Infer conditional options repeatedly, using just the latest ten packets."""

    def __init__(self, roster, home_direction, selected):
        self.roster = roster
        self.numbers = roster_numbers(roster)
        assert home_direction in (-1, 1)
        self.home_direction = home_direction
        self.selected = selected
        self.past = deque(maxlen=10)

    def update(self, packet):
        frame = packet["frame_num"]
        if self.past and (
            frame != self.past[-1]["frame_num"] + 1
            or packet["period_slots"] != self.past[-1]["period_slots"]
        ):
            self.past.clear()
        self.past.append(packet)
        result = {"frame": frame, "status": "warming"}
        if len(self.past) < 10:
            return result
        a = {key: np.asarray([p[key] for p in self.past]) for key in FIELDS}
        if not (
            np.isfinite(a["positions"]).all()
            and np.isfinite(a["ball_xyz"]).all()
            and (a["visibility"] > 0).all()
            and (a["ball_source"] > 0).all()
            and np.all((np.diff(a["video_ms"]) >= 15) & (np.diff(a["video_ms"]) <= 60))
        ):
            return dict(result, status="missing")
        candidate = near_ball(a["positions"], a["ball_xyz"], a["video_ms"], self.numbers)
        result.update(candidate)
        actor = candidate["gated"]
        if not actor:
            return dict(result, status=candidate["reason"])
        # snapshot uses anchor - lead as the final position in the supplied buffer.
        # A fixed buffer-end index here is independent of the time of any real kick.
        row = dict(
            self.roster,
            sample_id="continuous",
            team_side="home" if actor > 0 else "away",
            period=packet["period_slots"],
            anchor=len(self.past) - 1 + LEAD,
            attack_dir=self.home_direction * (1 if actor > 0 else -1),
        )
        features = snapshot(row, abs(actor), LEAD, a)
        if features["why"] != "ok":
            return dict(result, status=features["why"])
        assert features["frame"] == frame
        prediction = forecast(features, self.selected, LEAD)
        return dict(
            result, status="scored", first=self.past[0]["frame_num"], passer=actor, **prediction
        )
