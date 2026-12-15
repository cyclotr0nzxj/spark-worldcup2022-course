"""Shared batch and prefix-replay period-to-minute reducer on GAR frame evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from v2_engine.possession import control, pressure, sequences, timeline

MINUTE_KEYS = ["game_id", "period", "team_id", "opponent", "split", "minute"]
COUNTS = [
    "sequences",
    "presses",
    "press_tight",
    "press_loose",
    "bounded_n",
    "releases",
    "local_n",
    "visible_clips",
]
METRICS = [
    "gain_m",
    "tracked_s",
    "opponent_s",
    "bounded_s",
    "bounded_gain",
    "fast_gap_s",
    "fast_gap_gain",
    "slow_gap_s",
    "slow_gap_gain",
    "local_sum",
]
MINUTE_SCHEMA = (
    "game_id string, period int, team_id string, opponent string, split string, minute int,"
    + ",".join(k + " long" for k in COUNTS)
    + ","
    + ",".join(k + " double" for k in METRICS)
)


def minute_rows(rows):
    return timeline_minutes(timeline(rows))


def timeline_minutes(t):
    import math

    player, owner = control(t)
    frame = t["src"]
    head = t["rows"][0]
    n = int(t["stats"]["ms_last"] // 60000) + 1
    grid = np.arange(n)
    buckets = np.minimum((t["clock"] // 60000).astype(int), n - 1)
    dt = np.diff(frame["ms"]) / 1000
    dx = np.diff(frame["x"].astype("f8")) * head["direction"]
    base = 2700000 * (int(head["period"]) - 1)
    actions = t["rows"]
    minutes = np.clip([(int(r["match_ms"]) - base) // 60000 for r in actions], 0, n - 1)

    def histogram(indices, weight=None):
        return np.bincount(np.asarray(indices, dtype="i4"), weights=weight, minlength=n)[:n]

    links = sequences(t, owner)
    tight = sequences(t, owner, 1500)
    loose = sequences(t, owner, 3500)
    presses = {
        name: pressure(t, player, flag)
        for name, flag in [("press_tight", 1), ("presses", 2), ("press_loose", 4)]
    }
    result = []
    for side in (1, -1):
        team, opponent = (head["home"], head["away"]) if side == 1 else (head["away"], head["home"])
        columns = {
            "game_id": head["game_id"],
            "period": head["period"],
            "team_id": team,
            "opponent": opponent,
            "split": head["split"],
            "minute": grid + 1,
        }
        for source, duration, distance, number in (
            (links, "tracked_s", "gain_m", "sequences"),
            (tight, "fast_gap_s", "fast_gap_gain", None),
            (loose, "slow_gap_s", "slow_gap_gain", None),
            ([seg for seg in links if seg[3]], "bounded_s", "bounded_gain", "bounded_n"),
        ):
            # Assign each native step once, so a long move straddling minute 15 is not
            # allocated entirely to the second window. Count sequences by start.
            valid = np.zeros(len(dt), dtype=bool)
            starts = []
            for a, b, attacking, _ in source:
                if attacking == side:
                    valid[a:b] = True
                    starts.append(buckets[a])
            columns[duration] = histogram(buckets[1:][valid], dt[valid])
            columns[distance] = histogram(buckets[1:][valid], dx[valid] * side)
            if number:
                columns[number] = histogram(starts)
        for name, events in presses.items():
            columns[name] = histogram(
                [buckets[start] for start, _, defending in events if side == defending]
            )
        observable = t["link"] & (frame["exposed"][1:] == 1) & (side * player[1:] < 0)
        columns["opponent_s"] = histogram(buckets[1:][observable], dt[observable])
        releases = [
            j for j, r in enumerate(actions) if r["side"] == side and r["action"] in ("PASS", "CROSS")
        ]
        valid_speed = [
            j
            for j in releases
            if actions[j]["local_speed"] is not None and math.isfinite(actions[j]["local_speed"])
        ]
        columns["local_sum"] = histogram(
            minutes[valid_speed], [actions[j]["local_speed"] for j in valid_speed]
        )
        columns["local_n"] = histogram(minutes[valid_speed])
        columns["releases"] = histogram(minutes[releases])
        columns["visible_clips"] = histogram(minutes[[j for j in releases if actions[j]["anchor"] >= 0]])
        result.append(pd.DataFrame(columns))
    return pd.concat(result, ignore_index=True)[MINUTE_KEYS + COUNTS + METRICS]


def grouped_minutes(frame):
    return minute_rows(frame.to_dict("records"))


def checks(reference, observed, counts=COUNTS, values=METRICS, keys=MINUTE_KEYS):
    for data in (reference, observed):
        if data.duplicated(keys).any():
            raise ValueError("Repeated analytical keys")
    merged = reference.merge(observed, on=keys, how="outer", suffixes=("_batch", "_replay"), indicator=True)
    status = {
        "keys": len(merged),
        "unmatched": int((merged._merge != "both").sum()),
        "max_error": {},
        "mismatch": {},
    }
    for c in counts + values:
        x, y = merged[c + "_batch"], merged[c + "_replay"]
        if c in counts:
            status["mismatch"][c] = int((x != y).sum())
        else:
            status["mismatch"][c] = int((~np.isclose(x, y, rtol=0, atol=1e-6, equal_nan=True)).sum())
            status["max_error"][c] = float(np.abs(x - y).max())
    assert status["unmatched"] == 0 and not any(status["mismatch"].values()), status
    return status
