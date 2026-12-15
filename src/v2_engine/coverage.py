"""Full source audit and non-Spark totals from the compact evidence control."""

from __future__ import annotations

import numpy as np
import pandas as pd

from v2_engine.action_lab import dump, root
from v2_engine.phase import minute_rows
from v2_engine.possession import control, describe, groups, pressure, timeline


def coverage(control_path=None, tag="control"):
    out = root()
    path = control_path or out / "scratch" / "reference"
    stats = []
    events = []
    minutes = []
    keys = set()
    goals = []
    for game, period, rows in groups(path):
        samples = {r["sample_id"] for r in rows}
        assert len(rows) == len(samples) and not samples.intersection(keys)
        keys.update(samples)
        t = timeline(rows)
        src = t["src"]
        intervals = describe(t)
        progress = [o for o in intervals if o["kind"] == "progress"]
        presses = [o for o in intervals if o["kind"] == "press"]
        for series in [progress, presses]:
            assert all(l["end_frame"] < r["start_frame"] for l, r in zip(series, series[1:]))
        assert sum(r["ms"] for r in progress) / 1000 <= t["stats"]["live_s"] + 0.001
        players, _ = control(t)
        for a, b, side in pressure(t, players):
            assert (players[a : a + 5] * side < 0).all() and (src["flags"][a : a + 5] & 2).all()
            assert t["link"][a:b].all()
        # Source-time exposure near a carrier can be observed, without inferred time in gaps.
        stats.append(
            dict(
                game_id=game,
                period=period,
                **t["stats"],
                sequence_s=sum(r["ms"] for r in progress) / 1000,
                segments=len(progress),
                presses=len(presses),
                observed_anchors=sum(r["anchor"] >= 0 for r in rows),
                frame_jump_cuts=int((np.diff(src["frame"]) != 1).sum()),
            )
        )
        goals.extend(
            {k: r[k] for k in ("game_id", "period", "match_ms", "sample_id", "home", "away", "side")}
            for r in rows
            if r["action"] == "GOAL" and game == "10517"
        )
        events.extend(intervals)
        period_frame = minute_rows(rows)
        for team, metric in period_frame.groupby("team_id"):
            own = [e for e in progress if e["team_id"] == team]
            assert sum(e["team_id"] == team for e in presses) == metric.presses.sum()
            assert abs(sum(e["gain"] for e in own) - metric.gain_m.sum()) < 1e-6
            assert abs(sum(e["ms"] for e in own) / 1000 - metric.tracked_s.sum()) < 1e-6
        minutes.append(period_frame)
        print(game, period, len(keys), len(progress), len(presses), flush=True)
    assert len(stats) == 128 and len(keys) == 86634
    evidence = pd.DataFrame(stats)
    detail = pd.DataFrame(events)
    data = pd.concat(minutes, ignore_index=True)
    data.to_parquet(out / "scratch" / (tag + "_minutes.parquet"), index=False)
    detail.to_parquet(out / "parquet" / (tag + "_events.parquet"), index=False)
    evidence.to_csv(out / "checks" / (tag + "_coverage.csv"), index=False)
    pd.DataFrame(goals).sort_values("match_ms").to_csv(out / "derived" / "final_goals.csv", index=False)
    result = {
        "coverage": evidence.sum(numeric_only=True).to_dict(),
        "matches": int(data.game_id.nunique()),
        "teams": int(data.team_id.nunique()),
        "missing_minutes": int((data.tracked_s == 0).sum()),
        "minutes": len(data),
        "events": detail.kind.value_counts().to_dict(),
        "terminal_intervals": int((detail.end_ms < detail.start_ms).sum()),
    }
    assert result["terminal_intervals"] == 0
    dump(tag + "_evidence", result)
    print(result, flush=True)


def support():
    """Check for missing defenders independently of how many pressures are detected."""
    path = root() / "scratch" / "reference"
    data = []
    for game, period, rows in groups(path):
        t = timeline(rows)
        src = t["src"]
        good = t["live"]
        for side in [1, -1]:
            mine = src["player"] * side > 0

            def count(mask, good=good):
                return int((good & mask).sum())

            team = rows[0]["home" if side == 1 else "away"]
            data.append(
                {
                    "game": game,
                    "period": period,
                    "team": team,
                    "raw": len(rows),
                    "live": count(good),
                    "held": count(mine),
                    "seen": count(mine & (src["exposed"] == 1)),
                    "flag": count(mine & ((src["flags"] & 2) > 0)),
                    "contacts": count(src["touch"] * side > 0),
                    "clock": t["stats"]["clock_conflicts"],
                }
            )
    df = pd.DataFrame(data)
    df["support"] = df.seen / df.held
    df["coverage"] = df.held / df.live
    df["frequency"] = df.flag / df.seen
    df.to_csv(root() / "checks" / "pressure_support.csv", index=False)


def spotcheck():
    """Use native positions to test the missing-defender diagnosis, before frame stitching."""
    import pyarrow.parquet as pq

    from v2_engine.action_lab import clips_path
    from v2_engine.fixed_trends import MIN_SUPPORT
    from v2_engine.fixed_trends import support as half_support
    from v2_lakehouse.compact import VISIBLE, unpack

    flags = half_support()
    games = set(flags.loc[flags.support < MIN_SUPPORT, "game_id"])
    tests = games | {"10517"}
    data = []
    for f in sorted(clips_path().glob("part*.parquet")):
        source = pq.ParquetFile(f)
        if not tests.intersection(
            source.read(columns=["game_id"], use_threads=False)["game_id"].to_pylist()
        ):
            continue
        for batch in source.iter_batches(100, use_threads=False):
            for r in batch.to_pylist():
                k = r["anchor"]
                if (
                    k is None
                    or r["game_id"] not in tests
                    or r["period"] > 2
                    or r["action"] not in ("PASS", "CROSS")
                ):
                    continue
                a = unpack(r)
                ball = a["ball_xyz"][k, :2]
                h = len(r["home_jerseys"])
                for side, sl in [("home", slice(0, h)), ("away", slice(h, None))]:
                    coords = a["positions"][k, sl]
                    seen = a["visibility"][k, sl]
                    near = np.linalg.norm(coords - ball, axis=1) <= 1.6
                    shirts = r[side + "_jerseys"]
                    data.append(
                        {
                            "game": r["game_id"],
                            "period": r["period"],
                            "sample": r["sample_id"],
                            "team": r[side + "_team_id"],
                            "side": side,
                            "own": r["team_side"] == side,
                            "count": len(shirts),
                            "valid": np.isfinite(coords[:, 0]).sum(),
                            "seen": (seen == VISIBLE).sum(),
                            "estimated": (seen == 1).sum(),
                            "unknown": (seen == 0).sum(),
                            "near": bool(near.any()),
                            "seen_near": bool((near & (seen == VISIBLE)).any()),
                            "jerseys": ",".join(shirts),
                        }
                    )
    result = pd.DataFrame(data)
    assert set(result.game) == tests and not result.duplicated(["sample", "side"]).any()
    result.to_csv(root() / "checks" / "four_half_spotcheck.csv", index=False)
    summary = result.groupby(["game", "period", "team", "own"])[
        ["count", "valid", "seen", "estimated", "unknown", "near", "seen_near"]
    ].mean()
    summary.to_csv(root() / "checks" / "spotcheck_summary.csv")
