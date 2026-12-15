"""Post-play check of existing tactical rules at the reconstructed first control.

No column from this diagnostic enters the predictive model. Only a corroborated
overlap can extend an individual pass. A missing shape is not a negative label.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.spark_utils import get_repo_root
from v2_engine.action_lab import dump, root
from v2_engine.core import (
    contiguous_frames,
    pass_clip,
    run_clips,
    supported_at_y,
    velocities,
)
from v2_engine.formation import line_x_at_y, pre_action_slots, team_shape
from v2_engine.pass_evidence import subwindows
from v2_engine.pass_replay import FIRST, LAST, read_packets
from v2_lakehouse.compact import VISIBLE, unpack

MODES = ("Through", "Around", "Over")
HOME = np.arange(11)
AWAY = np.arange(11, 22)


def formation_pass(arrays, release, end, attack_dir, home):
    points = arrays["positions"].astype("f8") * attack_dir
    ball = arrays["ball_xyz"].astype("f8")
    ball[:, :2] *= attack_dir
    defence = AWAY if home else HOME
    if (
        not np.isfinite(ball[release : end + 1, :2]).all()
        or not arrays["ball_source"][release : end + 1].all()
    ):
        return {"reason": "ball"}
    if ball[end, 0] - ball[release, 0] <= 2:
        return {"reason": "under_two_metres"}
    visible = arrays["visibility"] == VISIBLE
    ok = contiguous_frames(arrays)
    if not ok[release:end].all():
        return {"reason": "clock_gap"}
    history = pre_action_slots(arrays["video_ms"], ok, release)
    roles = arrays["roles"]
    shape = team_shape(points, roles, defence, history, -1, visible)
    if not shape["lines"]:
        return {"reason": shape["status"]}
    score = pass_clip(ball, points, roles, release, end, defence, None, shape, visible)
    if not score:
        return {"reason": "not_direct"}
    back = shape["lines"][0]
    ids = back["members"]

    def offset(t):
        pos = points[t, ids]
        seen = visible[t, ids] & np.isin(ids, back["supported"])
        if not np.isfinite(pos).all() or not supported_at_y(pos, seen, ball[t, 1]):
            return None
        return round(float(ball[t, 0] - line_x_at_y(pos, ball[t, 1])), 3)

    last = score["broke_last_line"]
    return {
        "reason": "resolved" if last is not None else "partial",
        "mode": score["pass_break_mode"],
        "lines": score["lines_broken"],
        "last": last,
        "back_start_m": offset(release),
        "back_end_m": offset(end),
        "details": json.loads(score["pass_crossings"]),
    }


def recheck_attack():
    """Reconstruct all five first-control intervals from their original 369 packets."""
    roster, packets = read_packets()
    arrays = {k: np.asarray([r[k] for r in packets]) for k in packets[0]}
    readings = []
    assert contiguous_frames(arrays).all()
    actions = pd.read_csv(root() / "derived/five_passes.csv")
    assert len(actions) == 5
    for action in actions.itertuples():
        a, b = int(action.release) - FIRST, int(action.end) - FIRST
        score = formation_pass(arrays, a, b, 1, True)
        for item in score.get("details", []):
            item["source_frame"] = item["slot"] + FIRST
        row = {
            "sample": action.sample,
            "sender": int(action.passer),
            "receiver": int(action.receiver),
            "release": a + FIRST,
            "end": b + FIRST,
            **score,
        }
        readings.append(row)
        print(row, flush=True)
    assert readings[0]["mode"] == "Through" and readings[0]["details"][0]["source_frame"] == 67935
    # Keep the original sustained, visible speed and possession tests. Only the
    # window is different. Collapse repeated detections of the same segment.
    good = arrays["visibility"] == VISIBLE
    speeds = np.linalg.norm(velocities(arrays, 3), axis=-1)
    support = np.lib.stride_tricks.sliding_window_view(good, 7, axis=0).all(axis=-1)
    speeds[3:-3] = np.where(support, speeds[3:-3], np.nan)
    xt = np.array(json.loads((get_repo_root() / "configs/v2_xt_12x8.json").read_text()))
    touch = np.zeros(len(packets), dtype="i1")
    for f in set(actions.release) | set(actions.end):
        touch[int(f) - FIRST] = 1
    runs = {}
    for row in readings:
        events = run_clips(
            arrays["positions"],
            speeds,
            arrays["video_ms"],
            arrays["roles"],
            HOME,
            AWAY,
            arrays["ball_xyz"],
            contiguous_frames(arrays),
            row["release"] - FIRST,
            row["end"] - FIRST,
            xt,
            True,
            good,
            touch,
        )
        for run in json.loads(events):
            shirt = int(roster["home_jerseys"][run["player_index"]])
            tag = (shirt, run["start"], run["end"], run["kind"])
            runs[tag] = {
                "shirt": shirt,
                "first": run["start"] + FIRST,
                "last": run["end"] + FIRST,
                "type": run["kind"],
                "path": run["path_m"],
                "duration": run["duration_s"],
            }
    print("runs", list(runs.values()), flush=True)
    result = {
        "first": FIRST,
        "last": LAST,
        "passes": readings,
        "runs": list(runs.values()),
        "scope": "retrospective replay, first control endpoints, original geometry rules",
        "run_context": "five annotated teammate controls plus shot, expanded window",
    }
    dump("reviewed_attack", result)
    return readings


def routes(labels):
    """Select only the suffixes needed to reach the actual teammate control."""
    coverage = subwindows()
    by_period = {}
    for key, items in coverage.items():
        by_period[key] = sorted(
            (start, finish, s) for s, ranges in items.items() for start, finish in ranges
        )
    plan = {}
    for sample, r in labels[labels.stitched].iterrows():
        key = (str(r.game_id), int(r.period))
        span = next(((a, b) for a, b in coverage[key][sample] if a <= r.release <= b), None)
        if not span:
            continue
        stop = span[1]
        route = []
        while stop < r.end:
            # Require two actual common slots when connecting sources.
            best = max(((b, s) for a, b, s in by_period[key] if a < stop < b), default=None)
            if best is None:
                break
            stop, s = best
            route.append(s)
        if stop >= r.end:
            plan[sample] = route
    return plan


def extend(row, arrays, route, neighbors, period, release, end):
    for name in route:
        other = neighbors[name]
        if (other["game_id"], other["period"]) != (row["game_id"], period):
            return "wrong_period"
        if any(other[s] != row[s] for s in ("home_jerseys", "away_jerseys")):
            return "roster_change"
        b = unpack(other)
        i = release
        while (
            i + 1 < len(arrays["frame_num"])
            and arrays["period_slots"][i + 1] == period
            and contiguous_frames(arrays)[i]
        ):
            i += 1
        j = np.flatnonzero(
            (b["frame_num"] == arrays["frame_num"][i]) & (b["period_slots"] == period)
        )
        if len(j) != 1 or j[0] < 1 or i < 1:
            return "overlap_missing"
        j = int(j[0])
        for field in (
            "frame_num",
            "video_ms",
            "period_slots",
            "positions",
            "roles",
            "ball_xyz",
            "visibility",
            "ball_source",
        ):
            if not np.array_equal(
                arrays[field][i - 1 : i + 1], b[field][j - 1 : j + 1], equal_nan=True
            ):
                return "overlap_conflict"
        for key in arrays:
            arrays[key] = np.concatenate((arrays[key][: i + 1], b[key][j + 1 :]))
        if arrays["frame_num"][i] >= end:
            break
    return None


def review_sample(row, meta, plan, neighbors):
    if row["attack_dir"] not in (-1, 1) or row["team_side"] not in ("home", "away"):
        return {"reason": "side"}
    if len(row["home_jerseys"]) != 11 or len(row["away_jerseys"]) != 11:
        return {"reason": "roster"}
    arrays = unpack(row)
    a = row["anchor"]
    if a is None or int(arrays["frame_num"][a]) != meta.release:
        return {"reason": "anchor"}
    if meta.stitched:
        route = plan.get(row["sample_id"])
        if not route:
            return {"reason": "no_overlap"}
        error = extend(row, arrays, route, neighbors, int(meta.period), a, int(meta.end))
        if error:
            return {"reason": error}
    b = int(meta.end - meta.release) + a
    if (
        b <= a
        or b >= len(arrays["frame_num"])
        or arrays["frame_num"][b] != meta.end
        or arrays["period_slots"][b] != meta.period
    ):
        return {"reason": "end"}
    return formation_pass(arrays, a, b, row["attack_dir"], row["team_side"] == "home")
