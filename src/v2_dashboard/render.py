"""Seeded Gate 1 examples for offline inspection of tracking clips."""

import html
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from v2_engine.core import RUN_CLASSES, contiguous_frames
from v2_engine.formation import convex_hull, formation_context
from v2_lakehouse.compact import VISIBLE, unpack

LABELS = {
    "Through": "穿透",
    "Over": "越顶",
    "Around": "绕外侧",
    "run_in_behind": "插身后",
    "box_crash": "高速进入禁区",
    "wide_overlap": "外侧套上",
    "half_space": "肋部前插",
    "underlap": "内侧套上",
    "dropping_off": "回撤接应",
}
GROUPS = ("Through", "Over", "Around", *RUN_CLASSES)


def replay_clip(clip, feature, label, run=None):
    arrays = unpack(clip)
    anchor = int(clip["anchor"])
    direction = int(clip["attack_dir"])
    times = arrays["video_ms"]
    xyz = arrays["ball_xyz"].astype("f8", copy=True)
    xyz[:, :2] *= direction
    players = arrays["positions"].astype("f8") * direction
    sizes = (len(clip["home_jerseys"]), len(clip["away_jerseys"]))
    home = np.arange(sizes[0])
    away = np.arange(sizes[0], sum(sizes))
    attack, defence = (home, away) if clip["team_side"] == "home" else (away, home)
    order = np.r_[attack, defence]
    to_screen = {int(source): target for target, source in enumerate(order)}
    begin = anchor if run is None else run["start"]
    finish = feature.get("pass_end_slot") if run is None else run["end"]

    visible = arrays["visibility"] == VISIBLE
    if run is not None:
        # A run may start seconds before the labelled action. Draw the exact
        # pre-run groups that the detector followed, using its original indices.
        formation = formation_context(
            players,
            arrays["roles"],
            attack,
            defence,
            times,
            contiguous_frames(arrays),
            begin,
            finish,
            xyz,
            visible,
        )
    else:
        formation = json.loads(feature.get("formation_context") or "null")
    if formation:
        for side in ("attacking", "defending"):
            for line in formation[side]["lines"]:
                for key in ("members", "supported"):
                    if key in line:
                        line[key] = [to_screen[index] for index in line[key]]
    if run is not None:
        run = dict(run)
        for key in ("player_index", "carrier_index"):
            if key in run:
                run[key] = to_screen[run[key]]

    def clean(points):
        return np.where(np.isfinite(points), np.round(points, 2), None).tolist()

    def envelope(t, side):
        direct = (arrays["roles"][t, side] == 1) & visible[t, side]
        if direct.sum() < 5:
            return []
        return np.round(convex_hull(players[t, side[direct]]), 2).tolist()

    return {
        "label": label,
        "id": clip["sample_id"],
        "game": clip["game_id"],
        "minute": clip["match_ms"] / 60000,
        "ball": clean(xyz),
        "players": clean(players[:, order]),
        "relative_ms": clean(times - times[anchor]),
        "hulls": [
            [envelope(t, side) for side in (attack, defence)] for t in range(len(times))
        ],
        "visible": visible[:, order].astype("u1").tolist(),
        "jerseys": np.asarray(list(clip["home_jerseys"]) + list(clip["away_jerseys"]))[
            order
        ].tolist(),
        "own_count": len(attack),
        "anchor": anchor,
        "begin": begin,
        "finish": finish,
        "runner": None if run is None else run["player_index"],
        "run": run,
        "crossings": [] if run else json.loads(feature["pass_crossings"] or "[]"),
        "lines": feature["lines_broken"],
        "action": clip["action"],
        "formation": formation,
        "next_touch_team": feature.get("next_touch_team"),
    }


def pick_cases(pairs, count=4, groups=GROUPS):
    """Seeded reservoir per class. Each category includes each event key at most once."""
    rng = random.Random(2022)
    chosen = {kind: [] for kind in groups}
    seen = dict.fromkeys(groups, 0)
    intervals = defaultdict(list)
    for clip, feature in pairs:
        cases = {}
        mode = feature["pass_break_mode"]
        if mode in chosen and feature["pass_end_slot"] is not None:
            cases[mode] = None
        for run in json.loads(feature["off_ball_runs"]):
            if run["kind"] not in chosen:
                continue
            jersey = (list(clip["home_jerseys"]) + list(clip["away_jerseys"]))[
                run["player_index"]
            ]
            key = (
                clip["game_id"],
                clip["period"],
                clip["team_side"],
                jersey,
                run["kind"],
            )
            frame_num = np.frombuffer(clip["frame_num"], dtype="<i8")
            begin, end = frame_num[run["start"]], frame_num[run["end"]]
            if any(
                min(end, b) - max(begin, a) >= 0.5 * min(end - begin, b - a)
                for a, b in intervals[key]
            ):
                continue
            intervals[key].append((begin, end))
            cases.setdefault(run["kind"], run)
        for kind, run in cases.items():
            seen[kind] += 1
            pool = chosen[kind]
            index = len(pool) if len(pool) < count else rng.randrange(seen[kind])
            if index >= count:
                continue
            item = replay_clip(clip, feature, kind, run)
            if index == len(pool):
                pool.append(item)
            else:
                pool[index] = item
    return [item for pool in chosen.values() for item in pool], seen


def render(path, title, cases, notes, review):
    payload = json.dumps(
        {"clips": cases, "labels": LABELS, "review": review},
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    content = (
        template.replace("__TITLE__", html.escape(title))
        .replace("__NOTES__", html.escape(notes))
        .replace("__DATA__", payload)
    )
    path.write_text(content, encoding="utf-8")
