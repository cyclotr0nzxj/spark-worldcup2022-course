"""Clip-local metric kernel shared by Spark batch and historical replay."""

import json
from functools import partial

import numpy as np
import pandas as pd

from p1_physics.core import DEFAULT_PARAMS, evaluate_frame, make_grid
from v2_lakehouse.compact import SLOTS, VISIBLE, unpack
from v2_engine.formation import block_relation, formation_context, line_x_at_y, pre_action_slots, team_shape

METRICS = ("xt_control", "direct_speed_mps", "def_mat_s", "def_line_height_m")
ATTACK_ACTIONS = {"PASS", "CROSS", "SHOT", "GOAL", "DRIBBLE"}
MAX_BALL_SPEED_MPS = 40.0
MAX_DROPPING_OFF_BALL_DISTANCE_M = 25.0
RUN_CLASSES = ("run_in_behind", "box_crash", "wide_overlap", "half_space", "underlap", "dropping_off")
KEYS = ("split", "sample_id", "game_id", "period", "match_ms", "team_id", "other_team_id", "action",
        "position_ms", "last_available_ms")
FEATURE_SCHEMA = """
split string, sample_id string, game_id string, period int, match_ms long, team_id string,
other_team_id string, action string, position_ms long, last_available_ms long,
xt_control double, direct_speed_mps double, def_mat_s double, def_line_height_m double,
opponents_bypassed int, lines_broken int, broke_last_line boolean, pass_break_mode string,
under_pressure boolean, pass_end_slot int, pass_crossings string, next_touch_team string,
off_ball_runs string, passing_options string, formation_context string
"""


def contiguous_frames(arrays):
    dt = np.diff(arrays["video_ms"])
    return ((np.diff(arrays["frame_num"]) == 1) & (arrays["frame_num"][:-1] >= 0)
            & (np.diff(arrays["period_slots"]) == 0) & (dt >= 15) & (dt <= 60))


def velocities(arrays, half_window):
    position, source = arrays["positions"], arrays["sources"]
    if half_window not in (1, 3, 5):
        raise ValueError("half_window must be 1, 3 or 5")
    pair = contiguous_frames(arrays)[:, None] & (source[:-1] == source[1:]) & (source[:-1] != 0)
    width = 2 * half_window
    legal = np.lib.stride_tricks.sliding_window_view(pair, width, axis=0).all(axis=-1)
    dt = (arrays["video_ms"][width:] - arrays["video_ms"][:-width]) / 1000
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = (position[width:].astype("f8") - position[:-width]) / dt[:, None, None]
    legal &= np.linalg.norm(estimate, axis=-1) <= DEFAULT_PARAMS["v_max_valid_mps"]
    result = np.full(position.shape, np.nan, dtype="f8")
    result[half_window:-half_window] = np.where(legal[:, :, None], estimate, np.nan)
    return result


def outfield_line(points, roles):
    mask = (roles == 1) & np.isfinite(points[:, 0])
    return float(np.max(points[mask, 0])) if mask.sum() >= 7 else None


def threat_at(grid, x, y):
    # Cell-centred bilinear coordinates on the 105 x 68 m pitch.
    xf = np.clip((np.asarray(x) / 105.0 + 0.5) * 12 - 0.5, 0, 11)
    yf = np.clip((np.asarray(y) / 68.0 + 0.5) * 8 - 0.5, 0, 7)
    x0, y0 = xf.astype(int), yf.astype(int)
    x1, y1 = np.minimum(x0 + 1, 11), np.minimum(y0 + 1, 7)
    dx, dy = xf - x0, yf - y0
    return ((1 - dy) * ((1 - dx) * grid[y0, x0] + dx * grid[y0, x1])
            + dy * ((1 - dx) * grid[y1, x0] + dx * grid[y1, x1]))


def supported_at_y(line, direct, y):
    """Witness the two players bracketing an inside route, or the flank on an outside route."""
    if direct.sum() < min(2, len(line)):
        return False
    order = np.argsort(line[:, 1], kind="stable")
    insertion = np.searchsorted(line[order, 1], y)
    return bool(direct[order[max(0, insertion - 1):insertion + 1]].all())


def pass_clip(ball, positions, roles, anchor, end, defence, mat, defending_shape, visible=None):
    finish = ball[end]
    begin = ball[anchor]
    opponents = positions[anchor, defence]
    opponents = opponents[(roles[anchor, defence] == 1) & np.isfinite(opponents[:, 0])]
    if len(opponents) < 7 or not np.isfinite(finish[:2]).all() or finish[0] <= begin[0] + 2:
        return {}
    xs = ball[anchor:end + 1, 0]
    if np.max(np.maximum.accumulate(xs) - xs) > 2.0:
        # An intervening reversal makes the marked endpoints ambiguous as a single flight.
        return {}
    # Identify each line at release, then compare the ball with those same defenders.
    # Re-clustering every frame can change the line's identity while the ball is in flight.
    broken = {}
    unresolved = set()
    for rank, group in enumerate(defending_shape["lines"]):
        ids = np.asarray(group["members"])
        track = positions[anchor:end + 1, ids]
        witnessed = np.isin(ids, group.get("supported", ids))
        # A missing teammate can change the line's width or its local depth.
        if not np.isfinite(track).all() or witnessed.sum() < min(2, len(ids)):
            unresolved.add(rank + 1)
            continue
        line_x = np.array([line_x_at_y(line, y) for line, y in zip(track, ball[anchor:end + 1, 1])])
        relative_x = xs - line_x
        if relative_x[0] > -0.5 or relative_x[-1] < 0.5:
            continue
        bypassed = (track[0, :, 0] >= begin[0]) & (track[-1, :, 0] < finish[0])
        if bypassed.sum() < min(2, len(ids)):
            continue
        crossings = np.flatnonzero((relative_x[:-1] <= 0) & (relative_x[1:] > 0) & (np.diff(xs) > 0))
        # The final crossing corresponds to the ball remaining beyond this line at reception.
        if not crossings.size:
            continue
        j = int(crossings[-1])
        t = anchor + j
        alpha = -relative_x[j] / (relative_x[j + 1] - relative_x[j])
        ball_at_crossing = ball[t] + alpha * (ball[t + 1] - ball[t])
        x, y, z = map(float, ball_at_crossing)
        line_at_crossing = track[j] + alpha * (track[j + 1] - track[j])
        if visible is not None:
            witnessed &= visible[t, ids] & visible[t + 1, ids]
            if (not supported_at_y(line_at_crossing, witnessed, y)
                or not supported_at_y(track[-1], visible[end, ids], finish[1])
                or (bypassed & witnessed).sum() < min(2, len(ids))):
                unresolved.add(rank + 1)
                continue
        line_y = line_at_crossing[:, 1]
        lo, hi = float(line_y.min()), float(line_y.max())
        outside = max(lo - y, y - hi)
        mode = None
        if np.isfinite(z):
            if outside >= 2:
                mode = "Around"
            elif outside <= 0:
                mode = "Over" if z > 2 else "Through"
        broken[rank + 1] = {
            "role": group["role"], "mode": mode, "slot": t, "x": x, "y": y,
            "z": z if np.isfinite(z) else None, "lateral_extent": [lo, hi],
            "players": len(ids), "group_bypassed": int((bypassed & witnessed).sum()),
            "line_xy": line_at_crossing[np.argsort(line_y)].round(3).tolist(),
        }
    highest = min(broken) if broken else None
    shape_known = bool(defending_shape["lines"])
    clear_last_line = shape_known and 1 not in unresolved
    distance = np.min(np.linalg.norm(opponents - begin[:2], axis=-1))
    start_x = positions[anchor, defence, 0]
    end_x = positions[end, defence, 0]
    clearly_observed = np.isfinite(start_x) & np.isfinite(end_x) & (roles[anchor, defence] == 1)
    if visible is not None:
        clearly_observed &= visible[anchor, defence] & visible[end, defence]
    bypassed_total = ((start_x >= begin[0]) & (end_x < finish[0]) & clearly_observed).sum()
    return {
        "opponents_bypassed": int(bypassed_total) if clearly_observed.sum() >= 7 else None,
        # Count confirmed crossings, even if another line could not be assessed.
        "lines_broken": min(2, len(broken)) if broken or (shape_known and not unresolved) else None,
        "broke_last_line": (1 in broken) if clear_last_line else None,
        "pass_break_mode": broken[highest]["mode"] if highest is not None else None,
        "pass_crossings": json.dumps([broken[depth] for depth in sorted(broken)], separators=(",", ":")),
        "under_pressure": bool(distance <= 5 or (mat is not None and mat <= 1.5)),
        "pass_end_slot": end,
    }


def passing_options(points, roles, attack, defence, ball, carrier, defending_shape, visible):
    opposing = points[defence]
    valid = (roles[defence] == 1) & np.isfinite(opposing[:, 0])
    lines = {}
    for group in defending_shape["lines"]:
        ids = group["members"]
        members = points[ids]
        direct = np.isin(ids, group["supported"]) & visible[ids]
        if np.isfinite(members).all() and direct.sum() >= min(2, len(ids)):
            lines[group["role"]] = members, direct
    if len(lines) < 2 or not valid.any() or carrier is None or not visible[carrier]:
        return None
    options = {"behind": 0, "between": 0, "behind_ball": 0,
               "by_line": {name: {"through": 0, "around": 0} for name in lines}}
    for player in attack:
        point = points[player]
        if player == carrier or roles[player] != 1 or not visible[player] or not np.isfinite(point).all():
            continue
        if np.linalg.norm(opposing[valid] - point, axis=-1).min() < 3:
            continue
        if point[0] < ball[0]:
            options["behind_ball"] += 1
            continue
        available = []
        for name, (line, direct) in lines.items():
            if (ball[0] > line_x_at_y(line, ball[1]) - 0.5
                or point[0] < line_x_at_y(line, point[1]) + 1
                or not supported_at_y(line, direct, point[1])):
                continue
            available.append(name)
            route = "through" if line[:, 1].min() <= point[1] <= line[:, 1].max() else "around"
            options["by_line"][name][route] += 1
        if "back" in available:
            options["behind"] += 1
        elif available:
            options["between"] += 1
    return json.dumps(options)


def classify_run(start, finish, first_line, last_line, mates):
    dx, dy = finish - start
    if first_line is not None and last_line is not None and start[0] <= first_line and finish[0] >= last_line + 1 and dx >= 3:
        return "run_in_behind"
    if in_penalty_area(finish[None, :])[0] and dx > 2 and not in_penalty_area(start[None, :])[0]:
        return "box_crash"
    ahead = mates[0, :, 0] - start[0]
    behind = finish[0] - mates[1, :, 0]
    flanks = np.sign(start[1]) == np.sign(mates[:, :, 1])
    nearby = np.linalg.norm(mates[0] - start, axis=-1) <= 15
    overtaken = (ahead >= 0.5) & (behind >= 1.5) & flanks.all(axis=0) & nearby
    lateral = abs(finish[1]) - np.abs(mates[1, :, 1])
    flank_run = (finish[0] > 0 and dx >= 3 and min(abs(start[1]), abs(finish[1])) >= 9
                 and start[1] * finish[1] > 0)
    if flank_run and (overtaken & (lateral >= 2)).any():
        return "wide_overlap"
    if flank_run and (overtaken & (lateral <= -2)).any():
        return "underlap"
    if (dx >= 3 and dx >= 0.35 * np.hypot(dx, dy) and start[0] >= 17.5
        and abs(start[1]) < 9 <= abs(finish[1]) < 22):
        return "half_space"
    if dx <= -3 and -dx >= 0.5 * np.hypot(dx, dy):
        return "dropping_off"
    return None


def possession_context(points, ball, times, contiguous, attack, anchor, visible=None, touches=None):
    """Estimate team context from clean contact; build no evidence across a tracking gap."""
    distances = np.linalg.norm(points - ball[:, None, :2], axis=-1)
    distances = np.where(np.isfinite(distances), distances, np.inf)
    owner = np.full(len(ball), -1, dtype=int)
    if points.shape[1] >= 2:
        closest = np.argsort(distances, axis=1)[:, :2]
        nearest, second = distances[np.arange(len(ball))[:, None], closest].T
        grounded = np.isfinite(ball[:, 2]) & (ball[:, 2] <= 1.5)
        unambiguous = grounded & (nearest <= 1.6) & (second >= nearest + 0.45)
        if visible is not None:
            unambiguous &= visible[np.arange(len(ball)), closest[:, 0]]
        owner[unambiguous] = closest[unambiguous, 0]
    direct = np.r_[False, (owner[1:] == owner[:-1]) & (owner[1:] >= 0) & contiguous]
    confirmed = direct & np.r_[direct[1:], False]
    support = np.zeros(len(ball), dtype="i1")
    own = np.isin(owner, attack)
    last_vote, last_time = 0, -np.inf
    for t in range(len(ball)):
        if t and not contiguous[t - 1]:
            last_vote, last_time = 0, -np.inf
        if confirmed[t]:
            last_vote, last_time = (1 if own[t] else -1), times[t]
        if t == anchor and not (confirmed[t] and not own[t]):
            # The event annotation identifies the acting team at the action itself.
            last_vote, last_time = 1, times[t]
        if touches is not None and touches[t]:
            last_vote, last_time = int(touches[t]), times[t]
        if times[t] - last_time <= 650:
            support[t] = last_vote
    return distances, owner, support


def stays_inside(points, times, inside):
    """The last three valid samples span roughly a tenth of a second at native rate."""
    recent = np.flatnonzero(times >= times[-1] - 130)
    return len(recent) >= 3 and bool(inside(points[recent]).all())


def lane_clearance(ball, receiver, opponents):
    if not np.isfinite(ball).all() or not np.isfinite(receiver).all():
        return None
    opponents = opponents[np.isfinite(opponents).all(axis=-1)]
    lane = receiver - ball
    length2 = float(lane @ lane)
    if length2 < 4 or len(opponents) < 7:
        return None
    relative = opponents - ball
    along = (relative @ lane) / length2
    between = (along > 0.1) & (along < 0.95)
    if not between.any():
        return 8.0
    offsets = relative[between] - along[between, None] * lane
    return min(8.0, float(np.linalg.norm(offsets, axis=1).min()))


def overtake_slot(points, times, owner, visible, player, carrier, start, end, kind):
    """Find a sustained overtake on the stated flank, close to actual possession."""
    gap = points[start:end + 1, player, 0] - points[start:end + 1, carrier, 0]
    crossings = np.flatnonzero((gap[:-1] <= 0) & (gap[1:] > 0))
    if not crossings.size:
        return None
    slot = int(start + crossings[-1] + 1)
    if not visible[slot - 1:slot + 1, carrier].all():
        return None
    recent = (times[start:slot + 1] >= times[slot] - 350) & (owner[start:slot + 1] == carrier)
    if not recent.any():
        return None
    runner_y, carrier_y = points[slot, [player, carrier], 1]
    margin = abs(runner_y) - abs(carrier_y)
    if runner_y * carrier_y <= 0 or abs(margin) < 1 or abs(margin) > 12:
        return None
    return slot if (margin > 0) == (kind == "wide_overlap") else None


def run_clips(points, speeds, times, roles, attack, defence, ball, contiguous, anchor, end, xt, tier2,
              visible, touches):
    results = []
    shapes = {}
    distance_to_ball, owner, context = possession_context(
        points, ball, times, contiguous, attack, anchor, visible, touches,
    )
    for player in attack:
        fast = (speeds[:, player] >= 5) & (roles[:, player] == 1) & visible[:, player] & (owner != player)
        starts = np.flatnonzero(fast & ~np.r_[False, fast[:-1] & contiguous])
        ends = np.flatnonzero(fast & ~np.r_[fast[1:] & contiguous, False])
        for a, b in zip(starts, ends):
            duration = times[b] - times[a]
            if duration < 500 or not np.isfinite(ball[a, :2]).all():
                continue
            segment = slice(a, b + 1)
            votes = context[segment]
            attack_share = float(np.mean(votes == 1))
            if attack_share < 0.5 or np.mean(votes == -1) > 0.15:
                continue
            distances = distance_to_ball[segment, player]
            # A contested shoulder-to-shoulder contact cannot establish an off-ball sprint.
            if np.mean(np.isfinite(distances)) < 0.75 or np.mean(distances < 1.5) > 0.2:
                continue
            movement = points[segment, player]
            start, finish = movement[[0, -1]]
            path_m = float(np.linalg.norm(np.diff(movement, axis=0), axis=-1).sum())
            if path_m <= 0 or np.linalg.norm(finish - start) < 0.6 * path_m:
                continue

            if a not in shapes:
                shapes[a] = team_shape(points, roles, defence, pre_action_slots(times, contiguous, a), -1, visible)
            back = next((line for line in shapes[a]["lines"] if line["role"] == "back"), None)
            recent = np.flatnonzero(times[segment] >= times[b] - 130) + a
            first_line = last_line = None
            if back:
                members = back["members"]
                direct = np.isin(members, back["supported"])
                direct &= visible[np.ix_(np.r_[a, recent], members)].all(axis=0)
                if (np.isfinite(points[np.ix_(np.r_[a, recent], members)]).all()
                    and supported_at_y(points[a, members], direct, start[1])
                    and supported_at_y(points[b, members], direct, finish[1])):
                    first_line = line_x_at_y(points[a, members], start[1])
                    last_line = line_x_at_y(points[b, members], finish[1])
            # Overlap and underlap are defined relative to the player in possession.
            # Take the start's nearest evidenced owner, if that owner is a teammate.
            owner_at_start = owner[a]
            recent_owner = owner[max(0, a - 2):a + 3]
            reliable_owner = (np.count_nonzero(recent_owner == owner_at_start) >= 3
                              and contiguous[max(0, a - 2):a + 2].all()
                              and owner_at_start >= 0 and visible[b, owner_at_start])
            teammates = [owner_at_start] if reliable_owner and owner_at_start in attack and owner_at_start != player else []
            mates = points[np.ix_([a, b], teammates)]
            run = classify_run(start, finish, first_line, last_line, mates)
            if run in ("wide_overlap", "underlap"):
                overtake = overtake_slot(points, times, owner, visible, player, owner_at_start, a, b, run)
                if overtake is None:
                    run = None
            if run == "box_crash" and not stays_inside(movement, times[segment], in_penalty_area):
                run = None
            if run == "run_in_behind":
                stable = len(recent) >= 3 and all(
                    points[t, player, 0] >= line_x_at_y(points[t, members], points[t, player, 1]) + 0.5
                    for t in recent
                )
                if not stable:
                    run = None
            if run == "half_space" and not stays_inside(
                movement, times[segment], lambda p: (p[:, 0] > 0) & (9 <= np.abs(p[:, 1])) & (np.abs(p[:, 1]) < 22),
            ):
                run = None
            if run == "dropping_off":
                previous_lane = lane_clearance(ball[a, :2], start, points[a, defence])
                new_lane = lane_clearance(ball[b, :2], finish, points[b, defence])
                static_lane = lane_clearance(ball[b, :2], start, points[b, defence])
                if (context[b] != 1 or distances[-1] > MAX_DROPPING_OFF_BALL_DISTANCE_M
                    or None in (previous_lane, new_lane, static_lane)
                    or new_lane < max(2.0, previous_lane + 1.0, static_lane + 1.0)):
                    run = None
            if not tier2 and run not in RUN_CLASSES[:3]:
                run = None

            target = None
            if (end is not None and a <= end and times[end] <= times[b] + 350
                and owner[end] >= 0 and touches[end] >= 0):
                target = bool(player == owner[end])
                if target:
                    release_x = points[anchor, player, 0]
                    opposing_x = points[anchor, defence, 0]
                    observed = np.sort(opposing_x[np.isfinite(opposing_x)])
                    if len(observed) < 8 or not np.isfinite(release_x):
                        target = None
                    elif release_x > max(0.0, observed[-2], ball[anchor, 0]) + 0.5:
                        target = None
            marked = (roles[b, defence] == 1) & np.isfinite(points[b, defence, 0])
            distance = np.linalg.norm(points[b, defence][marked] - finish, axis=-1)
            xt_end = float(threat_at(xt, *finish))
            result = {
                "kind": run or "unclassified", "player_index": int(player), "start": int(a), "end": int(b),
                "duration_s": round(float(duration) / 1000, 4), "path_m": round(path_m, 4),
                "attack_support": round(attack_share, 4), "targeted": target, "end_xt": xt_end,
                "dangerous_xt": bool(xt_end >= 0.05 and distance.min() >= 3) if len(distance) >= 7 else None,
            }
            if run in ("wide_overlap", "underlap"):
                result["carrier_index"] = int(owner_at_start)
                result["overtake_slot"] = overtake
                result["lateral_margin_m"] = round(float(abs(finish[1]) - abs(points[b, owner_at_start, 1])), 2)
            elif run == "run_in_behind":
                result["back_line_margin_m"] = [round(float(start[0] - first_line), 2),
                                                round(float(finish[0] - last_line), 2)]
            elif run == "dropping_off":
                result["lane_clearance_m"] = [round(previous_lane, 2), round(new_lane, 2), round(static_lane, 2)]
            if run:
                result["block_relation"] = [
                    block_relation(points[t], roles[t], defence, points[t, player], visible[t]) for t in (a, b)
                ]
            results.append(result)
    return json.dumps(results, separators=(",", ":"))


def in_penalty_area(points):
    return (36 <= points[:, 0]) & (points[:, 0] <= 52.5) & (np.abs(points[:, 1]) <= 20.16)


def direct_speed(ball, times, sources, anchor, post):
    if post is None or not sources[anchor] or not (sources[anchor:post + 1] == sources[anchor]).all():
        return None
    track = ball[anchor:post + 1, :2]
    elapsed = np.diff(times[anchor:post + 1]) / 1000
    # Check every observed step. A jump and return can cancel in the endpoint average.
    if not (np.linalg.norm(np.diff(track, axis=0), axis=-1) <= MAX_BALL_SPEED_MPS * elapsed).all():
        return None
    return float((track[-1, 0] - track[0, 0]) * 1000 / (times[post] - times[anchor]))


def evaluate_clip(row, xt, half_window=3, tier2=False, velocity=None):
    result = dict.fromkeys(METRICS + ("opponents_bypassed", "lines_broken", "broke_last_line",
                                    "pass_break_mode", "under_pressure", "pass_end_slot", "pass_crossings",
                                    "next_touch_team", "passing_options", "formation_context"))
    result.update({key: row[key] for key in KEYS})
    result["off_ball_runs"] = "[]"
    anchor = row["anchor"]
    direction = row["attack_dir"]
    if pd.isna(anchor) or pd.isna(direction) or row["team_side"] not in ("home", "away"):
        return result
    if row["action"] not in ATTACK_ACTIONS:
        return result
    anchor = int(anchor)
    arrays = unpack(row)
    points = arrays["positions"].astype("f8") * direction
    ball = arrays["ball_xyz"].astype("f8")
    ball[:, :2] *= direction
    if not np.isfinite(ball[anchor, :2]).all():
        return result
    roles = arrays["roles"]
    visible = arrays["visibility"] == VISIBLE
    speed_vectors = (velocities(arrays, half_window) if velocity is None else velocity) * direction
    jerseys = list(row["home_jerseys"]) + list(row["away_jerseys"])
    home = np.arange(len(row["home_jerseys"]))
    away = np.arange(len(home), len(jerseys))
    attack, defence = (home, away) if row["team_side"] == "home" else (away, home)
    clip_end = anchor
    contiguous = contiguous_frames(arrays)
    while clip_end + 1 < SLOTS and contiguous[clip_end] and arrays["ball_source"][clip_end + 1]:
        clip_end += 1
    times = arrays["video_ms"]
    acting_side = 1 if row["team_side"] == "home" else 2
    touches = np.where(arrays["touch_side"] == 0, 0, np.where(arrays["touch_side"] == acting_side, 1, -1))
    # Use the next marked possession action, if one is observable in the continuous flight.
    next_touch = next((i for i in range(anchor + 1, clip_end + 1)
                       if times[i] - times[anchor] >= 100 and arrays["touch"][i]), None)
    end = next_touch if row["action"] in {"PASS", "CROSS"} else None
    context = formation_context(points, roles, attack, defence, times, contiguous, anchor, end, ball, visible)
    defending_shape = context["defending"]
    post = next((i for i in range(anchor + 1, clip_end + 1) if times[i] - times[anchor] >= 400), None)
    result["direct_speed_mps"] = direct_speed(ball, times, arrays["ball_source"], anchor, post)
    line = outfield_line(points[anchor, defence], roles[anchor, defence])
    if line is not None:
        result["def_line_height_m"] = 52.5 - line

    def roster(indices):
        return [
            {"jersey_num": jerseys[i], "x": points[anchor, i, 0], "y": points[anchor, i, 1],
             "vx": speed_vectors[anchor, i, 0], "vy": speed_vectors[anchor, i, 1],
             "identity_valid": True, "is_gk": roles[anchor, i] == 2}
            for i in indices
        ]

    frame = {"event_team_side": "home", "event_attack_dir": 1, "attack_dir_status": "verified",
             "ball_x": ball[anchor, 0], "ball_y": ball[anchor, 1],
             "home_players": roster(attack), "away_players": roster(defence)}
    cx, cy = make_grid()
    forward = cx >= 0
    physics = evaluate_frame(frame, (cx[forward], cy[forward]))
    if physics["pc_grid"] is not None:
        result["xt_control"] = float(np.mean(physics["pc_grid"] * threat_at(xt, cx[forward], cy[forward])))
    result["def_mat_s"] = physics["mat_other_s"]
    geometric_dist = np.linalg.norm(points[anchor, attack] - ball[anchor, :2], axis=-1)
    carrier = None
    if row["actor_jersey"] in [jerseys[i] for i in attack]:
        carrier = next(i for i in attack if jerseys[i] == row["actor_jersey"])
    elif np.isfinite(geometric_dist).any() and np.nanmin(geometric_dist) <= 3:
        carrier = attack[np.nanargmin(geometric_dist)]
    if end is not None:
        result["next_touch_team"] = {1: "own", -1: "opponent", 0: "unknown"}[touches[end]]
        context["next_touch_team"] = result["next_touch_team"]
        result.update(pass_clip(ball, points, roles, anchor, end, defence, result["def_mat_s"], defending_shape, visible))
    result["formation_context"] = json.dumps(context, separators=(",", ":"))
    if row["action"] in {"PASS", "CROSS"}:
        result["passing_options"] = passing_options(points[anchor], roles[anchor], attack, defence,
                                                    ball[anchor, :2], carrier, defending_shape, visible[anchor])
    # The centre of a speed estimate can be visible while its endpoints are estimates.
    direct_window = np.lib.stride_tricks.sliding_window_view(visible, 2 * half_window + 1, axis=0).all(axis=-1)
    speeds = np.linalg.norm(speed_vectors, axis=-1)
    speeds[half_window:-half_window] = np.where(direct_window, speeds[half_window:-half_window], np.nan)
    result["off_ball_runs"] = run_clips(points, speeds, times, roles, attack,
                                       defence, ball, contiguous, anchor, end, xt, tier2, visible, touches)
    return result


def evaluate_clip_batch(batches, xt, half_window=3, tier2=False):
    evaluate = partial(evaluate_clip, xt=xt, half_window=half_window, tier2=tier2)
    for batch in batches:
        yield pd.DataFrame(evaluate(row) for row in batch.to_dict("records"))
