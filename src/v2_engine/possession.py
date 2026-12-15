"""Stitch overlapping native GAR observations inside a single match period."""

from __future__ import annotations

import numpy as np

from v2_engine.contact import FRAME, SLOTS

# Every interval is closed within this game and period. No imputing flight across camera cuts.
MIN_CONTACT = 4
MAX_FLIGHT_MS = 2500
MIN_SEQUENCE_MS = 500
MIN_PRESS_FRAMES = 5
COOLDOWN_MS = 500


def ranges(values, links):
    """Half-open ranges of a constant value; False link splits two adjacent slots."""
    cuts = np.flatnonzero((values[1:] != values[:-1]) | ~links) + 1
    return np.r_[0, cuts], np.r_[cuts, len(values)]


def timeline(rows):
    rows = sorted(rows, key=lambda r: (r["position_ms"], r["sample_id"]))
    assert len({(r["game_id"], r["period"], r["home"], r["away"], r["direction"]) for r in rows}) == 1
    frames = np.frombuffer(b"".join(r["trace"] for r in rows), dtype=FRAME)
    pos = np.asarray([r["position_ms"] for r in rows])
    match = np.asarray([r["match_ms"] for r in rows])
    base = (int(rows[0]["period"]) - 1) * 2700000
    good = np.flatnonzero((frames["frame"] >= 0) & np.isfinite(frames["ms"]))
    # Duplicate copies can differ after smoothing at the clip edge. Prefer direct support
    # near a clip centre. Do not allow a conflicting source clock to bridge intervals.
    dist = np.abs(frames["ms"][good] - pos[good // SLOTS])
    order = good[np.lexsort((good, dist, frames["source"][good] == 0, frames["frame"][good]))]
    frame = frames["frame"][order]
    first = np.r_[0, np.flatnonzero(frame[1:] != frame[:-1]) + 1]
    ms = frames["ms"][order]
    bad_clock = (np.maximum.reduceat(ms, first) - np.minimum.reduceat(ms, first)) > 1.0
    take = order[first]
    src = frames[take]
    assert np.all(np.diff(src["frame"]) > 0)
    now = src["ms"]
    near = np.searchsorted(pos, now).clip(0, len(pos) - 1)
    back = np.maximum(0, near - 1)
    near = np.where(np.abs(now - pos[back]) <= np.abs(pos[near] - now), back, near)
    clock = np.maximum(0, match[near] - base + now - pos[near])
    # The native display clock is quantised to seconds. Use it for binning only.
    clock = np.maximum.accumulate(clock)
    action = np.asarray([r["action"] for r in rows])
    available = np.asarray([r["available_ms"] for r in rows])
    # Exclude out-of-play footage after OUT/GOAL, before restarts, and beyond the
    # recorded half. No assumption of continuous observation between source clips.
    left = np.searchsorted(pos, now + 1, side="right") - 1
    right = np.minimum(len(pos) - 1, left + 1)
    dead = (left < 0) | (now > pos[-1] + 1) | np.isin(action[left], ["OUT", "GOAL"])
    dead |= (now < pos[right] - 1) & np.isin(action[right], ["THROW IN", "FREE KICK"])
    ball_ok = (src["source"] > 0) & ~bad_clock & np.isfinite(src["x"]) & np.isfinite(src["y"])
    ball_ok &= (np.abs(src["x"]) <= 53.5) & (np.abs(src["y"]) <= 35.0)
    live = ball_ok & ~dead
    dt = np.diff(now)
    dist = np.hypot(np.diff(src["x"]), np.diff(src["y"]))
    link = (
        (np.diff(src["frame"]) == 1)
        & (dt >= 15)
        & (dt <= 60)
        & (dist <= 0.04 * dt)
        & (np.diff(src["source"]) == 0)
        & live[1:]
        & live[:-1]
    )
    stats = {
        "frame_slots": len(good),
        "unique_frames": len(src),
        "clock_conflicts": int(bad_clock.sum()),
        "observed_ball_frames": int(ball_ok.sum()),
        "live_s": float(dt[link].sum() / 1000),
        "live_frames": int(live.sum()),
        "samples": len(rows),
        "ms_last": int(match.max() - base),
    }
    return {
        "rows": rows,
        "src": src,
        "clock": clock,
        "link": link,
        "live": live,
        "near": near,
        "idx": take // SLOTS,
        "slot": take % SLOTS,
        "stats": stats,
        "available": available,
    }


def control(t):
    src, links = t["src"], t["link"]
    player = np.where(t["live"], src["player"], 0)
    a, b = ranges(player, links)
    stable = np.repeat(b - a >= MIN_CONTACT, b - a)
    owner = np.where(stable, np.sign(player), 0)
    touch = np.where(t["live"], src["touch"], 0)
    owner[touch != 0] = touch[touch != 0]
    return player, owner


def sequences(t, owner, max_flight=MAX_FLIGHT_MS):
    """Consecutive observed controls, admitting only short, fully tracked intervening flights."""
    src = t["src"]
    contacts = np.flatnonzero(owner)
    if len(contacts) < 2:
        return []
    teams = owner[contacts]
    now = src["ms"][contacts]
    components = np.r_[0, np.cumsum(~t["link"])][contacts]
    connected = (np.diff(components) == 0) & (np.diff(now) <= max_flight)
    starts, ends = ranges(teams, connected)
    length = now[ends - 1] - now[starts]
    out = []
    for k in np.flatnonzero(length >= MIN_SEQUENCE_MS):
        i, j = starts[k], ends[k] - 1
        s, e = contacts[i], contacts[j]
        side = int(teams[i])
        bounded = bool(
            i > 0
            and j < len(teams) - 1
            and connected[i - 1]
            and connected[j]
            and teams[i - 1] != side
            and teams[j + 1] != side
        )
        out.append((s, e, side, bounded))
    return out


def pressure(t, player, flag=2):
    """One episode per defending team; several simultaneous markers count only once."""
    src, links = t["src"], t["link"]
    pressed = np.where((src["flags"] & flag) > 0, player, 0)
    a, b = ranges(pressed, links)
    valid = np.flatnonzero((pressed[a] != 0) & (b - a >= MIN_PRESS_FRAMES))
    blocks = np.r_[0, np.cumsum(~links)]
    events = []
    for k in valid:
        start, end = a[k], b[k] - 1
        defender = -int(np.sign(pressed[start]))
        if events:
            last = events[-1]
            prev = last[1]
            gap = src["ms"][start] - src["ms"][prev]
            if (
                last[2] == defender
                and blocks[start] == blocks[prev]
                and gap <= COOLDOWN_MS
                and not np.any(player[prev + 1 : start] * defender > 0)
            ):
                last[1] = end
                continue
        events.append([start, end, defender])
    return events


def describe(t):
    r = t["rows"][0]
    player, owner = control(t)
    src = t["src"]
    result = []

    def record(kind, s, e, side, strict=0):
        team = r["home"] if side == 1 else r["away"]
        sign = r["direction"] * side
        # Choose a centred witness for replay; its shirt numbers are clip-local.
        idx = (s + e) // 2
        proof = t["rows"][t["idx"][idx]]
        return {
            "game_id": r["game_id"],
            "period": r["period"],
            "team_id": team,
            "kind": kind,
            "start_frame": int(src["frame"][s]),
            "end_frame": int(src["frame"][e]),
            "start_ms": int(t["clock"][s]),
            "end_ms": int(t["clock"][e]),
            "ms": float(src["ms"][e] - src["ms"][s]),
            "gain": float(sign * (float(src["x"][e]) - float(src["x"][s]))),
            "bounded": int(strict),
            "sample_id": proof["sample_id"],
            "slot": int(t["slot"][idx]),
            "player": int(src["player"][idx]),
            "opponent": int(src["opponent"][idx]),
        }

    for s, e, side, bounded in sequences(t, owner):
        result.append(record("progress", s, e, side, bounded))
    for s, e, side in pressure(t, player):
        result.append(record("press", s, e, side))
    for flag, label in [(1, "narrow"), (4, "wide")]:
        for s, e, side in pressure(t, player, flag):
            result.append(record(label, s, e, side))
    for duration, label in [(1500, "short"), (3500, "long")]:
        for s, e, side, bounded in sequences(t, owner, duration):
            result.append(record(label, s, e, side, bounded))
    return result


def groups(path, selected=None):
    """Read within bounded chunks, processing each complete game-period only once."""
    from collections import defaultdict

    import pyarrow.parquet as pq

    index = defaultdict(list)
    for file in sorted(path.glob("part*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(
            2048, columns=["game_id", "period"], use_threads=False
        ):
            for key in set(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())):
                if not index[key] or index[key][-1] != file:
                    index[key].append(file)
    for (game, period), files in sorted(index.items()):
        if selected is not None and game not in selected:
            continue
        rows = []
        for f in files:
            dataset = pq.ParquetFile(f)
            for i in range(dataset.num_row_groups):
                col = dataset.metadata.row_group(i).column(2).statistics
                if col and not (col.min <= game <= col.max):
                    continue
                rows.extend(
                    r
                    for r in dataset.read_row_group(i, use_threads=False).to_pylist()
                    if r["game_id"] == game and r["period"] == period
                )
        yield game, period, rows


def offline(sample=False):
    import pandas as pd

    from v2_engine.action_lab import root

    path = root() / "scratch" / ("sample" if sample else "reference")
    summary, events = [], []
    for game, period, rows in groups(path):
        t = timeline(rows)
        obs = describe(t)
        events.extend(obs)
        print(game, period, t["stats"], len(obs), flush=True)
        summary.append(dict(game_id=game, period=period, **t["stats"]))
    data = pd.DataFrame(events)
    print(
        data.groupby(["kind", "team_id"])
        .agg(n=("ms", "size"), ms=("ms", "sum"), gain=("gain", "sum"), bounded=("bounded", "sum"))
        .to_string()[:1200]
    )
    name = "sample" if sample else "reference"
    data.to_parquet(root() / "scratch" / (name + "_events.parquet"), index=False)
    pd.DataFrame(summary).to_csv(root() / "checks" / (name + "_coverage.csv"), index=False)
