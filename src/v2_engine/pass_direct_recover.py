"""Follow unlabelled first events in the original game clock, preserving gaps."""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pandas as pd

from v2_engine import pass_direct as d
from v2_engine.action_lab import root
from v2_engine.pass_labels import SPLITS, games, period_index
from v2_lakehouse.compact import VISIBLE


def distances(obs, frame, side):
    if frame not in obs:
        return {}
    ms, _, a, j, shirts = obs[frame]
    b = a["ball_xyz"][j]
    if not a["ball_source"][j] or not np.isfinite(b).all():
        return {}
    ok = (shirts * side > 0) & (a["visibility"][j] == VISIBLE)
    distance = np.linalg.norm(a["positions"][j] - b[:2], axis=1)
    order = np.argsort(np.where(ok, distance, np.inf))
    values = distance[order[ok[order]]]
    near = abs(int(shirts[order[0]])) if len(values) else 0
    return dict(
        clock=ms,
        height=float(b[2]),
        nearest=near,
        distance=float(values[0]) if len(values) else 1e3,
        clearance=float(values[1] - values[0]) if len(values) >= 2 else 0.0,
        bx=float(b[0]),
        by=float(b[1]),
    )


def qualities(obs, marks, f, g, local, other):
    view = distances(obs, g, other)
    own = distances(obs, g, local)
    release = distances(obs, f, local)
    slots = range(f, g + 1)
    covered = [x for x in slots if x in obs]
    available = [x for x in covered if obs[x][2]["ball_source"][obs[x][3]] > 0]
    gaps = np.diff(covered) - 1
    # Do not bridge any unobserved period. The following is diagnostic only.
    close = 0
    for i in range(g, min(g + 4, marks)):
        rec = distances(obs, i, other)
        if rec and rec["height"] <= 2.4 and rec["distance"] <= 1.8:
            close += 1
    flight = np.nan
    if view and release:
        flight = np.hypot(view["bx"] - release["bx"], view["by"] - release["by"])
    return dict(
        duration_ms=obs[g][0] - obs[f][0],
        frames=g - f,
        missing=len(slots) - len(covered),
        max_gap=int(np.max(gaps, initial=0)),
        ball_missing=len(slots) - len(available),
        flight_m=flight,
        from_shirt=release.get("nearest", 0),
        from_m=release.get("distance", np.nan),
        opp_m=view.get("distance", np.nan),
        opp_number=view.get("nearest", 0),
        own_m=own.get("distance", np.nan),
        own_number=own.get("nearest", 0),
        height=view.get("height", np.nan),
        near_frames=close,
    )


def inspect():
    a = d.panel(initial=True)
    un = a[~a.known].copy()
    assert len(un) == 2139
    ledger = pd.read_parquet(root() / "parquet/onball")
    grouped = ledger.groupby(["game_id", "period"])
    pending = un.groupby(["game_id", "period"])
    records = []
    for split in SPLITS:
        for game, rows in games(split):
            home = rows[0]["home_team_id"]
            away = rows[0]["away_team_id"]
            for period in (1, 2):
                key = (game, period)
                if key not in pending.groups:
                    continue
                subrows = [r for r in rows if r["period"] == period]
                ll = grouped.get_group(key)
                obs, segment, tags = period_index(subrows, ll)
                marked = np.asarray(sorted(tags))
                for r in pending.get_group(key).itertuples(index=False):
                    f = int(r.release)
                    actor = tags[f]
                    assert actor[4] == "PA" and actor[2] == r.team_id
                    i = np.searchsorted(marked, f, side="right")
                    while i < len(marked) and tags[marked[i]][:4] == actor[:4]:
                        i += 1
                    g = int(marked[i])
                    assert g in obs
                    event = tags[g]
                    next_index = i + 1
                    while next_index < len(marked) and tags[marked[next_index]][:4] == event[:4]:
                        next_index += 1
                    next_mark = int(marked[next_index]) if next_index < len(marked) else g + 4
                    next_team = tags[next_mark][2] if next_mark in tags else ""
                    side = 1 if actor[2] == home else -1
                    evidence = qualities(obs, next_mark, f, g, side, -side)
                    details = ll[(ll["first"] <= g) & (ll["last"] >= g)]
                    sources = details.sample_id.nunique()
                    rec = dict(
                        sample_id=r.sample_id,
                        fold=r.fold,
                        game_id=game,
                        reason=r.reason,
                        release=f,
                        end=g,
                        passer=int(r.passer),
                        direct_clock=segment[f] == segment[g],
                        tag=event[0],
                        code=event[4],
                        who=event[3],
                        team=event[2],
                        own=event[2] == actor[2],
                        opponent=bool(event[2] in (home, away) and event[2] != actor[2]),
                        distinct_id=event[1] != actor[1],
                        same_actor=bool(event[3] and event[3] == actor[3]),
                        sources=sources,
                        last_span=int(details["last"].max() - g),
                        outside_window=not bool((details.sample_id == r.sample_id).any()),
                        next_own=next_team == actor[2],
                        next_same=next_team == event[2],
                        **evidence,
                    )
                    records.append(rec)
                del obs, segment, tags
            if len(records) % 8 < 5:
                print(game, len(records), flush=True)
    tab = pd.DataFrame(records)
    assert len(tab) == len(un) and tab.sample_id.is_unique
    tab.to_parquet(d.out() / "private" / "recovery_evidence.parquet", index=False)
    print(tab.groupby(["reason", "direct_clock", "tag"]).size().to_string(), flush=True)
    print(
        tab.query("reason=='too_soon'")
        .groupby(["code", "opponent"])
        .agg(
            n=("tag", "size"),
            two=("sources", lambda x: (x >= 2).sum()),
            near=("near_frames", lambda x: (x > 0).sum()),
            player=("who", lambda x: x.ne("").sum()),
            new=("distinct_id", "sum"),
        )
        .to_string()
    )
    print(Counter(tab[tab.direct_clock & tab.reason.eq("timeout")].code))


if __name__ == "__main__":
    if sys.argv[1:] == ["inspect"]:
        inspect()
