"""Join the first on-ball annotation to a pass without using the next pass as its end.

The name-to-shirt crosswalk is an offline label aid. Each event contributes at most
one proximity vote. Player IDs, event IDs, elapsed flight and future visibility never
enter either estimator. All times here refer to source frames, not displayed minutes.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from v2_engine.action_lab import FINAL, checksum, clips_path, root
from v2_lakehouse.compact import VISIBLE, unpack

MAX_FLIGHT_MS = 5000
SPLITS = ("valid", "train", "test")


def games(split):
    # Do not assume Spark part numbers are ordered by time.
    parts = []
    for path in clips_path().glob("*.parquet"):
        ids = pq.read_table(path, columns=["sample_id"])["sample_id"]
        if not len(ids):
            continue
        if ids[0].as_py().startswith(split + "_"):
            parts.append((ids[0].as_py(), path))

    def rows():
        prior = ""
        for _, path in sorted(parts):
            for chunk in pq.ParquetFile(path).iter_batches(batch_size=64, use_threads=False):
                for row in chunk.to_pylist():
                    if row["sample_id"] <= prior or row["split"] != split:
                        raise ValueError("Need sample-ordered compact fragments within each split")
                    prior = row["sample_id"]
                    if row["period"] in (1, 2):
                        yield row

    seen = set()
    for game, group in groupby(rows(), key=lambda r: r["game_id"]):
        assert game not in seen
        seen.add(game)
        yield game, list(group)


def period_index(rows, ledger):
    """Collapse duplicates within one half, retaining source-clock and annotation conflicts."""
    obs = {}
    bad = set()
    for row in rows:
        a = unpack(row)
        shirts = np.array([int(s) for s in row["home_jerseys"]] + [-int(s) for s in row["away_jerseys"]])
        slots = np.flatnonzero((a["period_slots"] == row["period"]) & (a["frame_num"] >= 0))
        for slot in slots:
            f = int(a["frame_num"][slot])
            ms = float(a["video_ms"][slot])
            priority = (not a["ball_source"][slot], abs(ms - row["position_ms"]), row["sample_id"])
            before = obs.get(f)
            if before is not None:
                if abs(ms - before[0]) > 1:
                    bad.add(f)
                if priority >= before[1]:
                    continue
            obs[f] = (ms, priority, a, slot, shirts)
    frames = np.array(sorted(obs))
    clocks = np.array([obs[f][0] for f in frames])
    dt = np.diff(clocks)
    cuts = np.cumsum(np.r_[0, (np.diff(frames) != 1) | (dt < 15) | (dt > 60)])
    continuous = dict(zip(frames, cuts))
    tagged = {}
    for r in ledger.itertuples(index=False):
        key = (r.kind, r.event, r.team, r.player, r.code)
        for f in range(r.first, r.last + 1):
            if f in tagged and tagged[f] != key:
                bad.add(f)
            tagged[f] = key
    for f in bad:
        tagged[f] = ("conflict", -1, "", "", "")
    return obs, continuous, tagged


def witness(obs, frame, side):
    """Direct nearest teammate with a gap to the next nearest teammate, if observed."""
    if frame not in obs or not side:
        return None, None, None
    _, _, a, j, shirts = obs[frame]
    ball = a["ball_xyz"][j]
    if not a["ball_source"][j] or ball[2] > 2.4:
        return None, None, None
    d = np.linalg.norm(a["positions"][j] - ball[:2], axis=1)
    d[shirts * side <= 0] = np.inf
    d[~np.isfinite(d)] = np.inf
    idx = d.argmin()
    if d[idx] > 1.8 or a["visibility"][j, idx] != VISIBLE:
        return None, None, None
    gap = float(np.partition(d, 1)[1] - d[idx])
    if gap < 0.35:
        return None, None, None
    return abs(int(shirts[idx])), float(d[idx]), gap


def crosswalk(indices, sides):
    # A long spell and a one-touch pass each contribute at most one vote.
    votes = defaultdict(Counter)
    by_event = {}
    for period, (obs, _, tags) in indices.items():
        best = {}
        for f, (kind, event, team, actor, code) in tags.items():
            if not actor or team not in sides or kind != "OTB" or event < 0 or code == "CH":
                continue
            if not code and f - 1 in tags and tags[f - 1][1] == event:
                continue
            choice, dist, gap = witness(obs, f, sides[team])
            if not choice:
                continue
            rank = (code in ("PA", "CR", "SH"), -dist, gap)
            k = (period, team, actor, event)
            if k not in best or rank > best[k][0]:
                best[k] = (rank, choice)
        for k, (_, shirt) in best.items():
            votes[k[1:3]][shirt] += 1
            by_event[k] = shirt
    # Strict support remains after omitting any one possession. Reject collisions.
    mapping = {}
    for k, table in votes.items():
        top, count = table.most_common(1)[0]
        if count >= 4 and (count - 1) / (sum(table.values()) - 1) >= 0.75:
            mapping[k] = top
    used = Counter((k[0], v) for k, v in mapping.items())
    mapping = {k: v for k, v in mapping.items() if used[k[0], v] == 1}
    check = [(mapping[k[1:3]] == v) for k, v in by_event.items() if k[1:3] in mapping]
    return mapping, {
        "identified": len(mapping),
        "witnessed": len(votes),
        "events": len(check),
        "agreed": sum(check),
    }


def resolve(obs, f, team, actor, sides, mapping):
    nearest, _, _ = witness(obs, f, sides[team])
    shirt = mapping.get((team, actor))
    if shirt is None:
        return nearest, "geometry" if nearest else "unknown"
    if nearest == shirt:
        return shirt, "confirmed"
    return shirt, "disputed" if nearest else "roster"


def initial_direction(a, k, sign, end):
    """Direction of initial ball travel, including passes that never reach another player."""
    j = min(k + 8, end - 1) if end is not None else k + 8
    if j >= len(a["frame_num"]) or j < k + 3:
        return None
    sl = slice(k, j + 1)
    t = np.diff(a["video_ms"][sl]) / 1000
    xyz = a["ball_xyz"][sl]
    src = a["ball_source"][sl]
    if (
        not src[0]
        or not np.all(src == src[0])
        or not np.all(np.diff(a["frame_num"][sl]) == 1)
        or not np.all(a["period_slots"][sl] == a["period_slots"][k])
        or not np.all((t >= 0.015) & (t <= 0.060))
        or not np.all(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) <= 40 * t)
    ):
        return None
    delta = (xyz[-1, :2] - xyz[0, :2]) * sign
    norm = np.linalg.norm(delta)
    if norm < 1.0:
        return None
    return "forward" if delta[0] >= 0.5 * norm else "back" if delta[0] <= -0.5 * norm else "side"


def outcome(row, index, marked, sides, mapping):
    obs, segment, tags = index
    a = unpack(row)
    k = row["anchor"]
    rec = {x: row[x] for x in ("sample_id", "game_id", "period", "action", "team_id", "match_ms")}
    rec["fold"] = "final" if row["game_id"] == FINAL else row["split"]
    rec["outcome"] = "unknown"

    def finish(reason):
        return dict(rec, reason=reason)

    if k is None or row["attack_dir"] not in (1, -1):
        return finish("no_anchor")
    f = int(a["frame_num"][k])
    rec["release"] = f
    if f not in obs or f not in tags:
        return finish("unmatched_release")
    kind, _event, team, player, code = tags[f]
    if (
        team != row["team_id"]
        or code != ("PA" if row["action"] == "PASS" else "CR")
        or team not in sides
    ):
        return finish("release_conflict")
    if kind not in ("OTB", "FIRSTKICKOFF", "SECONDKICKOFF"):
        return finish("release_kind")
    rec["passer"], rec["passer_support"] = resolve(obs, f, team, player, sides, mapping)
    rec["passer_id"] = player
    idx = np.searchsorted(marked, f, side="right")
    while idx < len(marked) and tags[marked[idx]][:4] == tags[f][:4]:
        idx += 1
    g = int(marked[idx]) if idx < len(marked) else None
    rec["direction"] = initial_direction(a, k, row["attack_dir"], k + g - f if g else None)
    if g is None or g not in obs:
        return finish("no_end")
    elapsed = obs[g][0] - obs[f][0]
    if elapsed < 100:
        return finish("too_soon")
    if elapsed > MAX_FLIGHT_MS:
        return finish("timeout")
    if segment[f] != segment[g]:
        return finish("gap")
    k2, eid, other, actor, tag = tags[g]
    rec.update(
        end=g,
        dt_ms=elapsed,
        end_kind=k2,
        end_code=tag,
        target_id=actor,
        cross_clip=bool(g not in a["frame_num"]),
        end_event=eid,
        full_ball=all(obs[z][2]["ball_source"][obs[z][3]] > 0 for z in range(f, g + 1)),
    )
    if k2 == "OUT":
        rec["outcome"] = "out"
        return finish("out")
    if k2 != "OTB" or other not in sides:
        return finish("unclear_first_event")
    if tag == "CH":
        return finish("challenge")
    if other != team:
        rec["outcome"] = "opponent"
        return finish("opponent")
    if actor and actor == player:
        return finish("same_player")
    rec["receiver"], rec["receiver_support"] = resolve(obs, g, other, actor, sides, mapping)
    if rec.get("passer") and rec["receiver"] == rec["passer"]:
        return finish("same_shirt")
    rec["outcome"] = "own"
    return finish("teammate" if rec["receiver"] else "unresolved_shirt")


def make_labels(split, limit=None):
    files = sorted((root() / "parquet/onball").glob(split + "_*.parquet"))
    folder = Path(os.getenv("TRACKING_" + split.upper(), os.environ["TRACKING_FULL"])) / split
    meta = pq.read_table(folder / "metadata.parquet", columns=["shard_name"])
    expected = Counter(split + "_" + Path(name).stem for name in meta["shard_name"].to_pylist())
    if set(expected) != {p.stem for p in files}:
        raise ValueError(f"Need all {len(expected)} verified on-ball fragments for {split}")
    for file in files:
        audit = json.loads(file.with_name("_" + file.stem + ".json").read_text())
        if audit["output"] != checksum(file) or audit["n"] != expected[file.stem]:
            raise ValueError("Invalid on-ball fragment " + file.stem)
    ledger = pq.read_table(files).to_pandas()
    counts, records = [], []
    for game, rows in games(split):
        sides = {rows[0]["home_team_id"]: 1, rows[0]["away_team_id"]: -1}
        assert len(sides) == 2 and all(
            r["home_team_id"] in sides and r["away_team_id"] in sides for r in rows
        )
        indices = {}
        for period in (1, 2):
            ll = ledger[(ledger.game_id == game) & (ledger.period == period)]
            indices[period] = period_index([r for r in rows if r["period"] == period], ll)
        mapping, counts_game = crosswalk(indices, sides)
        counts.append(dict(game_id=game, **counts_game))
        marked = {p: np.asarray(sorted(ix[2])) for p, ix in indices.items()}
        for r in rows:
            p = r["period"]
            if r["action"] in ("PASS", "CROSS") and 0 <= r["match_ms"] - (p - 1) * 2700000 < 2700000:
                records.append(outcome(r, indices[p], marked[p], sides, mapping))
        print(game, counts_game, len(records), flush=True)
        del indices
        if limit and len(counts) == limit:
            break
    table = pd.DataFrame(records)
    print(table.groupby(["action", "reason"]).size(), flush=True)
    assert table.sample_id.is_unique
    if not limit:
        table.to_parquet(root() / f"parquet/labels_{split}.parquet", index=False)
        pd.DataFrame(counts).to_csv(root() / f"checks/crosswalk_{split}.csv", index=False)
    return table


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:] or SPLITS:
        make_labels(split)
