"""One row per historical event with native frame slots and clip-local player identities."""

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from p0_etl.run_p0_etl import (
    align_team_players, deduplicate_clip_frames, normalize_jersey, normalize_team_side,
    parse_ball_coords, parse_json_safe,
)
from scripts.v2_probe_tracking_full import PASS_EVENT_CODES, _pass_release_index

SLOTS = 144
SIDES = ("home", "away")
VISIBLE = 2
VISIBILITY = {"ESTIMATED": 1, "VISIBLE": VISIBLE}
POSITION_GROUP = {"DEF": 1, "MID": 2, "FWD": 3, "GK": 4}
CLOCK = re.compile(r"\s*([1-4])\s*-\s*(\d+):(\d{2})\s*")
SCHEMA = pa.schema([
    ("split", pa.string()), ("sample_id", pa.string()), ("game_id", pa.string()),
    ("period", pa.int32()), ("match_ms", pa.int64()), ("position_ms", pa.int64()),
    ("action", pa.string()), ("team_side", pa.string()), ("anchor", pa.int32()),
    ("last_available_ms", pa.int64()), ("team_observed", pa.string()),
    ("actor_jersey", pa.string()), ("home_jerseys", pa.list_(pa.string())),
    ("away_jerseys", pa.list_(pa.string())), ("frame_num", pa.binary()),
    ("video_ms", pa.binary()), ("period_slots", pa.binary()), ("ball_xyz", pa.binary()),
    ("ball_source", pa.binary()), ("positions", pa.binary()), ("sources", pa.binary()),
    ("roles", pa.binary()), ("visibility", pa.binary()), ("position_group", pa.binary()),
    ("touch", pa.binary()), ("touch_side", pa.binary()), ("home_gk_x", pa.list_(pa.float32())),
    ("away_gk_x", pa.list_(pa.float32())), ("shot_x", pa.float32()),
])
ARRAY_FIELDS = {
    "frame_num": ("<i8", (SLOTS,)), "video_ms": ("<f8", (SLOTS,)),
    "period_slots": ("u1", (SLOTS,)), "ball_xyz": ("<f4", (SLOTS, 3)),
    "ball_source": ("u1", (SLOTS,)), "touch": ("u1", (SLOTS,)),
}


def unpack(row):
    count = len(row["home_jerseys"]) + len(row["away_jerseys"])
    fields = {
        **ARRAY_FIELDS, "positions": ("<f4", (SLOTS, count, 2)),
        "sources": ("u1", (SLOTS, count)), "roles": ("u1", (SLOTS, count)),
    }
    arrays = {key: np.frombuffer(row[key], dtype=dtype).reshape(shape)
              for key, (dtype, shape) in fields.items()}
    # Old compact clips lack these observations. Preserve unknowns on replay.
    for key in ("visibility", "position_group", "touch_side"):
        shape = (SLOTS,) if key == "touch_side" else (SLOTS, count)
        arrays[key] = (np.frombuffer(row[key], dtype="u1").reshape(shape)
                       if row.get(key) is not None else np.zeros(shape, dtype="u1"))
    return arrays


def match_clock(value):
    match = CLOCK.fullmatch(str(value))
    if not match or int(match[3]) >= 60:
        return 0, None
    return int(match[1]), (60 * int(match[2]) + int(match[3])) * 1000


def extract_roles(data, frames, side):
    seen = defaultdict(set)
    for _, _, original, _, _ in frames:
        raw, _ = parse_json_safe(data[f"{side}Players"][original])
        for player in raw if isinstance(raw, list) else ():
            if not isinstance(player, dict):
                continue
            jersey = normalize_jersey(player.get("jerseyNum"))
            group = str(player.get("positionGroup") or "").upper()
            if jersey is not None and group in {"GK", "DEF", "MID", "FWD"}:
                seen[jersey].add(group)
    return {jersey: (None, next(iter(groups))) for jersey, groups in seen.items() if len(groups) == 1}


def nearest_frame(frames, position_ms):
    if position_ms is None:
        return None
    candidates = sorted((abs(frame[4] - position_ms), index) for index, frame in enumerate(frames))
    if not candidates or candidates[0][0] > 150:
        return None
    if len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) <= 1e-6:
        return None
    return candidates[0][1]


def compact_clip(split, payload, data, quality):
    info = payload["metadata"]
    sample = str(payload["id"])
    action = payload["labels"]["action"]["label"]
    size = len(data["frameNum"])
    if size != SLOTS or any(value is None for value in data["tracking_valid"]):
        raise ValueError(f"{split}/{sample}: expected {SLOTS} slots with a defined tracking_valid")
    observed = [i for i, valid in enumerate(data["tracking_valid"]) if valid]
    observed_data = {key: [column[i] for i in observed] for key, column in data.items()}
    retained, duplicates, conflicts, quarantined, _ = deduplicate_clip_frames(observed_data, len(observed))
    frames = sorted(
        ((num, sort, observed[i], period, ms) for num, sort, i, period, ms in retained
         if 1 <= period <= 4 and ms is not None),
        key=lambda frame: frame[2],
    )
    quality.update({"raw_slots": size, "tracked_slots": len(observed), "retained_slots": len(frames),
                    "duplicates": duplicates, "conflicting_numbers": conflicts, "quarantined_slots": quarantined})
    period, clock_ms = match_clock(info.get("game_time"))
    position_ms = int(info["position_ms"]) if info.get("position_ms") is not None else None
    event_frames = [frame for frame in frames if frame[3] == period]
    codes = [data["possession_event_type"][frame[2]] for frame in event_frames]
    if action in PASS_EVENT_CODES:
        index = _pass_release_index(event_frames, codes, position_ms, PASS_EVENT_CODES[action])
    else:
        index = nearest_frame(event_frames, position_ms)
    anchor = None if index is None else event_frames[index][2]
    role_maps = {side: extract_roles(data, frames, side) for side in SIDES}
    players_by_slot = {}
    team_jerseys = {side: set() for side in SIDES}
    gk_x = {side: [] for side in SIDES}
    arrays = {
        "frame_num": np.full(SLOTS, -1, dtype="<i8"),
        "video_ms": np.full(SLOTS, np.nan, dtype="<f8"),
        "period_slots": np.zeros(SLOTS, dtype="u1"),
        "ball_xyz": np.full((SLOTS, 3), np.nan, dtype="<f4"),
        "ball_source": np.zeros(SLOTS, dtype="u1"),
        "touch": np.zeros(SLOTS, dtype="u1"),
        "touch_side": np.zeros(SLOTS, dtype="u1"),
    }
    for number, _, original, frame_period, ms in frames:
        arrays["frame_num"][original] = number
        arrays["video_ms"][original] = ms
        arrays["period_slots"][original] = frame_period
        smooth = data["ballsSmoothed"][original]
        ball, raw = parse_ball_coords(smooth, None), data["balls"][original]
        source = 2 if ball[3] else 0
        if not source:
            ball = parse_ball_coords(smooth, raw)
            source = 1 if ball[3] else 0
        arrays["ball_xyz"][original] = [np.nan if coord is None else coord for coord in ball[:3]]
        arrays["ball_source"][original] = source
        arrays["touch"][original] = bool(data["possession_event_type"][original])
        if arrays["touch"][original] and "home_team" in data:
            arrays["touch_side"][original] = {"1": 1, "0": 2}.get(str(data["home_team"][original]), 0)
        for side in SIDES:
            players, _ = align_team_players(data[f"{side}PlayersSmoothed"][original],
                                            data[f"{side}Players"][original], role_maps[side])
            valid = [p for p in players if p["identity_valid"]]
            quality["invalid_player_observations"] += len(players) - len(valid)
            players_by_slot[original, side] = valid
            team_jerseys[side].update(p["jersey_num"] for p in valid)
            if frame_period == period:
                gk_x[side].extend(p["x"] for p in valid if p["is_gk"] is True)
    jerseys = {side: sorted(team_jerseys[side]) for side in SIDES}
    keys = [(side, jersey) for side in SIDES for jersey in jerseys[side]]
    slot_by_player = {key: i for i, key in enumerate(keys)}
    arrays["positions"] = np.full((SLOTS, len(keys), 2), np.nan, dtype="<f4")
    arrays["sources"] = np.zeros((SLOTS, len(keys)), dtype="u1")
    arrays["roles"] = np.zeros((SLOTS, len(keys)), dtype="u1")
    arrays["visibility"] = np.zeros_like(arrays["roles"])
    arrays["position_group"] = np.zeros_like(arrays["roles"])
    for (original, side), players in players_by_slot.items():
        for player in players:
            column = slot_by_player[side, player["jersey_num"]]
            arrays["positions"][original, column] = (player["x"], player["y"])
            arrays["sources"][original, column] = 2 if player["coord_source"] == "smoothed" else 1
            arrays["roles"][original, column] = {None: 0, False: 1, True: 2}[player["is_gk"]]
            arrays["visibility"][original, column] = VISIBILITY.get(player["visibility"], 0)
            arrays["position_group"][original, column] = POSITION_GROUP.get(player["position_group"], 0)
    quality["visible_observations"] += int((arrays["visibility"] == VISIBLE).sum())
    quality["estimated_observations"] += int((arrays["visibility"] == VISIBILITY["ESTIMATED"]).sum())
    event_side = normalize_team_side(info.get("team"))
    actor_jersey = None
    if anchor is not None and event_side:
        # The native event identifies the actor by name. Recover the jersey only from
        # an explicit actor jersey field when present. The engine can use a proximity proxy.
        if "player_jersey_num" in data:
            actor_jersey = normalize_jersey(data["player_jersey_num"][anchor])
    quality["event_anchor"] += anchor is not None
    shot_x = float(arrays["ball_xyz"][anchor, 0]) if anchor is not None and action in {"SHOT", "GOAL"} else None
    available_ms = max((int(round(frame[4])) for frame in event_frames), default=None)
    team_observed = None if anchor is None else data["team_id"][anchor]
    return {
        "split": split, "sample_id": sample, "game_id": str(info["game_id"]), "period": period,
        "match_ms": clock_ms, "position_ms": position_ms, "action": action, "team_side": event_side,
        "anchor": anchor, "last_available_ms": available_ms,
        "team_observed": str(team_observed).strip() if team_observed is not None else None,
        "actor_jersey": actor_jersey, "home_jerseys": jerseys["home"], "away_jerseys": jerseys["away"],
        "home_gk_x": gk_x["home"], "away_gk_x": gk_x["away"],
        "shot_x": shot_x if shot_x is not None and np.isfinite(shot_x) else None,
        **{name: array.tobytes() for name, array in arrays.items()},
    }


def iter_shard(data_dir, split, shard, game_ids=None, max_clips=None):
    root = Path(data_dir) / split
    meta = pq.read_table(root / "metadata.parquet", columns=["shard_name", "sample_index", "sample_payload"],
                         filters=[("shard_name", "=", shard)])
    pending = {}
    for row in meta.to_pylist():
        payload = json.loads(row["sample_payload"])
        if game_ids is None or str(payload["metadata"]["game_id"]) in game_ids:
            index = int(row["sample_index"])
            if index in pending:
                raise ValueError(f"{split}/{shard}: duplicate metadata sample_index {index}")
            pending[index] = payload
    if max_clips is not None:
        rng = np.random.default_rng(0)
        indices = rng.permutation(sorted(pending))[:max_clips]
        pending = {index: pending[index] for index in indices}
    quality = Counter()
    with tarfile.open(root / "shards" / shard, "r:") as archive:
        for member in archive:
            if not pending:
                break
            prefix, _, extension = member.name.partition(".")
            if extension != "0.parquet" or not prefix.isdigit() or int(prefix) not in pending:
                continue
            with archive.extractfile(member) as stream:
                with pq.ParquetFile(io.BytesIO(stream.read())) as parquet:
                    data = parquet.read(use_threads=False).to_pydict()
            yield compact_clip(split, pending.pop(int(prefix)), data, quality), quality
    if pending:
        raise ValueError(f"{split}/{shard}: missing {len(pending)} clips in TAR")
