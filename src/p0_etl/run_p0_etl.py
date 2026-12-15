#!/usr/bin/env python3
"""Pack 0 (L0): Pure Spark Core RDD ETL Lakehouse Builder.

Strictly implements docs/p0-data-contract.md v1.0:
  - ZERO business metrics (no convex hull, no R, no pressure index, no Pitch Control).
  - Parallel streaming unpack of 19 WebDataset .tar shards via Spark RDD `mapPartitions`.
  - Aligns raw `homePlayers`/`awayPlayers` role fields (`position`, `positionGroup`, `visibility`)
    onto `homePlayersSmoothed`/`awayPlayersSmoothed` by `jerseyNum`, with `coord_source` ('smoothed'/'raw').
  - Handles asymmetric ball JSON (`balls` array vs `ballsSmoothed` object); strict `math.isfinite`
    check; missing/non-finite coords -> NULL (never 0.0); true ground ball z=0.0 preserved.
  - Strict `event_team_side` ('home'/'away'/null; never defaults to 'home').
  - Strict per-frame/per-team `identity_valid` (missing or duplicate `jerseyNum` -> False).
  - Three-level cross-validated half-time attack direction normalization per (game_id, period):
      1) GK median separation: med_gk_home_x * med_gk_away_x < 0 and |diff| > 50.0 m
      2) Half-time flip check: home_attack_dir(p1) == -home_attack_dir(p2) (and p3/p4)
      3) SHOT/GOAL empirical check: median(ball_x * expected_dir) > 0
      4) 180-deg rotation: x_norm = x * event_attack_dir, y_norm = y * event_attack_dir (verified only)
  - Outputs 3 native Parquet + Zstd tables (`events_meta`, `ball_frames`, `player_frames`),
    `quality/data_quality_report.json`, `quality/match_team_summary.csv`, `run_manifest.json`.
  - Supports `--dev-games <N>` (e.g. `--dev-games 3`) writing identical-schema sample to `work/dev_sample/`.

Usage:
  spark-submit src/p0_etl/run_p0_etl.py --dev-games 3
  RUN_ID=20261209_full spark-submit src/p0_etl/run_p0_etl.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import statistics
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.spark_utils import (
    build_spark,
    get_data_dir,
    get_output_root,
    to_file_uri,
    write_run_manifest,
)

try:
    from pyspark import StorageLevel
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        FloatType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
    )
    _HAS_PYSPARK = True
except ImportError:  # pragma: no cover - allows pure-Python unit tests without PySpark
    _HAS_PYSPARK = False
    StorageLevel = None  # type: ignore[assignment]
    Window = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


# =============================================================================
# Pure-Python Parsing & Validation Kernels (unit-tested in tests/test_p0_etl.py)
# =============================================================================


_FLOAT32_MAX = 3.4028234663852886e38


def to_finite_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
        return fv if (math.isfinite(fv) and abs(fv) <= _FLOAT32_MAX) else None
    except (TypeError, ValueError):
        return None


def normalize_team_side(raw: Any) -> Optional[str]:
    """Only 'home' or 'away' are valid; missing or invalid returns None (strictly NULL)."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    return s if s in ("home", "away") else None


def normalize_jersey(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "none":
        return None
    return s


def parse_json_safe(raw: Any) -> Tuple[Any, Optional[str]]:
    """Parse JSON string safely; return (parsed_obj, error_tag_or_None)."""
    if raw is None:
        return None, None
    if isinstance(raw, (dict, list)):
        return raw, None
    if not isinstance(raw, str):
        return None, "non_string_json"
    s = raw.strip()
    if not s:
        return None, None
    try:
        return json.loads(s), None
    except Exception:
        return None, "json_decode_error"


def parse_ball_coords(
    balls_smoothed_raw: Any, balls_raw: Any
) -> Tuple[Optional[float], Optional[float], Optional[float], bool, bool, Optional[str]]:
    """Parse asymmetric ball JSON (`ballsSmoothed` object OR `balls` list).

    Per PR #8 p0-data-contract.md §1.2:
    - Prefer unique object with finite (x, y) in smoothed; fallback to unique object in raw.
    - If a list contains >1 distinct candidate with finite (x, y), record conflict & discard that source.
    - x, y, z are extracted from the same chosen object; if no valid xy, keep z only from a unique unambiguous object.
    - Returns (ball_x, ball_y, ball_z, ball_xy_valid, ball_z_valid, err_tag).
    """
    err_tag = None

    def _extract_unique(obj: Any) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
        if isinstance(obj, dict):
            return (
                to_finite_float(obj.get("x")),
                to_finite_float(obj.get("y")),
                to_finite_float(obj.get("z")),
                None,
            )
        if isinstance(obj, list):
            xy_cands = []
            z_only_cands = []
            for item in obj:
                if not isinstance(item, dict):
                    continue
                x = to_finite_float(item.get("x"))
                y = to_finite_float(item.get("y"))
                z = to_finite_float(item.get("z"))
                if x is not None and y is not None:
                    xy_cands.append((x, y, z))
                elif z is not None:
                    z_only_cands.append(z)
            if len(xy_cands) == 1:
                return xy_cands[0][0], xy_cands[0][1], xy_cands[0][2], None
            if len(xy_cands) > 1:
                return None, None, None, "ball_multi_candidate_conflict"
            if len(z_only_cands) == 1:
                return None, None, z_only_cands[0], None
            if len(z_only_cands) > 1:
                return None, None, None, "ball_multi_candidate_conflict"
        return None, None, None, None

    s_obj, s_err = parse_json_safe(balls_smoothed_raw)
    if s_err:
        err_tag = s_err
    bx, by, bz, s_conf = _extract_unique(s_obj)
    if s_conf and err_tag is None:
        err_tag = s_conf

    if bx is None or by is None:
        r_obj, r_err = parse_json_safe(balls_raw)
        if r_err and err_tag is None:
            err_tag = r_err
        rx, ry, rz, r_conf = _extract_unique(r_obj)
        if r_conf and err_tag is None:
            err_tag = r_conf
        if rx is not None and ry is not None:
            bx, by, bz = rx, ry, rz
        elif bz is None and rz is not None:
            bz = rz

    xy_valid = (bx is not None) and (by is not None)
    if not xy_valid:
        bx, by = None, None
    z_valid = bz is not None
    return bx, by, bz, xy_valid, z_valid, err_tag


def align_team_players(
    smoothed_raw: Any,
    raw_players_raw: Any,
    clip_role_map: Optional[Dict[str, Tuple[Optional[str], Optional[str]]]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Align raw player roles (`position`, `positionGroup`, `visibility`) onto smoothed coords.

    - Matches by normalized `jerseyNum` within the frame, falling back to `clip_role_map`
      (same team & jersey within the 4.5s clip) when raw frame omits role metadata.
    - Falls back to finite raw coordinates (`coord_source='raw'`) when smoothed is missing.
    - Marks `identity_valid = False` for any row with missing or duplicate `jerseyNum` in this
      frame & team (does NOT silently drop or fabricate array-index IDs).
    """
    err_tag = None
    s_obj, s_err = parse_json_safe(smoothed_raw)
    if s_err:
        err_tag = s_err
    r_obj, r_err = parse_json_safe(raw_players_raw)
    if r_err and err_tag is None:
        err_tag = r_err

    s_list = s_obj if isinstance(s_obj, list) else []
    r_list = r_obj if isinstance(r_obj, list) else []

    # Count jersey_num separately on raw and smoothed sides (PR #8 §1.1: ban join if duplicated on EITHER side)
    raw_by_jersey: Dict[str, dict] = {}
    raw_jersey_counts: Counter = Counter()
    for rp in r_list:
        if not isinstance(rp, dict):
            continue
        jn = normalize_jersey(rp.get("jerseyNum"))
        if jn is not None:
            raw_jersey_counts[jn] += 1
            if jn not in raw_by_jersey:
                raw_by_jersey[jn] = rp

    sm_jersey_counts: Counter = Counter()
    for sp in s_list:
        if not isinstance(sp, dict):
            continue
        jn = normalize_jersey(sp.get("jerseyNum"))
        if jn is not None:
            sm_jersey_counts[jn] += 1

    dup_jerseys: Set[str] = {
        jn for jn in (set(raw_jersey_counts) | set(sm_jersey_counts))
        if raw_jersey_counts[jn] > 1 or sm_jersey_counts[jn] > 1
    }

    combined: List[Dict[str, Any]] = []
    seen_unique_in_smoothed: Set[str] = set()

    # 1. Process smoothed entries first
    for sp in s_list:
        if not isinstance(sp, dict):
            continue
        jn = normalize_jersey(sp.get("jerseyNum"))
        sx = to_finite_float(sp.get("x"))
        sy = to_finite_float(sp.get("y"))
        can_join_raw = (jn is not None) and (jn not in dup_jerseys) and (raw_jersey_counts[jn] == 1)
        raw_match = raw_by_jersey.get(jn) if can_join_raw else None

        coord_source = "smoothed"
        x, y = sx, sy
        if x is None or y is None:
            if raw_match is not None:
                rx = to_finite_float(raw_match.get("x"))
                ry = to_finite_float(raw_match.get("y"))
                if rx is not None and ry is not None:
                    x, y = rx, ry
                    coord_source = "raw"
        if x is None or y is None:
            continue

        if jn is not None and jn not in dup_jerseys:
            seen_unique_in_smoothed.add(jn)

        pos = (raw_match.get("position") if raw_match else None) or sp.get("position")
        pg = (raw_match.get("positionGroup") if raw_match else None) or sp.get("positionGroup")
        if (pos is None or pg is None) and clip_role_map and jn is not None and jn not in dup_jerseys and jn in clip_role_map:
            c_pos, c_pg = clip_role_map[jn]
            pos = pos or c_pos
            pg = pg or c_pg
        vis = (raw_match.get("visibility") if raw_match else None) or sp.get("visibility")

        pos_s = str(pos).strip() if pos is not None and str(pos).strip() else None
        pg_s = str(pg).strip().upper() if pg is not None and str(pg).strip() else None
        if pg_s not in ("GK", "DEF", "MID", "FWD"):
            pg_s = None
        vis_s = str(vis).strip() if vis is not None and str(vis).strip() else None
        is_gk = (pg_s == "GK") if pg_s is not None else None

        combined.append(
            {
                "jersey_num": jn,
                "position": pos_s,
                "position_group": pg_s,
                "is_gk": is_gk,
                "visibility": vis_s,
                "x": x,
                "y": y,
                "coord_source": coord_source,
            }
        )

    # 2. Fallback: raw players not already uniquely matched from smoothed (keep finite raw rows for dup groups too)
    for rp in r_list:
        if not isinstance(rp, dict):
            continue
        jn = normalize_jersey(rp.get("jerseyNum"))
        if jn is not None and jn in seen_unique_in_smoothed:
            continue
        rx = to_finite_float(rp.get("x"))
        ry = to_finite_float(rp.get("y"))
        if rx is None or ry is None:
            continue
        pos = rp.get("position")
        pg = rp.get("positionGroup")
        vis = rp.get("visibility")
        pos_s = str(pos).strip() if pos is not None and str(pos).strip() else None
        pg_s = str(pg).strip().upper() if pg is not None and str(pg).strip() else None
        if pg_s not in ("GK", "DEF", "MID", "FWD"):
            pg_s = None
        vis_s = str(vis).strip() if vis is not None and str(vis).strip() else None
        is_gk = (pg_s == "GK") if pg_s is not None else None

        combined.append(
            {
                "jersey_num": jn,
                "position": pos_s,
                "position_group": pg_s,
                "is_gk": is_gk,
                "visibility": vis_s,
                "x": rx,
                "y": ry,
                "coord_source": "raw",
            }
        )

    # 3. Mark identity_valid strictly: non-null jersey_num AND not duplicated on either source or combined
    j_counts = Counter(row["jersey_num"] for row in combined if row["jersey_num"] is not None)
    for row in combined:
        jn = row["jersey_num"]
        row["identity_valid"] = (jn is not None) and (jn not in dup_jerseys) and (j_counts[jn] == 1)

    return combined, err_tag


def resolve_attack_directions(
    gk_medians: Dict[Tuple[str, int], Tuple[Optional[float], Optional[float]]],
    shot_ball_x: Dict[Tuple[str, int, str], List[float]],
) -> Dict[Tuple[str, int], Tuple[Optional[int], str]]:
    """Three-level cross-validated half-time attack direction normalization (PR #8 §4).

    Each check reports pass / fail / not_available:
      1) GK median separation: med_gk_home_x * med_gk_away_x < 0 and |diff| > 50.0 m (missing -> failed_gk)
      2) Half-time flip check: p1 vs p2 (and p3 vs p4) when both have valid GK candidates
      3) SHOT / GOAL ball_x check on aligned event frames: at least one side testable & all testable sides > 0
    Final status:
      - First failure in order (gk -> half_flip -> shot_check) -> failed_* with dir=None
      - GK pass & both auxiliary checks pass -> 'verified' with dir=+1/-1
      - GK pass & any auxiliary check not_available (with all available checks passing) -> 'provisional' with dir=None
    """
    candidates: Dict[Tuple[str, int], Optional[int]] = {}
    gk_state: Dict[Tuple[str, int], str] = {}
    flip_state: Dict[Tuple[str, int], str] = {}
    shot_state: Dict[Tuple[str, int], str] = {}

    # Level 1: Primary GK median separation
    for key, (mh, ma) in gk_medians.items():
        if mh is None or ma is None or not math.isfinite(mh) or not math.isfinite(ma):
            candidates[key] = None
            gk_state[key] = "fail"
        elif (mh * ma < 0.0) and (abs(mh - ma) > 50.0):
            candidates[key] = 1 if mh < 0.0 else -1
            gk_state[key] = "pass"
        else:
            candidates[key] = None
            gk_state[key] = "fail"
        flip_state[key] = "not_available"
        shot_state[key] = "not_available"

    # Level 2: Half-time flip check (p1 vs p2, p3 vs p4)
    by_game: Dict[str, Dict[int, Optional[int]]] = defaultdict(dict)
    for (gid, per), d in candidates.items():
        by_game[gid][per] = d

    for gid, pmap in by_game.items():
        for p_a, p_b in ((1, 2), (3, 4)):
            if p_a in pmap and p_b in pmap:
                da, db = pmap[p_a], pmap[p_b]
                if da is not None and db is not None:
                    st = "pass" if (da == -db) else "fail"
                    flip_state[(gid, p_a)] = st
                    flip_state[(gid, p_b)] = st

    # Level 3: SHOT / GOAL ball_x empirical endorsement
    for (gid, per), d_home in candidates.items():
        if d_home is None:
            continue
        tested = 0
        failed = False
        for side, expected_dir in (("home", d_home), ("away", -d_home)):
            xs = shot_ball_x.get((gid, per, side), [])
            if xs:
                tested += 1
                med_proj = statistics.median([x * expected_dir for x in xs])
                if med_proj <= 0.0:
                    failed = True
        if tested == 0:
            shot_state[(gid, per)] = "not_available"
        else:
            shot_state[(gid, per)] = "fail" if failed else "pass"

    out: Dict[Tuple[str, int], Tuple[Optional[int], str]] = {}
    for key in gk_medians:
        if gk_state[key] != "pass":
            out[key] = (None, "failed_gk")
        elif flip_state[key] == "fail":
            out[key] = (None, "failed_half_flip")
        elif shot_state[key] == "fail":
            out[key] = (None, "failed_shot_check")
        elif flip_state[key] == "pass" and shot_state[key] == "pass":
            out[key] = (candidates[key], "verified")
        else:
            # Auxiliary check missing -> provisional, canonical direction stays NULL
            out[key] = (None, "provisional")
    return out


def rotate_180(
    x: Optional[float], y: Optional[float], event_attack_dir: Optional[int]
) -> Tuple[Optional[float], Optional[float]]:
    """180-degree coordinate rotation preserving handedness; returns (None, None) if dir or coord is None."""
    if x is None or y is None or event_attack_dir is None:
        return None, None
    return float(x) * int(event_attack_dir), float(y) * int(event_attack_dir)


def resolve_canonical_team_ids(
    observations: List[Tuple[str, str, Optional[str]]]
) -> Dict[Tuple[str, str], str]:
    """Resolve canonical (game_id, team_side) -> majority event_team_id per match.

    Eliminates per-frame actor attribution noise (e.g. OUT/TACKLE clips where an adjacent frame
    carries the opponent's team_id or null).
    """
    counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for gid, side, tid in observations:
        if side in ("home", "away") and tid is not None and str(tid).strip() and str(tid).strip() != "-1":
            counts[(str(gid), side)][str(tid).strip()] += 1
    return {k: cnt.most_common(1)[0][0] for k, cnt in counts.items() if cnt}


def _canonical_json_val(raw_val: Any) -> Any:
    """Normalize JSON strings/objects for content-equivalence comparison across duplicate frame_num rows."""
    if raw_val is None:
        return None
    if isinstance(raw_val, (bytes, bytearray)):
        raw_val = raw_val.decode("utf-8", errors="replace")
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if not s:
            return ""
        try:
            parsed = json.loads(s)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            return s
    if isinstance(raw_val, (dict, list)):
        try:
            return json.dumps(raw_val, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            return str(raw_val)
    return raw_val


def _frame_content_fingerprint(data: Dict[str, List[Any]], idx: int, per_i: int, vtime: Optional[float]) -> Tuple[Any, ...]:
    """Build a canonical content fingerprint for row `idx` of a clip's raw tracking dict."""
    def _get(col: str) -> Any:
        arr = data.get(col)
        return arr[idx] if arr is not None else None

    pn = _get("player_name")
    tid = _get("team_id")
    return (
        per_i,
        vtime,
        _canonical_json_val(_get("balls")),
        _canonical_json_val(_get("ballsSmoothed")),
        _canonical_json_val(_get("homePlayers")),
        _canonical_json_val(_get("homePlayersSmoothed")),
        _canonical_json_val(_get("awayPlayers")),
        _canonical_json_val(_get("awayPlayersSmoothed")),
        str(pn).strip() if pn is not None else None,
        str(tid).strip() if tid is not None else None,
    )


def deduplicate_clip_frames(
    data: Dict[str, List[Any]],
    n_raw: int,
) -> Tuple[List[Tuple[int, float, int, int, Optional[float]]], int, int, int, List[int]]:
    """Deduplicate clip frames by source `frameNum` per docs/p0-data-contract.md §4.1.

    - Identical duplicate rows for the same `frame_num` collapse to 1 row (`duplicate_dropped += len - 1`).
    - Conflicting rows for the same `frame_num` quarantine ALL rows of that `frame_num`
      (`conflict_fnums += 1`, `conflict_rows_quarantined += len`) and record the gap.
    - Retained rows are sorted by `(frame_num, video_time_ms)`.
    """
    grouped: Dict[int, List[Tuple[int, float, int, int, Optional[float]]]] = defaultdict(list)
    fnums = data["frameNum"]
    vtimes = data["videoTimeMs"]
    periods = data["period"]

    for i in range(n_raw):
        fnum = fnums[i]
        if fnum is None:
            continue
        fnum_i = int(fnum)
        vtime = to_finite_float(vtimes[i])
        per = periods[i]
        per_i = int(per) if per is not None else 0
        grouped[fnum_i].append((fnum_i, vtime if vtime is not None else -1.0, i, per_i, vtime))

    dedup_rows: List[Tuple[int, float, int, int, Optional[float]]] = []
    duplicate_dropped = 0
    conflict_fnums = 0
    conflict_rows_quarantined = 0
    conflict_frame_nums: List[int] = []

    for fnum_i in sorted(grouped.keys()):
        group = grouped[fnum_i]
        if len(group) == 1:
            dedup_rows.append(group[0])
            continue
        fingerprints = {
            _frame_content_fingerprint(data, row[2], row[3], row[4])
            for row in group
        }
        if len(fingerprints) == 1:
            group.sort(key=lambda t: (t[0], t[1], t[2]))
            dedup_rows.append(group[0])
            duplicate_dropped += len(group) - 1
        else:
            conflict_fnums += 1
            conflict_rows_quarantined += len(group)
            conflict_frame_nums.append(fnum_i)

    dedup_rows.sort(key=lambda t: (t[0], t[1]))
    return dedup_rows, duplicate_dropped, conflict_fnums, conflict_rows_quarantined, conflict_frame_nums


# =============================================================================
# Spark Schemas (Exact Match to docs/p0-data-contract.md §3)
# =============================================================================

if _HAS_PYSPARK:
    EVENTS_RAW_SCHEMA = StructType(
        [
            StructField("split", StringType(), False),
            StructField("sample_id", StringType(), False),
            StructField("game_id", StringType(), False),
            StructField("period", IntegerType(), False),
            StructField("position_ms", LongType(), True),
            StructField("game_time", StringType(), True),
            StructField("action_label", StringType(), False),
            StructField("event_team_side", StringType(), True),
            StructField("event_actor_name", StringType(), True),
            StructField("event_team_id", StringType(), True),
            StructField("n_frames_raw", IntegerType(), False),
            StructField("n_frames_valid", IntegerType(), False),
            StructField("ball_valid_frames", IntegerType(), False),
            StructField("event_frame_idx", IntegerType(), True),
        ]
    )

    BALL_RAW_SCHEMA = StructType(
        [
            StructField("split", StringType(), False),
            StructField("sample_id", StringType(), False),
            StructField("game_id", StringType(), False),
            StructField("period", IntegerType(), False),
            StructField("frame_idx", IntegerType(), False),
            StructField("frame_num", IntegerType(), False),
            StructField("video_time_ms", DoubleType(), True),
            StructField("dt_prev_s", DoubleType(), True),
            StructField("ball_x", FloatType(), True),
            StructField("ball_y", FloatType(), True),
            StructField("ball_z", FloatType(), True),
            StructField("ball_xy_valid", BooleanType(), False),
            StructField("ball_z_valid", BooleanType(), False),
        ]
    )

    PLAYER_RAW_SCHEMA = StructType(
        [
            StructField("split", StringType(), False),
            StructField("sample_id", StringType(), False),
            StructField("game_id", StringType(), False),
            StructField("period", IntegerType(), False),
            StructField("frame_idx", IntegerType(), False),
            StructField("video_time_ms", DoubleType(), True),
            StructField("team_side", StringType(), False),
            StructField("jersey_num", StringType(), True),
            StructField("position", StringType(), True),
            StructField("position_group", StringType(), True),
            StructField("is_gk", BooleanType(), True),
            StructField("visibility", StringType(), True),
            StructField("x", FloatType(), False),
            StructField("y", FloatType(), False),
            StructField("identity_valid", BooleanType(), False),
            StructField("coord_source", StringType(), False),
        ]
    )
else:  # pragma: no cover
    EVENTS_RAW_SCHEMA = None
    BALL_RAW_SCHEMA = None
    PLAYER_RAW_SCHEMA = None


def _parse_tar_partition(
    shard_items: Iterator[Tuple[str, str]],
    allowed_games: Optional[Set[str]] = None,
) -> Iterator[Tuple[str, Any]]:
    """RDD mapPartitions worker emitting tagged tuples:
      ('E', event_row)
      ('B', ball_row)
      ('P', player_row)
      ('Q', quality_dict)
    """
    import pyarrow.parquet as pq

    cols_needed = [
        "videoTimeMs",
        "frameNum",
        "period",
        "player_name",
        "team_id",
        "homePlayers",
        "homePlayersSmoothed",
        "awayPlayers",
        "awayPlayersSmoothed",
        "balls",
        "ballsSmoothed",
    ]

    for split_name, tar_path in shard_items:
        shard_base = os.path.basename(tar_path)
        q: Dict[str, Any] = {
            "shards_read": 1,
            "clips_json_ok": 0,
            "clips_json_err": 0,
            "clips_parquet_ok": 0,
            "clips_parquet_err": 0,
            "clips_missing_meta": 0,
            "clips_skipped_dev_filter": 0,
            "clips_empty_frames": 0,
            "frames_raw_total": 0,
            "frames_valid_total": 0,
            "frames_duplicate_dropped": 0,
            "frames_conflict_fnums": 0,
            "frames_conflict_quarantined": 0,
            "ball_json_errors": 0,
            "player_json_errors": 0,
            "error_samples": [],
        }

        def _log_err(sample_id: str, err_type: str):
            if len(q["error_samples"]) < 20:
                q["error_samples"].append(
                    {"shard": shard_base, "sample_id": sample_id, "error": err_type}
                )

        meta_by_prefix: Dict[str, dict] = {}
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                if name.endswith(".json"):
                    prefix = name[:-5]
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        try:
                            meta_by_prefix[prefix] = json.loads(fobj.read().decode("utf-8"))
                            q["clips_json_ok"] += 1
                        except Exception:
                            q["clips_json_err"] += 1
                            _log_err(f"{split_name}_{prefix}", "meta_json_decode_error")
                elif name.endswith(".0.parquet"):
                    prefix = name[:-10]
                    meta = meta_by_prefix.pop(prefix, None)
                    if meta is None:
                        q["clips_missing_meta"] += 1
                        sample_id = f"{split_name}_{prefix}"
                        _log_err(sample_id, "missing_meta_json")
                        action_label = "UNKNOWN"
                        game_id = "UNKNOWN"
                        game_time = None
                        position_ms = None
                        event_team_side = None
                    else:
                        sample_id = str(meta.get("id") or f"{split_name}_{prefix}")
                        action_label = str(
                            meta.get("labels", {}).get("action", {}).get("label") or "UNKNOWN"
                        )
                        m_info = meta.get("metadata", {}) or {}
                        game_id = str(m_info.get("game_id")) if m_info.get("game_id") is not None else "UNKNOWN"
                        game_time = str(m_info.get("game_time")) if m_info.get("game_time") is not None else None
                        raw_pms = m_info.get("position_ms")
                        try:
                            position_ms = int(raw_pms) if raw_pms is not None else None
                        except (TypeError, ValueError):
                            position_ms = None
                        event_team_side = normalize_team_side(m_info.get("team"))

                    if allowed_games is not None and game_id not in allowed_games:
                        q["clips_skipped_dev_filter"] += 1
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        q["clips_parquet_err"] += 1
                        _log_err(sample_id, "tar_extract_none")
                        continue
                    try:
                        tbl = pq.read_table(io.BytesIO(fobj.read()), columns=cols_needed)
                        q["clips_parquet_ok"] += 1
                    except Exception:
                        q["clips_parquet_err"] += 1
                        _log_err(sample_id, "parquet_read_error")
                        continue

                    data = tbl.to_pydict()
                    n_raw = tbl.num_rows
                    q["frames_raw_total"] += n_raw
                    if n_raw == 0:
                        q["clips_empty_frames"] += 1
                        _log_err(sample_id, "empty_parquet_clip")
                        continue

                    # Sort & deduplicate frames by source frame_num per docs/p0-data-contract.md §4.1:
                    # identical duplicates collapse & count; conflicting frame_num rows are quarantined.
                    (
                        dedup_rows,
                        dup_dropped,
                        conflict_fnums,
                        conflict_rows,
                        conflict_fnum_list,
                    ) = deduplicate_clip_frames(data, n_raw)
                    q["frames_duplicate_dropped"] += dup_dropped
                    q["frames_conflict_fnums"] += conflict_fnums
                    q["frames_conflict_quarantined"] += conflict_rows
                    for cfnum in conflict_fnum_list:
                        _log_err(sample_id, f"frame_conflict_quarantined:frame_num={cfnum}")

                    n_valid = len(dedup_rows)
                    if n_valid == 0:
                        q["clips_empty_frames"] += 1
                        _log_err(sample_id, "no_valid_frame_num")
                        continue

                    q["frames_valid_total"] += n_valid

                    # Determine clip-level period, event_frame_idx (closest to position_ms), actor, team_id
                    periods = [r[3] for r in dedup_rows if r[3] > 0]
                    clip_period = Counter(periods).most_common(1)[0][0] if periods else 0

                    event_frame_idx: Optional[int] = None
                    if position_ms is not None:
                        best_diff = float("inf")
                        best_idxs: List[int] = []
                        for fidx, r in enumerate(dedup_rows):
                            vt = r[4]
                            if vt is not None:
                                diff = abs(vt - float(position_ms))
                                if diff < best_diff - 1e-6:
                                    best_diff = diff
                                    best_idxs = [fidx]
                                elif abs(diff - best_diff) <= 1e-6:
                                    best_idxs.append(fidx)
                        # PR #8 §3: strict unique nearest frame within 0.15 s (150 ms) tolerance
                        if len(best_idxs) == 1 and best_diff <= 150.0:
                            event_frame_idx = int(best_idxs[0])

                    # Extract event_actor_name (prefer event_frame_idx) and event_team_id (ONLY at event_frame_idx
                    # to avoid picking up opponent team_id from adjacent frames; match-level canonical lookup fills nulls)
                    actor_name: Optional[str] = None
                    team_id_val: Optional[str] = None
                    if event_frame_idx is not None:
                        ev_orig_i = dedup_rows[event_frame_idx][2]
                        pn = data["player_name"][ev_orig_i]
                        if pn is not None and str(pn).strip():
                            actor_name = str(pn).strip()
                        tid = data["team_id"][ev_orig_i]
                        if tid is not None and str(tid).strip() and str(tid).strip() != "-1":
                            team_id_val = str(tid).strip()
                    if actor_name is None:
                        for fidx in range(n_valid):
                            orig_i = dedup_rows[fidx][2]
                            pn = data["player_name"][orig_i]
                            if pn is not None and str(pn).strip():
                                actor_name = str(pn).strip()
                                break

                    # Build clip-level (team_side, jersey_num) -> (position, positionGroup) lookup
                    # so frames where raw homePlayers/awayPlayers is empty still retain exact roles!
                    clip_roles: Dict[str, Dict[str, Tuple[Optional[str], Optional[str]]]] = {
                        "home": {},
                        "away": {},
                    }
                    for _, _, orig_i, _, _ in dedup_rows:
                        for side_name, raw_col in (("home", "homePlayers"), ("away", "awayPlayers")):
                            r_obj, _ = parse_json_safe(data[raw_col][orig_i])
                            if not isinstance(r_obj, list):
                                continue
                            for rp in r_obj:
                                if not isinstance(rp, dict):
                                    continue
                                jn = normalize_jersey(rp.get("jerseyNum"))
                                if jn is None or jn in clip_roles[side_name]:
                                    continue
                                rpos = rp.get("position")
                                rpg = rp.get("positionGroup")
                                if rpos or rpg:
                                    clip_roles[side_name][jn] = (
                                        str(rpos).strip() if rpos else None,
                                        str(rpg).strip().upper() if rpg else None,
                                    )

                    prev_vtime: Optional[float] = None
                    prev_per: Optional[int] = None
                    ball_valid_cnt = 0

                    for fidx, (fnum, _, orig_i, per_i, vtime) in enumerate(dedup_rows):
                        dt_prev_s: Optional[float] = None
                        if (
                            fidx > 0
                            and vtime is not None
                            and prev_vtime is not None
                            and per_i == prev_per
                        ):
                            dt = (vtime - prev_vtime) / 1000.0
                            if dt > 0.0:
                                dt_prev_s = float(dt)
                        prev_vtime = vtime
                        prev_per = per_i

                        bx, by, bz, xy_ok, z_ok, b_err = parse_ball_coords(
                            data["ballsSmoothed"][orig_i], data["balls"][orig_i]
                        )
                        if b_err:
                            q["ball_json_errors"] += 1
                            _log_err(sample_id, b_err)
                        if xy_ok:
                            ball_valid_cnt += 1

                        yield (
                            "B",
                            (
                                split_name,
                                sample_id,
                                game_id,
                                int(per_i),
                                int(fidx),
                                int(fnum),
                                vtime,
                                dt_prev_s,
                                float(bx) if bx is not None else None,
                                float(by) if by is not None else None,
                                float(bz) if bz is not None else None,
                                bool(xy_ok),
                                bool(z_ok),
                            ),
                        )

                        for side_name, sm_col, raw_col in (
                            ("home", "homePlayersSmoothed", "homePlayers"),
                            ("away", "awayPlayersSmoothed", "awayPlayers"),
                        ):
                            p_rows, p_err = align_team_players(
                                data[sm_col][orig_i], data[raw_col][orig_i], clip_roles[side_name]
                            )
                            if p_err:
                                q["player_json_errors"] += 1
                                _log_err(sample_id, p_err)
                            for pr in p_rows:
                                yield (
                                    "P",
                                    (
                                        split_name,
                                        sample_id,
                                        game_id,
                                        int(per_i),
                                        int(fidx),
                                        vtime,
                                        side_name,
                                        pr["jersey_num"],
                                        pr["position"],
                                        pr["position_group"],
                                        pr["is_gk"],
                                        pr["visibility"],
                                        float(pr["x"]),
                                        float(pr["y"]),
                                        bool(pr["identity_valid"]),
                                        pr["coord_source"],
                                    ),
                                )

                    yield (
                        "E",
                        (
                            split_name,
                            sample_id,
                            game_id,
                            int(clip_period),
                            position_ms,
                            game_time,
                            action_label,
                            event_team_side,
                            actor_name,
                            team_id_val,
                            int(n_raw),
                            int(n_valid),
                            int(ball_valid_cnt),
                            event_frame_idx,
                        ),
                    )

        yield ("Q", q)


def discover_dev_games(spark, data_dir: Path, splits: List[str], n_games: int) -> Set[str]:
    """Deterministically pick the first N distinct game_ids from metadata.parquet."""
    gids: Set[str] = set()
    for sp in splits:
        p = data_dir / sp / "metadata.parquet"
        if not p.is_file():
            continue
        df = spark.read.parquet(to_file_uri(p)).select(
            F.get_json_object("sample_payload", "$.metadata.game_id").alias("game_id")
        ).distinct().orderBy("game_id")
        for r in df.collect():
            if r["game_id"]:
                gids.add(str(r["game_id"]))
                if len(gids) >= n_games:
                    return gids
    return gids


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack 0 (L0): Pure Spark Core RDD ETL")
    parser.add_argument("--splits", default="train,valid,test")
    parser.add_argument(
        "--dev-games",
        type=int,
        default=0,
        help="Dev sample mode: process only first N games -> work/dev_sample/ (0 = full 64 matches)",
    )
    parser.add_argument("--run-id", default=None, help="Override RUN_ID")
    args = parser.parse_args()

    t0 = time.time()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    data_dir = get_data_dir()
    out_root, run_id = get_output_root(dev_games=args.dev_games, run_id=args.run_id)
    parquet_dir = out_root / "parquet"
    qual_dir = out_root / "quality"

    spark = build_spark(f"WC2022_Pack0_ETL_{run_id}")
    sc = spark.sparkContext

    # Count raw metadata.parquet rows for reconciliation
    meta_file_counts: Dict[str, int] = {}
    for sp in splits:
        mp = data_dir / sp / "metadata.parquet"
        if mp.is_file():
            meta_file_counts[sp] = spark.read.parquet(to_file_uri(mp)).count()

    allowed_games: Optional[Set[str]] = None
    if args.dev_games > 0:
        allowed_games = discover_dev_games(spark, data_dir, splits, args.dev_games)
        print(f"[Pack 0] DEV SAMPLE MODE (--dev-games {args.dev_games}): games={sorted(allowed_games)}")

    shard_tasks: List[Tuple[str, str]] = []
    for sp in splits:
        sdir = data_dir / sp / "shards"
        if sdir.is_dir():
            for tp in sorted(sdir.glob("*.tar")):
                shard_tasks.append((sp, str(tp)))
    if not shard_tasks:
        print(f"[ERROR] No .tar shards found under {data_dir}")
        spark.stop()
        return 1

    print(f"[Pack 0] Streaming {len(shard_tasks)} .tar shards -> {out_root}")
    bc_games = sc.broadcast(allowed_games)
    tagged_rdd = (
        sc.parallelize(shard_tasks, numSlices=len(shard_tasks))
        .mapPartitions(lambda it: _parse_tar_partition(it, bc_games.value))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # 1. Quality counters aggregation
    q_list = tagged_rdd.filter(lambda x: x[0] == "Q").map(lambda x: x[1]).collect()
    q_totals: Dict[str, Any] = defaultdict(int)
    err_samples: List[dict] = []
    for qd in q_list:
        for k, v in qd.items():
            if k == "error_samples":
                err_samples.extend(v)
            else:
                q_totals[k] += int(v)

    events_raw = spark.createDataFrame(
        tagged_rdd.filter(lambda x: x[0] == "E").map(lambda x: x[1]), schema=EVENTS_RAW_SCHEMA
    ).persist(StorageLevel.MEMORY_AND_DISK)
    ball_raw = spark.createDataFrame(
        tagged_rdd.filter(lambda x: x[0] == "B").map(lambda x: x[1]), schema=BALL_RAW_SCHEMA
    ).persist(StorageLevel.MEMORY_AND_DISK)
    player_raw = spark.createDataFrame(
        tagged_rdd.filter(lambda x: x[0] == "P").map(lambda x: x[1]), schema=PLAYER_RAW_SCHEMA
    ).persist(StorageLevel.MEMORY_AND_DISK)

    # Materialize base counts before unpersisting tagged_rdd
    n_events = events_raw.count()
    n_ball = ball_raw.count()
    n_player = player_raw.count()
    tagged_rdd.unpersist()
    print(f"[Pack 0] Unpacked raw tables: events={n_events:,} | ball_frames={n_ball:,} | player_frames={n_player:,}")

    # 1a. Canonical match-level (game_id, event_team_side) -> majority event_team_id resolution
    # Fixes ~10% wrong/null team_id on OUT/TACKLE clips caused by adjacent-frame attribution noise.
    raw_tid_obs = (
        events_raw.filter(F.col("event_team_side").isNotNull() & F.col("event_team_id").isNotNull())
        .select("game_id", "event_team_side", "event_team_id")
        .collect()
    )
    canonical_tid_map = resolve_canonical_team_ids(
        [(r["game_id"], r["event_team_side"], r["event_team_id"]) for r in raw_tid_obs]
    )
    tid_schema = StructType(
        [
            StructField("game_id", StringType(), False),
            StructField("event_team_side", StringType(), False),
            StructField("_canonical_team_id", StringType(), False),
        ]
    )
    tid_df = spark.createDataFrame(
        [(gid, side, tid) for (gid, side), tid in sorted(canonical_tid_map.items())],
        schema=tid_schema,
    )
    events_canonical = (
        events_raw.join(F.broadcast(tid_df), on=["game_id", "event_team_side"], how="left")
        .withColumn(
            "event_team_id",
            F.when(F.col("event_team_side").isNotNull(), F.coalesce(F.col("_canonical_team_id"), F.col("event_team_id")))
            .otherwise(F.lit(None).cast(StringType())),
        )
        .drop("_canonical_team_id")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    events_canonical.count()
    events_raw.unpersist()
    events_raw = events_canonical

    # 1b. Match-level (game_id, team_side, jersey_num) role backfill for frames where raw players lacked metadata
    match_role_lookup = (
        player_raw.filter(F.col("identity_valid") & F.col("position_group").isNotNull())
        .groupBy("game_id", "team_side", "jersey_num")
        .agg(
            F.first("position", ignorenulls=True).alias("_m_pos"),
            F.first("position_group", ignorenulls=True).alias("_m_pg"),
        )
    )
    player_enriched = (
        player_raw.join(F.broadcast(match_role_lookup), on=["game_id", "team_side", "jersey_num"], how="left")
        .withColumn("position", F.coalesce(F.col("position"), F.col("_m_pos")))
        .withColumn("position_group", F.coalesce(F.col("position_group"), F.col("_m_pg")))
        .withColumn(
            "is_gk",
            F.when(F.col("position_group").isNotNull(), F.col("position_group") == F.lit("GK")),
        )
        .drop("_m_pos", "_m_pg")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    player_enriched.count()
    player_raw.unpersist()
    player_raw = player_enriched

    # 2. Three-level cross-validated half-time attack direction normalization (§4)
    gk_rows = (
        player_raw.filter(F.col("is_gk") == True)  # noqa: E712
        .groupBy("game_id", "period", "team_side")
        .agg(F.expr("percentile_approx(x, 0.5)").alias("med_x"))
        .collect()
    )
    gk_by_gp: Dict[Tuple[str, int], List[Optional[float]]] = defaultdict(lambda: [None, None])
    all_gp = {(r["game_id"], int(r["period"])) for r in events_raw.select("game_id", "period").distinct().collect()}
    for gp in all_gp:
        gk_by_gp[gp] = [None, None]
    for r in gk_rows:
        gp = (r["game_id"], int(r["period"]))
        if r["team_side"] == "home":
            gk_by_gp[gp][0] = float(r["med_x"]) if r["med_x"] is not None else None
        elif r["team_side"] == "away":
            gk_by_gp[gp][1] = float(r["med_x"]) if r["med_x"] is not None else None
    gk_medians = {k: (v[0], v[1]) for k, v in gk_by_gp.items()}

    # PR #8 §4.3: unique per-event observation at aligned event_frame_idx for SHOT / GOAL
    shot_rows = (
        ball_raw.join(
            F.broadcast(
                events_raw.filter(F.col("action_label").isin("SHOT", "GOAL"))
                .filter(F.col("event_team_side").isNotNull() & F.col("event_frame_idx").isNotNull())
                .select("split", "sample_id", "event_team_side", F.col("event_frame_idx").alias("frame_idx"))
            ),
            on=["split", "sample_id", "frame_idx"],
            how="inner",
        )
        .filter(F.col("ball_xy_valid") == True)  # noqa: E712
        .select("game_id", "period", "event_team_side", "ball_x")
        .collect()
    )
    shot_ball_x: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
    for r in shot_rows:
        shot_ball_x[(r["game_id"], int(r["period"]), r["event_team_side"])].append(float(r["ball_x"]))

    dir_map = resolve_attack_directions(gk_medians, shot_ball_x)
    dir_rows = [(gid, int(per), hdir, st) for (gid, per), (hdir, st) in sorted(dir_map.items())]
    dir_schema = StructType(
        [
            StructField("game_id", StringType(), False),
            StructField("period", IntegerType(), False),
            StructField("home_attack_dir", IntegerType(), True),
            StructField("attack_dir_status", StringType(), False),
        ]
    )
    dir_df = spark.createDataFrame(dir_rows, schema=dir_schema)

    # 3. Assemble final 3 contract tables with 180-degree normalized coordinates
    events_final = (
        events_raw.join(F.broadcast(dir_df), on=["game_id", "period"], how="left")
        .withColumn("attack_dir_status", F.coalesce(F.col("attack_dir_status"), F.lit("failed_gk")))
        .withColumn(
            "event_attack_dir",
            F.when(
                (F.col("attack_dir_status") == "verified") & (F.col("event_team_side") == "home"),
                F.col("home_attack_dir"),
            )
            .when(
                (F.col("attack_dir_status") == "verified") & (F.col("event_team_side") == "away"),
                -F.col("home_attack_dir"),
            )
            .cast(IntegerType()),
        )
        .select(
            "split",
            "sample_id",
            "game_id",
            "period",
            "position_ms",
            "game_time",
            "action_label",
            "event_team_side",
            "home_attack_dir",
            "event_attack_dir",
            "attack_dir_status",
            "event_actor_name",
            "event_team_id",
            "n_frames_raw",
            "n_frames_valid",
            "ball_valid_frames",
            "event_frame_idx",
        )
        .cache()
    )

    ev_dir_slim = F.broadcast(events_final.select("split", "sample_id", "event_attack_dir"))

    ball_final = (
        ball_raw.join(ev_dir_slim, on=["split", "sample_id"], how="left")
        .withColumn("ball_x_norm", (F.col("ball_x") * F.col("event_attack_dir")).cast(FloatType()))
        .withColumn("ball_y_norm", (F.col("ball_y") * F.col("event_attack_dir")).cast(FloatType()))
        .select(
            "split",
            "sample_id",
            "game_id",
            "period",
            "frame_idx",
            "frame_num",
            "video_time_ms",
            "dt_prev_s",
            "ball_x",
            "ball_y",
            "ball_z",
            "ball_x_norm",
            "ball_y_norm",
            "ball_xy_valid",
            "ball_z_valid",
        )
    )

    player_final = (
        player_raw.join(ev_dir_slim, on=["split", "sample_id"], how="left")
        .withColumn("x_norm", (F.col("x") * F.col("event_attack_dir")).cast(FloatType()))
        .withColumn("y_norm", (F.col("y") * F.col("event_attack_dir")).cast(FloatType()))
        .select(
            "split",
            "sample_id",
            "game_id",
            "period",
            "frame_idx",
            "video_time_ms",
            "team_side",
            "jersey_num",
            "position",
            "position_group",
            "is_gk",
            "visibility",
            "x",
            "y",
            "x_norm",
            "y_norm",
            "identity_valid",
            "coord_source",
        )
    )

    # 4. Write Zstd Parquet partitioned by split (sorted within partitions per §3)
    ev_out = parquet_dir / "events_meta.parquet"
    ball_out = parquet_dir / "ball_frames.parquet"
    pl_out = parquet_dir / "player_frames.parquet"

    events_final.write.mode("overwrite").partitionBy("split").parquet(to_file_uri(ev_out))
    (
        ball_final.repartition("split")
        .sortWithinPartitions("game_id", "sample_id", "frame_idx")
        .write.mode("overwrite")
        .partitionBy("split")
        .parquet(to_file_uri(ball_out))
    )
    (
        player_final.repartition("split")
        .sortWithinPartitions("game_id", "sample_id", "frame_idx", "team_side", "jersey_num")
        .write.mode("overwrite")
        .partitionBy("split")
        .parquet(to_file_uri(pl_out))
    )

    # 5. Build quality/match_team_summary.csv (§5.2)
    mt_rows = (
        events_final.filter(F.col("event_team_side").isNotNull())
        .groupBy("game_id", "split", F.col("event_team_side").alias("team_side"), "event_team_id")
        .agg(
            F.count("*").alias("event_count"),
            F.collect_list("event_actor_name").alias("actors"),
        )
        .orderBy("game_id", "team_side", F.desc("event_count"))
        .collect()
    )
    with open(qual_dir / "match_team_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "split", "team_side", "event_team_id", "event_count", "top5_actor_names"])
        for r in mt_rows:
            cnt = Counter(a for a in (r["actors"] or []) if a)
            top5 = "; ".join(f"{name}({c})" for name, c in cnt.most_common(5))
            w.writerow([r["game_id"], r["split"], r["team_side"], r["event_team_id"] or "", r["event_count"], top5])

    # 6. Build quality/data_quality_report.json (§5.1 + PR #8 FK/count reconciliation)
    distinct_ev_keys = events_final.select("split", "sample_id").distinct().count()
    missing_team_side = events_final.filter(F.col("event_team_side").isNull()).count()
    frame_cnt_violations = events_final.filter(
        (F.col("n_frames_raw") < F.col("n_frames_valid"))
        | (F.col("n_frames_valid") < F.col("ball_valid_frames"))
    ).count()
    orphan_ball_rows = (
        ball_raw.select("split", "sample_id")
        .join(F.broadcast(events_final.select("split", "sample_id")), on=["split", "sample_id"], how="left_anti")
        .count()
    )
    orphan_player_rows = (
        player_raw.select("split", "sample_id", "frame_idx")
        .join(ball_raw.select("split", "sample_id", "frame_idx"), on=["split", "sample_id", "frame_idx"], how="left_anti")
        .count()
    )

    action_cov = (
        ball_raw.join(F.broadcast(events_final.select("split", "sample_id", "action_label")), on=["split", "sample_id"], how="left")
        .groupBy("action_label")
        .agg(
            F.count("*").alias("frames"),
            F.sum(F.col("ball_xy_valid").cast("int")).alias("xy_valid"),
            F.sum(F.col("ball_z_valid").cast("int")).alias("z_valid"),
        )
        .orderBy(F.desc("frames"))
        .collect()
    )
    action_coverage = {
        r["action_label"]: {
            "frames": int(r["frames"]),
            "ball_xy_valid_pct": round(int(r["xy_valid"]) / int(r["frames"]) * 100.0, 2) if r["frames"] else 0.0,
            "ball_z_valid_pct": round(int(r["z_valid"]) / int(r["frames"]) * 100.0, 2) if r["frames"] else 0.0,
        }
        for r in action_cov
    }

    p_stats = player_raw.agg(
        F.avg(F.col("identity_valid").cast("double")).alias("id_valid_rate"),
        F.avg(F.col("is_gk").isNotNull().cast("double")).alias("is_gk_non_null_rate"),
        F.min("x").alias("px_min"),
        F.max("x").alias("px_max"),
        F.expr("percentile_approx(x, array(0.05, 0.5, 0.95))").alias("px_q"),
        F.min("y").alias("py_min"),
        F.max("y").alias("py_max"),
        F.expr("percentile_approx(y, array(0.05, 0.5, 0.95))").alias("py_q"),
    ).first()

    b_stats = ball_raw.agg(
        F.min("ball_x").alias("bx_min"),
        F.max("ball_x").alias("bx_max"),
        F.expr("percentile_approx(ball_x, array(0.05, 0.5, 0.95))").alias("bx_q"),
        F.min("ball_y").alias("by_min"),
        F.max("ball_y").alias("by_max"),
        F.expr("percentile_approx(ball_y, array(0.05, 0.5, 0.95))").alias("by_q"),
        F.min("ball_z").alias("bz_min"),
        F.max("ball_z").alias("bz_max"),
        F.expr("percentile_approx(ball_z, array(0.05, 0.5, 0.95))").alias("bz_q"),
        F.sum(F.when(F.col("ball_z_valid") & (F.col("ball_z") < 0.0), 1).otherwise(0)).alias("bz_neg_cnt"),
        F.sum(F.col("ball_z_valid").cast("int")).alias("bz_valid_cnt"),
        F.expr("percentile_approx(dt_prev_s, array(0.05, 0.5, 0.95))").alias("dt_quantiles"),
    ).first()

    dir_status_counts = Counter(st for _, st in dir_map.values())
    failed_halves = [
        {"game_id": gid, "period": per, "status": st}
        for (gid, per), (_, st) in sorted(dir_map.items())
        if st != "verified"
    ]

    bz_neg = int(b_stats["bz_neg_cnt"] or 0)
    bz_val = int(b_stats["bz_valid_cnt"] or 0)

    quality_report = {
        "run_id": run_id,
        "dev_games": args.dev_games,
        "metadata_parquet_counts": meta_file_counts,
        "tar_etl_counters": dict(q_totals),
        "error_samples": err_samples[:20],
        "primary_key_check": {
            "events_meta_rows": n_events,
            "distinct_split_sample_id": distinct_ev_keys,
            "duplicate_keys": n_events - distinct_ev_keys,
            "frame_count_order_violations": frame_cnt_violations,
            "orphan_ball_rows": orphan_ball_rows,
            "orphan_player_rows": orphan_player_rows,
        },
        "event_team_side_null_count": missing_team_side,
        "player_quality": {
            "total_player_frames": n_player,
            "identity_valid_pct": round(float(p_stats["id_valid_rate"] or 0.0) * 100.0, 3),
            "is_gk_coverage_pct": round(float(p_stats["is_gk_non_null_rate"] or 0.0) * 100.0, 3),
            "x_range_m": [round(float(p_stats["px_min"]), 2), round(float(p_stats["px_max"]), 2)],
            "x_p05_p50_p95_m": [round(float(v), 2) for v in (p_stats["px_q"] or [])],
            "y_range_m": [round(float(p_stats["py_min"]), 2), round(float(p_stats["py_max"]), 2)],
            "y_p05_p50_p95_m": [round(float(v), 2) for v in (p_stats["py_q"] or [])],
        },
        "ball_quality": {
            "total_ball_frames": n_ball,
            "x_range_m": [round(float(b_stats["bx_min"]), 2), round(float(b_stats["bx_max"]), 2)] if b_stats["bx_min"] is not None else None,
            "x_p05_p50_p95_m": [round(float(v), 2) for v in (b_stats["bx_q"] or [])],
            "y_range_m": [round(float(b_stats["by_min"]), 2), round(float(b_stats["by_max"]), 2)] if b_stats["by_min"] is not None else None,
            "y_p05_p50_p95_m": [round(float(v), 2) for v in (b_stats["by_q"] or [])],
            "z_range_m": [round(float(b_stats["bz_min"]), 2), round(float(b_stats["bz_max"]), 2)] if b_stats["bz_min"] is not None else None,
            "z_p05_p50_p95_m": [round(float(v), 2) for v in (b_stats["bz_q"] or [])],
            "ball_z_negative_frames": bz_neg,
            "ball_z_negative_pct": round(bz_neg / max(bz_val, 1) * 100.0, 3),
            "dt_prev_s_p05_p50_p95": [round(float(v), 4) for v in (b_stats["dt_quantiles"] or [])],
            "coverage_by_action": action_coverage,
        },
        "attack_direction_validation": {
            "total_game_periods": len(dir_map),
            "status_counts": dict(dir_status_counts),
            "verified_pct": round(dir_status_counts.get("verified", 0) / max(len(dir_map), 1) * 100.0, 2),
            "failed_halves": failed_halves,
        },
    }
    (qual_dir / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== [Pack 0] Output Parquet Schemas (printSchema) ===")
    print("-- events_meta.parquet --")
    spark.read.parquet(to_file_uri(ev_out)).printSchema()
    print("-- ball_frames.parquet --")
    spark.read.parquet(to_file_uri(ball_out)).printSchema()
    print("-- player_frames.parquet --")
    spark.read.parquet(to_file_uri(pl_out)).printSchema()

    wall_sec = time.time() - t0
    write_run_manifest(
        out_root=out_root,
        run_id=run_id,
        spark=spark,
        input_tar_count=len(shard_tasks),
        output_row_counts={
            "events_meta": n_events,
            "ball_frames": n_ball,
            "player_frames": n_player,
        },
        wall_time_seconds=wall_sec,
        extra={"dev_games": args.dev_games, "splits": splits},
    )

    events_final.unpersist()
    events_raw.unpersist()
    ball_raw.unpersist()
    player_raw.unpersist()

    print(
        f"[Pack 0] DONE in {wall_sec:.1f}s | events={n_events:,} | ball={n_ball:,} | "
        f"players={n_player:,} | attack_dir_verified={quality_report['attack_direction_validation']['verified_pct']}%"
    )
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
