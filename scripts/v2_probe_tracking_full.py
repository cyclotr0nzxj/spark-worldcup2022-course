#!/usr/bin/env python3
"""Step-0 Downloader, Verifier, and Feasibility Probe for SoccerNet-GAR (`tracking-full`, 30fps).

Designed for Colab Google AI Pro (local `/content/` SSD) and parameterized via `--data-dir` / `DATA_DIR`
with zero hardcoded machine paths. Never prints or logs `HF_TOKEN`.

Examples:
  # 1. Gate-0 probe (valid split plus train metadata, ~984 MB)
  python3 scripts/v2_probe_tracking_full.py --download valid --probe \\
      --data-dir /content/data/SoccerNet-GAR/tracking-full \\
      --report-json /content/work/v2_step0_probe_report.json

  # 2. Download all 64 matches (14 files, 7.11 GB) and verify
  python3 scripts/v2_probe_tracking_full.py --download all --verify-only

  # 3. Download only the shard(s) containing the 2022 World Cup Final (game_id=10517)
  python3 scripts/v2_probe_tracking_full.py --download final --probe
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

HF_REPO_ID = "OpenSportsLab/SoccerNet-GAR"
HF_REVISION = "tracking-full"
FINAL_GAME_ID = "10517"
TOTAL_CLIPS_EXPECTED = 87939

# Exact 14-file byte manifest for OpenSportsLab/SoccerNet-GAR (revision: tracking-full)
TRACKING_FULL_MANIFEST: Dict[str, int] = {
    "test/metadata.parquet": 1671596,
    "test/shard_manifest.parquet": 126530,
    "test/shards/shard-000000.tar": 1012981760,
    "test/shards/shard-000001.tar": 78366720,
    "train/metadata.parquet": 7565487,
    "train/shard_manifest.parquet": 427268,
    "train/shards/shard-000000.tar": 1012439040,
    "train/shards/shard-000001.tar": 1012551680,
    "train/shards/shard-000002.tar": 1012961280,
    "train/shards/shard-000003.tar": 1013032960,
    "train/shards/shard-000004.tar": 978032640,
    "valid/metadata.parquet": 1477794,
    "valid/shard_manifest.parquet": 114529,
    "valid/shards/shard-000000.tar": 974571520,
}

EXPECTED_P0_COLUMNS = {
    "videoTimeMs",
    "frameNum",
    "period",
    "balls",
    "ballsSmoothed",
    "homePlayers",
    "homePlayersSmoothed",
    "awayPlayers",
    "awayPlayersSmoothed",
    "possession_event_type",
    "game_event_type",
    "player_name",
    "team_id",
}
REQUIRED_COLUMNS = EXPECTED_P0_COLUMNS | {"tracking_valid"}
FINAL_METADATA = "train/metadata.parquet"
PASS_EVENT_CODES = {"PASS": "PA", "CROSS": "CR"}


def _continuous(left, right) -> bool:
    """Check adjacent observed native frames in the shared P0 frame representation."""
    return (
        right[0] == left[0] + 1
        and left[3] == right[3]
        and 15.0 <= right[4] - left[4] <= 60.0
    )


def _pass_release_index(frames, event_codes, position_ms, expected_code):
    """Use the unique nearby event of the target type on the source video clock."""
    try:
        position_ms = float(position_ms)
    except (TypeError, ValueError):
        return None
    candidates = sorted(
        (abs(frame[4] - position_ms), index)
        for index, (frame, code) in enumerate(zip(frames, event_codes))
        if code == expected_code and abs(frame[4] - position_ms) <= 150.0
    )
    if not candidates or (len(candidates) > 1 and math.isclose(
        candidates[0][0], candidates[1][0], rel_tol=0.0, abs_tol=1e-6
    )):
        return None
    return candidates[0][1]


def _sample_by_game(shards_meta, avail_shards, max_clips):
    by_game = defaultdict(list)
    for shard in avail_shards:
        for index, payload in sorted(shards_meta[shard].items()):
            by_game[str(payload["metadata"]["game_id"])].append((shard, index))
    rng = random.Random(0)
    for clips in by_game.values():
        rng.shuffle(clips)
    games = [by_game[key] for key in sorted(by_game)]
    selected = defaultdict(set)
    count = 0
    while games and count < max_clips:
        for clips in games:
            shard, index = clips.pop()
            selected[shard].add(index)
            count += 1
            if count == max_clips:
                break
        games = [clips for clips in games if clips]
    return selected, count


def compute_multistride_speeds(
    times_s: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    strides: Sequence[int] = (1, 3, 5),
    min_dt_per_step_s: float = 0.015,
    max_dt_per_step_s: float = 0.06,
) -> Dict[int, np.ndarray]:
    """Compute symmetric central-difference speeds at half-window `k` with strict continuity.

    For index `i` and half-window `k`, speed is computed from `(i - k)` to `(i + k)` ONLY if:
      - every coordinate `(x, y)` and timestamp `t` in `[i - k, i + k]` is finite, AND
      - every consecutive step `dt = t[m + 1] - t[m]` in `[i - k, i + k - 1]` lies in
        `[min_dt_per_step_s, max_dt_per_step_s]`.
    Gaps or NaNs are NEVER bridged; invalid positions remain `np.nan`.
    """
    t = np.asarray(times_s, dtype=np.float64)
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    n = len(t)
    if not (len(x) == n and len(y) == n):
        raise ValueError("times_s, xs, ys must have identical length")

    finite_pt = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    if n >= 2:
        step_dt = np.diff(t)
        step_ok = (
            finite_pt[:-1]
            & finite_pt[1:]
            & (step_dt >= min_dt_per_step_s)
            & (step_dt <= max_dt_per_step_s)
        )
    else:
        step_ok = np.zeros(0, dtype=bool)

    # Prefix sum of invalid steps allows O(1) continuity query over any [i-k, i+k]
    bad_prefix = np.zeros(n, dtype=np.int64)
    if n >= 2:
        bad_prefix[1:] = np.cumsum(~step_ok)

    out: Dict[int, np.ndarray] = {}
    for k in strides:
        k_int = int(k)
        if k_int < 1:
            raise ValueError(f"Stride must be >= 1, got {k}")
        arr = np.full(n, np.nan, dtype=np.float64)
        if n > 2 * k_int:
            lo = np.arange(0, n - 2 * k_int)
            hi = lo + 2 * k_int
            mid = lo + k_int
            span_ok = (bad_prefix[hi] - bad_prefix[lo]) == 0
            if np.any(span_ok):
                lo_ok = lo[span_ok]
                hi_ok = hi[span_ok]
                dt_span = t[hi_ok] - t[lo_ok]
                dist = np.hypot(x[hi_ok] - x[lo_ok], y[hi_ok] - y[lo_ok])
                arr[mid[span_ok]] = dist / dt_span
        out[k_int] = arr
    return out


def count_sustained_runs(
    times_s: Sequence[float],
    speeds: Sequence[float],
    speed_threshold_mps: float = 5.0,
    min_duration_s: float = 0.5,
    max_gap_s: float = 0.06,
) -> Tuple[int, int]:
    """Count contiguous high-speed runs (`speed >= threshold`) lasting `>= min_duration_s`.

    Any NaN speed or time gap `> max_gap_s` terminates the active segment cleanly.
    Returns `(num_runs, total_run_frames)`.
    """
    t = np.asarray(times_s, dtype=np.float64)
    v = np.asarray(speeds, dtype=np.float64)
    n = len(t)
    if len(v) != n:
        raise ValueError("times_s and speeds must have identical length")
    if n == 0:
        return 0, 0

    num_runs = 0
    total_frames = 0
    seg_start: Optional[int] = None

    def _flush(start_idx: int, end_idx: int) -> None:
        nonlocal num_runs, total_frames
        if end_idx > start_idx and (t[end_idx] - t[start_idx]) >= (min_duration_s - 1e-9):
            num_runs += 1
            total_frames += end_idx - start_idx + 1

    for i in range(n):
        active = math.isfinite(t[i]) and math.isfinite(v[i]) and (v[i] >= speed_threshold_mps)
        if not active:
            if seg_start is not None:
                _flush(seg_start, i - 1)
                seg_start = None
            continue
        if seg_start is None:
            seg_start = i
        else:
            dt = t[i] - t[i - 1]
            if dt <= 0.0 or dt > max_gap_s:
                _flush(seg_start, i - 1)
                seg_start = i

    if seg_start is not None:
        _flush(seg_start, n - 1)
    return num_runs, total_frames


def _safe_quantiles(values: Sequence[float], qs: Sequence[float] = (0.05, 0.50, 0.95, 0.99)) -> Dict[str, Optional[float]]:
    if not values:
        return {f"p{int(q * 100)}": None for q in qs}
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {f"p{int(q * 100)}": None for q in qs}
    res = np.quantile(arr, qs)
    return {f"p{int(q * 100)}": round(float(val), 4) for q, val in zip(qs, res)}


def _is_hf_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("401", "403", "gated", "unauthorized"))


def _download_subset(
    data_dir: Path,
    subset: Dict[str, int],
    workers: int,
    retries: int,
) -> bool:
    if all((data_dir / path).is_file() and (data_dir / path).stat().st_size == size
           for path, size in subset.items()):
        return verify_manifest(data_dir, subset)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[ERROR] huggingface_hub is not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return False

    data_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    def _fetch_one(rel_path: str, expected_size: int) -> Tuple[str, str]:
        target = data_dir / rel_path
        if target.is_file() and target.stat().st_size == expected_size:
            return rel_path, "SKIP (verified)"
        for attempt in range(1, retries + 1):
            try:
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=rel_path,
                    repo_type="dataset",
                    revision=HF_REVISION,
                    local_dir=str(data_dir),
                    token=token,
                )
                if target.is_file() and target.stat().st_size == expected_size:
                    return rel_path, f"OK (attempt {attempt})"
                got = target.stat().st_size if target.is_file() else None
                raise RuntimeError(f"Size mismatch: got {got}, expected {expected_size}")
            except Exception as exc:
                if _is_hf_auth_error(exc):
                    raise PermissionError("HF auth required (set HF_TOKEN or run hf auth login)") from exc
                print(f"[RETRY {attempt}/{retries}] {rel_path}: {type(exc).__name__}", flush=True)
                if attempt == retries:
                    raise
                time.sleep(min(3 * attempt, 15))
        return rel_path, "FAILED"

    done = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_fetch_one, p, s): p for p, s in subset.items()}
            for fut in as_completed(futs):
                rel_path, status = fut.result()
                done += 1
                print(f"[{done}/{len(subset)}] {rel_path}: {status}", flush=True)
    except PermissionError as exc:
        print(f"[AUTH REQUIRED] {exc}", file=sys.stderr)
        return False
    except Exception as exc:
        print(f"[DOWNLOAD FAILED] {type(exc).__name__}; check the file and retry logs", file=sys.stderr)
        return False
    return verify_manifest(data_dir, subset)


def verify_manifest(data_dir: Path, subset: Optional[Dict[str, int]] = None) -> bool:
    checks = subset if subset is not None else TRACKING_FULL_MANIFEST
    ok_n = 0
    got_bytes = 0
    exp_bytes = sum(checks.values())
    for rel_path, exp_sz in sorted(checks.items()):
        p = data_dir / rel_path
        if p.is_file() and p.stat().st_size == exp_sz:
            ok_n += 1
            got_bytes += exp_sz
        else:
            actual = p.stat().st_size if p.is_file() else None
            print(f"[MISS/MISMATCH] {rel_path}: got={actual}, expected={exp_sz}")
    print(
        f"[VERIFY] {data_dir}: {ok_n}/{len(checks)} OK | "
        f"{got_bytes:,} / {exp_bytes:,} bytes ({exp_bytes / 1e9:.2f} GB)"
    )
    return ok_n == len(checks)


def locate_final_game(data_dir: Path, game_id: str = FINAL_GAME_ID) -> Optional[Dict[str, Any]]:
    import pyarrow.parquet as pq

    train_meta = data_dir / FINAL_METADATA
    if not train_meta.is_file():
        return None
    table = pq.read_table(train_meta, columns=["shard_name", "sample_payload"])
    shards: Counter = Counter()
    periods: Counter = Counter()
    goals: List[Dict[str, Any]] = []
    for row in table.to_pylist():
        payload = json.loads(row["sample_payload"])
        meta = payload["metadata"]
        if str(meta.get("game_id")) != str(game_id):
            continue
        shards[row["shard_name"]] += 1
        per = str(meta.get("game_time", "")).split(" - ")[0]
        periods[per] += 1
        if payload["labels"]["action"]["label"] == "GOAL":
            goals.append(
                {
                    "sample_id": payload["id"],
                    "shard_name": row["shard_name"],
                    "game_time": meta.get("game_time"),
                    "team_side": meta.get("team"),
                    "position_ms": meta.get("position_ms"),
                }
            )
    return {
        "game_id": game_id,
        "total_clips": int(sum(shards.values())),
        "shards": dict(sorted(shards.items())),
        "clips_by_period": dict(sorted(periods.items())),
        "goal_clips": sorted(goals, key=lambda g: (g["position_ms"] or 0)),
    }


def run_probe(
    data_dir: Path, split: str = "valid", max_clips: int = 200, game_id: Optional[str] = None,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq
    from p0_etl.run_p0_etl import (
        align_team_players,
        deduplicate_clip_frames,
        parse_ball_coords,
    )

    if max_clips < 1:
        raise ValueError("max_clips must be positive")

    meta_path = data_dir / split / "metadata.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    meta_tbl = pq.read_table(meta_path, columns=["shard_name", "sample_index", "sample_payload"])
    shards_meta: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for row in meta_tbl.to_pylist():
        payload = json.loads(row["sample_payload"])
        if game_id is None or str(payload["metadata"]["game_id"]) == game_id:
            shard, index = row["shard_name"], int(row["sample_index"])
            if index in shards_meta[shard]:
                raise ValueError(f"Duplicate metadata index {index} in {shard}")
            shards_meta[shard][index] = payload

    avail_shards = [
        s for s in sorted(shards_meta) if (data_dir / split / "shards" / s).is_file()
    ]
    if not avail_shards:
        raise FileNotFoundError(f"No downloaded TAR shards found under {data_dir / split / 'shards'}")

    selected, expected_clips = _sample_by_game(shards_meta, avail_shards, max_clips)
    games_probed: Counter = Counter()
    schema_cols: set[str] = set()
    schema_types = defaultdict(set)
    frame_counts: List[int] = []
    frame_num_steps: Counter = Counter()
    dt_ms_list: List[float] = []
    dup_identical_total = 0
    dup_conflict_total = 0
    non_monotonic_clips = 0
    missing_tracking_slots = 0
    observed_counts: List[int] = []
    longest_observed_runs: List[int] = []
    unusable_observed_rows = 0
    conflict_frame_nums = 0

    ball_frames_total = 0
    ball_xy_valid_n = 0
    ball_z_valid_n = 0
    ball_z_over_2m_n = 0

    player_obs_total = 0
    identity_valid_n = 0
    is_gk_valid_n = 0
    coord_source_counts: Counter = Counter()

    poss_event_counts: Counter = Counter()
    game_event_counts: Counter = Counter()
    pass_clips_total = 0
    pass_clips_with_1s_after_release = 0
    pass_clips_aligned = 0
    post_release_durations = []

    strides = (1, 3, 5)
    stride_speeds: Dict[int, List[float]] = {k: [] for k in strides}
    stride_valid_n: Counter = Counter()
    stride_total_n: Counter = Counter()
    stride_over12_n: Counter = Counter()
    stride_sprints_per_clip: Dict[int, List[int]] = {k: [] for k in strides}

    clips_probed = 0
    bytes_read = 0
    t0 = time.perf_counter()

    for shard_name, selected_indices in sorted(selected.items()):
        pending = set(selected_indices)
        shard_path = data_dir / split / "shards" / shard_name
        targets = shards_meta[shard_name]
        with tarfile.open(shard_path, "r:") as tf:
            for member in tf:
                if not pending:
                    break
                prefix, _, ext = member.name.partition(".")
                if ext != "0.parquet" or not prefix.isdigit():
                    continue
                idx = int(prefix)
                if idx not in pending:
                    continue
                pending.remove(idx)
                payload = targets[idx]
                raw_bytes = tf.extractfile(member).read()
                bytes_read += len(raw_bytes)
                with pq.ParquetFile(io.BytesIO(raw_bytes)) as pf:
                    tbl = pf.read(use_threads=False)
                missing_columns = REQUIRED_COLUMNS - set(tbl.column_names)
                if missing_columns or str(tbl.schema.field("tracking_valid").type) != "bool":
                    raise ValueError(
                        f"{shard_name}/{member.name}: invalid tracking-full schema "
                        f"(missing={sorted(missing_columns)}, expected boolean tracking_valid)"
                    )
                schema_cols.update(tbl.column_names)
                for field in tbl.schema:
                    schema_types[field.name].add(str(field.type))
                data = tbl.to_pydict()
                n_raw = len(data["frameNum"])
                frame_counts.append(n_raw)
                raw_frame_nums = [number for number in data["frameNum"] if number is not None]
                non_monotonic_clips += any(
                    later < earlier for earlier, later in zip(raw_frame_nums, raw_frame_nums[1:])
                )
                valid_mask = data["tracking_valid"]
                if any(value is None for value in valid_mask):
                    raise ValueError(f"{shard_name}/{member.name}: null tracking_valid")
                missing_tracking_slots += valid_mask.count(False)

                # Missing placeholders never compete with observed data in frame deduplication.
                observed = [index for index, valid in enumerate(valid_mask) if valid]
                observed_data = {name: [col[i] for i in observed] for name, col in data.items()}
                retained, dup_id, conflicts, conflict_rows, _ = deduplicate_clip_frames(
                    observed_data, len(observed)
                )
                dup_identical_total += dup_id
                conflict_frame_nums += conflicts
                dup_conflict_total += conflict_rows
                frames = [
                    (number, sort_time, observed[index], period, time_ms)
                    for number, sort_time, index, period, time_ms in retained
                    if period > 0 and time_ms is not None
                ]
                unusable_observed_rows += len(observed) - dup_id - conflict_rows - len(frames)
                observed_counts.append(len(frames))

                segment_ids = []
                segment_start = 0
                longest = 0
                for index, frame in enumerate(frames):
                    if index:
                        previous = frames[index - 1]
                        frame_num_steps[frame[0] - previous[0]] += 1
                        if _continuous(previous, frame):
                            dt_ms_list.append(frame[4] - previous[4])
                        else:
                            segment_start = index
                    segment_ids.append(segment_start)
                    longest = max(longest, index - segment_start + 1)
                longest_observed_runs.append(longest)

                action_label = payload["labels"]["action"]["label"]
                event_codes = [data["possession_event_type"][frame[2]] for frame in frames]
                poss_event_counts.update(str(code) for code in event_codes if code)
                game_event_counts.update(
                    str(data["game_event_type"][frame[2]]) for frame in frames
                    if data["game_event_type"][frame[2]]
                )
                if action_label in PASS_EVENT_CODES:
                    pass_clips_total += 1
                    release = _pass_release_index(
                        frames, event_codes, payload["metadata"].get("position_ms"),
                        PASS_EVENT_CODES[action_label],
                    )
                    if release is not None:
                        pass_clips_aligned += 1
                        end = release
                        while end + 1 < len(frames) and segment_ids[end + 1] == segment_ids[release]:
                            end += 1
                        duration = (frames[end][4] - frames[release][4]) / 1000.0
                        post_release_durations.append(duration)
                        if duration >= 1.0 - 1e-9:
                            pass_clips_with_1s_after_release += 1

                # Only join adjacent, known outfield observations from the same coordinate source.
                trajectories = []
                last_by_player = {}
                for frame_index, row in enumerate(frames):
                    ri = row[2]
                    t_s = row[4] / 1000.0
                    bx, by, bz, xy_ok, z_ok, _ = parse_ball_coords(
                        data["ballsSmoothed"][ri], data["balls"][ri]
                    )
                    ball_frames_total += 1
                    if xy_ok:
                        ball_xy_valid_n += 1
                    if z_ok:
                        ball_z_valid_n += 1
                        if bz is not None and bz > 2.0:
                            ball_z_over_2m_n += 1

                    for side in ("home", "away"):
                        roster, _ = align_team_players(
                            data[side + "PlayersSmoothed"][ri],
                            data[side + "Players"][ri],
                        )
                        for p in roster:
                            player_obs_total += 1
                            coord_source_counts[p["coord_source"]] += 1
                            if p["identity_valid"]:
                                identity_valid_n += 1
                            if p["is_gk"] is not None:
                                is_gk_valid_n += 1
                            if not p["identity_valid"] or p["is_gk"] is not False:
                                continue
                            player_key = (side, p["jersey_num"])
                            source = p["coord_source"]
                            previous = last_by_player.get(player_key)
                            if (
                                previous is not None
                                and previous[0] == frame_index - 1
                                and previous[1] == segment_ids[frame_index]
                                and previous[2] == source
                            ):
                                trajectory = previous[3]
                            else:
                                trajectory = ([], [], [])
                                trajectories.append(trajectory)
                            last_by_player[player_key] = (frame_index, segment_ids[frame_index], source, trajectory)
                            times, xs, ys = trajectory
                            times.append(t_s)
                            xs.append(p["x"])
                            ys.append(p["y"])

                clip_runs = {k: 0 for k in strides}
                for ts_l, xs_l, ys_l in trajectories:
                    sp_map = compute_multistride_speeds(ts_l, xs_l, ys_l, strides=strides)
                    for k, sp_arr in sp_map.items():
                        stride_total_n[k] += len(sp_arr)
                        valid = sp_arr[np.isfinite(sp_arr)]
                        stride_valid_n[k] += len(valid)
                        if len(valid) > 0:
                            stride_over12_n[k] += int((valid > 12.0).sum())
                            # Subsample every 4th frame for compact quantile memory
                            stride_speeds[k].extend(valid[::4].tolist())
                        n_runs, _ = count_sustained_runs(ts_l, sp_arr, speed_threshold_mps=5.0, min_duration_s=0.5)
                        clip_runs[k] += n_runs
                for k in strides:
                    stride_sprints_per_clip[k].append(clip_runs[k])

                clips_probed += 1
                games_probed[str(payload["metadata"]["game_id"])] += 1
        if pending:
            raise ValueError(f"{shard_name}: {len(pending)} selected samples missing from TAR")

    if clips_probed != expected_clips or not sum(observed_counts):
        raise ValueError("Probe did not read a non-empty sample of observed tracking frames")

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    clips_per_s = clips_probed / elapsed_s
    mb_per_s = (bytes_read / 1e6) / elapsed_s
    median_frames = float(np.median(frame_counts)) if frame_counts else 0.0

    # Projection for coordinate arrays only: 22 xy pairs + one xyz ball, guessed 2.5x compression.
    raw_tensor_gb = TOTAL_CLIPS_EXPECTED * median_frames * (22 * 2 + 3) * 4 / 1e9
    est_compact_parquet_gb = raw_tensor_gb / 2.5

    velocity_audit: Dict[str, Any] = {}
    for k in strides:
        tot = max(stride_total_n[k], 1)
        val = max(stride_valid_n[k], 1)
        velocity_audit[f"stride_k{k}"] = {
            "span_frames": 2 * k,
            "valid_rate": round(stride_valid_n[k] / tot, 4),
            "over_12mps_rate": round(stride_over12_n[k] / val, 5),
            "speed_mps_quantiles": _safe_quantiles(stride_speeds[k]),
            "avg_sustained_sprints_per_clip": round(float(np.mean(stride_sprints_per_clip[k])), 3)
            if stride_sprints_per_clip[k]
            else 0.0,
        }

    report: Dict[str, Any] = {
        "revision": HF_REVISION,
        "split_probed": split,
        "shards_used": sorted(selected),
        "clips_by_game": dict(sorted(games_probed.items())),
        "sampling": "Round robin by game; seeded shuffle within each game (seed=0)",
        "clips_probed": clips_probed,
        "schema": {
            "columns": sorted(schema_cols),
            "column_types": {name: sorted(types) for name, types in sorted(schema_types.items())},
            "missing_expected_p0_columns": sorted(EXPECTED_P0_COLUMNS - schema_cols),
            "extra_columns": sorted(schema_cols - EXPECTED_P0_COLUMNS),
        },
        "frames": {
            "min": int(min(frame_counts)) if frame_counts else 0,
            "median": median_frames,
            "max": int(max(frame_counts)) if frame_counts else 0,
            "native_slots_total": sum(frame_counts),
            "observed_tracking_frames": sum(observed_counts),
            "missing_tracking_slots": missing_tracking_slots,
            "unusable_observed_rows": unusable_observed_rows,
            "longest_contiguous_observed": {
                "min": min(longest_observed_runs),
                "median": float(np.median(longest_observed_runs)),
                "max": max(longest_observed_runs),
            },
            "dup_identical_collapsed": dup_identical_total,
            "conflicting_source_frame_nums": conflict_frame_nums,
            "dup_conflict_quarantined": dup_conflict_total,
            "non_monotonic_clips": non_monotonic_clips,
            "top_frame_num_steps": dict(frame_num_steps.most_common(6)),
            "dt_ms_quantiles": _safe_quantiles(dt_ms_list),
        },
        "quality": {
            "ball_frames_total": ball_frames_total,
            "ball_xy_valid_rate": round(ball_xy_valid_n / max(ball_frames_total, 1), 5),
            "ball_z_valid_rate": round(ball_z_valid_n / max(ball_frames_total, 1), 5),
            "ball_z_over_2m_rate_of_valid_z": round(ball_z_over_2m_n / max(ball_z_valid_n, 1), 5),
            "player_obs_total": player_obs_total,
            "identity_valid_rate": round(identity_valid_n / max(player_obs_total, 1), 5),
            "is_gk_valid_rate": round(is_gk_valid_n / max(player_obs_total, 1), 5),
            "coord_source_counts": dict(coord_source_counts),
        },
        "velocity_30fps_audit": velocity_audit,
        "events_and_passes": {
            "possession_event_type_counts": dict(poss_event_counts.most_common()),
            "game_event_type_counts": dict(game_event_counts.most_common()),
            "pass_cross_clips_probed": pass_clips_total,
            "pass_cross_clips_aligned": pass_clips_aligned,
            "post_release_contiguous_seconds_quantiles": _safe_quantiles(post_release_durations),
            "pass_cross_with_ge_1s_after_release_rate": round(
                pass_clips_with_1s_after_release / max(pass_clips_total, 1), 4
            ),
        },
        "throughput_and_footprint": {
            "elapsed_s": round(elapsed_s, 3),
            "clips_per_sec_single_thread": round(clips_per_s, 2),
            "mb_per_sec_single_thread": round(mb_per_s, 2),
            "projected_64match_single_thread_min": round(TOTAL_CLIPS_EXPECTED / max(clips_per_s, 1e-6) / 60.0, 2),
            "est_flat_player_rows_millions": round(TOTAL_CLIPS_EXPECTED * median_frames * 22 / 1e6, 1),
            "coordinates_raw_gb": round(raw_tensor_gb, 2),
            "assumed_coordinate_compression_ratio": 2.5,
            "est_clips_compact_parquet_gb": round(est_compact_parquet_gb, 2),
            "footprint_note": "Coordinate payload projection only. No measured compression, masks or metadata.",
        },
        "world_cup_final_10517": locate_final_game(data_dir, FINAL_GAME_ID),
    }
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=os.environ.get("DATA_DIR", ROOT / "data/SoccerNet-GAR/tracking-full"),
        help="Target directory for tracking-full shards (default: $DATA_DIR or data/SoccerNet-GAR/tracking-full).",
    )
    parser.add_argument(
        "--download",
        choices=("none", "valid", "final", "all"),
        default="none",
        help="Download scope (valid=~976 MB plus ~7.6 MB final metadata for --probe, final=final shards, all=7.11 GB).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel HF download threads.")
    parser.add_argument("--retries", type=int, default=4, help="Per-file download retry limit.")
    parser.add_argument("--verify-only", action="store_true", help="Verify downloaded file sizes against manifest.")
    parser.add_argument("--probe", action="store_true", help="Run Step-0 feasibility and 30fps velocity probe.")
    parser.add_argument("--split", choices=("train", "valid", "test"), help="Split to probe (default: valid, or train for final).")
    parser.add_argument("--max-clips", type=int, default=200, help="Max clips to inspect during --probe.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to save JSON probe report.")
    parser.add_argument("--backup-drive", type=Path, default=None, help="Optional Drive dir to copy probe report.")
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    split = args.split or ("train" if args.download == "final" else "valid")
    if min(args.max_clips, args.workers, args.retries) < 1:
        parser.error("--max-clips, --workers and --retries must be positive")
    if args.probe and (
        (args.download == "valid" and split != "valid")
        or (args.download == "final" and split != "train")
    ):
        parser.error("--split must match the requested download scope")
    if args.backup_drive and (not args.probe or args.report_json is None):
        parser.error("--backup-drive requires --probe and --report-json")

    # A download verifies exactly its selected files. Standalone verification checks the full manifest.
    if args.download == "valid":
        subset = {k: v for k, v in TRACKING_FULL_MANIFEST.items() if k.startswith("valid/")}
        if args.probe:
            subset[FINAL_METADATA] = TRACKING_FULL_MANIFEST[FINAL_METADATA]
        if not _download_subset(data_dir, subset, args.workers, args.retries):
            return 1
    elif args.download == "all":
        if not _download_subset(data_dir, TRACKING_FULL_MANIFEST, args.workers, args.retries):
            return 1
    elif args.download == "final":
        meta_sub = {
            k: v
            for k, v in TRACKING_FULL_MANIFEST.items()
            if k in (FINAL_METADATA, "train/shard_manifest.parquet")
        }
        if not _download_subset(data_dir, meta_sub, args.workers, args.retries):
            return 1
        final_info = locate_final_game(data_dir, FINAL_GAME_ID)
        if not final_info or not final_info["shards"]:
            print(f"[ERROR] Could not locate game_id={FINAL_GAME_ID} in train/metadata.parquet", file=sys.stderr)
            return 1
        shard_paths = {f"train/shards/{name}" for name in final_info["shards"]}
        unknown = shard_paths - TRACKING_FULL_MANIFEST.keys()
        if unknown:
            print(f"[ERROR] Unknown final shards: {sorted(unknown)}", file=sys.stderr)
            return 1
        shard_sub = {path: TRACKING_FULL_MANIFEST[path] for path in sorted(shard_paths)}
        print(f"[FINAL {FINAL_GAME_ID}] Located in shards: {sorted(shard_sub.keys())}")
        if not _download_subset(data_dir, shard_sub, args.workers, args.retries):
            return 1

    if args.verify_only and args.download == "none" and not verify_manifest(data_dir):
        return 1

    if args.probe:
        try:
            report = run_probe(
                data_dir, split=split, max_clips=args.max_clips,
                game_id=FINAL_GAME_ID if args.download == "final" else None,
            )
        except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
            print(f"[PROBE FAILED] {exc}", file=sys.stderr)
            return 1
        if args.download != "none" and not (report["world_cup_final_10517"] or {}).get("shards"):
            print("[PROBE FAILED] Could not locate the final in verified train metadata", file=sys.stderr)
            return 1
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        print(payload)
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(payload + "\n", encoding="utf-8")
            print(f"[SAVED] Probe report -> {args.report_json}")
            if args.backup_drive is not None:
                args.backup_drive.mkdir(parents=True, exist_ok=True)
                dst = args.backup_drive / args.report_json.name
                shutil.copy2(args.report_json, dst)
                print(f"[BACKUP] Copied report -> {dst}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
