"""Produce the labeled real-data clips for Gate 1 without a Spark installation."""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from p0_etl.run_p0_etl import resolve_attack_directions, resolve_canonical_team_ids
from v2_dashboard.render import GROUPS, pick_cases, render
from v2_engine.core import evaluate_clip
from v2_engine.provenance import source_fingerprint
from v2_lakehouse.spark_job import write_shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    staging = args.out / "staging"
    staging.mkdir()
    started = time.perf_counter()
    shards = sorted((args.data_dir / "valid" / "shards").glob("*.tar"))
    tasks = [("valid", shard.name) for shard in shards]
    receipts = list(
        write_shards(tasks, args.data_dir, staging, game_ids=None, limit_per_shard=None)
    )
    if sum(item["rows"] for item in receipts) != 12091:
        raise ValueError("Gate 1 needs the entire tracking-full validation split")
    print("Prepared all 12,091 validation clips", flush=True)

    coords = defaultdict(lambda: ([], []))
    shots = defaultdict(list)
    observations = []
    metadata_cols = (
        "game_id",
        "period",
        "team_side",
        "team_observed",
        "home_gk_x",
        "away_gk_x",
        "shot_x",
    )
    for path in sorted(staging.glob("*.parquet")):
        if not {"visibility", "position_group", "touch_side"}.issubset(
            pq.read_schema(path).names
        ):
            raise RuntimeError(
                "Rebuild Gate 1 staging from tracking-full to include visibility and touch evidence"
            )
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=list(metadata_cols)
        ):
            for row in batch.to_pylist():
                key = (row["game_id"], row["period"])
                coords[key][0].extend(row["home_gk_x"])
                coords[key][1].extend(row["away_gk_x"])
                if row["team_side"] and row["shot_x"] is not None:
                    shots[(*key, row["team_side"])].append(row["shot_x"])
                observations.append(
                    (row["game_id"], row["team_side"], row["team_observed"])
                )
    medians = {
        key: tuple(float(np.median(x)) if x else None for x in xs)
        for key, xs in coords.items()
    }
    dirs = resolve_attack_directions(medians, shots)
    teams = resolve_canonical_team_ids(observations)
    xt = np.array(json.loads((ROOT / "configs/v2_xt_12x8.json").read_text()))
    coverage = Counter()
    half_window = 3

    def pairs():
        for path in sorted(staging.glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    direction, status = dirs[row["game_id"], row["period"]]
                    away = row["team_side"] == "away"
                    row.update(
                        attack_dir=direction
                        if not away or direction is None
                        else -direction,
                        team_id=teams.get((row["game_id"], row["team_side"])),
                        other_team_id=teams.get(
                            (row["game_id"], "home" if away else "away")
                        ),
                    )
                    feature = evaluate_clip(row, xt, half_window, tier2=True)
                    coverage["events"] += 1
                    coverage["verified_direction"] += status == "verified"
                    yield row, feature

    cases, seen = pick_cases(pairs(), count=4)
    render(
        args.out / "gate1-review.html",
        "破线传球与无球跑动复核",
        cases,
        notes="逐帧核对出球、防线与跑段。九类动作每类至少确认三个片段，再导出复核记录。",
        review={
            "source_fingerprint": source_fingerprint(),
            "half_window": half_window,
            "required": list(GROUPS),
        },
    )
    report = {
        "source_shards": receipts,
        "coverage": dict(coverage),
        "candidates": seen,
        "samples": {
            kind: [case["id"] for case in cases if case["label"] == kind]
            for kind in GROUPS
        },
        "source_fingerprint": source_fingerprint(),
        "velocity_half_window": half_window,
        "wall_time_s": time.perf_counter() - started,
        "review_status": "requires_visual_review",
        "candidate_count_pass": all(seen[k] >= 3 for k in GROUPS),
    }
    (args.out / "gate1-samples.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "source_shards"},
            indent=2,
        )
    )
    if not report["candidate_count_pass"]:
        raise RuntimeError(
            "Not enough candidates for all nine classes. Review the extraction before continuing."
        )


if __name__ == "__main__":
    main()
