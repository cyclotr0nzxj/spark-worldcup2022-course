"""Nine independent attack actions. Match the frozen action kernel, collapse duplicate runs."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from v2_engine.action_lab import clips_path, dump, record_plan, root, stage
from v2_engine.contact import KINDS
from v2_engine.core import RUN_CLASSES

ACTION_COLS = (
    "game_id",
    "period",
    "team_id",
    "sample_id",
    "split",
    "match_ms",
    "position_ms",
    "pass_break_mode",
    "next_touch_team",
    "off_ball_runs",
)


def merge_runs(candidates):
    """A continuous observed run from two clips has one identity in source time.

    Conflicting actions remain in the ledger but are not assigned a unique type.
    A single representative retains the clip's replay slot and attack context.
    """
    by_player = defaultdict(list)
    for run in candidates:
        by_player[run["jersey"]].append(run)
    output = []
    for jersey, runs in sorted(by_player.items()):
        runs.sort(key=lambda r: (r["first"], r["last"], r["sample_id"]))
        clusters = []
        last = -1
        for run in runs:
            if run["first"] > last:
                clusters.append([])
            clusters[-1].append(run)
            last = max(last, run["last"])
        for cluster in clusters:
            types = sorted({r["kind"] for r in cluster})
            # Longest directly seen portion. Ties use source time only, never the pass type.
            rep = min(cluster, key=lambda r: (r["first"] - r["last"], r["position_ms"], r["sample_id"]))
            output.append(
                {
                    **rep,
                    "kind": types[0] if len(types) == 1 else "ambiguous",
                    "source_first": min(x["first"] for x in cluster),
                    "source_last": max(x["last"] for x in cluster),
                    "copies": len(cluster),
                    "types": "|".join(types),
                }
            )
    return output


def extract_runs(rows):
    candidates = []
    for r in rows:
        frames = np.frombuffer(r["frame_num"], "<i8")
        shirts = list(r["home_jerseys"]) + list(r["away_jerseys"])
        for run in json.loads(r["off_ball_runs"]):
            if run["kind"] not in RUN_CLASSES:
                continue
            i, j = int(run["start"]), int(run["end"])
            a, b = int(frames[i]), int(frames[j])
            assert b - a == j - i and a >= 0 and j > i
            candidates.append(
                {
                    "game_id": r["game_id"],
                    "period": r["period"],
                    "team_id": r["team_id"],
                    "sample_id": r["sample_id"],
                    "position_ms": r["position_ms"],
                    "match_ms": r["match_ms"],
                    "kind": run["kind"],
                    "jersey": str(shirts[run["player_index"]]),
                    "first": a,
                    "last": b,
                    "start_slot": i,
                    "end_slot": j,
                    "path_m": run["path_m"],
                }
            )
    return merge_runs(candidates)


RUN_FIELDS = [
    "game_id",
    "period",
    "team_id",
    "sample_id",
    "position_ms",
    "match_ms",
    "kind",
    "jersey",
    "first",
    "last",
    "start_slot",
    "end_slot",
    "path_m",
    "source_first",
    "source_last",
    "copies",
    "types",
]
RUN_SCHEMA = (
    "game_id string, period int, team_id string, sample_id string, position_ms long, "
    "match_ms long, kind string, jersey string, first long, last long, start_slot int, "
    "end_slot int, path_m double, source_first long, source_last long, copies int, types string"
)


def dedup_group(frame):
    return pd.DataFrame(extract_runs(frame.to_dict("records")), columns=RUN_FIELDS)


def aggregate_actions(spark):
    from pyspark.sql import functions as F

    p = root() / "parquet"
    stage(spark, "run_candidates")
    features = (
        spark.read.parquet(str(p / "actions")).where("action in ('PASS','CROSS')").select(*ACTION_COLS)
    )
    # The denominator is the set of pass/cross anchors with a valid ball at release.
    # A blank pass mode means "no classified line break seen", not a negative label.
    roster = spark.read.parquet(str(clips_path())).where("period IN (1,2) and anchor is not null")
    anchor = (
        roster.select("sample_id", "anchor", "ball_source")
        .where(F.expr("hex(substring(ball_source,anchor+1,1)) IN ('01','02')"))
        .select("sample_id")
    )
    releases = features.join(F.broadcast(anchor), "sample_id")
    annotated = releases.where(F.col("off_ball_runs").rlike('"kind":"(' + "|".join(RUN_CLASSES) + ')"'))
    run_raw = roster.select("sample_id", "frame_num", "home_jerseys", "away_jerseys").join(
        F.broadcast(annotated), "sample_id"
    )
    classified = run_raw.groupBy("game_id", "period", "team_id").applyInPandas(dedup_group, RUN_SCHEMA)
    record_plan(classified, "runs_dedup")
    classified.write.mode("overwrite").parquet(str(p / "runs"))
    stage(spark, "nine_actions")
    runs = spark.read.parquet(str(p / "runs")).filter("kind != 'ambiguous'")
    reduced = runs.groupBy("sample_id").agg(
        *[F.sum(F.when(F.col("kind") == k, 1).otherwise(0)).alias(k) for k in RUN_CLASSES]
    )
    base = (
        releases.drop("off_ball_runs")
        .join(F.broadcast(reduced), "sample_id", "left")
        .fillna(0, subset=list(RUN_CLASSES))
    )
    for name in KINDS[:3]:
        base = base.withColumn(name, F.when(F.col("pass_break_mode") == name, 1).otherwise(0))
    # Exclude stoppage from fixed phases only. Every event remains available for the full tally.
    base = base.withColumn(
        "minute", F.floor((F.col("match_ms") - (F.col("period") - 1) * 2700000) / 60000) + 1
    )
    record_plan(base, "basket")
    base.write.mode("overwrite").parquet(str(p / "baskets"))
    stage(spark, "action_bins")
    sets = spark.read.parquet(str(p / "baskets"))
    grouped = sets.groupBy("game_id", "period", "team_id", "split", "minute").agg(
        F.count("*").alias("observed_passes"), *[F.sum(k).alias(k) for k in KINDS]
    )
    record_plan(grouped, "action_minute")
    grouped.write.mode("overwrite").parquet(str(p / "action_minute"))


def audit_actions():
    p = root() / "parquet"
    runs = pd.read_parquet(p / "runs")
    baskets = pd.read_parquet(p / "baskets")
    raw = pd.read_parquet(
        p / "actions", columns=["sample_id", "action", "pass_break_mode", "off_ball_runs"]
    )
    assert not baskets.sample_id.duplicated().any()
    assert not runs.duplicated(["game_id", "period", "team_id", "jersey", "source_first"]).any()
    summary = {
        "release_opportunities": int(raw.action.isin(["PASS", "CROSS"]).sum()),
        "valid_releases": len(baskets),
        "unique_runs": len(runs),
        "raw_run_observations": int(runs.copies.sum()),
        "run_conflicts": int((runs.kind == "ambiguous").sum()),
        "by_kind": {k: int(baskets[k].sum()) for k in KINDS},
        "same_team_touch": {
            k: int(((baskets.pass_break_mode == k) & (baskets.next_touch_team == "own")).sum())
            for k in KINDS[:3]
        },
    }
    assert (baskets[list(KINDS[:3])].sum(axis=1) <= 1).all()
    assert len(runs) == sum(summary["by_kind"][k] for k in RUN_CLASSES) + summary["run_conflicts"]
    for k in KINDS[:3]:
        assert summary["by_kind"][k] == int((raw.pass_break_mode == k).sum())
    # Verify the native running labels in every participating source clip.
    raw_pass = raw[raw.sample_id.isin(baskets.sample_id)]
    n = sum(
        x["kind"] in RUN_CLASSES for serialized in raw_pass.off_ball_runs for x in json.loads(serialized)
    )
    assert n == summary["raw_run_observations"]
    dump("nine_actions", summary)
    print(summary, flush=True)
    runs.to_csv(root() / "derived" / "runs.csv", index=False, encoding="utf-8-sig")
    baskets[baskets[list(KINDS)].sum(axis=1) > 0].to_csv(
        root() / "derived" / "classified_passes.csv", index=False, encoding="utf-8-sig"
    )
