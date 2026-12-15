"""Spark RDD native-clip staging and match-level normalization on one local VM."""

from collections import defaultdict
from functools import partial
from pathlib import Path
import time
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from p0_etl.run_p0_etl import resolve_attack_directions
from v2_lakehouse.compact import SCHEMA, iter_shard


def write_shards(shards, data_dir, staging, game_ids, limit_per_shard):
    for split, tar_name in shards:
        name = f"{split}-{Path(tar_name).stem}.parquet"
        destination = Path(staging) / name
        temp = destination.with_name(f".{name}.{uuid.uuid4().hex}.tmp")
        started = time.perf_counter()
        batch, count, quality = [], 0, {}
        try:
            with pq.ParquetWriter(temp, SCHEMA, compression="zstd", write_statistics=False) as writer:
                for clip, quality in iter_shard(data_dir, split, tar_name, game_ids, limit_per_shard):
                    batch.append(clip)
                    count += 1
                    if len(batch) >= 128:
                        writer.write_table(pa.Table.from_pylist(batch, SCHEMA))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, SCHEMA))
            temp.replace(destination)
        finally:
            if temp.exists():
                temp.unlink()
        yield {"split": split, "shard": tar_name, "rows": count, "quality": dict(quality),
               "seconds": round(time.perf_counter() - started, 3), "bytes": destination.stat().st_size}


def normalize_matches(spark, clips):
    from pyspark.sql import Window, functions as F

    sides = ("home", "away")
    lookup = []
    plan_frames = []
    for side in sides:
        gk = (
            clips.select("game_id", "period", F.explode(f"{side}_gk_x").alias("gk"))
            .groupBy("game_id", "period").agg(F.percentile_approx("gk", 0.5).alias("median"))
        )
        plan_frames.append(gk)
        lookup.append({(r.game_id, r.period): r.median for r in gk.collect()})
    halves = set(map(tuple, clips.select("game_id", "period").distinct().collect()))
    shots = defaultdict(list)
    for row in clips.filter("shot_x is not null and team_side is not null").select(
        "game_id", "period", "team_side", "shot_x",
    ).toLocalIterator():
        shots[row.game_id, row.period, row.team_side].append(row.shot_x)
    gk_positions = {key: (lookup[0].get(key), lookup[1].get(key)) for key in halves}
    dirs = resolve_attack_directions(gk_positions, shots)
    dir_schema = "game_id string, period int, home_attack_dir int, attack_dir_status string"
    dir_df = spark.createDataFrame([(game, period, *value) for (game, period), value in dirs.items()], dir_schema)
    ranks = Window.partitionBy("game_id", "team_side").orderBy(F.desc("count"), "team_observed")
    teams = (clips.filter("team_side in ('home','away') and team_observed rlike '^[0-9]+$'")
             .groupBy("game_id", "team_side", "team_observed").count()
             .withColumn("rank", F.row_number().over(ranks)).filter("rank = 1"))
    team_rows = {(r.game_id, r.team_side): r.team_observed for r in teams.collect()}
    game_teams = []
    for game in sorted({game for game, _ in halves}):
        home, away = team_rows.get((game, "home")), team_rows.get((game, "away"))
        # Contradictory side evidence invalidates both assignments.
        game_teams.append((game, home if home != away else None, away if home != away else None))
    team_df = spark.createDataFrame(game_teams, "game_id string, home_team_id string, away_team_id string")
    compact = (
        clips.drop("home_gk_x", "away_gk_x", "shot_x", "team_observed")
        .join(F.broadcast(dir_df), ["game_id", "period"], "left")
        .join(F.broadcast(team_df), ["game_id"], "left")
        .withColumn("attack_dir", F.when(F.col("team_side") == "home", F.col("home_attack_dir"))
                    .when(F.col("team_side") == "away", -F.col("home_attack_dir")))
        .withColumn("team_id", F.when(F.col("team_side") == "home", F.col("home_team_id"))
                    .when(F.col("team_side") == "away", F.col("away_team_id")))
        .withColumn("other_team_id", F.when(F.col("team_side") == "home", F.col("away_team_id"))
                    .when(F.col("team_side") == "away", F.col("home_team_id")))
    )
    return compact, dirs, game_teams, plan_frames + [teams]


def build_lakehouse(spark, data_dir, out, splits, game_ids=None, limit_per_shard=None, full=False):
    from pyspark.sql import functions as F

    stage = out / "shard-staging"
    stage.mkdir()
    tasks = [(split, p.name) for split in splits for p in sorted((data_dir / split / "shards").glob("*.tar"))]
    if not tasks:
        raise RuntimeError(f"No TAR input in {data_dir}")
    started = time.perf_counter()
    results = (spark.sparkContext.parallelize(tasks, len(tasks))
               .mapPartitions(partial(write_shards, data_dir=str(data_dir), staging=str(stage),
                                      game_ids=game_ids, limit_per_shard=limit_per_shard)).collect())
    clips = spark.read.parquet(str(stage))
    summary = clips.agg(F.count("*").alias("rows"), F.countDistinct("split", "sample_id").alias("distinct"),
                        F.countDistinct("game_id").alias("games")).first().asDict()
    actual_splits = {r.split: r["count"] for r in clips.groupBy("split").count().collect()}
    if summary["rows"] != summary["distinct"] or summary["rows"] == 0:
        raise RuntimeError(f"Invalid compact event keys: {summary}")
    if full and (summary["games"] != 64 or actual_splits != {"train": 62159, "valid": 12091, "test": 13689}):
        raise RuntimeError(f"Full-run count mismatch: {summary} {actual_splits}")
    compact, dirs, teams, aggregation_plans = normalize_matches(spark, clips)
    compact.write.mode("error").parquet(str(out / "clips_compact.parquet"), compression="zstd")
    report = {**summary, "splits": actual_splits, "shards": results, "seconds": time.perf_counter() - started,
              "match_directions": [{"game_id": g, "period": p, "home_attack_dir": d, "status": s}
                                   for (g, p), (d, s) in sorted(dirs.items())],
              "team_mapping": teams}
    return report, aggregation_plans
