"""Run compact Spark contact extraction. Compare identical inputs and serialized outputs."""

from __future__ import annotations

import statistics
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from v2_engine.action_lab import clips_path, dump, record_plan, root, session, stage
from v2_engine.contact import FRAME, HEADER, arrow_batches, evaluate, pandas_batches
from v2_engine.phase import (
    MINUTE_SCHEMA,
    checks,
    grouped_minutes,
)

EVIDENCE = """
split string, sample_id string, game_id string, period int, action string, home string, away string,
side int, direction int, match_ms long, position_ms long, available_ms long, anchor int, jerseys string,
local_speed double, trace binary
"""


def evaluate_arrow(records):
    return pa.StructArray.from_arrays(
        list(pa.RecordBatch.from_pylist([evaluate(r) for r in records.to_pylist()], schema=HEADER).columns),
        names=HEADER.names,
    )


def methods(clips):
    from pyspark.sql import functions as F

    choices = {
        "arrow_map": clips.mapInArrow(arrow_batches, EVIDENCE),
        "pandas_map": clips.mapInPandas(pandas_batches, EVIDENCE),
    }
    if hasattr(F, "arrow_udf"):
        udf = F.arrow_udf(evaluate_arrow, returnType=EVIDENCE)
        choices["arrow_udf"] = clips.select(udf(F.struct(*clips.columns)).alias("packet")).select(
            "packet.*"
        )
    return choices


def assert_outputs(a, b):
    """Each mode must match shirt IDs, trace bytes including nulls and original sample keys."""
    import pandas as pd

    def table(p):
        df = pq.read_table(p, use_threads=False).to_pandas().sort_values("sample_id")
        if df.sample_id.duplicated().any():
            raise AssertionError("Duplicate sample")
        return df.reset_index(drop=True)

    x, y = table(a), table(b)
    pd.testing.assert_frame_equal(x, y, check_exact=True)
    return len(x)


def benchmark(n=1024, repeats=3):
    from pyspark.sql import functions as F

    out = root() / "scratch" / "interfaces"
    out.mkdir(exist_ok=True)
    with session("interfaces") as spark:
        stage(spark, "sample")
        # Hash the IDs first. Never sort every full tensor to draw the sample.
        all_clips = spark.read.parquet(str(clips_path())).filter("period IN (1,2)")
        ids = all_clips.select("sample_id").orderBy(F.xxhash64("sample_id")).limit(n)
        path = out / "input"
        if not (path / "_SUCCESS").exists():
            all_clips.join(F.broadcast(ids), "sample_id").coalesce(2).write.mode("overwrite").parquet(
                str(path)
            )
        sample = spark.read.parquet(str(path))
        assert sample.count() == n
        tests = methods(sample)
        order = list(tests)
        results = {k: [] for k in tests}
        for k, query in tests.items():
            assert "Exchange" not in record_plan(query, "interface_" + k)
        for i in range(repeats + 1):
            rotated = order[i % len(order) :] + order[: i % len(order)]
            for k in rotated:
                stage(spark, f"{k}_{i}")
                start = time.monotonic()
                tests[k].write.mode("overwrite").parquet(str(out / k))
                results[k].append(time.monotonic() - start)
                if k != order[0]:
                    assert assert_outputs(out / order[0], out / k) == n
                print(k, i, round(results[k][-1], 3), flush=True)
        dump(
            "interfaces",
            {
                "rows": n,
                "repeats": repeats,
                "including_warmup_sec": results,
                "median_sec": {k: statistics.median(v[1:]) for k, v in results.items()},
                "identical": True,
                "fields": HEADER.names,
            },
        )


def guard_evidence(target):
    """Reconcile every Spark clip with its independent non-Spark control execution."""
    import hashlib
    import json

    def scan(path):
        signatures = {}
        for f in sorted(path.glob("part*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(128, use_threads=False):
                for r in batch.to_pylist():
                    key = r["sample_id"]
                    assert key not in signatures, key
                    trace = np.frombuffer(r.pop("trace"), FRAME)
                    # Numerical changes at array precision across NumPy versions are permissible
                    # only for the recorded diagnostics. The Boolean decisions must match.
                    evidence = hashlib.sha256()
                    for k in FRAME.names:
                        if k not in ("distance", "closing"):
                            evidence.update(trace[k].tobytes())
                    speed = r.pop("local_speed")
                    evidence.update(json.dumps(r, sort_keys=True).encode())
                    signatures[key] = (evidence.digest(), speed)
        return signatures

    reference = scan(root() / "scratch" / "reference")
    actual = scan(target)
    assert actual.keys() == reference.keys() and len(actual) == 86634
    mismatches = sum(reference[k][0] != actual[k][0] for k in actual)
    speed_errors = [
        abs(reference[k][1] - actual[k][1])
        for k in actual
        if reference[k][1] is not None and actual[k][1] is not None
    ]
    missing = sum((reference[k][1] is None) != (actual[k][1] is None) for k in actual)
    summary = {
        "checked": len(actual),
        "mismatched_frames_or_metadata": mismatches,
        "missing_speeds": missing,
        "max_speed_difference": max(speed_errors),
    }
    dump("evidence_control", summary)
    assert not mismatches and not missing and max(speed_errors) <= 1e-6, summary


def core_metrics(method="arrow_map"):
    import pandas as pd
    from pyspark.sql import functions as F

    out = root() / "parquet"
    if (out / "trace").exists():
        raise FileExistsError("Use a fresh RUN_ID to measure the selected evidence method")
    with session("core_metrics") as spark:
        clips = spark.read.parquet(str(clips_path())).filter("period IN (1,2)")
        stage(spark, "evidence_" + method)
        path = out / "trace"
        available = methods(clips)
        if method not in available:
            raise ValueError(f"Unknown or unavailable evidence method {method}, choose from {list(available)}")
        query = available[method]
        plan = record_plan(query, "trace_local")
        assert "Exchange" not in plan
        query.write.parquet(str(path))
        stage(spark, "period_stitch")
        source = spark.read.parquet(str(path))
        minutes = source.groupBy("game_id", "period").applyInPandas(grouped_minutes, MINUTE_SCHEMA)
        record_plan(minutes, "minutes")
        minutes.write.mode("overwrite").parquet(str(out / "minutes"))
        stable = spark.read.parquet(str(out / "minutes"))
        stage(spark, "aggregate_check")
        counts = (
            stable.agg(
                F.countDistinct("game_id").alias("games"),
                F.countDistinct("team_id").alias("teams"),
                F.countDistinct("game_id", "period").alias("halves"),
                F.sum("presses").alias("presses"),
                F.sum("sequences").alias("sequences"),
            )
            .first()
            .asDict()
        )
        assert (counts["games"], counts["teams"], counts["halves"]) == (64, 32, 128)
        data = pd.read_parquet(out / "minutes")
        assert not data.duplicated(["game_id", "period", "team_id", "minute"]).any()
        reference = pd.read_parquet(root() / "scratch/control_minutes.parquet")
        counts["minute_control"] = checks(reference, data)
        counts["method"] = method
        dump("core_metrics", counts)
        print(counts, flush=True)
    guard_evidence(path)


# A frame row still retains its player vector, so this is a stronger baseline
# than splitting into one row for every (frame, player) pair.
FRAME_COLUMNS = (
    "frame_num",
    "video_ms",
    "period_slots",
    "ball_xyz",
    "ball_source",
    "touch",
    "positions",
    "sources",
    "roles",
    "visibility",
    "position_group",
    "touch_side",
)
META_COLUMNS = (
    "split",
    "game_id",
    "period",
    "action",
    "home_jerseys",
    "away_jerseys",
    "home_team_id",
    "away_team_id",
    "team_side",
    "home_attack_dir",
    "attack_dir",
    "match_ms",
    "position_ms",
    "last_available_ms",
    "anchor",
)


def explode_input(compact):
    """Project materialised native frames. Header is stored only once per clip."""
    from pyspark.sql import functions as F

    from v2_lakehouse.compact import SLOTS

    expanded = compact.withColumn("slot", F.explode(F.sequence(F.lit(0), F.lit(SLOTS - 1))))
    fields = []
    for key in FRAME_COLUMNS:
        width = f"CAST(length({key}) / {SLOTS} AS INT)"
        fields.append(F.expr(f"substring({key},1+slot*{width},{width})").alias(key))
    metadata = F.when(F.col("slot") == 0, F.struct(*META_COLUMNS)).alias("meta")
    return expanded.select("sample_id", "slot", metadata, *fields)


def rebuild_arrow(batch_stream):
    from v2_lakehouse.compact import SLOTS

    slots = list(range(SLOTS))
    for batch in batch_stream:
        output = []
        for row in batch.to_pylist():
            frames = row["frames"]
            assert [f["slot"] for f in frames] == slots
            record = dict(row["meta"], sample_id=row["sample_id"])
            for name in FRAME_COLUMNS:
                record[name] = b"".join(f[name] for f in frames)
            output.append(evaluate(record))
        yield pa.RecordBatch.from_pylist(output, schema=HEADER)


def layout_benchmark(repeats=3):
    """One event versus 144 chronological frames. All timers include Parquet output."""
    from pyspark.sql import functions as F

    from v2_lakehouse.compact import SLOTS

    out = root() / "scratch" / "layouts"
    out.mkdir(exist_ok=True)
    source = root() / "scratch" / "interfaces" / "input"
    with session("layouts") as spark:
        stage(spark, "frame_input")
        clips = spark.read.parquet(str(source)).select("sample_id", *META_COLUMNS, *FRAME_COLUMNS)
        flat_path = out / "frame_input"
        projection = explode_input(clips)
        record_plan(projection, "frame_projection")
        projection.write.mode("overwrite").parquet(str(flat_path))
        flat = spark.read.parquet(str(flat_path))
        n = clips.count()
        flat_n = flat.count()
        assert n > 0 and flat_n == SLOTS * n
        grouped = flat.groupBy("sample_id").agg(
            F.first("meta", ignorenulls=True).alias("meta"),
            F.sort_array(F.collect_list(F.struct("slot", *FRAME_COLUMNS))).alias("frames"),
        )
        queries = {
            "compact": clips.mapInArrow(arrow_batches, EVIDENCE),
            "frames": grouped.mapInArrow(rebuild_arrow, EVIDENCE),
        }
        plans = {k: record_plan(df, "layout_" + k) for k, df in queries.items()}
        assert "Exchange" not in plans["compact"] and "Exchange" in plans["frames"]
        times = {k: [] for k in queries}
        raw = root() / "scratch" / "interfaces" / "arrow_map"
        for i in range(repeats + 1):
            for k in ("compact", "frames") if i % 2 == 0 else ("frames", "compact"):
                stage(spark, f"layout_{k}_{i}")
                then = time.monotonic()
                queries[k].write.mode("overwrite").parquet(str(out / k))
                times[k].append(time.monotonic() - then)
                assert assert_outputs(raw, out / k) == n
                print(k, i, round(times[k][-1], 3), flush=True)
        medians = {k: statistics.median(v[1:]) for k, v in times.items()}
        dump(
            "layouts",
            {
                "identical": True,
                "clips": n,
                "frames": flat_n,
                "including_warmup_sec": times,
                "repeats": repeats,
                "median_sec": medians,
                "ratio": medians["frames"] / medians["compact"],
                "source_bytes": {
                    k: sum(f.stat().st_size for f in p.glob("part*parquet"))
                    for k, p in [("compact", source), ("frames", flat_path)]
                },
            },
        )
