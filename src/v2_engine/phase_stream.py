"""Replay 64 historical match clocks through a checkpointed Spark stateful query."""

from __future__ import annotations

import json
import os
import time
from functools import partial

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from v2_engine.action_lab import dump, root, session, stage
from v2_engine.contact import HEADER
from v2_engine.fixed_trends import CASES, base, compare_fixed
from v2_engine.match_updates import freeze_references, verify_labels
from v2_engine.period_state import (
    CLOCK,
    EXPIRED,
    HALF_MS,
    OUTPUT,
    PERIOD_BATCHES,
    STEP_MS,
    TICKS,
    decode,
    digest,
    ready_time,
    update_half,
    wave_of,
)
from v2_engine.phase import checks
from v2_engine.possession import groups

SCHEMA = HEADER.append(pa.field("wave", pa.int32())).append(pa.field("ready_ms", pa.int64()))
RESTART_AFTER = 4


def half_feed(game, period, rows):
    """Offer real events by availability and issue one clock marker per tick, even in a gap."""
    ticks = [[] for _ in range(PERIOD_BATCHES)]
    for row in sorted(rows, key=lambda r: (r["position_ms"], r["sample_id"])):
        if row["split"] in (CLOCK, EXPIRED):
            raise ValueError("Reserved replay namespace in source")
        ticks[wave_of(row) % PERIOD_BATCHES].append(dict(row, ready_ms=ready_time(row)))
    if len(ticks[0]) < 3:
        raise ValueError("The replay fixture requires three opening clips per half")

    # Delay a genuine clip by one tick, including in both examples. Repeat another
    # after the checkpoint restart. An unseen key older than 20 minutes tests late
    # rejection independently of deduplication.
    ticks[1].append(ticks[0].pop(1))
    duplicate = ticks[0][0]
    expired = dict(ticks[0][1], split=EXPIRED)
    for tick, items in enumerate(ticks):
        wave = (period - 1) * PERIOD_BATCHES + tick
        marker = {
            "game_id": game,
            "period": period,
            "split": CLOCK,
            "sample_id": f"{game}-{wave}",
            "ready_ms": min(HALF_MS, (tick + 1) * STEP_MS) - 1,
            "home": rows[0]["home"],
            "away": rows[0]["away"],
        }
        # A separate expected ledger contains only unique, admissible source events.
        offered = [*items, marker]
        if tick == RESTART_AFTER:
            offered.append(duplicate)
        if tick == 9:
            offered.append(expired)
        yield wave, items, [dict(r, wave=wave) for r in offered]


def feed(folder, selected=None):
    folder.mkdir(parents=True)
    writers = [
        pq.ParquetWriter(folder / f"tick-{k:02d}.parquet", SCHEMA, compression="zstd")
        for k in range(2 * PERIOD_BATCHES)
    ]
    total = halves = deferred = 0
    arrivals, expected = [], []
    try:
        for game, period, rows in groups(base() / "parquet/trace", selected):
            total += len(rows)
            halves += 1
            deferred += sum(
                wave_of(r) % PERIOD_BATCHES != min(TICKS, (r["match_ms"] - (period - 1) * HALF_MS) // STEP_MS)
                for r in rows
            )
            for wave, items, records in half_feed(game, period, rows):
                writers[wave].write_table(pa.Table.from_pylist(records, schema=SCHEMA))
                expected.append(
                    {
                        "game_id": game,
                        "period": period,
                        "wave": wave,
                        "added": len(items),
                        "input_digest": digest(items),
                    }
                )
                if game in CASES:
                    arrivals.extend(
                        {
                            "game_id": game,
                            "period": period,
                            "wave": wave,
                            "sample_id": r["sample_id"],
                            "ready_ms": r["ready_ms"],
                        }
                        for r in items
                    )
    finally:
        for writer in writers:
            writer.close()
    for k, file in enumerate(sorted(folder.glob("tick-*.parquet"))):
        assert pq.read_metadata(file).num_rows > 0
        os.utime(file, (1700000000 + k, 1700000000 + k))
    if selected is None:
        assert total == 86634 and halves == 128
    report = {
        "clips": total,
        "games": halves // 2,
        "clock_markers": len(expected),
        "inserted_duplicates": halves,
        "delayed": halves,
        "expired_probes": halves,
        "deferred_until_last_frame": deferred,
        "files": 2 * PERIOD_BATCHES,
    }
    pd.DataFrame(expected).to_parquet(folder.parent / "expected.parquet", index=False)
    pd.DataFrame(arrivals).to_csv(folder.parent / "case_arrivals.csv", index=False)
    (folder.parent / "feed.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Input ready", report, flush=True)
    return report


def run_stream(spark, destination, references):
    from pyspark.sql import functions as F
    from pyspark.sql.streaming.state import GroupStateTimeout

    source = destination / "incoming"
    schema = spark.read.parquet(str(source)).schema
    events = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(str(source))
    # Keep added time distinct from the next half on the virtual match clock.
    stamped = events.withColumn(
        "event_time", F.expr("timestamp_millis(86400000L + (period-1)*7200000L + ready_ms)")
    )
    accepted = stamped.withWatermark("event_time", "20 minutes").dropDuplicatesWithinWatermark(
        ["split", "sample_id"]
    )
    updates = (
        accepted.drop("event_time")
        .groupBy("game_id", "period")
        .applyInPandasWithState(
            partial(update_half, references=references),
            outputStructType=OUTPUT,
            stateStructType="tick int, packet binary",
            outputMode="Append",
            timeoutConf=GroupStateTimeout.NoTimeout,
        )
    )
    query = (
        updates.writeStream.format("parquet")
        .option("checkpointLocation", str(destination / "checkpoint"))
        .outputMode("append")
        .trigger(availableNow=True)
        .start(str(destination / "updates"))
    )
    query.awaitTermination()
    result = []
    for p in query.recentProgress:
        progress = json.loads(p.json)
        ops = progress["stateOperators"]
        if len(ops) != 2:
            raise ValueError("Expected both watermark deduplication and per-half state")
        dedup = next(op for op in ops if "numDroppedDuplicateRows" in op["customMetrics"])
        reducer = next(op for op in ops if op is not dedup)
        result.append(
            {
                "batch": progress["batchId"],
                "input": progress["numInputRows"],
                "ms": progress["durationMs"]["triggerExecution"],
                "watermark": progress["eventTime"]["watermark"],
                "watermark_dropped": dedup["numRowsDroppedByWatermark"],
                "duplicates": dedup["customMetrics"]["numDroppedDuplicateRows"],
                "state_rows": reducer["numRowsTotal"],
                "state_updates": reducer["numRowsUpdated"],
                "state_removed": reducer["numRowsRemoved"],
                "dedup_keys": dedup["numRowsTotal"],
                "operators": [op["operatorName"] for op in ops],
            }
        )
    return result


def replay():
    out = root()
    staging = out / "scratch/clock_source"
    if staging.exists():
        raise FileExistsError("Use a fresh RUN_ID for replay; the previous clock source is preserved")
    info = feed(staging / "files")
    sources = sorted((staging / "files").glob("tick-*.parquet"))
    assert len(sources) == info["files"]
    info["references"] = freeze_references()
    conf = {
        "spark.sql.streaming.stateStore.providerClass": "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
        "spark.sql.streaming.minBatchesToRetain": "2",
        "spark.sql.streaming.stateStore.rocksdb.boundedMemoryUsage": "true",
        "spark.sql.streaming.stateStore.rocksdb.maxMemoryUsageMB": os.getenv("ROCKS_MEMORY_MB", "96"),
        "spark.sql.streaming.stateStore.rocksdb.changelogCheckpointing.enabled": "true",
        "spark.sql.streaming.stateStore.rocksdb.trackTotalNumberOfRows": "true",
        "spark.sql.parquet.enableVectorizedReader": "false",
    }
    with session("stream_clock", **conf) as spark:
        dst = out / "scratch" / ("clock_" + spark.sparkContext.applicationId)
        incoming = dst / "incoming"
        incoming.mkdir(parents=True)
        info["archive"] = str(dst.relative_to(out))
        info["app"] = spark.sparkContext.applicationId
        started = time.perf_counter()
        stage(spark, "stream_clock")
        for file in sources[:RESTART_AFTER]:
            os.link(file, incoming / file.name)
        first = run_stream(spark, dst, info["references"])
        assert first[-1]["batch"] == RESTART_AFTER - 1 and first[-1]["state_rows"] == info["games"]
        print("Restart with live match states", first[-1], flush=True)
        for file in sources[RESTART_AFTER:]:
            os.link(file, incoming / file.name)
        later = run_stream(spark, dst, info["references"])
        assert later[0]["batch"] == RESTART_AFTER
        info["resumed_at"] = RESTART_AFTER
        info["batches"] = first + later
        info["wall_s"] = time.perf_counter() - started
        times = [p["ms"] for p in info["batches"]]
        info["trigger_ms"] = {str(v): float(np.percentile(times, v)) for v in (50, 95, 100)}
        dump("stream_clock", info)
    verify_stream(dst, info)


def verify_stream(dst, info):
    """Audit persisted summaries. No driver-side reconstruction from clip traces."""
    batches = info["batches"]
    assert [p["batch"] for p in batches] == list(range(2 * PERIOD_BATCHES))
    assert sum(p["input"] for p in batches) == sum(
        info[k] for k in ("clips", "clock_markers", "inserted_duplicates", "expired_probes")
    )
    assert sum(p["watermark_dropped"] for p in batches) == info["expired_probes"]
    assert sum(p["duplicates"] for p in batches) == info["inserted_duplicates"]
    assert batches[RESTART_AFTER]["duplicates"] == info["games"]
    for p in batches:
        closed = p["batch"] % PERIOD_BATCHES == TICKS
        assert p["state_rows"] == (0 if closed else info["games"])
        assert p["state_removed" if closed else "state_updates"] == info["games"]

    keys = ["game_id", "period", "wave"]
    expected = pd.read_parquet(root() / "scratch/clock_source/expected.parquet").sort_values(keys)
    actual = pd.read_parquet(dst / "updates").sort_values(keys)
    assert len(actual) == info["games"] * 32 and not actual.duplicated(keys).any()
    pd.testing.assert_frame_equal(
        actual[expected.columns].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    assert actual.added.sum() == info["clips"] and actual.delayed.sum() == info["delayed"]
    assert actual.seen.eq(actual.groupby(["game_id", "period"]).added.cumsum()).all()
    assert actual.closed.eq(actual.wave % PERIOD_BATCHES == TICKS).all()
    assert actual.closed.eq(actual.closed_minutes.notna()).all()
    assert actual.state_bytes.eq(0).eq(actual.closed).all()

    settled = actual[actual.closed]
    closed = pd.concat([decode(packet).to_pandas() for packet in settled.closed_minutes], ignore_index=True)
    info["minutes"] = checks(pd.read_parquet(base() / "parquet/minutes"), closed)
    fixed = pd.read_parquet(root() / "parquet/fixed_intervals")
    info["fixed_error"] = compare_fixed(fixed, closed)
    info["fixed_counts"] = fixed.groupby("width").size().to_dict()
    info["accepted"] = int(actual.added.sum())
    info["closed_halves"] = len(settled)
    info["snapshots"] = len(actual)
    info["peak_compressed_bytes"] = int(actual.groupby("wave").state_bytes.sum().max())
    info["case_delays"] = int(actual.loc[actual.game_id.isin(CASES), "delayed"].sum())
    info["static_label_differences"] = verify_snapshots(settled, info["references"])
    dump("replay_64", info)
    print("Closed stream", info["fixed_counts"], info["fixed_error"], flush=True)


def verify_snapshots(settled, references):
    """Check the worker's visible 3-minute bars and 15-minute labels for all 128 halves."""

    def by_team(name):
        frame = pd.read_csv(root() / "derived" / name, dtype={"game_id": str, "team_id": str})
        return frame.sort_values("end").groupby(["game_id", "period", "team_id"])

    trends = by_team("trend_3min.csv")
    phases = by_team("phases_15min.csv")
    differences = 0
    for row in settled.itertuples():
        snapshot = json.loads(row.snapshot)
        assert len(snapshot["sides"]) == 2
        for team, side in snapshot["sides"].items():
            key = (row.game_id, row.period, team)
            bars = trends.get_group(key)[["speed_bar", "press_bar"]]
            np.testing.assert_allclose(
                np.array(side["bars"], dtype=float), bars, equal_nan=True, rtol=0, atol=1e-6
            )
            expected = phases.get_group(key)
            reference = references.get(row.game_id, references["tournament"])
            differences += verify_labels(side["phases"], expected.code.tolist(), expected, reference)
    return differences
