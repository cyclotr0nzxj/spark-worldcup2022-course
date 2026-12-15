"""Isolate file-trigger overhead using the very same serialized frame packets.

availableNow + memory sink. Read only, no Python UDF, no model and no rendering.
This is a scheduling diagnostic, not a speed ratio or a field latency test.
"""

from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path

from common.spark_utils import build_spark
from scripts.v2_pass_direct_design import out, save


def measure(spark, folder: Path, lines: list[str]):
    source = folder / "source"
    source.mkdir()
    for i in range(0, len(lines), 30):
        (source / f"block-{i:04}.txt").write_text("\n".join(lines[i : i + 30]) + "\n")
    query = (
        spark.readStream.option("maxFilesPerTrigger", 1)
        .text(str(source))
        .writeStream.format("memory")
        .queryName("packet_probe")
        .option("checkpointLocation", str(folder / "checkpoint"))
        .trigger(availableNow=True)
        .start()
    )
    try:
        query.awaitTermination()
        # No result is accepted until every message can be recovered bit for bit.
        seen = [r.value for r in spark.table("packet_probe").collect()]
        assert sorted(seen) == sorted(lines)
        active = [row for row in query.recentProgress if row["numInputRows"]]
        assert len(active) == (len(lines) + 29) // 30
        duration = [int(row["durationMs"]["triggerExecution"]) for row in active]
        return {
            "app": spark.sparkContext.applicationId,
            "master": spark.sparkContext.master,
            "spark": spark.version,
            "batches": len(active),
            "n": len(seen),
            "rows": [int(row["numInputRows"]) for row in active],
            "trigger_ms": duration,
            "warm_median_ms": statistics.median(duration[1:]),
            "scope": "availableNow, one text file per batch to a memory sink, no scoring. First batch excluded only from warm median.",
        }
    finally:
        if query.isActive:
            query.stop()


def main():
    base = out()
    lines = (base / "private/ticks.jsonl").read_text().splitlines()
    with tempfile.TemporaryDirectory(dir=base / "scratch") as temp:
        spark = build_spark(
            "WC22-FileProbe",
            extra_conf={
                "spark.ui.enabled": "false",
                "spark.driver.bindAddress": "127.0.0.1",
                "spark.local.dir": temp,
                "spark.sql.warehouse.dir": temp + "/warehouse",
            },
        )
        try:
            measurement = measure(spark, Path(temp), lines)
        finally:
            spark.stop()
    save(base / "checks/microbatch.json", measurement)
    print(json.dumps(measurement))


if __name__ == "__main__":
    main()
