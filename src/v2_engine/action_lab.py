"""Independent experiments on the reviewed v2 compact table. Never writes to the input."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from common.spark_utils import build_spark, get_output_root, get_repo_root
from v2_engine.core import FEATURE_SCHEMA, RUN_CLASSES, evaluate_clip_batch
from v2_engine.provenance import source_fingerprint

PASS_MODES = ("Through", "Around", "Over")
FINAL = "10517"


def root():
    out, _ = get_output_root()
    for name in ("checks", "derived", "images", "video", "scratch"):
        (out / name).mkdir(parents=True, exist_ok=True)
    return out


def clips_path():
    return Path(os.environ["DATA_DIR"]).resolve() / "clips_compact.parquet"


def checksum(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(name, obj):
    path = root() / "checks" / (name + ".json")
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n")
    temp.replace(path)


def record_plan(table, name):
    plan = table._jdf.queryExecution().executedPlan().toString()
    (root() / "checks" / (name + ".txt")).write_text(plan)
    return plan


def stage(spark, name):
    print(time.strftime("%H:%M:%S"), name, flush=True)
    spark.sparkContext.setJobGroup(name, name)


@contextmanager
def session(name, **extra):
    out = root()
    logs = out / "logs" / name
    logs.mkdir(exist_ok=True)
    options = {
        "spark.sql.session.timeZone": "UTC",
        "spark.local.dir": str(out / "scratch"),
        "spark.sql.warehouse.dir": str(out / "scratch" / "warehouse"),
        "spark.ui.enabled": "false",
        "spark.eventLog.enabled": "true",
        "spark.eventLog.dir": logs.as_uri(),
        "spark.eventLog.compress": "false",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.parquet.columnarReaderBatchSize": "128",
        "spark.sql.execution.arrow.maxRecordsPerBatch": os.getenv("SPARK_ARROW_ROWS", "48"),
        "spark.sql.files.maxPartitionBytes": "33554432",
        "spark.sql.files.openCostInBytes": "8388608",
        "spark.driver.bindAddress": "127.0.0.1",
        "spark.sql.streaming.noDataMicroBatches.enabled": "false",
    }
    options.update(extra)
    start = time.monotonic()
    spark = build_spark("WC22-" + name, extra_conf=options)
    meta = {
        "version": spark.version,
        "master": spark.sparkContext.master,
        "app": spark.sparkContext.applicationId,
        "partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "memory": spark.conf.get("spark.driver.memory"),
        "status": "incomplete",
    }
    try:
        yield spark
        meta["status"] = "ok"
    finally:
        spark.stop()
        meta["wall_sec"] = time.monotonic() - start
        dump(name + "_session", meta)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_gates():
    gates = Path(os.environ["GATES"])
    gate0_path = Path(os.environ["GATE0"])
    gate1_path = gates / "gate1-review.json"
    audit_path = gates / "gate1-samples.json"
    half_window = 3
    report = load_json(gate0_path)
    if (
        report.get("revision") != "tracking-full"
        or report.get("split_probed") != "valid"
        or report.get("clips_probed", 0) < 200
        or report.get("status") == "failed"
        or report.get("note")
        or not report.get("velocity_30fps_audit")
        or not report.get("frames")
        or not report.get("world_cup_final_10517")
    ):
        raise RuntimeError("Gate 0 requires a successful tracking-full data probe")
    review = load_json(gate1_path)
    audit = load_json(audit_path)
    categories = (*PASS_MODES, *RUN_CLASSES)
    expected = set(categories)
    samples = audit.get("samples", {})
    passed = review.get("passed", {})
    fingerprint = source_fingerprint()
    if (
        audit.get("source_fingerprint") != fingerprint
        or audit.get("velocity_half_window") != half_window
        or review.get("source_fingerprint") != fingerprint
        or review.get("half_window") != half_window
        or not isinstance(review.get("reviewer"), str)
        or not review["reviewer"].strip()
        or not expected.issubset(samples)
        or not expected.issubset(passed)
        or any(
            not isinstance(passed[key], list)
            or not 3 <= len(passed[key]) <= 5
            or len(set(passed[key])) != len(passed[key])
            or not set(passed[key]).issubset(samples[key])
            for key in categories
        )
    ):
        raise RuntimeError(
            "Gate 1 needs 3–5 visually verified samples per category for this exact kernel and window"
        )

    if "cases" in review:
        verdicts = {}
        for item in review["cases"]:
            kind, sample = item["classification"], item["sample_id"]
            if sample not in samples.get(kind, []) or (kind, sample) in verdicts:
                raise RuntimeError("Gate 1 has an unknown or repeated review entry")
            verdicts[kind, sample] = item["verdict"]
        approved = {pair for pair, value in verdicts.items() if value == "pass"}
        if approved != {(kind, sample) for kind in categories for sample in passed[kind]}:
            raise RuntimeError("Gate 1 per-clip verdicts disagree with the approved IDs")
    return {"fingerprint": fingerprint, "passed": {key: len(passed[key]) for key in categories}}


def actions():
    """Rerun the signed nine-action kernel and emit just the event evidence."""
    from pyspark.sql import functions as F

    validate_gates()
    xt = np.array(json.loads((get_repo_root() / "configs/v2_xt_12x8.json").read_text()))
    with session("actions") as spark:
        stage(spark, "inventory")
        clips = spark.read.parquet(str(clips_path()))
        quality = (
            clips.agg(
                F.count("*").alias("n"),
                F.countDistinct("split", "sample_id").alias("keys"),
                F.countDistinct("game_id").alias("games"),
            )
            .first()
            .asDict()
        )
        assert quality == {"n": 87939, "keys": 87939, "games": 64}, quality
        regular = clips.where("period IN (1,2)")
        quality["periods"] = [
            r.asDict()
            for r in clips.groupBy("period", "attack_dir_status")
            .count()
            .orderBy("period", "attack_dir_status")
            .collect()
        ]
        quality["fingerprint"] = source_fingerprint()
        print(quality, flush=True)
        kernel = partial(evaluate_clip_batch, xt=xt, half_window=3, tier2=True)
        result = regular.mapInPandas(kernel, FEATURE_SCHEMA).select(
            "split",
            "sample_id",
            "game_id",
            "period",
            "team_id",
            "other_team_id",
            "action",
            "match_ms",
            "position_ms",
            "last_available_ms",
            "pass_break_mode",
            "next_touch_team",
            "lines_broken",
            "pass_end_slot",
            "off_ball_runs",
            "pass_crossings",
        )
        plan = record_plan(result, "actions_clip_plan")
        assert "Exchange" not in plan and "MapInPandas" in plan
        stage(spark, "smoke_actions")
        check = regular.where("split='valid' and action='PASS'").limit(128)
        sample = (
            check.mapInPandas(kernel, FEATURE_SCHEMA)
            .select("sample_id", "pass_break_mode", "off_ball_runs")
            .collect()
        )
        assert len(sample) == 128 and all(isinstance(json.loads(r.off_ball_runs), list) for r in sample)
        stage(spark, "actions_full")
        target = root() / "parquet" / "actions"
        start = time.monotonic()
        result.write.parquet(str(target), compression="zstd")
        quality["kernel_wall_sec"] = time.monotonic() - start
        stage(spark, "check_actions")
        paths = spark.read.parquet(str(target))
        rows = (
            paths.agg(
                F.count("*").alias("n"),
                F.countDistinct("split", "sample_id").alias("keys"),
                F.countDistinct("game_id").alias("games"),
            )
            .first()
            .asDict()
        )
        assert rows["keys"] == rows["n"] == regular.count() and rows["games"] == 64
        quality["output"] = rows
        quality["passes"] = [r.asDict() for r in paths.groupBy("pass_break_mode").count().collect()]
        dump("action_inventory", quality)
        print(quality, flush=True)
