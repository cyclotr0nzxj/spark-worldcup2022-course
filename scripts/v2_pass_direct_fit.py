"""Fit one failure score per pass and one shared receiver score for all ten teammates."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark import StorageLevel
from pyspark.ml.classification import LogisticRegression, MultilayerPerceptronClassifier
from pyspark.ml.functions import array_to_vector
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if __package__:
    from scripts import v2_pass_direct_design as d
    from scripts import v2_pass_fit as common
else:
    import v2_pass_direct_design as d
    import v2_pass_fit as common
checksum = d.checksum


def estimate(frame, tag, seed, meta, verify, native):
    frame.sparkSession.sparkContext.setJobGroup(tag, tag)
    start = time.perf_counter()
    model = dict(meta, seed=seed, method="mlp" if seed else "lr")
    if seed:
        model["layers"] = [len(model["columns"]), 16, 2]
        estimator = MultilayerPerceptronClassifier(
            layers=model["layers"], maxIter=55, seed=seed, solver="l-bfgs", blockSize=256, tol=1e-6
        )
    else:
        estimator = LogisticRegression(
            maxIter=45,
            regParam=0.0005,
            elasticNetParam=0.0,
            standardization=False,
            fitIntercept=True,
            tol=1e-7,
        )
    fitted = estimator.fit(frame.select("features", "label"))
    summary = fitted.summary() if seed else fitted.summary
    model.update(
        iterations=summary.totalIterations, objective=list(map(float, summary.objectiveHistory))
    )
    if seed:
        model["weights"] = fitted.weights.toArray().tolist()
    else:
        model.update(
            weights=fitted.coefficientMatrix.toArray().tolist(),
            intercept=fitted.interceptVector.toArray().tolist(),
        )
    if native:
        folder = str(d.out() / "models" / "native" / tag)
        fitted.write().overwrite().save(folder)
        fitted = type(fitted).load(folder)
    step = max(1, meta["rows"] // 128)
    check = (
        fitted.transform(frame.where((F.col("idx") % step) == 0)).select("idx", "probability").collect()
    )
    idx = np.asarray([item.idx for item in check])
    p = np.stack([item.probability.toArray() for item in check])
    raw = common.head_logits(verify[idx], model)
    if not seed:
        raw = np.column_stack([np.zeros(len(raw)), raw])
    error = float(np.max(np.abs(common.softmax(raw) - p)))
    assert error < 1e-6, (tag, error)
    model.update(
        verified=len(idx), max_error=error, seconds=time.perf_counter() - start, native_reload=native
    )
    print(tag, model["rows"], model["iterations"], round(model["seconds"], 2), error, flush=True)
    return model


def design(spark, run, task, variant, cols):
    store = d.out() / "models"
    file = d.out() / "private" / (task + ".npz")
    digest = checksum(file)
    run["data"][task] = digest
    with np.load(file, allow_pickle=False) as z:
        assert set(z.files) == {"x", "y", "names"}
        full = z["x"]
        verify = full.reshape(-1, full.shape[-1])
        x, y, meta = common.matrix(full, z["y"], z["names"], task, cols)
    assert len(np.unique(y)) == 2 and len(verify) == len(x)
    meta.update(
        variant=variant,
        input_digest=digest,
        trainer_digest=run["trainer"],
        app=run["application"],
    )
    path = d.out() / "scratch" / f"{variant}.parquet"
    values = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), len(cols))
    pq.write_table(
        pa.table({"idx": np.arange(len(y), dtype=np.int64), "v": values, "label": y.astype(float)}),
        path,
        row_group_size=32768,
        compression="zstd",
    )
    frame = (
        spark.read.parquet(str(path))
        .select("idx", "label", array_to_vector("v").alias("features"))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    try:
        assert frame.count() == len(y)
        for seed in (0, *common.SEEDS):
            method = "mlp" if seed else "lr"
            tag = f"{task}_{variant}_{method}_{seed}"
            dest = store / (tag + ".json")
            if dest.exists():
                model = json.loads(dest.read_text())
                assert model["input_digest"] == digest and model["trainer_digest"] == run["trainer"]
            else:
                model = estimate(frame, tag, seed, meta, verify, variant in ("all11", "scene"))
                d.save(dest, model)
            run["completed"].append(tag)
            d.save(store / "progress.json", run)
    finally:
        frame.unpersist(blocking=True)
        path.unlink(missing_ok=True)


def main():
    out = d.out()
    logs = out / "logs" / "events"
    logs.mkdir(exist_ok=True)
    builder = (
        SparkSession.builder.master(os.environ.get("SPARK_MASTER", "local[*]"))
        .appName("WorldCup-Pass-Direct")
        .config(
            "spark.sql.shuffle.partitions",
            os.environ.get("SPARK_SHUFFLE_PARTITIONS", str(os.cpu_count() or 1)),
        )
        .config("spark.local.dir", str(out / "scratch" / "local"))
        .config("spark.sql.warehouse.dir", str(out / "scratch" / "warehouse"))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.eventLog.enabled", "true")
        .config("spark.eventLog.dir", logs.as_uri())
        .config("spark.sql.files.maxPartitionBytes", "4m")
    )
    if "SPARK_DRIVER_MEMORY" in os.environ:
        builder = builder.config("spark.driver.memory", os.environ["SPARK_DRIVER_MEMORY"])
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    run = dict(
        application=spark.sparkContext.applicationId,
        master=spark.sparkContext.master,
        version=spark.version,
        python=platform.python_version(),
        driver=spark.conf.get("spark.driver.memory", "default"),
        trainer=checksum(Path(__file__)),
        common=checksum(Path(common.__file__)),
        features=checksum(Path(d.__file__)),
        started=time.time(),
        data={},
        completed=[],
    )
    try:
        for task, variant, cols in d.designs():
            design(spark, run, task, variant, cols)
    finally:
        spark.stop()
    run["elapsed"] = time.time() - run["started"]
    d.save(out / "models" / "run.json", run)
    print("done", run["application"], len(run["completed"]), flush=True)


if __name__ == "__main__":
    main()
