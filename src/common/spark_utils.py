#!/usr/bin/env python3
"""Shared hardware-adaptive SparkSession factory, path helpers & run_manifest writer (Pack 0 Contract).

Complies with docs/p0-data-contract.md §2:
- Never hardcode machine-specific absolute paths or fixed 5 GB memory ceilings.
- Externalizes DATA_DIR, WORK_DIR, RUN_ID, SPARK_MASTER, SPARK_DRIVER_MEMORY,
  SPARK_SHUFFLE_PARTITIONS.
- Uses Parquet + Zstd compression and forces local defaultFS so Hadoop-configured VMs work seamlessly.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover - allows pure-Python unit tests without PySpark
    SparkSession = Any  # type: ignore[misc, assignment]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (get_repo_root() / "data" / "SoccerNet-GAR" / "tracking").resolve()


def get_work_dir() -> Path:
    env_dir = os.environ.get("WORK_DIR")
    p = Path(env_dir).expanduser().resolve() if env_dir else (get_repo_root() / "work").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_git_info(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    root = repo_root or get_repo_root()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        short_sha = sha[:7]
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"git_sha": sha, "short_sha": short_sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": "unknown", "short_sha": "nogit", "git_dirty": None}


def get_run_id() -> str:
    env_id = os.environ.get("RUN_ID", "").strip()
    if env_id:
        return env_id
    short_sha = get_git_info()["short_sha"]
    return f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{short_sha}"


def get_output_root(dev_games: int = 0, run_id: Optional[str] = None) -> Tuple[Path, str]:
    """Return (output_root_dir, resolved_run_id).

    - Full run: <WORK_DIR>/runs/<run_id>/
    - Dev sample (--dev-games N > 0): <WORK_DIR>/dev_sample/
    """
    rid = run_id or get_run_id()
    if dev_games and dev_games > 0:
        out_root = get_work_dir() / "dev_sample"
    else:
        out_root = get_work_dir() / "runs" / rid
    for sub in ("parquet", "quality", "logs"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    return out_root, rid


def to_file_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _detect_ram_gb() -> Optional[float]:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 2)
    except Exception:
        pass
    return None


def write_run_manifest(
    out_root: Path,
    run_id: str,
    spark: SparkSession,
    input_tar_count: int,
    output_row_counts: Dict[str, int],
    wall_time_seconds: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    git_info = get_git_info()
    pkgs: Dict[str, str] = {}
    for pkg in ("pyarrow", "pandas", "numpy", "pyspark"):
        try:
            m = __import__(pkg)
            pkgs[pkg] = getattr(m, "__version__", "unknown")
        except Exception:
            pkgs[pkg] = "missing"

    conf_subset = {
        k: spark.conf.get(k, "")
        for k in (
            "spark.master",
            "spark.driver.memory",
            "spark.sql.shuffle.partitions",
            "spark.sql.parquet.compression.codec",
            "spark.sql.adaptive.enabled",
        )
    }
    payload: Dict[str, Any] = {
        "run_id": run_id,
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "host_os": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": _detect_ram_gb(),
        "python_version": sys.version.split()[0],
        "spark_version": spark.version,
        "pyarrow_version": pkgs["pyarrow"],
        "pandas_version": pkgs["pandas"],
        "spark_conf": conf_subset,
        "input_tar_count": input_tar_count,
        "output_row_counts": output_row_counts,
        "wall_time_seconds": round(wall_time_seconds, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        payload.update(extra)

    manifest_path = out_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def build_spark(
    app_name: str,
    master: Optional[str] = None,
    driver_memory: Optional[str] = None,
    shuffle_partitions: Optional[int] = None,
    extra_conf: Optional[Dict[str, str]] = None,
) -> SparkSession:
    if SparkSession is Any:
        raise RuntimeError("PySpark is not installed in this Python environment.")
    resolved_master = master or os.environ.get("SPARK_MASTER", "local[*]")
    resolved_mem = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "4g")
    resolved_parts = str(
        shuffle_partitions
        if shuffle_partitions is not None
        else int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", "32"))
    )

    builder = (
        SparkSession.builder.appName(app_name)
        .master(resolved_master)
        .config("spark.hadoop.fs.defaultFS", "file:///")
        .config("spark.driver.memory", resolved_mem)
        .config("spark.sql.shuffle.partitions", resolved_parts)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if extra_conf:
        for k, v in extra_conf.items():
            builder = builder.config(k, v)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
