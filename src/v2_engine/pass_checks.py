"""Check compact-table provenance and Spark feature parity against the Arrow reference."""

from __future__ import annotations

import json
import os
from pathlib import Path

from v2_engine.action_lab import checksum, dump, root


def verify_compact():
    """Reconcile all compact shards against the authorized prior-run receipt."""
    import pyarrow.parquet as pq

    from v2_engine.action_lab import clips_path, validate_gates
    from v2_engine.fixed_audit import inventory

    validate_gates()
    folder = clips_path()
    files = sorted(folder.glob("*.parquet"))
    rows = sum(pq.read_metadata(p).num_rows for p in files)
    receipt = json.loads(Path(os.environ["PASS_INPUT_RECEIPT"]).read_text())["compact"]
    observed = inventory(folder, files)
    assert len(observed) == 47 and rows == 87939 and observed == receipt
    dump("compact_verified", observed)
    print("verified", len(files), "shards", rows, "rows", flush=True)


def spark_check():
    import pyarrow.parquet as pq

    from v2_engine.pass_features import SCHEMA

    folder = root() / "parquet"
    keys = [("sample_id", "ascending"), ("lead", "ascending")]
    spark = pq.read_table(folder / "pass_features", schema=SCHEMA, use_threads=False)
    ref = pq.read_table(folder / "arrow_reference", schema=SCHEMA, use_threads=False)
    expected = json.loads((root() / "checks/pass_features_session.json").read_text())
    assert expected["status"] == "ok"
    assert (
        len(spark)
        == len(ref)
        == sum(
            pq.read_metadata(folder / f"labels_{s}.parquet").num_rows
            for s in ["train", "valid", "test"]
        )
        * 2
    )
    target = spark.sort_by(keys)
    del spark
    verified = ref.sort_by(keys)
    del ref
    failures = [key for key in SCHEMA.names if not target[key].equals(verified[key])]
    check = {
        "rows": len(target),
        "fields": len(SCHEMA),
        "differing_columns": failures,
        "plan": checksum(root() / "checks/pass_features_plan.txt"),
        **expected,
    }
    dump("spark_full_check", check)
    print(check, flush=True)
    assert not failures


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compact", action="store_true", help="Verify the upstream receipt")
    mode.add_argument("--spark", action="store_true", help="Compare both feature tables")
    if parser.parse_args().compact:
        verify_compact()
    else:
        spark_check()
