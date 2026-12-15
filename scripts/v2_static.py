#!/usr/bin/env python3
"""Run one stage of the fixed-interval GAR study, with separate Spark applications."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def lakehouse():
    """Optionally rebuild the compact lake from the authorised local tracking-full release."""
    from scripts.v2_probe_tracking_full import verify_manifest
    from v2_engine.action_lab import dump, record_plan, root, session
    from v2_lakehouse.spark_job import build_lakehouse

    source = Path(os.environ["DATA_DIR"]).resolve()
    if not verify_manifest(source):
        raise ValueError("Incomplete tracking-full input")
    with session("lakehouse") as spark:
        summary, plans = build_lakehouse(spark, source, root(), ["train", "valid", "test"], full=True)
        dump("lakehouse", summary)
        for i, table in enumerate(plans):
            record_plan(table, f"match_aggregation_{i}")
    print("Use this DATA_DIR for subsequent stages", root())


def main(step):
    from v2_engine.action_lab import actions, root, session

    root()
    if step == "check-gates":
        from v2_engine.action_lab import validate_gates

        print(validate_gates())
    elif step == "lakehouse":
        lakehouse()
    elif step == "actions":
        actions()
    elif step == "control":
        from v2_engine.contact import reference
        from v2_engine.coverage import coverage, spotcheck, support

        reference()
        coverage()
        support()
        spotcheck()
    elif step == "metrics":
        from v2_engine.arrow_lab import core_metrics

        core_metrics(method=os.getenv("V2_EVIDENCE_METHOD", "arrow_map"))
    elif step == "events":
        from v2_engine.motifs import aggregate_actions, audit_actions

        with session("motifs") as spark:
            aggregate_actions(spark)
        audit_actions()
    elif step == "interfaces":
        from v2_engine.arrow_lab import benchmark

        benchmark()
    elif step == "layouts":
        from v2_engine.arrow_lab import layout_benchmark

        layout_benchmark()
    elif step == "verify-input":
        from v2_engine.fixed_audit import verify_input

        verify_input()
    elif step == "fixed":
        from v2_engine.fixed_trends import run_fixed

        run_fixed()
    elif step == "tables":
        from v2_engine.fixed_trends import tables

        tables()
    elif step == "replay":
        from v2_engine.phase_stream import replay

        replay()
    elif step == "figures":
        subprocess.run(["node", str(REPO / "scripts/v2_render_trends.cjs")], check=True)
    elif step == "updates":
        from v2_engine.match_updates import export_updates

        export_updates()
    elif step == "motion":
        from v2_dashboard.trend_movie import render

        subprocess.run(["node", str(REPO / "scripts/v2_render_trends.cjs"), "--motion"], check=True)
        for tag in ("semi", "final"):
            render(tag)
    elif step == "check-movies":
        from v2_dashboard.trend_movie import check_movies

        check_movies()
    elif step == "audit":
        from v2_engine.fixed_audit import audit

        audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=(
            "check-gates",
            "lakehouse",
            "actions",
            "control",
            "metrics",
            "events",
            "interfaces",
            "layouts",
            "verify-input",
            "fixed",
            "tables",
            "figures",
            "replay",
            "updates",
            "motion",
            "check-movies",
            "audit",
        ),
    )
    args = parser.parse_args()
    run_id = os.environ.get("RUN_ID", "").strip()
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        parser.error("Set RUN_ID to one local directory name")
    if not __debug__:
        parser.error("Run the study with Python assertions enabled")
    if os.getenv("BASE_RUN") and args.step in {
        "lakehouse",
        "actions",
        "control",
        "metrics",
        "events",
        "interfaces",
        "layouts",
    }:
        parser.error("Unset BASE_RUN to start a new upstream run")
    # Local Spark workers need the same import roots as the driver.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")]
    )
    main(args.step)
