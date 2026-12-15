"""Reconcile the release against its upstream evidence, Spark logs and rendered media."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pyarrow.parquet as pq

from common.spark_utils import get_repo_root
from v2_engine.action_lab import (
    checksum,
    clips_path,
    dump,
    load_json,
    root,
    validate_gates,
)
from v2_engine.fixed_trends import base
from v2_engine.provenance import source_fingerprint

UPSTREAM_TABLES = (
    "actions",
    "trace",
    "minutes",
    "runs",
    "baskets",
    "action_minute",
    "control_events.parquet",
)
UPSTREAM_CHECKS = (
    "action_inventory.json",
    "control_evidence.json",
    "core_metrics.json",
    "evidence_control.json",
    "nine_actions.json",
    "pressure_support.csv",
    "trace_local.txt",
    "actions_clip_plan.txt",
)


def inventory(folder, paths):
    return {file.relative_to(folder).as_posix(): checksum(file) for file in sorted(paths)}


def verify_input():
    """Check only the input tables used by this study, including hashes for a reused run."""
    validate_gates()
    upstream = base()
    folder = clips_path()
    clips = sorted(folder.glob("*.parquet"))
    fingerprint = source_fingerprint()
    clip_hashes = inventory(folder, clips)
    n = sum(pq.read_metadata(p).num_rows for p in clips)
    checks = upstream / "checks"
    source = load_json(checks / "action_inventory.json")
    assert source["fingerprint"] == fingerprint and n == source["keys"] == source["n"] == 87939
    assert source["games"] == 64
    periods = source["periods"]
    assert sum(p["count"] for p in periods) == n
    regular = sum(
        p["count"] for p in periods if p["period"] in (1, 2) and p["attack_dir_status"] == "verified"
    )
    assert regular == 86634
    inputs = [checks / name for name in UPSTREAM_CHECKS]
    sizes = {}
    for name in UPSTREAM_TABLES:
        path = upstream / "parquet" / name
        files = [path] if path.is_file() else sorted(path.glob("*.parquet"))
        if not files:
            raise ValueError(f"Missing upstream records in {name}")
        inputs.extend(files)
        sizes[name] = sum(pq.read_metadata(p).num_rows for p in files)
    for name in ("layouts", "interfaces"):
        report = checks / (name + ".json")
        if report.exists():
            inputs.append(report)
    hashes = inventory(upstream, inputs)
    reused = upstream != root()
    if reused:
        origin = load_json(upstream / "run_manifest.json")
        if "reviewed_kernel" in origin:
            # Fresh runs store the source inventory separately from the exported artifacts.
            path = checks / "verified_inputs.json"
            if checksum(path) != origin["files_sha256"].get("checks/verified_inputs.json"):
                raise ValueError("Source inventory does not match the run manifest")
            catalog = load_json(path)
            kernel = origin["reviewed_kernel"]
            originals, expected = catalog["compact"], catalog["upstream"]
        else:
            # Previously verified runs recorded both inventories in the manifest.
            kernel = origin["legacy_kernel"]
            originals, expected = origin["source_parquet_sha256"], origin["files_sha256"]
        if originals != clip_hashes or kernel != fingerprint:
            raise ValueError("The compact input or the reviewed kernel has changed")
        for name in UPSTREAM_TABLES:
            prefix = "parquet/" + name
            previous = {
                p
                for p in expected
                if (p == prefix or p.startswith(prefix + "/")) and p.endswith(".parquet")
            }
            if not previous or previous.difference(hashes):
                raise ValueError(f"Missing previously verified partitions in {name}")
        for name, sha in hashes.items():
            if expected.get(name) != sha:
                raise ValueError(f"Unverified upstream file: {name}")
    coverage = load_json(checks / "control_evidence.json")["coverage"]
    alignment = load_json(checks / "evidence_control.json")
    assert coverage["clock_conflicts"] == 0
    assert sizes["actions"] == sizes["trace"] == alignment["checked"] == coverage["samples"] == regular
    assert alignment["mismatched_frames_or_metadata"] == 0
    assert sizes["minutes"] == 13048
    quality = {
        "games": source["games"],
        "teams": load_json(checks / "core_metrics.json")["teams"],
        "clips": n,
        "parts": len(clips),
        "unique_keys": source["keys"],
        "periods": periods,
        "regular_including_added_time": regular,
        "extra_time_excluded": n - regular,
        "regular_team_minutes": 64 * 2 * 90,
        "upstream_rows": sizes,
        "reuse_verified": reused,
        "frames": {
            key: int(coverage[key])
            for key in (
                "frame_slots",
                "unique_frames",
                "clock_conflicts",
                "observed_ball_frames",
                "live_frames",
            )
        },
        "evidence": alignment,
        "reviewed_kernel": fingerprint,
    }
    dump("data_quality_report", quality)
    dump("verified_inputs", {"compact": clip_hashes, "upstream": hashes})
    print("Inputs", len(clips), n, regular, len(hashes), "files checked", flush=True)
    return quality


def audit():
    from v2_dashboard.trend_movie import check_movies
    from v2_engine.shuffle_audit import costs

    quality = verify_input()
    out = root()
    check = out / "checks"
    costs_by_app = costs()
    reference = load_json(check / "reference.json")
    stream = load_json(check / "replay_64.json")
    clock = load_json(check / "clock_comparison.json")
    measured = costs_by_app["stream_clock"]
    assert measured["app"] == clock["app"] == stream["app"]
    assert measured["totals"]["input_records"] == sum(p["input"] for p in stream["batches"])
    assert measured["totals"]["output_records"] == stream["snapshots"]
    for batch in stream["batches"]:
        counts = measured["groups"][f"clock_batch_{batch['batch']:02d}"]
        assert counts["output_records"] == quality["games"]
    assert stream["accepted"] == quality["regular_including_added_time"]
    assert stream["closed_halves"] == 128 and stream["resumed_at"] == 4
    assert len(stream["batches"]) == 32 and stream["minutes"]["unmatched"] == 0
    assert not any(stream["minutes"]["mismatch"].values())
    assert stream["fixed_error"] <= 1e-6 and max(reference["max_abs_error"].values()) <= 1e-6
    assert stream["snapshots"] == 64 * 32 and stream["case_delays"] == 4
    assert sum(p["watermark_dropped"] for p in stream["batches"]) == stream["expired_probes"] == 128
    assert sum(p["duplicates"] for p in stream["batches"]) == stream["inserted_duplicates"] == 128
    assert stream["references"] == clock["references"]
    assert all(game["same_reference_verified"] for game in clock["games"].values())
    sensitivity = load_json(check / "team_sensitivity.json")
    assert not sensitivity["scenarios"]["all_observations"]["changed_recomputed_medians"]
    check_movies()
    graphics = load_json(check / "graphics.json")
    assert set(graphics) == {"team_quadrants", "semi", "final", "architecture"}
    assert all(not (d["overlap"] or d["errors"] or d["bad"]) for d in graphics.values())
    assert graphics["team_quadrants"]["dots"] == graphics["team_quadrants"]["flags"] == 32
    artifacts = [
        p
        for kind in ("images", "derived")
        for p in (out / kind).iterdir()
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith("_frames.csv")
    ]
    artifacts.extend(
        [
            check / name
            for name in (
                "reference.json",
                "team_sensitivity.json",
                "data_quality_report.json",
                "verified_inputs.json",
                "graphics.json",
                "spark_cost.json",
                "shuffle.csv",
                "shuffle_stages.csv",
                "clock_comparison.json",
                "stream_clock.json",
                "stream_clock_session.json",
                "match_fixed_session.json",
                "replay_64.json",
                "semi_trend.json",
                "final_trend.json",
                "video_check.json",
            )
        ]
    )
    artifacts.extend(check / "physical" / f"{name}.txt.gz" for name in costs_by_app)
    artifacts.extend((out / "video").glob("*_trend.mp4"))
    repo = get_repo_root()
    code = [
        repo / "scripts" / file
        for file in ("v2_static.py", "v2_render_trends.cjs", "v2_check_handoff.py", "v2_gate1.py")
    ]
    for folder in ("v2_engine", "v2_dashboard", "v2_lakehouse"):
        code.extend(p for p in (repo / "src" / folder).iterdir() if p.suffix in (".py", ".cjs"))
    code.extend(
        repo / filename
        for filename in (
            "src/common/spark_utils.py",
            "src/v2_dashboard/dashboard.html",
            "src/p0_etl/run_p0_etl.py",
            "src/p1_physics/core.py",
            "scripts/v2_probe_tracking_full.py",
            "configs/v2_xt_12x8.json",
            "configs/wc2022_teams.csv",
        )
    )
    result = {
        "run_id": out.name,
        "upstream_run": base().name,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "source": "OpenSportsLab/SoccerNet-GAR tracking-full",
        "reviewed_kernel": source_fingerprint(),
        "applications": {
            k: dict(app=r["app"], version=r["version"], master=r["master"], status=r["status"])
            for k, r in costs_by_app.items()
        },
        "files_sha256": inventory(out, artifacts),
        "code_sha256": inventory(repo, code),
    }
    path = out / "run_manifest.json"
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)
    print("Verified", len(artifacts), "outputs and", len(code), "source files")
