"""Reconcile Spark listener tasks with the stored session IDs and SQL plans."""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections import Counter, defaultdict

from v2_engine.action_lab import checksum, dump, root
from v2_engine.fixed_trends import base


def events(out, name, app):
    folder = out / "logs" / name
    if (folder / app).is_file():
        return [folder / app]
    files = sorted(
        (folder / ("eventlog_v2_" + app)).glob("events_*"), key=lambda p: int(p.name.split("_")[1])
    )
    assert files and all(app in p.name and not p.name.endswith(".inprogress") for p in files)
    return files


def check_clock_log(out, query, progress, plans, sql_jobs):
    """Verify every batch and the checkpoint restart against the Spark event log."""
    replay = json.loads((out / "checks/replay_64.json").read_text())
    events = sorted(progress, key=lambda event: event["batchId"])
    if [event["batchId"] for event in events] != list(range(len(replay["batches"]))):
        raise ValueError("Incomplete stream progress in the Spark event log")
    if len(query) != 1 or {event["id"] for event in events} != set(query):
        raise ValueError("The logged query does not match the checkpoint")
    restart = replay["resumed_at"]
    initial = {event["runId"] for event in events[:restart]}
    resumed = {event["runId"] for event in events[restart:]}
    if len(initial) != 1 or len(resumed) != 1 or initial == resumed:
        raise ValueError("Expected two distinct runs of one checkpointed query")

    measured = set()
    for ix, plan in plans.items():
        if "StreamingDeduplicateWithinWatermark" in plan and "FlatMapGroupsInPandasWithState" in plan:
            measured.update(sql_jobs[ix])
    for event, batch in zip(events, replay["batches"], strict=True):
        name = f"clock_batch_{event['batchId']:02d}"
        if name not in measured:
            raise ValueError(f"Missing deduplication or match state in the SQL plan of {name}")
        operators = {op["operatorName"]: op for op in event["stateOperators"]}
        reducer = operators["applyInPandasWithState"]
        dedup = operators["dedupeWithinWatermark"]
        log_values = {
            "batch": event["batchId"],
            "input": sum(s["numInputRows"] for s in event["sources"]),
            "duplicates": dedup["customMetrics"]["numDroppedDuplicateRows"],
            "watermark_dropped": dedup["numRowsDroppedByWatermark"],
            "state_rows": reducer["numRowsTotal"],
            "state_removed": reducer["numRowsRemoved"],
            "state_updates": reducer["numRowsUpdated"],
        }
        if any(batch[key] != value for key, value in log_values.items()):
            raise ValueError(f"Stream ledger and Spark event log differ for {name}")
    return {
        "query_id": events[0]["id"],
        "runs": [events[0]["runId"], events[restart]["runId"]],
        "verified_batches": len(events),
    }


def describe(out, name):
    info = json.loads((out / "checks" / (name + "_session.json")).read_text())
    assert info["status"] == "ok"
    app = info["app"]
    paths = events(out, name, app)
    query = {}
    if name.startswith("stream_"):
        for folder in (out / "scratch").glob("*_" + app):
            meta = folder / "checkpoint" / "metadata"
            if meta.is_file():
                query[json.loads(meta.read_text())["id"]] = folder.name.removesuffix("_" + app)
    jobs = set()
    submitted = {}
    stage_groups = {}
    stages = defaultdict(Counter)
    seen = set()
    plans = {}
    sql_jobs = defaultdict(set)
    progress = []
    succeeded = False
    failed = []
    failed_bytes = Counter()
    completed = set()
    for path in paths:
        with path.open() as file:
            for line in file:
                e = json.loads(line)
                kind = e["Event"]
                if kind == "SparkListenerJobStart":
                    jobs.add(e["Job ID"])
                    attrs = e.get("Properties") or {}
                    group = attrs.get("spark.jobGroup.id") or "setup"
                    wave = attrs.get("streaming.sql.batchId")
                    if wave is not None:
                        group = query[attrs["sql.streaming.queryId"]] + f"_batch_{int(wave):02d}"
                    if "spark.sql.execution.id" in attrs:
                        sql_jobs[int(attrs["spark.sql.execution.id"])].add(group)
                    for s in e["Stage IDs"]:
                        stage_groups.setdefault(s, group)
                elif kind == "SparkListenerJobEnd":
                    if e["Job Result"]["Result"] != "JobSucceeded":
                        raise ValueError(f"{name} job {e['Job ID']} failed")
                    completed.add(e["Job ID"])
                elif kind.endswith("SparkListenerSQLExecutionStart"):
                    plans[e["executionId"]] = e["physicalPlanDescription"]
                elif kind.endswith("StreamingQueryListener$QueryProgressEvent"):
                    progress.append(e["progress"])
                elif kind == "SparkListenerApplicationEnd":
                    succeeded = True
                elif kind == "SparkListenerStageSubmitted":
                    stage = e["Stage Info"]
                    submitted[stage["Stage ID"]] = stage["Stage Name"]
                elif kind == "SparkListenerTaskEnd":
                    if e["Task End Reason"]["Reason"] != "Success":
                        # A retried task may have consumed shuffle before failing. Report that
                        # separately instead of adding it to the logical output of its retry.
                        failed.append(
                            {
                                "stage": e["Stage ID"],
                                "index": e["Task Info"]["Index"],
                                "reason": e["Task End Reason"]["Reason"],
                            }
                        )
                        metrics = e.get("Task Metrics") or {}
                        reads = metrics.get("Shuffle Read Metrics") or {}
                        writes = metrics.get("Shuffle Write Metrics") or {}
                        failed_bytes.update(
                            read=reads.get("Local Bytes Read", 0) + reads.get("Remote Bytes Read", 0),
                            write=writes.get("Shuffle Bytes Written", 0),
                            missing_metrics=int(not metrics),
                        )
                        continue
                    stage = e["Stage ID"]
                    key = (stage, e["Task Info"]["Index"])
                    assert key not in seen and not e["Stage Attempt ID"], key
                    seen.add(key)
                    m = e["Task Metrics"]
                    rd = m.get("Shuffle Read Metrics") or {}
                    wr = m.get("Shuffle Write Metrics") or {}
                    inp = m.get("Input Metrics") or {}
                    sink = m.get("Output Metrics") or {}
                    local = rd.get("Local Bytes Read", 0)
                    remote = rd.get("Remote Bytes Read", 0)
                    stages[stage].update(
                        tasks=1,
                        source_bytes=inp.get("Bytes Read", 0),
                        sink_bytes=sink.get("Bytes Written", 0),
                        input_records=inp.get("Records Read", 0),
                        output_records=sink.get("Records Written", 0),
                        read_local=local,
                        read_remote=remote,
                        read=local + remote,
                        write=wr.get("Shuffle Bytes Written", 0),
                        read_records=rd.get("Total Records Read", 0),
                        write_records=wr.get("Shuffle Records Written", 0),
                        disk_spill=m.get("Disk Bytes Spilled", 0),
                        memory_spill=m.get("Memory Bytes Spilled", 0),
                        executor_run_ms=m.get("Executor Run Time", 0),
                    )
    assert succeeded and jobs == completed and len(seen) > 0, (name, succeeded, jobs - completed)
    assert all((r["stage"], r["index"]) in seen for r in failed), failed
    groups = defaultdict(Counter)
    sheet = []
    everything = Counter()
    for s, props in sorted(stages.items()):
        group = stage_groups[s]
        props.update(stages=1)
        groups[group].update(props)
        everything.update(props)
        sheet.append(dict(session=name, app=app, section=group, stage=s, name=submitted.get(s), **props))
    assert everything["tasks"] == len(seen)
    archive = root() / "checks" / "physical"
    archive.mkdir(exist_ok=True)
    shown = set()
    # Identical logs should have identical evidence hashes on repeated audits.
    with (
        gzip.GzipFile(archive / (name + ".txt.gz"), "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf8") as output,
    ):
        for ix, plan in sorted(plans.items()):
            labels = sorted(sql_jobs[ix])
            output.write(f"\n--- SQL {ix}   {', '.join(labels)} ---\n{plan}\n")
            for label in labels:
                base = label.split("_batch_")[0]
                if base not in shown:
                    (archive / f"{name}--{base}.txt").write_text(plan)
                    shown.add(base)
    report = dict(
        **info,
        input_run=out.name,
        jobs=len(jobs),
        sql_executions=len(plans),
        totals=everything,
        groups=groups,
        unsuccessful_attempts=failed,
        unsuccessful_attempt_bytes=failed_bytes,
        sources={str(p.relative_to(out)): checksum(p) for p in paths},
    )
    if name == "stream_clock":
        report["stateful"] = check_clock_log(out, query, progress, plans, sql_jobs)
    return report, sheet


def save_csv(name, rows):
    with (root() / "checks" / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def costs():
    """Trace task byte counts to completed applications, including optional experiments."""
    source, out = base(), root()
    runs = [(source, name) for name in ["actions", "core_metrics", "motifs"]]
    for name in ["lakehouse", "interfaces", "layouts"]:
        if (source / "checks" / (name + "_session.json")).is_file():
            runs.append((source, name))
    runs.append((out, "match_fixed"))
    for path in sorted((out / "checks").glob("stream_*_session.json")):
        runs.append((out, path.name.removesuffix("_session.json")))
    reports, stages, groups = {}, [], []
    for folder, name in runs:
        report, sheet = describe(folder, name)
        reports[name] = report
        stages.extend(sheet)
        for section, metrics in report["groups"].items():
            groups.append(dict(session=name, app=report["app"], section=section, **metrics))
        print(name, report["totals"]["read"], report["totals"]["write"], flush=True)
    # Older verified runs predate method metadata. Read the actual Spark job group.
    groups_used = [key for key in reports["core_metrics"]["groups"] if key.startswith("evidence_")]
    if len(groups_used) != 1:
        raise ValueError(f"Expected one evidence extraction job group, found {groups_used}")
    method = json.loads((source / "checks/core_metrics.json").read_text()).get("method")
    if method and groups_used[0] != "evidence_" + method:
        raise ValueError("The measured evidence method differs from the job log")
    for name, group, plan in (
        ("actions", "actions_full", "actions_clip_plan"),
        ("core_metrics", groups_used[0], "trace_local"),
    ):
        evidence = reports[name]["groups"][group]
        assert evidence["read"] == evidence["write"] == 0 and evidence["output_records"] == 86634
        assert "Exchange" not in (source / "checks" / (plan + ".txt")).read_text()
    fixed = reports["match_fixed"]["groups"]["fixed intervals"]
    assert fixed["output_records"] == 6912 and fixed["write"] > 0
    save_csv("shuffle_stages", stages)
    save_csv("shuffle", groups)
    dump("spark_cost", reports)
    return reports
