#!/usr/bin/env python3
"""Independent, standard-library-only checks on an unpacked v2 course bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

ACTIONS = (
    "Through",
    "Around",
    "Over",
    "run_in_behind",
    "box_crash",
    "wide_overlap",
    "half_space",
    "underlap",
    "dropping_off",
)
ARCHIVED_STYLES = ("直接型 · 高压迫强度", "直接型 · 低压迫强度", "控球型 · 高压迫强度", "控球型 · 低压迫强度")
STYLES = ("快推进 · 高压迫", "快推进 · 低压迫", "慢推进 · 高压迫", "慢推进 · 低压迫")
CASES = {"10514": "semi", "10517": "final"}


def close(x, y):
    if x is None or y is None:
        assert x is y, (x, y)
    else:
        assert math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-6), (x, y)


def verify(folder):
    results = folder / "04_结果与核验"
    figures = folder / "02_静态图"
    manifest = folder / "SHA256SUMS"
    if manifest.exists():
        names = set()
        for line in manifest.read_text(encoding="utf8").splitlines():
            sha, name = line.split("  ", 1)
            path = (folder / name).resolve()
            if folder.resolve() not in path.parents or name in names:
                raise ValueError("Invalid checksum path")
            names.add(name)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        # Classmates may add their own work beside the archived inputs.
        print(len(names), "checksums verified")

    def records(name):
        with (results / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def read(name):
        return json.loads((results / (name + ".json")).read_text(encoding="utf8"))

    def rate(row):
        return float(row["speed"]), float(row["intensity"])

    def cutoffs(rows):
        return [statistics.median(col) for col in zip(*map(rate, rows))]

    def check_code(row, bound):
        speed, pressure = rate(row)
        code = int(speed < bound[0]) * 2 + int(pressure < bound[1])
        assert int(row["code"]) == code
        assert row["style"] in (STYLES[code], ARCHIVED_STYLES[code])
        return code

    phase = records("phases_15min")
    trend = records("trend_3min")
    teams = records("teams_90min")
    assert (len(trend), len(phase), len(teams)) == (3840, 768, 32)
    valid = [r for r in phase if r["eligible"] == "True"]
    historical = [r for r in valid if r["game_id"] != "10517"]
    assert len(historical) == 724 and len(valid) == 736
    bound = cutoffs(historical)
    for key, value in zip(("speed", "intensity"), bound):
        close(read("reference")["references"]["first_63"][key], value)
    bins = defaultdict(list)
    for r in trend:
        start = int(r["start"])
        assert int(r["end"]) == start + 3 and start in range(0, 90, 3)
        bins[r["game_id"], r["team_id"], start // 15].append(r)
    assert len(bins) == 768
    fields = ("gain_m", "tracked_s", "opponent_s", "presses", "sequences")
    by_team = defaultdict(list)
    for row in phase:
        start = int(row["start"])
        assert start in range(0, 90, 15) and int(row["end"]) == start + 15
        chunk = bins.pop((row["game_id"], row["team_id"], start // 15))
        assert sorted(int(t["start"]) for t in chunk) == list(range(start, start + 15, 3))
        for key in fields:
            close(sum(float(t[key]) for t in chunk), row[key])
        ok = float(row["tracked_s"]) >= 30 and int(row["sequences"]) >= 3
        ok = ok and float(row["opponent_s"]) >= 20 and float(row["support"]) >= 0.5
        assert ok == (row["eligible"] == "True")
        if ok:
            close(float(row["gain_m"]) / float(row["tracked_s"]), row["speed"])
            close(60 * int(row["presses"]) / float(row["opponent_s"]), row["intensity"])
            check_code(row, bound)
        else:
            assert int(row["code"]) == -1
        by_team[row["team_id"]].append(row)

    team_cut = cutoffs(teams)
    chart = read("team_quadrants")
    assert len(by_team) == len(chart["teams"]) == 32
    plotted = {t["team_id"]: t for t in chart["teams"]}
    for key, limit in zip(("speed", "intensity"), team_cut):
        close(limit, chart["medians"][key])
    counts = Counter()
    for row in teams:
        team = row["team_id"]
        parts = by_team.pop(team)
        assert len(parts) == int(row["matches"]) * 6
        for key in fields:
            close(sum(float(r[key]) for r in parts), row[key])
        close(float(row["gain_m"]) / float(row["tracked_s"]), row["speed"])
        close(60 * int(row["presses"]) / float(row["opponent_s"]), row["intensity"])
        code = check_code(row, team_cut)
        counts[code] += 1
        assert plotted[team]["code"] == code and plotted[team]["name"] == row["name"]
        for k in ("speed", "intensity"):
            close(plotted[team][k], row[k])
    assert [counts[i] for i in range(4)] == chart["counts"] == [10, 6, 6, 10]
    svg = ET.parse(figures / "team_quadrants.svg")
    dots = {n.get("data-id"): n for n in svg.iter() if n.get("class") == "team-point"}
    flags = [n.get("href", "") for n in svg.iter() if n.tag.endswith("}image")]
    assert len(set(flags)) == 32 and all(f.startswith("data:image/svg+xml;base64,") for f in flags)
    assert len(dots) == 32
    for t, point in dots.items():
        close(point.get("cx"), 106 + 1424 * (plotted[t]["speed"] - 0.45) / 0.75)
        close(point.get("cy"), 172 + 900 * (18.4 - plotted[t]["intensity"]) / 11.2)
    print("32 teams on linear axes", list(chart["counts"]), "| stages", len(valid), "/", len(phase))

    actions = records("actions_summary")
    assert tuple(r["action"] for r in actions) == ACTIONS
    total = sum(int(r["observed_passes"]) for r in phase)
    assert total == 50521
    for row in actions:
        count = sum(int(r[row["action"]]) for r in phase)
        assert count == int(row["count"]) and total == int(row["observed_passes"])
        close(count * 1000 / total, row["per_1000"])
    print("9 actions | anchors", total)
    replay = read("replay_64")
    batches = replay["batches"]
    assert [b["batch"] for b in batches] == list(range(32))
    # The original course bundle has neither clock markers nor deliberately expired probes.
    probes = replay.get("expired_probes", 0)
    clocks = replay.get("clock_markers", 0)
    if "snapshots" in replay:
        assert replay["snapshots"] == clocks == 2048 and probes == 128
        assert replay["case_delays"] == 4 and replay["closed_halves"] == 128
        assert all(b["state_rows"] == (0 if b["batch"] in (15, 31) else 64) for b in batches)
    assert sum(b["input"] for b in batches) == 86762 + clocks + probes
    assert sum(b["duplicates"] for b in batches) == 128
    assert sum(b["watermark_dropped"] for b in batches) == probes
    assert replay["accepted"] == 86634 and replay["fixed_error"] <= 1e-6
    assert not any(replay["minutes"]["mismatch"].values()) and replay["minutes"]["unmatched"] == 0
    for game, tag in CASES.items():
        static = read("figures")[tag]
        history = read(tag + "_ticks")
        movie = read(tag + "_trend")
        ledger = [r for r in records("stream_ledger") if r["game_id"] == game]
        assert len(history) == len(ledger) == len(movie["cues"]) == 32
        excluded = {"10514", "10515", "10516", "10517"} if game == "10514" else {"10517"}
        live_speed, live_pressure = cutoffs([r for r in valid if r["game_id"] not in excluded])
        running = 0
        for i, (tick, step, cue) in enumerate(zip(history, ledger, movie["cues"])):
            running += int(step["new_clips"])
            assert tick["wave"] == int(step["batch"]) == cue["batch"] == i
            assert tick["seen"] == int(step["total_clips"]) == cue["seen"] == running
            assert tick["minute"] == int(step["minute"]) == cue["minute"]
            assert cue["score"] == [len(s["goals"]) for s in tick["sides"]]
            assert step["score"] == "-".join(map(str, cue["score"]))
            assert all(
                len(s["bars"]) == tick["minute"] // 3 and len(s["phases"]) == tick["minute"] // 15
                for s in tick["sides"]
            )
        for side, last in zip(static["sides"], history[-1]["sides"]):

            def selection(table):
                return sorted(
                    (r for r in table if r["game_id"] == game and r["name"] == side["team"]),
                    key=lambda r: int(r["start"]),
                )

            assert [int(r["code"]) for r in selection(phase)] == side["phases"]
            assert last["phases"] == [
                2 * int(float(r["speed"]) < live_speed) + int(float(r["intensity"]) < live_pressure)
                if r["eligible"] == "True" else -1
                for r in selection(phase)
            ]
            assert len(side["bars"]) == len(selection(trend)) == 30 and side["goals"] == last["goals"]
            for r, pair, settled in zip(selection(trend), side["bars"], last["bars"]):
                active = float(r["tracked_s"]) >= 18 and int(r["sequences"]) >= 3 and float(r["gain_m"]) > 0
                pressing = (
                    float(r["support"]) >= 0.5 and float(r["opponent_s"]) >= 12 and int(r["presses"]) > 0
                )
                close(float(r["gain_m"]) / float(r["tracked_s"]) if active else None, pair[0])
                close(60 * int(r["presses"]) / float(r["opponent_s"]) if pressing else None, pair[1])
                for x, y in zip(pair, settled):
                    close(x, y)
        path = folder / "03_动态视频" / (tag + "_trend.mp4")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == movie["sha256"]
        print(tag, "32 updates | clips", running, "|", movie["frames"], "frames")

    timings = read("layouts")
    assert timings["identical"] and timings["clips"] == 1024
    for key, seconds in timings["including_warmup_sec"].items():
        close(statistics.median(seconds[1:]), timings["median_sec"][key])
    close(timings["median_sec"]["frames"] / timings["median_sec"]["compact"], timings["ratio"])
    print("Layout median ratio", round(timings["ratio"], 3), "| fixed error", replay["fixed_error"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not use -O for verification")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    verify(root)
