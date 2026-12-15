"""Publish only completed time bins that can be derived from the accepted prefix."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from v2_engine.action_lab import FINAL, dump, root
from v2_engine.fixed_trends import (
    CASES,
    SEMIFINAL,
    SUMS,
    baseline,
    goal_times,
    label,
    lookup,
    qualified,
)

TAGS = {SEMIFINAL: "semi", FINAL: "final"}


def freeze_references():
    """Use pre-match cutoffs for the two cases. Other displays use a retrospective reference."""
    table = pd.read_csv(root() / "derived/phases_15min.csv", dtype={"game_id": str})
    references = {"tournament": baseline(table.loc[table.game_id != FINAL])}
    # The final four fixtures are known, so no chronological assumption about arbitrary IDs is needed.
    for game, excluded in (
        (SEMIFINAL, [SEMIFINAL, "10515", "10516", FINAL]),
        (FINAL, [FINAL]),
    ):
        historical = table.loc[~table.game_id.isin(excluded)]
        reference = baseline(historical)
        assert reference["games"] == (63 if game == FINAL else 60)
        references[game] = reference
    return references


def interval_frame(minutes, teams, limit, support, reference):
    """Revisit earlier bins when a later clip overlaps their boundary."""
    intervals = []
    for width in (3, 15):
        stop = limit // width * width
        if stop == 0:
            continue
        ends = range(width, stop + 1, width)
        index = pd.MultiIndex.from_product([teams, ends], names=["team_id", "end"])
        events = minutes.loc[minutes.minute.between(1, stop)].copy()
        events["end"] = ((events.minute - 1) // width + 1) * width
        sums = events.groupby(["team_id", "end"])[SUMS].sum().reindex(index, fill_value=0)
        intervals.append(sums.reset_index().assign(width=width, support=support))
    return label(qualified(pd.concat(intervals, ignore_index=True)), reference)


def current(data, minutes, teams, limit, reference):
    src = data["src"]
    coverage = []
    for side in [1, -1]:
        active = data["live"] & (side * src["player"] > 0)
        coverage.append(float(src["exposed"][active].mean()) if active.any() else 0.0)
    frame = interval_frame(minutes, teams, limit, min(coverage), reference)
    observed = pd.DataFrame(
        [
            {k: r[k] for k in ["period", "match_ms", "side", "home", "away"]}
            for r in data["rows"]
            if r["action"] == "GOAL"
        ]
    )
    goals = {team: [] for team in teams}
    if not observed.empty:
        observed["team_id"] = np.where(observed.side == 1, observed.home, observed.away)
        goals = goal_times(observed, teams)
    sides = {}
    for team in teams:
        own = frame[frame.team_id == team]
        bars = own[own.width == 3].sort_values("end")
        phases = own[own.width == 15].sort_values("end")
        sides[team] = {
            "goals": goals[team],
            "bars": json.loads(bars[["speed_bar", "press_bar"]].to_json(orient="values")),
            "phases": phases.code.tolist(),
        }
    return sides, min(coverage)


def case_history(updates, game):
    """Join two already-scored halves for display without reading any tracking rows."""
    names = lookup()
    history = []
    for row in updates.loc[updates.game_id == game].sort_values("wave").itertuples():
        snapshot = json.loads(row.snapshot)
        sides = []
        first = history[15] if row.period == 2 else None
        for j, team in enumerate(CASES[game]):
            side = snapshot["sides"][team]
            if first:
                for key in ("goals", "bars", "phases"):
                    side[key] = first["sides"][j][key] + side[key]
            sides.append(dict(side, team=names[team]))
        history.append(
            {
                "wave": row.wave,
                "minute": (row.period - 1) * 45 + min(45, 3 * (1 + row.wave % 16)),
                "closed": row.closed,
                "added": row.added,
                "seen": row.seen + (first["seen"] if first else 0),
                "support": snapshot["support"],
                "sides": sides,
            }
        )
    return history


def verify_labels(actual, static, rows, reference):
    """Only labels using the same calibration are required to agree."""
    expected = label(rows.sort_values("end"), reference).code.tolist()
    if actual != expected:
        raise ValueError("Replay labels differ from the batch values under the same reference")
    if len(actual) != len(static):
        raise ValueError("Missing labels in the comparison")
    return sum(x != y for x, y in zip(actual, static))


def export_updates():
    """Check timing, revisions and consistency before rendering any video."""
    run = root()
    report = json.loads((run / "checks/stream_clock.json").read_text())
    folder = run / report["archive"]
    static = json.loads((run / "derived/figures.json").read_text())
    updates = pd.read_parquet(folder / "updates", filters=[("game_id", "in", list(CASES))])
    phases = pd.read_csv(run / "derived/phases_15min.csv", dtype={"game_id": str, "team_id": str})
    arrivals = pd.read_csv(run / "scratch/clock_source/case_arrivals.csv", dtype={"game_id": str})
    arrivals = arrivals.sort_values("wave").drop_duplicates(["game_id", "sample_id"])
    result = {"references": report["references"], "app": report["app"], "games": {}}
    ledger = []
    for game, tag in TAGS.items():
        history = case_history(updates, game)
        assert len(history) == 32
        reference = static[tag]
        received = arrivals.loc[arrivals.game_id == game]
        count = changes = stage_changes = 0
        previous = None
        for i, state in enumerate(history):
            minute = i // 16 * 45 + min(45, 3 * (1 + i % 16))
            assert state["minute"] == minute and state["wave"] == i and state["closed"] == (i % 16 == 15)
            assert state["added"] == int(received.wave.eq(i).sum())
            count += state["added"]
            assert state["seen"] == count
            revised = revised_phases = 0
            for j, side in enumerate(state["sides"]):
                assert len(side["bars"]) == minute // 3 and len(side["phases"]) == minute // 15
                assert all(ms < minute * 60000 for ms in side["goals"])
                assert set(side["goals"]).issubset(reference["sides"][j]["goals"])
                if previous:
                    before = previous["sides"][j]
                    assert set(before["goals"]).issubset(side["goals"])
                    for old, current_bar in zip(before["bars"], side["bars"]):
                        for x, y in zip(old, current_bar):
                            if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-6):
                                revised += 1
                    revised_phases += sum(a != b for a, b in zip(before["phases"], side["phases"]))
            previous = state
            changes += revised
            stage_changes += revised_phases
            ledger.append(
                {
                    "game_id": game,
                    "batch": i,
                    "minute": minute,
                    "closed": state["closed"],
                    "new_clips": state["added"],
                    "total_clips": count,
                    "revised_bars": revised,
                    "revised_phases": revised_phases,
                    "score": "-".join(str(len(d["goals"])) for d in state["sides"]),
                }
            )
        differences = 0
        for team, actual, expected in zip(CASES[game], history[-1]["sides"], reference["sides"]):
            assert actual["goals"] == expected["goals"]
            rows = phases[(phases.game_id == game) & (phases.team_id == team)]
            differences += verify_labels(
                actual["phases"], expected["phases"], rows, result["references"][game]
            )
            np.testing.assert_allclose(
                np.array(actual["bars"], dtype=float),
                np.array(expected["bars"], dtype=float),
                equal_nan=True,
                rtol=0,
                atol=1e-6,
            )
        assert count == len(received)
        result["games"][game] = {
            "observed": count,
            "ticks": len(history),
            "revised_bars": changes,
            "revised_phases": stage_changes,
            "same_reference_verified": True,
            "static_label_differences": differences,
            "final_matches_static": differences == 0,
        }
        (run / "derived" / (tag + "_ticks.json")).write_text(
            json.dumps(history, ensure_ascii=False, allow_nan=False) + "\n"
        )
    pd.DataFrame(ledger).to_csv(run / "derived/stream_ledger.csv", index=False, encoding="utf-8-sig")
    # Link the local film to its incoming batch. No absolute tracking coordinates are exported.
    samples = [f"train_{j:06d}" for j in range(21699, 21705)]
    clip_times = arrivals[arrivals.sample_id.isin(samples)].sort_values("sample_id")
    assert clip_times.sample_id.tolist() == samples
    ready = int(clip_times.wave.max())
    result["film"] = {
        "samples": len(samples),
        "wave": ready,
        "available_by_minute": min(45, (ready + 1) * 3),
    }
    dump("clock_comparison", result)
    print(result, flush=True)
