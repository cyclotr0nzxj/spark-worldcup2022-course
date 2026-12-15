"""Non-overlapping match trends and independent 15-minute descriptors from the minute ledger."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common.spark_utils import get_repo_root
from v2_engine.action_lab import (
    FINAL,
    clips_path,
    dump,
    record_plan,
    root,
    session,
    stage,
)
from v2_engine.contact import KINDS


def lookup():
    frame = pd.read_csv(get_repo_root() / "configs" / "wc2022_teams.csv", dtype=str)
    return frame.set_index("team_id").team_zh.to_dict()


def write(frame, name):
    frame.to_csv(
        root() / "derived" / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.12g"
    )


SEMIFINAL = "10514"
K = ["game_id", "period", "team_id"]
GROUP = [*K, "minute"]
SUMS = ["gain_m", "tracked_s", "presses", "opponent_s", "press_tight", "press_loose", "sequences"]
WIDTHS = (3, 5, 15)
PHRASES = ("快推进 · 高压迫", "快推进 · 低压迫", "慢推进 · 高压迫", "慢推进 · 低压迫")
CASES = {SEMIFINAL: ("364", "371"), FINAL: ("364", "363")}
MIN_ON = 30.0
MIN_OFF = 20.0
MIN_SUPPORT = 0.5


def base():
    return Path(os.environ["BASE_RUN"]).resolve() if os.getenv("BASE_RUN") else root()


def support():
    v = pd.read_csv(base() / "checks/pressure_support.csv", dtype={"game": str})
    groups = v.groupby(["game", "period"])
    if not groups.team.nunique().eq(2).all() or len(v) != 256:
        raise ValueError("Expected separate coverage for both teams in each of 128 halves")
    v["support"] = v.support.fillna(0)
    return groups.support.min().reset_index().rename(columns={"game": "game_id"})


def attach(table):
    data = table.merge(support(), on=["game_id", "period"], how="left", validate="many_to_one")
    data["name"] = data.team_id.map(lookup())
    data["end"] = 45 * (data.period - 1) + data.minute
    if data.support.isna().any() or data.name.isna().any():
        raise ValueError("Missing coverage or unknown team")
    data["start"] = data.end - data.width
    return data


def rates(table):
    df = table.copy()
    df["speed"] = df.gain_m.div(df.tracked_s.replace(0, np.nan))
    df["intensity"] = 60 * df.presses.div(df.opponent_s.replace(0, np.nan))
    return df


def qualified(df):
    d = rates(df)
    # Keep the 5-minute exposure fractions for shorter bars only. Preserve the
    # original minimum of three distinct starts and the 15-minute thresholds.
    fraction = d.width.clip(upper=5) / 5
    d["speed_ok"] = (d.tracked_s >= MIN_ON * fraction) & (d.sequences >= 3)
    d["press_ok"] = (d.opponent_s >= MIN_OFF * fraction) & (d.support >= MIN_SUPPORT)
    d["speed_bar"] = d.speed.where(d.speed_ok & (d.speed > 0))
    d["press_bar"] = d.intensity.where(d.press_ok & (d.intensity > 0))
    d["eligible"] = d.speed_ok & d.press_ok
    return d


def label(df, reference):
    d = df.copy()
    fast = d.speed >= reference["speed"]
    frequent = d.intensity >= reference["intensity"]
    d["code"] = np.where(d.eligible, 2 * (~fast).astype(int) + (~frequent).astype(int), -1)
    d["style"] = d.code.map(dict(enumerate(PHRASES))).fillna("样本不足")
    return d


def baseline(d):
    f = d[d.eligible]
    return {
        "stages": len(f),
        "games": int(f.game_id.nunique()),
        "speed": float(f.speed.median()),
        "intensity": float(f.intensity.median()),
    }


def fixed_control(minutes):
    """Independent reference. Minute 1 spans [0, 1), minute 45 spans [44, 45)."""
    m = minutes[minutes.period.isin([1, 2]) & minutes.minute.between(1, 45)].sort_values(GROUP)
    if (
        m.empty
        or m.duplicated(GROUP).any()
        or not m.groupby(K).size().eq(45).all()
        or not m.minute.isin(range(1, 46)).all()
    ):
        raise ValueError("Expected one row per team and minute of each 45-minute half")
    result = []
    for width in WIDTHS:
        # Reshape complete halves, so neighboring bins can never share a minute.
        blocks = m.iloc[width - 1 :: width][GROUP].copy()
        blocks[SUMS] = m[SUMS].to_numpy().reshape(-1, width, len(SUMS)).sum(axis=1)
        blocks["width"] = width
        result.append(blocks)
    return pd.concat(result, ignore_index=True)


def run_fixed():
    from pyspark.sql import functions as F

    with session("match_fixed", **{"spark.sql.files.maxPartitionBytes": "128m"}) as spark:
        stage(spark, "fixed intervals")
        minutes = spark.read.parquet(str(base() / "parquet/minutes")).where(
            "period IN (1, 2) AND minute BETWEEN 1 AND 45"
        )
        # Each minute contributes once to each resolution. No ordered or overlapping windows.
        width = F.col("width")
        end = (F.floor((F.col("minute") - 1) / width) + 1) * width
        result = (
            minutes.withColumn("width", F.explode(F.array(*(F.lit(w) for w in WIDTHS))))
            .withColumn("minute", end.cast("int"))
            .groupBy("width", *GROUP)
            .agg(*[F.sum(field).alias(field) for field in SUMS], F.count("*").alias("source_minutes"))
        )
        record_plan(result, "fixed_plan")
        result.write.mode("errorifexists").parquet(str(root() / "parquet/fixed_intervals"))


def compare_fixed(result, minutes):
    """Check keys and additive quantities, never compare rounded rates."""
    keys = ["width", *GROUP]
    check = fixed_control(minutes).sort_values(keys).reset_index(drop=True)
    actual = result.sort_values(keys).reset_index(drop=True)
    if not actual.source_minutes.eq(actual.width).all():
        raise ValueError("A fixed interval is incomplete")
    pd.testing.assert_frame_equal(actual[keys], check[keys], check_dtype=False)
    np.testing.assert_allclose(actual[SUMS], check[SUMS], atol=1e-6, rtol=0)
    return float(np.abs(actual[SUMS].to_numpy() - check[SUMS].to_numpy()).max())


def action_counts(phases):
    """One row per team and interval, including intervals without a visible release."""
    columns = ["observed_passes", *KINDS]
    minutes = pd.read_parquet(base() / "parquet/action_minute")
    minutes = minutes.loc[minutes.period.isin([1, 2]) & minutes.minute.between(1, 45)].copy()
    minutes["minute"] = ((minutes.minute - 1) // 15 + 1) * 15
    counts = minutes.groupby(GROUP, as_index=False)[columns].sum()
    merged = phases.merge(counts, on=GROUP, how="left", validate="one_to_one")
    merged[columns] = merged[columns].fillna(0).astype("int64")
    # Rebuild from individual anchors, using their timestamps instead of integer minute labels.
    releases = pd.read_parquet(base() / "parquet/baskets")
    elapsed = releases.match_ms - (releases.period - 1) * 2700000
    visible = releases.loc[releases.period.isin([1, 2]) & elapsed.between(0, 2699999)].copy()
    if visible.duplicated(["split", "sample_id"]).any():
        raise ValueError("Duplicate release")
    visible["minute"] = (elapsed.loc[visible.index] // 900000 + 1) * 15
    visible["observed_passes"] = 1
    by_anchor = visible.groupby(GROUP)[columns].sum()
    actual = merged.set_index(GROUP)[columns].sort_index()
    pd.testing.assert_frame_equal(
        actual[actual.observed_passes > 0], by_anchor, check_dtype=False, check_index_type=False
    )
    return merged


def scores():
    """Use only the compact GAR goal records. Extra time contributes to the score alone."""
    import pyarrow.parquet as pq

    goals = pq.read_table(
        clips_path(),
        columns=["game_id", "period", "team_id", "match_ms"],
        filters=[("game_id", "in", list(CASES)), ("action", "=", "GOAL")],
    ).to_pandas()
    summary = {}
    times = {}
    for game, teams in CASES.items():
        group = goals.loc[goals.game_id == game]
        if not group.team_id.isin(teams).all():
            raise ValueError("Unexpected goal scorer's team")
        times[game] = goal_times(group, teams)
        summary[game] = {
            str(limit): [int(((group.team_id == team) & (group.period <= limit)).sum()) for team in teams]
            for limit in [2, 4]
        }
    assert summary == {SEMIFINAL: {"2": [3, 0], "4": [3, 0]}, FINAL: {"2": [2, 2], "4": [3, 3]}}
    for game, teams in CASES.items():
        assert [len(times[game][team]) for team in teams] == summary[game]["2"]
    return summary, times


def goal_times(group, teams):
    """Keep match-clock milliseconds. Exclude each half's own added time."""
    elapsed = group.match_ms - (group.period - 1) * 2700000
    regular = group[group.period.isin([1, 2]) & elapsed.between(0, 2699999)]
    return {
        team: sorted(regular.loc[regular.team_id == team, "match_ms"].astype(int).tolist())
        for team in teams
    }


def visibility(t):
    return {
        "slots": len(t),
        "speed_eligible": int(t.speed_ok.sum()),
        "speed_bars": int(t.speed_bar.count()),
        "speed_nonpositive": int((t.speed_ok & (t.speed <= 0)).sum()),
        "pressure_eligible": int(t.press_ok.sum()),
        "pressure_bars": int(t.press_bar.count()),
        "pressure_zero": int((t.press_ok & (t.intensity == 0)).sum()),
        "both": int(t.eligible.sum()),
        "unscaled_speed_eligible": int(((t.sequences >= 3) & (t.tracked_s >= MIN_ON)).sum()),
        "unscaled_pressure_eligible": int(((t.support >= MIN_SUPPORT) & (t.opponent_s >= MIN_OFF)).sum()),
    }


def figures(trend, phases, scores_by_game, goals):
    # The renderer only receives the two case studies, never a full-match video or tracking rows.
    payload = {}
    for game, teams in CASES.items():
        sides = []
        for team in teams:
            bars = trend[(trend.game_id == game) & (trend.team_id == team)].sort_values("end")
            bands = phases[(phases.game_id == game) & (phases.team_id == team)].sort_values("end")
            assert list(bars.end) == list(range(3, 91, 3))
            assert list(bands.end) == list(range(15, 91, 15))
            sides.append(
                {
                    "team": bars.name.iloc[0],
                    "goals": goals[game][team],
                    "bars": json.loads(bars[["speed_bar", "press_bar"]].to_json(orient="values")),
                    "phases": bands.code.tolist(),
                }
            )
        payload["final" if game == FINAL else "semi"] = {"sides": sides, "scores": scores_by_game[game]}
    (root() / "derived/figures.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def team_sensitivity(phases, teams):
    """Change only the set of observations in a diagnostic copy. Never relabel the main chart."""
    support_ok = phases.support >= MIN_SUPPORT
    flagged_games = set(phases.loc[~support_ok, "game_id"])
    all_rows = pd.Series(True, index=phases.index)
    scenarios = {
        "all_observations": (all_rows, all_rows),
        "exclude_affected_games": (~phases.game_id.isin(flagged_games),) * 2,
        "exclude_affected_halves": (support_ok, support_ok),
        "eligible_phases": (phases.eligible, phases.eligible),
        "per_metric": (phases.speed_ok, phases.press_ok),
    }
    original = teams.set_index("team_id").sort_index()
    original_lines = original[["speed", "intensity"]].median().to_dict()
    results = {}
    for scenario, (on, off) in scenarios.items():
        attack = phases.loc[on].groupby("team_id")[["gain_m", "tracked_s"]].sum()
        defence = phases.loc[off].groupby("team_id")[["presses", "opponent_s"]].sum()
        compared = rates(attack.join(defence, how="outer").reindex(original.index))
        if not np.isfinite(compared[["speed", "intensity"]]).all().all():
            raise ValueError(f"Missing team exposure in {scenario}")
        compared["eligible"] = True
        lines = compared[["speed", "intensity"]].median().to_dict()
        changed = label(compared, lines).code.ne(original.code)
        fixed_changed = label(compared, original_lines).code.ne(original.code)
        results[scenario] = {
            "speed_stages": int(on.sum()),
            "pressure_stages": int(off.sum()),
            "medians": lines,
            "changed_recomputed_medians": original.loc[changed, "name"].tolist(),
            "changed_original_medians": original.loc[fixed_changed, "name"].tolist(),
        }
        if scenario == "all_observations":
            np.testing.assert_allclose(
                compared[["speed", "intensity"]],
                original[["speed", "intensity"]],
                rtol=0,
                atol=1e-9,
            )
            if changed.any():
                raise ValueError("The sensitivity baseline differs from the published classification")
    halves = phases.loc[~support_ok, ["game_id", "period", "support"]].drop_duplicates()
    return {"low_support_halves": halves.to_dict("records"), "scenarios": results}


def tables():
    result = pd.read_parquet(root() / "parquet/fixed_intervals").sort_values(["width", *GROUP])
    if not np.isfinite(result[SUMS]).all().all():
        raise ValueError("Invalid observation in the minute ledger")
    errors = {}
    for name, path in (
        ("spark_minutes", "parquet/minutes"),
        ("local_minutes", "scratch/control_minutes.parquet"),
    ):
        errors[name] = compare_fixed(result, pd.read_parquet(base() / path))
    fixed = qualified(attach(result))
    counts = fixed.groupby("width").size().to_dict()
    if counts != {w: 64 * 2 * (90 // w) for w in WIDTHS} or fixed.game_id.nunique() != 64:
        raise ValueError("Expected both teams in 64 complete regulation-time matches")
    trend = fixed.loc[fixed.width == 3]
    phases = fixed.loc[fixed.width == 15]
    references = {
        "first_63": baseline(phases[phases.game_id != FINAL]),
        "exclude_both": baseline(phases[~phases.game_id.isin(CASES)]),
        "all": baseline(phases),
    }
    phases = label(phases, references["first_63"])
    for ref in references.values():
        changed = label(phases, ref).code != phases.code
        ref["case_differences"] = int((phases.game_id.isin(CASES) & changed).sum())
    phases = action_counts(phases)
    tournament(phases)
    totals = ["observed_passes", *KINDS]
    # Ratio of totals, so a three-minute spell cannot weigh as much as a full half.
    teams = (
        phases.groupby(["team_id", "name"], as_index=False)
        .agg({"game_id": "nunique", **{k: "sum" for k in [*SUMS, *totals]}})
        .rename(columns={"game_id": "matches"})
    )
    teams = rates(teams)
    teams["eligible_phases"] = teams.team_id.map(phases.groupby("team_id").eligible.sum())
    # Each point represents one team; these medians are not stage cut-offs.
    team_cutoffs = {key: float(teams[key].median()) for key in ("speed", "intensity")}
    teams = label(teams.assign(eligible=True), team_cutoffs).drop(columns="eligible")
    if len(teams) != 32 or not teams.team_id.is_unique or teams[["speed", "intensity"]].isna().any().any():
        raise ValueError("Need 32 complete teams for the team quadrant")
    dump("team_sensitivity", team_sensitivity(phases, teams))
    team_view = {
        "medians": team_cutoffs,
        "counts": teams.code.value_counts().reindex(range(4), fill_value=0).tolist(),
        "teams": teams[["team_id", "name", "speed", "intensity", "code", "matches"]].to_dict("records"),
    }
    (root() / "derived/team_quadrants.json").write_text(
        json.dumps(team_view, ensure_ascii=False, allow_nan=False) + "\n"
    )
    per_match = phases.groupby(["game_id", "team_id", "name"], as_index=False)[totals].sum()
    for name, table in (
        ("trend_3min", trend),
        ("control_5min", fixed[fixed.width == 5]),
        ("phases_15min", phases),
        ("teams_90min", teams),
        ("actions_90min", per_match),
    ):
        write(table, name)
    scoreboard, goals = scores()
    summary = {
        "scores": scoreboard,
        "goals_ms": goals,
        "max_abs_error": errors,
        "references": references,
        "by_width": {str(w): visibility(fixed[fixed.width == w]) for w in WIDTHS},
        "cases": {game: visibility(trend[trend.game_id == game]) for game in CASES},
        "actions": per_match[totals].sum().to_dict(),
        "regular": phases[SUMS].sum().to_dict(),
        "limits": {
            "3min": [18, 12],
            "5min": [30, 20],
            "15min": [30, 20],
            "sequences": 3,
            "support": MIN_SUPPORT,
        },
    }
    dump("reference", summary)
    figures(trend, phases, scoreboard, goals)
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def tournament(phases):
    """Compare the same 15-minute periods and count observed releases."""
    valid = phases.loc[phases.eligible].copy()
    report = []
    for end, part in valid.groupby("end", sort=True):
        strong = int((part.code == 0).sum())
        report.append(
            {
                "end": int(end),
                "valid": len(part),
                "fast_high": strong,
                "share": strong / len(part),
                "median_speed": float(part.speed.median()),
                "median_intensity": float(part.intensity.median()),
            }
        )
    write(pd.DataFrame(report), "tournament_periods")
    action_table = []
    for code, part in valid.groupby("code", sort=True):
        denominator = int(part.observed_passes.sum())
        for kind in KINDS:
            n = int(part[kind].sum())
            action_table.append(
                {
                    "code": int(code),
                    "style": PHRASES[code],
                    "action": kind,
                    "count": n,
                    "observed_passes": denominator,
                    "per_100": n * 100 / denominator,
                }
            )
    write(pd.DataFrame(action_table), "actions_by_phase")
    totals = phases[list(KINDS)].sum().astype(int)
    denominator = int(phases.observed_passes.sum())
    write(
        pd.DataFrame(
            [
                dict(
                    action=k,
                    count=int(totals[k]),
                    observed_passes=denominator,
                    per_1000=totals[k] * 1000 / denominator,
                )
                for k in KINDS
            ]
        ),
        "actions_summary",
    )
