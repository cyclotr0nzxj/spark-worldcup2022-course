"""Fixed intervals, observed data and event-time boundaries. No JVM or private inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from v2_engine.fixed_trends import SUMS, fixed_control, goal_times, label, qualified
from v2_engine.match_updates import interval_frame
from v2_engine.phase_stream import ready_time, wave_of


def minutes():
    return pd.DataFrame(
        [
            dict(game_id="sample", period=half, team_id="A", minute=i, **{col: i for col in SUMS})
            for half in [1, 2, 3]
            for i in range(1, 48)
        ]
    )


def test_no_overlap_or_added_time():
    table = fixed_control(minutes().sample(frac=1, random_state=13))
    first = table[(table.width == 3) & (table.period == 1)]
    assert first.minute.tolist() == list(range(3, 46, 3))
    assert first.gain_m.tolist()[:2] == [1 + 2 + 3, 4 + 5 + 6]
    assert first.gain_m.iloc[-1] == 43 + 44 + 45
    assert set(table.period) == {1, 2}
    assert table.groupby(["period", "width"]).gain_m.sum().eq(sum(range(1, 46))).all()


def test_broken_minute_ledger_rejected():
    frame = minutes()
    for invalid in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])):
        with pytest.raises(ValueError):
            fixed_control(invalid)


def test_sign_and_observation_rules_are_not_zero_imputation():
    rows = [
        (3, -8, 18, 0, 12, 3, 0.5),
        (3, 8, 18, 1, 11.99, 3, 0.5),
        (3, 8, 18, 1, 12, 2, 0.5),
        (15, 30, 30, 4, 20, 3, 0.49),
        (15, 30, 30, 4, 20, 3, 0.5),
    ]
    frame = pd.DataFrame(
        rows, columns=["width", "gain_m", "tracked_s", "presses", "opponent_s", "sequences", "support"]
    )
    out = label(qualified(frame), dict(speed=1, intensity=12))
    assert out.code.tolist() == [3, -1, -1, -1, 0]
    assert out.loc[0, "speed"] < 0 and out.loc[0, "intensity"] == 0
    assert np.isnan(out.loc[0, "speed_bar"]) and np.isnan(out.loc[0, "press_bar"])
    assert out.loc[2, "press_bar"] == 5
    assert out.loc[4, "style"] == "快推进 · 高压迫"


def test_stage_recomputes_rates_using_all_seconds_without_rounding():
    frame = minutes().query("period == 1").copy()
    frame.loc[:, "gain_m"] = 0
    frame.loc[:, "tracked_s"] = 2
    frame.loc[frame.minute == 1, "gain_m"] = 25
    reference = dict(speed=0.8414894152245, intensity=10.9359225339)
    early = interval_frame(frame, ["A", "B"], 14, 1, reference)
    assert len(early) == 8 and 15 not in early.width.values
    now = interval_frame(frame, ["A", "B"], 15, 1, reference).query("width==15").set_index("team_id")
    assert now.loc["A", "speed"] == 25 / 30
    assert now.loc["A", "code"] == 2 and now.loc["B", "code"] == -1


def test_last_frame_controls_first_eligible_tick():
    goal = dict(period=2, match_ms=4858000, position_ms=5503237, available_ms=5505606)
    assert ready_time(goal) == 2160369
    assert wave_of(goal) == 28
    assert wave_of(dict(goal, available_ms=goal["position_ms"])) == 27
    assert wave_of(dict(goal, period=1, match_ms=2700000)) == 15
    with pytest.raises(ValueError):
        wave_of(dict(goal, period=3))


def test_goal_ticks_never_move_added_time_or_extra_time_into_regular_play():
    frame = pd.DataFrame(
        {
            "period": [1, 1, 2, 2, 3, 4],
            "team_id": list("ABABAB"),
            "match_ms": [2699999, 2700000, 2700000, 5400000, 5400001, 7000000],
        }
    )
    assert goal_times(frame, ["A", "B"]) == {"A": [2699999, 2700000], "B": []}


def test_distinct_calibration_is_not_an_engine_mismatch():
    from v2_engine.match_updates import verify_labels

    stages = pd.DataFrame([dict(end=15, speed=0.835, intensity=12.0, eligible=True)])
    before_semi = dict(speed=0.829, intensity=10.979)
    # At the later 0.841 cutoff, the very same observations give code 2.
    assert verify_labels([0], [2], stages, before_semi) == 1
    with pytest.raises(ValueError, match="same reference"):
        verify_labels([2], [2], stages, before_semi)


def test_sensitivity_does_not_drop_short_observations_from_the_main_chart():
    from v2_engine.fixed_trends import rates, team_sensitivity

    def phase(team, game, speed, low):
        return {
            "team_id": team,
            "game_id": game,
            "period": 2,
            "gain_m": speed * 60,
            "tracked_s": 60,
            "presses": 6 if team == "a" else 12,
            "opponent_s": 60,
            "support": 0.3 if low else 1.0,
            "eligible": not low,
            "press_ok": not low,
            "speed_ok": True,
        }

    data = pd.DataFrame(
        [
            phase("a", "1", 0, False),
            phase("a", "2", 4, True),
            phase("b", "1", 1, False),
            phase("b", "2", 1, True),
        ]
    )
    totals = data.groupby("team_id", as_index=False)[["gain_m", "tracked_s", "presses", "opponent_s"]].sum()
    chart = rates(totals).assign(name=["A", "B"], code=[1, 2])
    before = chart.copy()
    comparison = team_sensitivity(data, chart)["scenarios"]
    assert comparison["all_observations"]["changed_recomputed_medians"] == []
    assert comparison["exclude_affected_halves"]["changed_recomputed_medians"] == ["A", "B"]
    assert comparison["per_metric"]["changed_recomputed_medians"] == []
    pd.testing.assert_frame_equal(chart, before)
