"""Edge cases unique to the event-centred phase experiments. No dataset or JVM required."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from v2_engine.contact import FRAME, evaluate
from v2_engine.phase import minute_rows
from v2_engine.possession import control, pressure, sequences, timeline
from v2_lakehouse.compact import SLOTS


def evidence(n=60):
    seq = np.zeros(n, dtype=FRAME)
    seq["ms"] = np.arange(n) * 34
    seq["frame"] = np.arange(n)
    seq["source"] = 2
    seq["player"] = 10
    seq["flags"] = 2
    seq["exposed"] = 1
    seq["x"] = np.arange(n) * 0.03
    return {"src": seq, "link": np.ones(n - 1, bool), "live": np.ones(n, bool)}


def clip(name, start, action="PASS", match_offset=0):
    seq = evidence(SLOTS)["src"]
    seq["ms"] += start * 34
    seq["frame"] += start
    seq["x"] += start * 0.03
    return {
        "sample_id": name,
        "home": "a",
        "away": "b",
        "game_id": "1",
        "period": 1,
        "direction": 1,
        "side": 1,
        "action": action,
        "position_ms": (start + 72) * 34,
        "match_ms": (start + 72) * 34 + match_offset,
        "available_ms": (start + 143) * 34,
        "anchor": 72,
        "trace": seq.tobytes(),
        "split": "train",
        "local_speed": None,
    }


class TestSourceUnion(unittest.TestCase):
    def test_overlap_and_multi_marker_cannot_multiply_an_episode(self):
        rows = [clip("one", 0), clip("two", 40), clip("three", 80)]
        ts = timeline(rows[::-1])
        assert ts["stats"]["unique_frames"] == 224
        self.assertEqual(ts["stats"]["clock_conflicts"], 0)
        a = minute_rows(rows)
        b = minute_rows(rows + [clip("new_id_same_frames", 40)])
        self.assertEqual(int(a.presses.sum()), 1)
        self.assertAlmostEqual(a.gain_m.sum(), 0.03 * 80, places=5)
        self.assertAlmostEqual(a.tracked_s.sum(), 0.034 * 80, places=5)
        self.assertTrue(a[["presses", "tracked_s", "gain_m"]].equals(b[["presses", "tracked_s", "gain_m"]]))

    def test_dead_ball_and_restart_stay_excluded(self):
        self.assertFalse(timeline([clip("one", 0, "GOAL"), clip("two", 80, "PASS")])["link"].any())
        self.assertFalse(timeline([clip("one", 0), clip("two", 80, "THROW IN")])["link"].any())

    def test_signed_gain_is_allocated_once_across_two_minutes(self):
        rows = [clip("one", 0, match_offset=56000), clip("two", 80, match_offset=56000)]
        for r in rows:
            r["direction"] = -1
        a = minute_rows(rows)
        self.assertEqual(len(a), 4)
        self.assertLess(a.gain_m.sum(), 0.0)
        self.assertEqual((a.gain_m < 0).sum(), 2)
        self.assertAlmostEqual(a.gain_m.sum(), -2.4, places=5)
        self.assertEqual(a.presses.sum(), 1)


class TestBallControl(unittest.TestCase):
    def test_opponent_touch_splits_a_short_flight(self):
        t = evidence(70)
        t["src"]["player"][28:41] = 0
        self.assertEqual(len(sequences(t, control(t)[1])), 1)
        t["src"]["touch"][34] = -1
        self.assertEqual(len(sequences(t, control(t)[1])), 2)

    def test_gaps_and_cut_frames_are_not_possession(self):
        t = evidence(140)
        t["src"]["player"][25:112] = 0
        self.assertEqual(len(sequences(t, control(t)[1])), 2)
        t["src"]["player"] = 10
        t["link"][72] = False
        self.assertEqual(len(sequences(t, control(t)[1])), 2)

    def test_marker_change_is_not_a_new_press_but_a_cut_is(self):
        t = evidence()
        t["src"]["opponent"][25:] = -8
        t["src"]["flags"][25:29] = 0
        self.assertEqual(len(pressure(t, t["src"]["player"])), 1)
        t["link"][26] = False
        self.assertEqual(len(pressure(t, t["src"]["player"])), 2)

    def test_short_flash_and_turnover(self):
        t = evidence()
        t["src"]["flags"][4:] = 0
        self.assertFalse(pressure(t, t["src"]["player"]))
        t["src"]["flags"][:] = 2
        t["src"]["player"][25:27] = -4
        self.assertEqual(len(pressure(t, t["src"]["player"])), 2)

    def test_holder_moving_towards_a_stationary_defender_is_not_a_defender_rush(self):
        # Three rivals directly visible. The only close rival stands 2.8m away at the end.
        arrays = {
            "positions": np.zeros((SLOTS, 4, 2), dtype="f4"),
            "visibility": np.full((SLOTS, 4), 2),
            "ball_xyz": np.zeros((SLOTS, 3), dtype="f4"),
            "video_ms": np.arange(SLOTS) * 34.0,
            "frame_num": np.arange(SLOTS),
            "period_slots": np.ones(SLOTS),
            "ball_source": np.ones(SLOTS),
            "sources": np.ones((SLOTS, 4)),
            "touch_side": np.zeros(SLOTS, dtype="i1"),
        }
        arrays["positions"][:, 2:, 0] = 15
        arrays["positions"][:, 1, 0] = 2.8
        arrays["positions"][:, 0, 0] = arrays["ball_xyz"][:, 0] = np.arange(1 - SLOTS, 1) * 0.09
        row = {
            "home_jerseys": ["10"],
            "away_jerseys": ["6", "7", "8"],
            "team_side": "home",
            "period": 1,
            "action": "DRIBBLE",
            "anchor": 72,
            "sample_id": "demo",
            "game_id": "1",
            "home_team_id": "a",
            "away_team_id": "b",
            "home_attack_dir": 1,
            "match_ms": 1000,
            "position_ms": 1000,
            "last_available_ms": 3450,
            "split": "valid",
        }

        def see():
            with (
                patch("v2_engine.contact.unpack", return_value=arrays),
                patch("v2_engine.contact.contiguous_frames", return_value=np.ones(SLOTS - 1, bool)),
            ):
                return np.frombuffer(evaluate(row)["trace"], FRAME)

        self.assertFalse((see()["flags"] & 2).any())
        arrays["positions"][:, 0, 0] = arrays["ball_xyz"][:, 0] = 0
        arrays["positions"][:, 1, 0] = 2.8 - np.arange(1 - SLOTS, 1) * 0.09
        self.assertEqual(int(see()["flags"][-1] & 2), 2)
        arrays["visibility"][:, 3] = 1
        self.assertFalse((see()["flags"] & 2).any())


class TestRunReconciliation(unittest.TestCase):
    def test_overlaps_merge_by_shirt_and_conflicting_types_are_not_counted(self):
        from v2_engine.motifs import merge_runs

        def run(kit, a, b, kind):
            return {
                "first": a,
                "last": b,
                "jersey": kit,
                "position_ms": a,
                "sample_id": str(a),
                "kind": kind,
            }

        runs = merge_runs(
            [
                run("9", 100, 149, "wide_overlap"),
                run("9", 147, 215, "underlap"),
                run("11", 100, 149, "wide_overlap"),
                run("11", 130, 192, "wide_overlap"),
            ]
        )
        self.assertEqual(len(runs), 2)
        self.assertEqual(sorted(r["kind"] for r in runs), ["ambiguous", "wide_overlap"])
        self.assertTrue(all(r["copies"] == 2 for r in runs))


class TestStreamingHalf(unittest.TestCase):
    """Recreate Spark's iterator and state protocol without launching a JVM."""

    class MemoryState:
        def __init__(self, value=None):
            self.get = value

        @property
        def exists(self):
            return self.get is not None

        def update(self, value):
            self.get = value

        def remove(self):
            self.get = None

    def test_late_clip_after_restart_empty_ticks_and_half_close(self):
        import pandas as pd
        import pyarrow as pa

        from v2_engine.period_state import decode, update_half
        from v2_engine.phase_stream import SCHEMA, half_feed

        rows = [dict(clip(str(i), i * 40), jerseys="[]") for i in range(3)]
        state = self.MemoryState()
        refs = {"tournament": {"speed": 0.8, "intensity": 10}}
        for wave, expected, offered in half_feed("1", 1, rows):
            # The SQL operator admits only the original keys and the clock.
            admitted = offered[: len(expected) + 1]
            frame = pa.Table.from_pylist(admitted, schema=SCHEMA).to_pandas()
            if wave == 1:
                state = self.MemoryState(state.get)
            chunks = iter([frame.iloc[:1], frame.iloc[1:]])
            result = next(update_half(("1", 1), chunks, state, references=refs)).iloc[0]
            self.assertEqual(result.delayed, int(wave == 1))
            self.assertEqual(result.seen, 2 if wave == 0 else 3)
            self.assertEqual(state.exists, wave != 15)
        pd.testing.assert_frame_equal(decode(result.closed_minutes).to_pandas(), minute_rows(rows))

    def test_rejects_future_clip_and_skipped_tick(self):
        import pyarrow as pa

        from v2_engine.period_state import update_half
        from v2_engine.phase_stream import SCHEMA, half_feed

        rows = [dict(clip(str(i), i * 40), jerseys="[]") for i in range(3)]
        _, _, offered = next(half_feed("1", 1, rows))
        frame = pa.Table.from_pylist(offered, schema=SCHEMA).to_pandas()
        with self.assertRaisesRegex(ValueError, "missing half clock"):
            next(update_half(("1", 1), iter([frame.assign(wave=2)]), self.MemoryState(), references={}))
        frame.loc[0, "match_ms"] += 180000
        frame.loc[0, "ready_ms"] += 180000
        with self.assertRaisesRegex(ValueError, "before the last"):
            next(update_half(("1", 1), iter([frame]), self.MemoryState(), references={}))


if __name__ == "__main__":
    unittest.main()
