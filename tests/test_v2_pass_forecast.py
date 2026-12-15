"""Decision-time isolation and label boundary cases, independent of any match data."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.v2_pass_direct_design import RECEIVER, designs
from scripts.v2_pass_fit import matrix, score, softmax
from v2_engine.pass_evaluate import average_precision, temperature
from v2_engine.pass_features import MATES, SITUATION, snapshot
from v2_engine.pass_labels import initial_direction, outcome
from v2_engine.pass_replay import Replay, forecast, prepare_head
from v2_engine.pass_rolling import ContactStream, near_ball, roster_numbers
from v2_lakehouse.compact import VISIBLE


def fixture():
    t = np.arange(40)
    row = {
        "anchor": 25,
        "attack_dir": 1,
        "team_side": "home",
        "sample_id": "train_1",
        "home_jerseys": list(range(1, 12)),
        "away_jerseys": list(range(1, 12)),
        "game_id": "abc",
        "team_id": "h",
        "period": 1,
        "action": "PASS",
        "match_ms": 200,
        "split": "train",
    }
    team = np.arange(22)
    a = {
        "frame_num": t + 100,
        "video_ms": t * 33.375,
        "period_slots": np.ones(len(t), int),
        "roles": np.ones((len(t), 22), int),
        "sources": np.ones((len(t), 22), int),
        "ball_source": np.ones(len(t), int),
        "ball_xyz": np.column_stack([0.5 * t, 0.1 * t, t * 0]),
        "positions": np.broadcast_to(np.column_stack([team - 10, team % 3]), (len(t), 22, 2)).astype(
            float
        ),
        "visibility": np.full((len(t), 22), VISIBLE),
    }
    return row, a


class ContinuousDecisions(unittest.TestCase):
    def test_both_teams_lookahead_and_uncertainty(self):
        row, a = fixture()
        numbers = roster_numbers(row)
        clock = a["video_ms"][:10]
        # No side input. Ball now at home 1 and travelling toward away 1.
        a["positions"][:] = 30
        a["positions"][:, 0] = [0, 0]
        a["positions"][:, 11] = [4, 0]
        a["ball_xyz"][:10] = 0
        a["ball_xyz"][:10, 0] = (clock - clock[-1]) * 0.02

        def estimate():
            return near_ball(a["positions"][:10], a["ball_xyz"][:10], clock, numbers)

        self.assertEqual(estimate()["nearest"], 1)
        self.assertEqual(estimate()["gated"], -1)
        a["positions"][:, 1] = [4.1, 0]
        self.assertEqual(estimate()["reason"], "crowded")
        self.assertEqual(estimate()["gated"], 0)
        a["positions"][:, [1, 11]] = 30
        self.assertEqual(estimate()["reason"], "far")
        a["ball_xyz"][9, 2] = 3.1
        self.assertEqual(estimate()["reason"], "high")

    def test_no_event_fields_and_reset_after_gap(self):
        row, a = fixture()
        a["ball_xyz"][:] = 0
        a["positions"][:, 13] = 0
        a["positions"][:, 8:13] = 8
        roster = {key: row[key] for key in ("home_jerseys", "away_jerseys")}
        engine = ContactStream(roster, 1, {})

        def tick(i):
            return engine.update({k: v[i].tolist() for k, v in a.items()})

        for i in range(9):
            self.assertEqual(tick(i)["status"], "warming")
        with patch("v2_engine.pass_rolling.forecast", return_value={}) as scorer:
            event = tick(9)
            self.assertEqual(event["passer"], -3)
            self.assertEqual(event["first"], 100)
            self.assertNotIn(3, scorer.call_args.args[0]["mates"])
        self.assertEqual(tick(11)["status"], "warming")


class Decisions(unittest.TestCase):
    def test_only_ten_past_frames_can_change_a_feature(self):
        row, a = fixture()
        baseline = snapshot(row, 3, 6, a)
        self.assertEqual(baseline["why"], "ok")
        self.assertNotIn(3, baseline["mates"])
        for v in a.values():
            v[:10] = 0
            v[20:] = 0
        row.update(receiver=5, outcome="opponent")
        self.assertEqual(snapshot(row, 3, 6, a), baseline)
        a["positions"][19, 5, 0] += 0.1
        self.assertNotEqual(snapshot(row, 3, 6, a)["candidates"], baseline["candidates"])

    def test_rotation_and_dropout(self):
        row, a = fixture()
        baseline = snapshot(row, 3, 6, a)
        row["attack_dir"] = -1
        a["positions"] *= -1
        a["ball_xyz"][:, :2] *= -1
        rotated = snapshot(row, 3, 6, a)
        for key in ("analytic", "candidates"):
            np.testing.assert_array_equal(
                np.frombuffer(rotated[key], "<f4"), np.frombuffer(baseline[key], "<f4")
            )
        a["sources"][13, 8] = 0
        self.assertEqual(snapshot(row, 3, 6, a)["why"], "position_source")

    def test_direction_ends_before_next_touch(self):
        _, a = fixture()
        self.assertEqual(initial_direction(a, 25, 1, 32), "forward")
        self.assertEqual(initial_direction(a, 25, -1, 32), "back")
        self.assertIsNone(initial_direction(a, 25, 1, 28))
        a["ball_xyz"][32:] = -999
        self.assertEqual(initial_direction(a, 25, 1, 32), "forward")
        self.assertIsNone(initial_direction(a, 25, 1, None))

    def target(self, kind="OTB", team="h", code="", gap=False):
        row, a = fixture()
        tags = {
            125: ("OTB", 1, "h", "one", "PA"),
            146: (kind, 2, team, "two", code),
            147: ("OTB", 3, "h", "three", "PA"),
        }
        obs = {f: (33.375 * f, 0, a, 0, None) for f in range(125, 148)}
        segment = {125: 1, 146: 2 if gap else 1, 147: 1}
        with (
            patch("v2_engine.pass_labels.unpack", return_value=a),
            patch("v2_engine.pass_labels.witness", return_value=(None, None, None)),
        ):
            return outcome(
                row,
                (obs, segment, tags),
                np.asarray(sorted(tags)),
                {"h": 1, "a": -1},
                {("h", "one"): 2, ("h", "two"): 5, ("h", "three"): 7},
            )

    def test_cross_clip_first_on_ball_marker_wins_over_next_pass(self):
        r = self.target()
        self.assertEqual((r["outcome"], r["end"], r["receiver"], r["cross_clip"]), ("own", 146, 5, True))

    def test_never_skip_a_challenge_or_unknown_team(self):
        self.assertEqual(self.target(code="CH")["reason"], "challenge")
        self.assertEqual(self.target(team="")["outcome"], "unknown")
        self.assertEqual(self.target(kind="OUT", team="")["outcome"], "out")
        self.assertEqual(self.target(team="a")["outcome"], "opponent")
        self.assertEqual(self.target(gap=True)["reason"], "gap")

    def test_refit_rebuilds_and_restandardizes_design(self):
        x = np.random.default_rng(2022).normal(size=(12, 10, len(RECEIVER)))
        labels = np.arange(12) % 10
        variants = {variant: columns for task, variant, columns in designs() if task == "receiver"}
        design, truth, meta = matrix(x[:5], labels[:5], RECEIVER, "receiver", variants["all11"])
        self.assertEqual(design.shape, (50, len(RECEIVER)))
        self.assertEqual(truth.sum(), 5)
        np.testing.assert_allclose(meta["mean"], x[:5].reshape(50, -1).mean(axis=0))
        design, truth, meta = matrix(x, labels, RECEIVER, "receiver", variants["omit_motion"])
        self.assertEqual(design.shape, (120, 7))
        self.assertNotIn("alignment", meta["columns"])
        self.assertNotIn("run", meta["columns"])
        self.assertEqual(truth.sum(), 12)

    def test_fused_network_preserves_logit_averages(self):
        rng = np.random.default_rng(83)
        for task, d, h, y in (("receiver", 19, 16, 2), ("direction", 30, 16, 3)):
            size = (d + 1) * h + (h + 1) * y
            models = [
                {
                    "task": task,
                    "indices": list(range(d)),
                    "mean": [1.5] * d,
                    "scale": [0.6] * d,
                    "method": "mlp",
                    "layers": [d, h, y],
                    "weights": rng.normal(size=size).tolist(),
                }
                for _ in range(3)
            ]
            batch = rng.normal(size=(10, d) if task == "receiver" else (d,))
            reference = np.mean([score(batch, m) for m in models], axis=0)
            fast = score(batch, prepare_head(models)[0])
            np.testing.assert_allclose(fast, reference, atol=1e-12, rtol=0)
            models[-1]["scale"][0] = 0.1
            with self.assertRaises(AssertionError):
                prepare_head(models)

    def test_replay_scores_match_the_same_pre_cut_and_reject_gaps(self):
        row, arrays = fixture()
        roster = {k: row[k] for k in ("home_jerseys", "away_jerseys")}
        selected = {}
        for task in ("receiver", "direction", "outcome"):
            size = len(MATES if task == "receiver" else SITUATION)
            labels = 1 if task == "receiver" else 3
            model = {
                "task": task,
                "method": "lr",
                "indices": list(range(size)),
                "weights": np.eye(labels, size).tolist(),
                "mean": np.zeros(size),
                "scale": np.ones(size),
                "intercept": np.zeros(labels),
            }
            selected[task, 6] = ([model], 0.5)
        replay = Replay(roster, selected)
        for i in range(20):
            packet = {k: v[i].tolist() for k, v in arrays.items()}
            trace = replay.update(packet, (3, 6) if i == 19 else None)
        expected = forecast(snapshot(row, 3, 6, arrays), selected, 6)
        self.assertEqual(len(replay.history), 10)
        for task in ("receiver", "direction", "outcome"):
            np.testing.assert_allclose(trace[task], expected[task])
            self.assertAlmostEqual(sum(trace[task]), 1)
        with self.assertRaises(ValueError):
            replay.update({**packet, "frame_num": packet["frame_num"] + 2}, None)

    def test_historical_motion_stops_at_prediction_time(self):
        from v2_engine.pass_evidence import sustained_runs

        t = np.arange(144)
        raw = {
            "frame_num": t.astype("<i8"),
            "video_ms": (t * 1001 / 30).astype("<f8"),
            "period_slots": np.ones(144, "u1"),
            "ball_xyz": np.zeros((144, 3), "<f4"),
            "ball_source": np.ones(144, "u1"),
            "positions": np.full((144, 22, 2), 8, "<f4"),
            "roles": np.ones((144, 22), "u1"),
            "visibility": np.full((144, 22), VISIBLE, "u1"),
            "sources": np.ones((144, 22), "u1"),
        }
        row, _ = fixture()
        row["anchor"] = 72
        raw["positions"][:, 1, 0] += np.maximum(t - 72, 0) * 0.2
        raw["positions"][:, 2, 0] += t * 0.2
        raw["visibility"][:, 2] = 0
        raw["positions"][:, 0, 0] += t * 0.2
        row.update({key: a.tobytes() for key, a in raw.items()})
        r = sustained_runs([row], {row["sample_id"]: 1})[0]
        self.assertEqual(r["whole_half_5"], 1)
        self.assertEqual(r["pre_half_5"], 0)
        self.assertEqual(r["pre_instant_2"], 0)

    def test_probability_scaling_and_ties(self):
        p = np.array([0.4, 0.4, 0.4, 0.4])
        self.assertEqual(average_precision(p, np.array([True, False, True, False])), 0.5)
        logits = np.array([[1.0, 0.0]] * 4)
        scale = temperature(logits, np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(softmax(scale * logits)[0, 0], 0.75)
        self.assertEqual(temperature(logits, np.ones(4, dtype=int)), 0.0)


class CandidateGeometry(unittest.TestCase):
    def test_hypothetical_lane_and_runner_use_observations_only(self):
        from v2_engine.pass_seven import ADDED, extrapolate

        times = np.linspace(-0.3, 0.0, 10)[None]
        people = np.zeros((1, 10, 22, 2))
        people[..., 11:, :] = [-8, 25]
        people[..., 11, :] = [50, 1]
        people[..., 12, :] = [11, 4]
        people[..., 13, :] = [5, 2]
        people[0, :, 13, 1] -= 2 * times[0]
        people[0, :, 1, 0] = 10 + 4 * times[0]
        ball = np.zeros((1, 10, 3))
        ball[0, :, 0] = 5 * times[0]
        values = extrapolate(people, ball, times)
        focus = dict(zip(ADDED, values[0, 0], strict=True))
        self.assertAlmostEqual(focus["line_gap"], -1)
        self.assertEqual(focus["line_cross"], 1)
        self.assertAlmostEqual(focus["lead_lane"], 1.5)
        self.assertAlmostEqual(focus["lead_space"], np.sqrt(17))
        self.assertAlmostEqual(focus["incoming_alignment"], 1)
        self.assertRaises(AssertionError, extrapolate, people, ball, times + 0.1)
        mirror = people.copy()
        mirror[..., 1] *= -1
        np.testing.assert_allclose(extrapolate(mirror, ball, times), values)
        swap = people.copy()
        swap[:, :, [1, 2]] = people[:, :, [2, 1]]
        np.testing.assert_allclose(extrapolate(swap, ball, times)[:, [1, 0]], values[:, [0, 1]])

    def test_exits_ignore_shirt_order_and_include_ties_for_third(self):
        from v2_engine.pass_seven import exits

        choices = np.zeros((1, 10, len(MATES)))
        choices[..., MATES.index("distance")] = [1, 2, 3, 3, 5, 6, 7, 8, 9, 10]
        choices[..., MATES.index("lane")] = [2, 3, 4, 5, 9, 9, 9, 9, 9, 9]
        choices[..., MATES.index("space")] = [4, 7, 5, 8, 11, 11, 11, 11, 11, 11]
        choices[..., MATES.index("opening")] = [1, 0, -1, 1, 1, 1, 1, 1, 1, 1]
        np.testing.assert_allclose(exits(choices), [[3.5, 8, 2]])
        np.testing.assert_allclose(exits(choices[:, ::-1]), exits(choices))


if __name__ == "__main__":
    unittest.main()
