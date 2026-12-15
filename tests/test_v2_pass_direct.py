"""Boundary conditions specific to the two pass tasks and the packet consumer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.v2_pass_direct_design import GROUPS, RECEIVER, designs
from v2_dashboard.pass_direct_film import FIRST, LAST, plan
from v2_engine import pass_direct_short as short
from v2_engine.pass_direct import classify, resolve_panel
from v2_engine.pass_direct_live import Analyst
from v2_engine.pass_direct_score import one_outcome
from v2_lakehouse.compact import VISIBLE


def test_recovered_receiver_uses_its_own_visibility():
    frame = pd.DataFrame(
        [
            {
                "game_id": "G",
                "sample_id": "A",
                "fold": "train",
                "period": 1,
                "action": "PASS",
                "why": "ok",
                "frame": 0,
                "release": 6,
                "reason": "too_soon",
                "end_kind": "",
                "end_code": "",
                "dt_ms": 80,
                "outcome": "unknown",
                "passer": 9,
                "receiver": None,
                "receiver_ix": -1,
                "mates": [1, 2],
                "seen": [False, True],
                "use_receiver": False,
                "receiver_visible": False,
            }
        ]
    )
    result = pd.DataFrame([{"sample_id": "A", "reason": "own", "receiver": 2, "end": 8}])
    resolved = resolve_panel(frame, result).iloc[0]
    assert resolved.use_receiver and resolved.receiver_visible and resolved.receiver_ix == 1


class PassDirect(unittest.TestCase):
    def test_contest_requires_event_and_continuity_but_not_winner(self):
        table = pd.DataFrame(
            [
                ("OTB", "CH", 110, "unclear_first_event", "unknown"),
                ("OTB", "CH", 115, "challenge", "unknown"),
                ("OTB", "CH", 99, "too_soon", "unknown"),
                ("OTB", "CH", 400, "gap", "unknown"),
                ("OTB", "CH", 5001, "timeout", "unknown"),
                ("OTB", "", 600, "unclear_first_event", "unknown"),
                ("OTB", "PA", 800, "teammate", "own"),
            ],
            columns=["end_kind", "end_code", "dt_ms", "reason", "outcome"],
        )
        self.assertEqual(
            list(classify(table)),
            ["contest", "contest", "unknown", "unknown", "unknown", "unknown", "own"],
        )

    def test_short_contact_rejects_camera_jumps_and_invisible_player(self):
        row = {"anchor": 0, "team_side": "home"}
        sample = SimpleNamespace(
            frames=1,
            release=3,
            end=4,
            direct_clock=True,
            distinct_id=True,
            duration_ms=33.4,
            tag="OTB",
            code="PA",
            opponent=True,
            own=False,
            same_actor=False,
            who="p",
        )
        packets = {
            "frame_num": np.array([3, 4]),
            "video_ms": np.array([0, 33.4]),
            "ball_source": np.array([1, 1]),
            "ball_xyz": np.array([[0.0, 0, 0], [1.0, 0, 0]]),
            "positions": np.full((2, 22, 2), 25.0),
            "visibility": np.full((2, 22), VISIBLE),
        }
        packets["positions"][1, 11] = [1.1, 0]
        with patch.object(short, "unpack", return_value=packets):
            self.assertEqual(short.verify(row, sample), "opponent")
            packets["visibility"][1, 11] = 0
            self.assertEqual(short.verify(row, sample), "no_visible_contact")
            packets["visibility"][1, 11] = VISIBLE
            packets["ball_source"][1] = 2
            self.assertEqual(short.verify(row, sample), "unreliable_ball")
            packets["ball_source"][1] = 1
            packets["ball_xyz"][1, 0] = 10
            self.assertEqual(short.verify(row, sample), "unreliable_ball")
            sample.distinct_id = False
            self.assertEqual(short.verify(row, sample), "no_continuity")

    def test_all_cumulative_steps_are_nested(self):
        subsets = {key: set(cols) for task, key, cols in designs() if task == "receiver"}
        ordered = [subsets[key] for key in ["add3", "add6", "add10", "all11"]]
        self.assertEqual([len(c) for c in ordered], [3, 6, 10, 11])
        self.assertTrue(all(a < b for a, b in zip(ordered, ordered[1:])))
        for group, names in GROUPS.items():
            subset = subsets["add10" if group == "ball" else "omit_" + group]
            self.assertEqual(set(RECEIVER) - {RECEIVER[i] for i in subset}, set(names))

    def test_loss_and_other_seven_retain_their_mass(self):
        conditional = np.arange(1, 11) / 55
        result = one_outcome(range(1, 11), conditional, 0.37)
        self.assertEqual(result["shirts"], [10, 9, 8])
        self.assertAlmostEqual(result["parts"][3], 0.63 * conditional[:7].sum())
        self.assertAlmostEqual(result["parts"][4], 0.37)
        self.assertAlmostEqual(sum(result["parts"]), 1)
        self.assertEqual(sum(result["tenths"]), 1000)

    def test_gap_discards_the_previous_frame_history(self):
        def infer(options, scene):
            self.assertEqual(options.shape, (10, 11))
            self.assertEqual(scene.shape, (11,))
            return np.full(10, 0.08), 0.2

        roster = {key: list(range(1, 12)) for key in ["home_jerseys", "away_jerseys"]}
        online = Analyst(infer, roster, 1)

        def tick(i):
            return online.update(
                dict(
                    frame_num=i,
                    video_ms=33.4 * i,
                    period_slots=1,
                    positions=[[2 * k, 0] for k in range(22)],
                    sources=[1] * 22,
                    visibility=[VISIBLE] * 22,
                    roles=[1] * 22,
                    ball_source=1,
                    ball_xyz=[0.0, 0.0, 0.0],
                )
            )

        self.assertEqual([tick(i)["status"] for i in range(10)], ["warmup"] * 9 + ["scored"])
        self.assertEqual(tick(11)["status"], "warmup")

    def test_film_ends_with_all_original_frames_once(self):
        events = list(plan())
        self.assertEqual(sum(k for _, _, k in events), 1200)
        self.assertEqual(
            [(f, k) for f, m, k in events if m == "original"], [(f, 1) for f in range(FIRST, LAST + 1)]
        )
        self.assertEqual(sum(k for _, m, k in events if m != "original"), 831)


if __name__ == "__main__":
    unittest.main()
