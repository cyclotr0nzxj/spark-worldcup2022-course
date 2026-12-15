"""Regression checks for continuity masks and pass-flight attribution."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from v2_engine.core import (
    classify_run, direct_speed, lane_clearance, overtake_slot, pass_clip, possession_context, run_clips, velocities,
)
from v2_lakehouse.compact import SLOTS


class TestClipKernel(unittest.TestCase):
    def test_direct_speed_rejects_a_jump_even_when_the_ball_returns(self):
        time = np.arange(13) * (1000 / 30)
        source = np.ones(13, dtype="u1")
        ball = np.zeros((13, 3))
        ball[:, 0] = -0.015 * time
        self.assertAlmostEqual(direct_speed(ball, time, source, 0, 12), -15)
        ball[6, 1] = 25
        self.assertIsNone(direct_speed(ball, time, source, 0, 12))
        ball[6, 1] = 0
        source[6] = 2
        self.assertIsNone(direct_speed(ball, time, source, 0, 12))

    def test_velocity_retains_stationary_and_rejects_internal_gap_or_source_switch(self):
        time = np.arange(SLOTS) * (1000 / 30)
        points = np.zeros((SLOTS, 3, 2), dtype="<f4")
        points[:, 0, 0] = time * 0.005
        points[:, 2, 0] = time * 0.005
        source = np.ones((SLOTS, 3), dtype="u1")
        source[55, 0] = 0
        source[55, 2] = 2
        arrays = {"positions": points, "sources": source, "frame_num": np.arange(SLOTS),
                  "period_slots": np.ones(SLOTS, dtype="u1"), "video_ms": time}
        speed = velocities(arrays, 3)
        self.assertAlmostEqual(speed[70, 0, 0], 5.0, places=5)
        self.assertEqual(speed[55, 1, 0], 0.0)
        self.assertTrue(np.isnan(speed[57, 0]).all())
        self.assertTrue(np.isnan(speed[57, 2]).all())
        self.assertTrue(np.isnan(speed[:3]).all())

    def test_pass_crossing_uses_interpolated_height_and_rejects_reversal(self):
        line = np.array([[2, -4], [2, -2], [2, 2], [2, 4], [8, -3], [8, 0], [8, 3]], dtype=float)
        positions = np.tile(line[None], (5, 1, 1))
        roles = np.ones((5, len(line)), dtype="u1")
        ball = np.array([[0, 0, 0], [1, 0, 3], [3, 0, 3], [5, 0, 0], [6, 0, 0]], dtype=float)
        shape = {"lines": [{"members": [4, 5, 6], "role": "back"}, {"members": [0, 1, 2, 3], "role": "front"}]}
        feature = pass_clip(ball, positions, roles, 0, 4, np.arange(len(line)), None, shape)
        self.assertEqual(feature["pass_break_mode"], "Over")
        ball[:, 1] = 22
        self.assertEqual(pass_clip(ball, positions, roles, 0, 4, np.arange(len(line)), None, shape)
                         ["pass_break_mode"], "Around")
        ball[-1, 0] = 2.5
        self.assertEqual(pass_clip(ball, positions, roles, 0, 4, np.arange(len(line)), None, shape), {})

    def test_moving_line_must_stay_bypassed_at_reception(self):
        defenders = np.array([[2, -4], [2, -2], [2, 2], [2, 4], [14, -3], [14, 0], [14, 3]], dtype=float)
        positions = np.tile(defenders[None], (5, 1, 1))
        positions[:, :4, 0] += np.arange(5)[:, None] * 2
        roles = np.ones((5, len(defenders)), dtype="u1")
        ball = np.array([[0, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0], [6, 0, 0]], dtype=float)
        shape = {"lines": [{"members": [4, 5, 6], "role": "back"}, {"members": [0, 1, 2, 3], "role": "front"}]}
        result = pass_clip(ball, positions, roles, 0, 4, np.arange(len(defenders)), None, shape)
        self.assertEqual(result["lines_broken"], 0)
        self.assertIsNone(result["pass_break_mode"])

    def test_overtake_requires_an_actual_teammate_and_correct_flank(self):
        start, finish = np.array([[4, 19], [12, 26]])
        alone = np.zeros((2, 0, 2))
        mate = np.array([[[6, 18]], [[9, 19]]])
        self.assertIsNone(classify_run(start, finish, 30, 32, alone))
        self.assertEqual(classify_run(start, finish, 30, 32, mate), "wide_overlap")
        mate[:, :, 1] *= -1
        self.assertIsNone(classify_run(start, finish, 30, 32, mate))

    def test_behind_uses_current_line_at_end_of_run(self):
        start, finish = np.array([[8, 0], [16, 0]])
        mates = np.zeros((2, 0, 2))
        self.assertEqual(classify_run(start, finish, 10, 14, mates), "run_in_behind")
        self.assertIsNone(classify_run(start, finish, 10, 18, mates))
        self.assertEqual(classify_run(finish, start, 30, 30, mates), "dropping_off")

    def test_parallel_run_uses_carrier_side_not_absolute_outward_motion(self):
        mates = np.array([[[4, 18]], [[8, 18]]], dtype=float)
        self.assertEqual(classify_run(np.array([1, 21]), np.array([13, 21]), None, None, mates), "wide_overlap")
        self.assertEqual(classify_run(np.array([1, 14]), np.array([13, 14]), None, None, mates), "underlap")
        self.assertIsNone(classify_run(np.array([5, 14]), np.array([13, 14]), None, None, mates))
        mates[:, :, 0] -= 15
        self.assertIsNone(classify_run(np.array([-14, 14]), np.array([-2, 14]), None, None, mates))

    def test_overtake_needs_recent_control_and_correct_side_at_crossing(self):
        points = np.tile([[[0.0, 14.0], [4.0, 18.0]]], (32, 1, 1))
        points[:, 0, 0] = np.arange(32) * 0.2
        times = np.arange(32) * (1000 / 30)
        visible = np.ones(points.shape[:2], dtype=bool)
        owner = np.ones(32, dtype=int)

        def when():
            return overtake_slot(points, times, owner, visible, 0, 1, 0, 31, "underlap")

        self.assertEqual(when(), 21)
        owner[5:] = -1
        self.assertIsNone(when())
        owner[:] = 1
        points[21, 0, 1] = 21
        self.assertIsNone(when())

    def test_estimated_winger_cannot_certify_a_flank_crossing(self):
        line = np.array([[2, -4], [2, -2], [2, 2], [2, 4], [8, -3], [8, 0], [8, 3]], dtype=float)
        positions = np.tile(line[None], (5, 1, 1))
        roles = np.ones((5, len(line)), dtype="u1")
        ball = np.array([[x, 7, 0] for x in (0, 1, 3, 5, 6)], dtype=float)
        shape = {"lines": [{"members": [4, 5, 6], "role": "back"}, {"members": [0, 1, 2, 3], "role": "front"}]}
        visible = np.ones_like(roles, dtype=bool)
        result = pass_clip(ball, positions, roles, 0, 4, np.arange(7), None, shape, visible)
        self.assertEqual(result["pass_break_mode"], "Around")
        visible[:, 3] = False
        result = pass_clip(ball, positions, roles, 0, 4, np.arange(7), None, shape, visible)
        self.assertIsNone(result["pass_break_mode"])
        self.assertIsNone(result["lines_broken"])

    def test_estimated_sprint_and_annotated_turnover_cannot_create_a_run(self):
        times = np.arange(32) * (1000 / 30)
        points = np.zeros((len(times), 12, 2))
        points[:, 0, 0] = 33 + times * 0.006
        points[:, 1, 0] = 26
        points[:, 2:, 0] = 45
        ball = np.tile([26.0, 0.0, 0.0], (len(times), 1))
        speeds = np.zeros(points.shape[:2])
        speeds[:, 0] = 6
        visible = np.ones_like(speeds, dtype=bool)
        votes = np.zeros(len(times), dtype=int)

        def runs():
            return run_clips(points, speeds, times, np.ones_like(speeds), np.arange(2), np.arange(2, 12),
                             ball, np.ones(len(times) - 1, dtype=bool), 12, None, np.zeros((8, 12)), True,
                             visible, votes)

        self.assertIn("box_crash", runs())
        visible[:, 0] = False
        self.assertEqual(runs(), "[]")
        visible[:, 0] = True
        votes[12:] = -1
        self.assertEqual(runs(), "[]")

    def test_passing_lane_uses_geometry_and_observation_coverage(self):
        opponents = np.array([[5, 1], [8, -10], [8, 10], [8, -11], [7, 11], [4, -15], [4, 15]], dtype=float)
        ball = np.array([0.0, 0.0])
        self.assertAlmostEqual(lane_clearance(ball, np.array([10.0, 0.0]), opponents), 1.0)
        self.assertGreater(lane_clearance(ball, np.array([8.0, -8.0]), opponents), 2.0)
        self.assertIsNone(lane_clearance(ball, np.array([8.0, -8.0]), opponents[:6]))

    def test_oblique_line_crosses_at_ball_y_even_before_the_line_median(self):
        players = np.array([[5, -8], [6, -4], [10, 8], [12, 12], [14, -8], [14, 0], [14, 8]], dtype=float)
        positions = np.tile(players[None], (4, 1, 1))
        roles = np.ones((4, len(players)), dtype="u1")
        shape = {"lines": [{"role": "back", "members": [4, 5, 6]}, {"role": "front", "members": [0, 1, 2, 3]}]}
        ball = np.array([[0, -6, 0], [3, -6, 0], [6, -6, 0], [7, -6, 0]], dtype=float)
        result = pass_clip(ball, positions, roles, 0, 3, np.arange(len(players)), None, shape)
        self.assertEqual(result["lines_broken"], 1)
        self.assertFalse(result["broke_last_line"])
        self.assertEqual(result["pass_break_mode"], "Through")
        self.assertEqual(result["opponents_bypassed"], 2)
        positions[1, 4] = np.nan
        result = pass_clip(ball, positions, roles, 0, 3, np.arange(len(players)), None, shape)
        self.assertEqual(result["pass_break_mode"], "Through")
        self.assertEqual(result["lines_broken"], 1)
        self.assertIsNone(result["broke_last_line"])

    def test_confirmed_opponent_contact_and_tracking_gap_end_attacking_context(self):
        times = np.arange(14) * (1000 / 30)
        points = np.tile([[[0.0, 0.0], [10.0, 0.0]]], (len(times), 1, 1))
        ball = np.zeros((len(times), 3))
        ball[5:9, 0] = 10.0
        ball[9:, 2] = 3.0
        contiguous = np.ones(len(times) - 1, dtype=bool)
        contiguous[10] = False
        _, owners, support = possession_context(points, ball, times, contiguous, np.array([0]), 0)
        self.assertEqual(list(owners[9:]), [-1] * 5)
        self.assertTrue((support[6:11] == -1).all())
        self.assertEqual(list(support[11:]), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
