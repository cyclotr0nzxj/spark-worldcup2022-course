#!/usr/bin/env python3
"""Unit tests for Pack 1 shared physics core (PR #8 hand-calculated synthetic assertions).

Run:
  python3 -m unittest tests/test_p1_physics.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p1_physics.core import DEFAULT_PARAMS, evaluate_frame, evaluate_frame_static, make_grid


class TestPack1PhysicsCore(unittest.TestCase):
    def test_1_hand_calculated_mat_stationary_and_moving(self):
        # PR #8 §2.2: reaction_s=0.7, vmax_mps=5.0:
        #   - stationary player 5 m from ball -> MAT = 0.7 + 5.0/5.0 = 1.7 s
        #   - moving toward ball at 1 m/s -> MAT = 0.7 + (5.0 - 0.7*1.0)/5.0 = 1.56 s
        grid = make_grid(21, 14)
        params = dict(DEFAULT_PARAMS, min_team_players=1)

        f_stat = {
            "event_team_side": "home",
            "event_attack_dir": 1,
            "attack_dir_status": "verified",
            "ball_x": 0.0,
            "ball_y": 0.0,
            "home_players": [{"jersey_num": "10", "x": -1.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False}],
            "away_players": [{"jersey_num": "5", "x": 5.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False}],
        }
        r_stat = evaluate_frame(f_stat, grid, params)
        self.assertAlmostEqual(r_stat["mat_other_s"], 1.7, places=9)
        self.assertEqual(r_stat["mat_other_jersey"], "5")

        f_mov = dict(f_stat)
        f_mov["away_players"] = [{"jersey_num": "5", "x": 5.0, "y": 0.0, "vx": -1.0, "vy": 0.0, "identity_valid": True, "is_gk": False}]
        r_mov = evaluate_frame(f_mov, grid, params)
        self.assertAlmostEqual(r_mov["mat_other_s"], 1.56, places=9)

    def test_2_symmetric_field_and_team_swap_complementarity(self):
        grid = make_grid(21, 14)
        params = dict(DEFAULT_PARAMS, min_team_players=1)
        f_home = {
            "event_team_side": "home",
            "event_attack_dir": 1,
            "attack_dir_status": "verified",
            "ball_x": 0.0,
            "ball_y": 0.0,
            "home_players": [{"jersey_num": "9", "x": -10.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False}],
            "away_players": [{"jersey_num": "4", "x": 10.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False}],
        }
        r_home = evaluate_frame(f_home, grid, params)
        self.assertAlmostEqual(r_home["pc_full"], 0.5, places=9)

        # Asymmetric swap -> exact complementarity C_home + C_away == 1.0
        f_asym_h = dict(f_home)
        f_asym_h["home_players"] = [{"jersey_num": "9", "x": -5.0, "y": 3.0, "vx": 2.0, "vy": -1.0, "identity_valid": True, "is_gk": False}]
        f_asym_a = dict(f_asym_h, event_team_side="away")
        rh = evaluate_frame(f_asym_h, grid, params)
        ra = evaluate_frame(f_asym_a, grid, params)
        self.assertAlmostEqual(rh["pc_full"] + ra["pc_full"], 1.0, places=9)
        self.assertTrue(np.allclose(rh["pc_grid"] + ra["pc_grid"], 1.0, atol=1e-12))

    def test_3_mat_tie_break_and_unverified_final_third_null(self):
        grid = make_grid(21, 14)
        params = dict(DEFAULT_PARAMS, min_team_players=1)
        frame = {
            "event_team_side": "home",
            "event_attack_dir": None,
            "attack_dir_status": "provisional",
            "ball_x": 0.0,
            "ball_y": 0.0,
            "home_players": [{"jersey_num": "10", "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False}],
            "away_players": [
                {"jersey_num": "8", "x": 5.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False},
                {"jersey_num": "12", "x": -5.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "identity_valid": True, "is_gk": False},
            ],
        }
        r = evaluate_frame(frame, grid, params)
        self.assertEqual(r["mat_other_jersey"], "12")  # lexicographic "12" < "8"
        self.assertIsNone(r["pc_final_third"])
        self.assertIsNotNone(evaluate_frame_static(frame, grid, params))


if __name__ == "__main__":
    unittest.main(verbosity=2)
