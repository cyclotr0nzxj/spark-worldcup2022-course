#!/usr/bin/env python3
"""Unit tests for Pack 0 (L0) Pure ETL Contract — covers all 7 DoD assertions in docs/p0-data-contract.md §6.

Run:
  pytest tests/test_p0_etl.py -v
  (or python3 -m unittest tests/test_p0_etl.py -v)
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0_etl.run_p0_etl import (
    _parse_tar_partition,
    align_team_players,
    deduplicate_clip_frames,
    normalize_team_side,
    parse_ball_coords,
    resolve_attack_directions,
    resolve_canonical_team_ids,
    rotate_180,
)


class TestPack0ETLContract(unittest.TestCase):
    def test_1_missing_nan_inf_ball_vs_true_ground_zero(self):
        # Missing / NaN / Inf ball -> None (never 0.0!)
        for bad in (
            None,
            json.dumps({"x": float("nan"), "y": 1.0, "z": 0.5}),
            json.dumps({"x": float("inf"), "y": 1.0, "z": float("nan")}),
            json.dumps({"x": "NaN", "y": "bad", "z": None}),
        ):
            bx, by, bz, xy_ok, z_ok, _ = parse_ball_coords(bad, None)
            self.assertFalse(xy_ok)
            self.assertIsNone(bx)
            self.assertIsNone(by)

        # True ground ball z=0.0 must preserve 0.0 and ball_z_valid == True
        bx, by, bz, xy_ok, z_ok, err = parse_ball_coords(
            json.dumps({"x": 12.5, "y": -4.2, "z": 0.0}), None
        )
        self.assertIsNone(err)
        self.assertTrue(xy_ok)
        self.assertTrue(z_ok)
        self.assertAlmostEqual(bx, 12.5)
        self.assertAlmostEqual(by, -4.2)
        self.assertEqual(bz, 0.0)

    def test_2_asymmetric_ball_list_vs_dict(self):
        # ballsSmoothed is dict, balls is list[dict]; fallback to raw list when smoothed missing
        raw_list = json.dumps([{"x": -3.5, "y": 2.1, "z": 1.8}])
        bx, by, bz, xy_ok, z_ok, err = parse_ball_coords(None, raw_list)
        self.assertIsNone(err)
        self.assertTrue(xy_ok)
        self.assertTrue(z_ok)
        self.assertAlmostEqual(bx, -3.5)
        self.assertAlmostEqual(bz, 1.8)

        # Multi-candidate ambiguous raw list -> conflict discarded (PR #8 §1.2)
        ambig_list = json.dumps([{"x": 1.0, "y": 2.0, "z": 0.1}, {"x": 3.0, "y": 4.0, "z": 0.2}])
        bx3, by3, bz3, xy_ok3, z_ok3, err3 = parse_ball_coords(None, ambig_list)
        self.assertEqual(err3, "ball_multi_candidate_conflict")
        self.assertFalse(xy_ok3)
        self.assertIsNone(bx3)

    def test_3_event_team_side_strict_null(self):
        self.assertEqual(normalize_team_side("home"), "home")
        self.assertEqual(normalize_team_side(" AWAY "), "away")
        self.assertIsNone(normalize_team_side(None))
        self.assertIsNone(normalize_team_side(""))
        self.assertIsNone(normalize_team_side("unknown"))
        self.assertIsNone(normalize_team_side("referee"))

    def test_4_missing_or_duplicate_jersey_identity_invalid(self):
        sm = json.dumps(
            [
                {"jerseyNum": "7", "x": 1.0, "y": 2.0},
                {"jerseyNum": "7", "x": 3.0, "y": 4.0},
                {"jerseyNum": "", "x": 5.0, "y": 6.0},
                {"jerseyNum": "10", "x": 7.0, "y": 8.0},
            ]
        )
        rows, err = align_team_players(sm, None)
        self.assertIsNone(err)
        self.assertEqual(len(rows), 4)
        by_x = {r["x"]: r for r in rows}
        self.assertFalse(by_x[1.0]["identity_valid"])
        self.assertFalse(by_x[3.0]["identity_valid"])
        self.assertFalse(by_x[5.0]["identity_valid"])
        self.assertIsNone(by_x[5.0]["jersey_num"])
        self.assertTrue(by_x[7.0]["identity_valid"])

    def test_5_role_alignment_raw_to_smoothed_and_fallback(self):
        raw = json.dumps(
            [
                {"jerseyNum": "1", "x": -48.0, "y": 0.0, "position": "GK", "positionGroup": "GK", "visibility": "VISIBLE"},
                {"jerseyNum": "9", "x": 10.0, "y": 5.0, "position": "CF", "positionGroup": "FWD", "visibility": "ESTIMATED"},
            ]
        )
        sm = json.dumps(
            [
                {"jerseyNum": "1", "x": -47.5, "y": 0.2},  # smoothed present, no role -> align from raw
                # jersey 9 missing from smoothed -> fallback to raw with coord_source='raw'
            ]
        )
        rows, err = align_team_players(sm, raw)
        self.assertIsNone(err)
        by_j = {r["jersey_num"]: r for r in rows}
        self.assertEqual(by_j["1"]["coord_source"], "smoothed")
        self.assertAlmostEqual(by_j["1"]["x"], -47.5)
        self.assertEqual(by_j["1"]["position_group"], "GK")
        self.assertTrue(by_j["1"]["is_gk"])
        self.assertEqual(by_j["9"]["coord_source"], "raw")
        self.assertEqual(by_j["9"]["position_group"], "FWD")
        self.assertFalse(by_j["9"]["is_gk"])

    def test_6_three_level_attack_direction_validation(self):
        # Case A: Normal verified game (p1 home left -> +1, p2 home right -> -1, shots confirm)
        gk_ok = {("g1", 1): (-45.0, 46.0), ("g1", 2): (45.0, -44.0)}
        shots_ok = {("g1", 1, "home"): [38.0, 42.0], ("g1", 2, "home"): [-40.0]}
        res_ok = resolve_attack_directions(gk_ok, shots_ok)
        self.assertEqual(res_ok[("g1", 1)], (1, "verified"))
        self.assertEqual(res_ok[("g1", 2)], (-1, "verified"))

        # Case B: GK not separated -> failed_gk
        gk_fail = {("g2", 1): (-10.0, 15.0)}
        res_gk = resolve_attack_directions(gk_fail, {})
        self.assertEqual(res_gk[("g2", 1)], (None, "failed_gk"))

        # Case C: Half-time flip conflict (same side both halves) -> failed_half_flip
        gk_flip = {("g3", 1): (-45.0, 45.0), ("g3", 2): (-42.0, 44.0)}
        res_flip = resolve_attack_directions(gk_flip, {})
        self.assertEqual(res_flip[("g3", 1)], (None, "failed_half_flip"))
        self.assertEqual(res_flip[("g3", 2)], (None, "failed_half_flip"))

        # Case D: Shot direction contradicts GK -> failed_shot_check
        gk_shot = {("g4", 1): (-45.0, 45.0)}
        shots_bad = {("g4", 1, "home"): [-40.0, -35.0]}
        res_shot = resolve_attack_directions(gk_shot, shots_bad)
        self.assertEqual(res_shot[("g4", 1)], (None, "failed_shot_check"))

        # Case E: GK passes, half_flip passes, but 0 shots -> provisional (dir=None per PR #8 §4)
        gk_prov = {("g5", 1): (-45.0, 45.0), ("g5", 2): (44.0, -45.0)}
        res_prov = resolve_attack_directions(gk_prov, {})
        self.assertEqual(res_prov[("g5", 1)], (None, "provisional"))
        self.assertEqual(res_prov[("g5", 2)], (None, "provisional"))

        # 180-degree coordinate rotation preserving handedness (and NULL when dir is None)
        self.assertEqual(rotate_180(12.5, -8.0, 1), (12.5, -8.0))
        self.assertEqual(rotate_180(12.5, -8.0, -1), (-12.5, 8.0))
        self.assertEqual(rotate_180(12.5, -8.0, None), (None, None))

    def test_8_canonical_team_id_resolution(self):
        obs = [
            ("10502", "home", "366"),
            ("10502", "home", "366"),
            ("10502", "home", "51"),  # noisy opponent frame
            ("10502", "home", None),
            ("10502", "away", "51"),
            ("10502", "away", "51"),
            ("10502", "away", "-1"),
        ]
        cmap = resolve_canonical_team_ids(obs)
        self.assertEqual(cmap[("10502", "home")], "366")
        self.assertEqual(cmap[("10502", "away")], "51")

    def test_7_corrupted_parquet_and_bad_json_counted_not_silent(self):
        with tempfile.TemporaryDirectory() as td:
            tar_p = Path(td) / "corrupt.tar"
            with tarfile.open(tar_p, "w") as tf:
                # Bad JSON
                b1 = b"{broken-json"
                ti1 = tarfile.TarInfo("000001.json")
                ti1.size = len(b1)
                tf.addfile(ti1, io.BytesIO(b1))
                # Corrupted parquet bytes
                b2 = b"NOT_A_PARQUET_FILE"
                ti2 = tarfile.TarInfo("000001.0.parquet")
                ti2.size = len(b2)
                tf.addfile(ti2, io.BytesIO(b2))

            emitted = list(_parse_tar_partition([("test", str(tar_p))]))
            q_items = [v for tag, v in emitted if tag == "Q"]
            self.assertEqual(len(q_items), 1)
            q = q_items[0]
            self.assertEqual(q["clips_json_err"], 1)
            self.assertEqual(q["clips_parquet_err"], 1)
            self.assertEqual(q["clips_missing_meta"], 1)
            self.assertGreaterEqual(len(q["error_samples"]), 2)

    def test_9_duplicate_identical_collapse_vs_conflict_quarantine(self):
        # docs/p0-data-contract.md §4.1:
        # - frame 100: unique -> retained
        # - frame 101: identical duplicate (different JSON key order/spacing) -> collapse to 1, dup_dropped=1
        # - frame 102: conflicting coordinates for same frame_num -> quarantine ALL rows of 102
        # - frame 103: unique -> retained in order
        data = {
            "frameNum": [103, 101, 101, 102, 102, 100],
            "videoTimeMs": [1300.0, 1100.0, 1100.0, 1200.0, 1200.0, 1000.0],
            "period": [1, 1, 1, 1, 1, 1],
            "player_name": ["A", "B", "B", "C", "C", "D"],
            "team_id": ["10", "10", "10", "10", "10", "10"],
            "balls": [
                '[{"x": 3.0, "y": 4.0, "z": 0.0}]',
                '[{"x": 1.0, "y": 2.0, "z": 0.0}]',
                '[{"z": 0.0, "y": 2.0, "x": 1.0}]',  # same JSON content, different key order
                '[{"x": 2.0, "y": 2.0, "z": 0.0}]',
                '[{"x": 9.5, "y": 2.0, "z": 0.0}]',  # conflicting ball coordinate
                '[{"x": 0.0, "y": 0.0, "z": 0.0}]',
            ],
            "ballsSmoothed": [None, None, None, None, None, None],
            "homePlayers": ["[]", '[{"jerseyNum": "10", "x": 1.0, "y": 2.0}]', '[{"y": 2.0, "x": 1.0, "jerseyNum": "10"}]', "[]", "[]", "[]"],
            "homePlayersSmoothed": [None, None, None, None, None, None],
            "awayPlayers": ["[]", "[]", "[]", "[]", "[]", "[]"],
            "awayPlayersSmoothed": [None, None, None, None, None, None],
        }
        dedup_rows, dup_dropped, conflict_fnums, conflict_rows, conflict_list = deduplicate_clip_frames(data, 6)
        self.assertEqual([r[0] for r in dedup_rows], [100, 101, 103])
        self.assertEqual(dup_dropped, 1)
        self.assertEqual(conflict_fnums, 1)
        self.assertEqual(conflict_rows, 2)
        self.assertEqual(conflict_list, [102])


if __name__ == "__main__":
    unittest.main(verbosity=2)
