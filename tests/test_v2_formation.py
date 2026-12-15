"""The two observed team shapes and line geometry under controlled counterexamples."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from v2_engine.formation import block_relation, pre_action_slots, team_shape, line_x_at_y


class TestObservedFormation(unittest.TestCase):
    @staticmethod
    def tilted_shape():
        back = np.array([[-25, -25], [-25, -8], [-25, 8], [-25, 25]], dtype=float)
        midfield = np.array([[-12, -24], [-12, -7], [-12, 7], [-12, 24]], dtype=float)
        front = np.array([[1, -8], [1, 8]], dtype=float)
        players = np.concatenate([back, midfield, front])
        players[:, 0] += players[:, 1] * 0.30
        return players

    def test_stable_tilted_shape_and_orientation(self):
        start = self.tilted_shape()
        points = np.tile(start, (18, 1, 1))
        points[:, :, 0] += np.linspace(0, 1.5, len(points))[:, None]
        roles = np.ones(points.shape[:2], dtype="u1")
        players = np.arange(len(start))
        attacking = team_shape(points, roles, players, np.arange(len(points)), 1)
        defending = team_shape(points, roles, players, np.arange(len(points)), -1)
        self.assertEqual(attacking["status"], "observed")
        self.assertEqual([len(x["members"]) for x in attacking["lines"]], [4, 4, 2])
        self.assertEqual(attacking["lines"][0]["members"], [0, 1, 2, 3])
        self.assertEqual(defending["lines"][0]["members"], [8, 9])

    def test_missing_tracking_and_shape_change_are_not_certified(self):
        start = self.tilted_shape()
        points = np.tile(start, (18, 1, 1))
        roles = np.ones(points.shape[:2], dtype="u1")
        roles[:, 6:] = 0
        self.assertEqual(team_shape(points, roles, np.arange(10), np.arange(18), 1)["status"], "insufficient_outfield")
        roles[:] = 1
        points[9:, [0, 8]] = points[9:, [8, 0]]
        self.assertEqual(team_shape(points, roles, np.arange(10), np.arange(18), 1)["lines"], [])
        contiguous = np.ones(17, dtype=bool)
        contiguous[13] = False
        slots = pre_action_slots(np.arange(18) * (1000 / 30), contiguous, 17)
        self.assertEqual(team_shape(points, roles, np.arange(10), slots, 1)["status"], "insufficient_history")

    def test_compact_mass_is_not_automatically_named_a_back_line(self):
        points = np.array([[-25, y] for y in range(-21, 22, 6)] + [[-8, -4], [-8, 4]], dtype=float)
        trajectory = np.tile(points, (18, 1, 1))
        roles = np.ones(trajectory.shape[:2], dtype="u1")
        result = team_shape(trajectory, roles, np.arange(10), np.arange(18), 1)
        self.assertEqual(result["status"], "compressed")
        self.assertEqual(result["lines"], [])

    def test_estimates_alone_do_not_validate_a_shape_or_block_boundary(self):
        points = np.tile(self.tilted_shape(), (18, 1, 1))
        roles = np.ones(points.shape[:2], dtype="u1")
        visible = np.zeros_like(roles, dtype=bool)
        players = np.arange(10)
        visible[:, :4] = True
        shape = team_shape(points, roles, players, np.arange(18), 1, visible)
        self.assertEqual(shape["status"], "insufficient_visibility")
        visible[:, :8] = True
        shape = team_shape(points, roles, players, np.arange(18), 1, visible)
        self.assertEqual(shape["status"], "partial")
        self.assertEqual(shape["lines"][-1]["supported"], [])
        self.assertEqual(block_relation(points[0], roles[0], players, [-4, 0]), "inside")
        self.assertEqual(block_relation(points[0], roles[0], players, [-4, 0], visible[0]), "unknown")

    def test_inside_outside_and_tilted_intersection(self):
        points = np.array([[0, 0], [0, 8], [0, 16], [8, 0], [16, 0], [8, 8], [4, 4]], dtype=float)
        roles, players = np.ones(7, dtype="u1"), np.arange(7)
        self.assertEqual(block_relation(points, roles, players, [4, 4]), "inside")
        self.assertEqual(block_relation(points, roles, players, [14, 14]), "outside")
        self.assertEqual(block_relation(points, roles, players, [8, 8]), "edge")
        self.assertAlmostEqual(line_x_at_y(np.array([[4, -8], [12, 8]]), -4), 6)
        self.assertAlmostEqual(line_x_at_y(np.array([[4, -8], [12, 8]]), 12), 12)
