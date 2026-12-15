"""Regression checks for sampling paint and placing facial features."""

import unittest

import numpy as np
from scipy.spatial import cKDTree

from .colorfield import _course, _vote, apply, register_face


class TestPaint(unittest.TestCase):
    def test_both_daughters_get_one_colour(self):
        self.assertEqual(
            _course({"ops": ["sc", "inc", "dec"]}, np.array([0.0, 0.3, 1.0, 0.0])),
            ["fur", "cream", "cream", "fur"],
        )

    def test_opposite_walls_are_distinct(self):
        points = np.array(
            [
                [x, y, z]
                for z in (-1, 1)
                for x in np.linspace(-1, 1, 8)
                for y in np.linspace(-1, 1, 8)
            ]
        )
        ring = np.array([[-1.0, 0, -1], [-1, 0, 1], [1, 0, 1], [1, 0, -1]])
        votes = _vote(cKDTree(points), points[:, 2] > 0, ring, 0.5)
        np.testing.assert_equal(votes, [0, 1, 1, 0])

    def test_absent_paint_preserves_existing_design(self):
        plan = {"size": 14, "palette": {"cream": "#aaaaaa"}}
        apply(plan, np.zeros((50, 3)), np.full((50, 3), 170), np.ones(50), False)
        self.assertEqual(plan, {"size": 14, "palette": {"cream": "#aaaaaa"}})

    def test_dark_pairs_and_apex(self):
        m = {"height": 14, "eye_y": 7, "eye_x": 1}
        points = np.asarray(
            [
                [s * (2 + i * 0.1), y + j * 0.1, 3]
                for s in (-1, 1)
                for y in (9, 10)
                for i in range(-2, 3)
                for j in range(-2, 3)
            ]
            + [[0, 7.6, 4]]
        )
        rgb = np.full(points.shape, 60)
        rgb[-1] = 200
        labels = np.ones(len(points))
        left = points[:, 0] <= 0
        register_face(m, points[left], rgb[left], labels[left], True)
        self.assertEqual(m["eye_y"], 7)
        register_face(m, points, rgb, labels, True)
        self.assertEqual((m["eye_x"], m["eye_y"], m["brow_y"]), (2.0, 9.0, 10.0))
        self.assertLess(m["smile_y"], 7.6)
        self.assertGreater(m["nose_y"], 7.6)

    def test_unpainted_features_follow_depth(self):
        from .relief import register

        x, y = np.meshgrid(np.linspace(-0.29, 0.29, 155), np.linspace(0.42, 0.87, 129))
        z = 0.24 - 0.6 * x**2 - 0.25 * (y - 0.65) ** 2

        def cloud():
            return np.column_stack((x.ravel(), y.ravel(), z.ravel())) * 14

        lab = np.ones(x.size)
        m = {"height": 14}
        register(m, cloud(), lab, False)
        self.assertNotIn("eye_peaks_cm", m)
        for a, b in ((-0.15, 0.725), (0.15, 0.725), (0, 0.65)):
            z += 0.03 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 0.00055)
        register(m, cloud(), lab, False)
        self.assertAlmostEqual(m["eye_x"], 2.1, delta=0.06)
        self.assertAlmostEqual(m["eye_y"], 10.15, delta=0.06)
        self.assertAlmostEqual(m["nose_y"], 9.1, delta=0.06)
