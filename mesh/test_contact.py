"""Regression checks for shoulder construction and registration."""

import unittest

import numpy as np

from .contact import _neck_fold
from .ears import winding
from .relief import _panda_eyes


class ShoulderTests(unittest.TestCase):
    def test_two_layers_on_both_sides(self):
        def ring(n, r, y, centre=0):
            a = 2 * np.pi * np.arange(n) / n
            return np.column_stack(
                [centre + r * np.sin(a), np.full(n, y), -r * np.cos(a)]
            )

        collar = ring(36, 2.2, 5)
        body = [ring(36, 3, 1), collar]
        for side in (-1, 1):
            arm = [
                ring(n, 0.8, i * 0.34, 2 * side)
                for i, n in enumerate([18] * 13 + [16, 14, 12, 10])
            ]
            target = np.arange(7, 12) if side == 1 else np.arange(25, 30)
            columns = np.r_[target, target[::-1]]
            pairs = [
                [["Arm", 17, i + 1], ["Body", 2, j + 1]] for i, j in enumerate(columns)
            ]
            rows = {"Body": body, "Arm": arm}
            original = arm[1].copy()
            separation = _neck_fold(rows, {"pairs": pairs}, 0.38, 0.34)
            self.assertLess(separation, 0.38)
            self.assertLess(np.max(np.abs(arm[-1][:, 1] - 5)), 0.34)
            self.assertGreater(arm[-1][:, 1].min(), arm[-2][:, 1].max())
            np.testing.assert_equal(arm[1], original)
            report = winding(rows, {"pieces": [{"kind": "open", "name": "Arm"}]})
            self.assertEqual(report["Arm"]["possible_reversals"], [])
            self.assertEqual(report["Arm"]["degenerate_rounds"], [])

    def test_two_peaks_below_dark_paint(self):
        x, y = np.meshgrid(np.linspace(-0.25, 0.25, 101), np.linspace(0.5, 0.75, 51))
        relief = 0.005 * np.exp(-((abs(x) - 0.13) ** 2 + (y - 0.605) ** 2) / 0.00013)
        marks = {"eye_x": 2.04, "eye_y": 9.2, "nose_y": 7.8}

        def register(field):
            _panda_eyes(marks, x, y, x * 0 + 0.21, x * 0, field, 14.0)

        register(relief * (x > 0))
        self.assertEqual(marks["eye_y"], 9.2)
        register(relief)
        self.assertAlmostEqual(marks["eye_y"], 8.47, places=2)
        self.assertAlmostEqual(marks["eye_x"], 1.82, places=2)
