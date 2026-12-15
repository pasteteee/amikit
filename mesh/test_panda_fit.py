"""Regression checks for fitting the seated red panda."""

import unittest

import numpy as np

from .panda_fit import _paw, fit, measure


class PandaFitTests(unittest.TestCase):
    def test_unknown_layout_has_no_effect(self):
        rows = {"Body": [np.zeros((4, 3))]}
        fit({}, rows, 1)
        np.testing.assert_array_equal(rows["Body"][0], 0)

    def test_wrist_and_shoulder(self):
        rings = [np.zeros((n, 3)) for n in [6, 12, 14, 14, 14, 14, 14, 10]]
        rings[-1][:] = [2.94, 3.54, 0.86]
        shoulder = rings[-1].copy()
        wrist = np.array([[0.95, 1.03, 1.4], [0.45, 1.04, 1.6]])
        _paw(rings, [1.63, 0.87, 4.25], 0.5, True, wrist)
        np.testing.assert_array_equal(shoulder, rings[-1])
        self.assertLess(np.max(np.linalg.norm(rings[2][:2] - wrist, axis=1)), 1.0)
        self.assertGreater(np.mean(rings[0][:, 2]), 3.75)
        self.assertTrue(np.isfinite(np.vstack(rings)).all())

    def test_measured_cap_tilt(self):
        x, z = np.meshgrid(np.linspace(-3, 3, 64), np.linspace(-3, 3, 64))
        points = np.c_[x.ravel(), 12 - 0.3 * x.ravel(), z.ravel()]
        plan = {
            "gauge": [0.5, 0.445],
            "panda_measurements": measure(points, np.full(len(points), 200), 14),
            "joins": [],
        }
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rows = {
            "Beret": [
                np.c_[np.cos(a) * 1.8, np.full_like(a, 12.0), np.sin(a) * 1.8]
                for _ in range(5)
            ],
            "Head": [],
        }
        fit(plan, rows, 1.0)
        self.assertGreater(rows["Beret"][0][12, 1] - rows["Beret"][0][0, 1], 0.6)
