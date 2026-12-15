"""Checks for the loose prop and both grip points after blocking."""

import unittest

import numpy as np

from .held import measure, seat


class SeatTests(unittest.TestCase):
    def test_measured_axis_scarf_and_grip(self):
        y = np.linspace(2.4, 7.4, 1800)
        x = (y - 4.9) / 5 + np.sin(y * 76)
        cloud = np.column_stack((x, y, np.full_like(y, 4.3)))
        bands = measure(cloud, np.full_like(y, 201), 14)
        plan = {"held_cm": bands, "landmarks": {"smile_y": 8}}
        body = [np.array([[0.0, h, 3.55]]) for h in range(2, 9)]
        rows = {
            "Body": body,
            "Seed": [
                np.zeros((n, 3)) for n in (4, 8, 10, 12, 12, 12, 12, 12, 10, 8, 6)
            ],
            "Scarf": [np.ones((3, 3))],
            "Arm L": [np.zeros((6, 3)) for _ in range(7)],
            "Arm R": [np.zeros((6, 3)) for _ in range(7)],
        }
        seat(plan, rows, 0.5, 0.445, 1)
        seed = rows["Seed"]
        self.assertGreater(seed[0][:, 0].mean(), seed[-1][:, 0].mean())
        self.assertGreater(seed[0][0, 1], 7)
        self.assertLess(seed[-1][0, 1], 3)
        self.assertGreater(seed[0][:, 2].min(), 3.55 + 1.6 * 0.5)
        grip = seed[len(seed) // 2]
        for name, side in (("Arm L", -1), ("Arm R", 1)):
            delta = rows[name][0].mean(axis=0) - grip[np.argmax(side * grip[:, 0])]
            np.testing.assert_allclose(delta, [side * 0.37, 0, 0])
            np.testing.assert_array_equal(rows[name][-1], 0)
        np.testing.assert_array_equal(rows["Scarf"][0], 1)
        np.testing.assert_array_equal(rows["Body"][0], [[0.0, 2.0, 3.55]])

    def test_seed_can_be_flattened_against_band(self):
        bands = [
            [2.5, -1.2, 0.6, 4.25],
            [4, -1, 1.3, 4.5],
            [6, -1, 1.5, 4.3],
            [7.4, -0.3, 1.2, 4.25],
        ]
        plan = {"held_cm": bands, "landmarks": {"smile_y": 8.1}}

        def fit():
            rows = {
                "Body": [np.array([[0.0, h, 3.45]]) for h in (3, 6, 8)],
                "Seed": [np.zeros((10, 3)) for _ in range(9)],
                "Scarf": [],
            }
            seat(plan, rows, 0.5, 0.445, 1)
            return np.vstack(rows["Seed"])

        a = fit()
        plan["collar"] = {"side": 1}
        b = fit()
        self.assertLess(b[:, 2].max(), a[:, 2].max())
        np.testing.assert_allclose(a[:, :2], b[:, :2])
        self.assertGreater(b[:, 2].min(), 3.45)

    def test_panda_unchanged(self):
        rows = {"Body": [np.zeros((3, 3))]}
        seat({}, rows, 0.5, 0.445, 1)
        np.testing.assert_array_equal(rows["Body"][0], 0)
