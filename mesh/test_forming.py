"""Check the optional blocking solver independently of WebGL."""

import unittest

import numpy as np

from .forming import form


class FormTests(unittest.TestCase):
    def test_target_and_join(self):
        points = np.array([[1.0, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]])
        cap = points + np.array([0, 1, 0])
        plan = {
            "gauge": [0.5, 0.445],
            "pieces": [
                {
                    "name": "Body",
                    "kind": "closed",
                    "surface_cm": [(points + [0, 2, 0]).tolist()],
                },
                {"name": "Ear", "kind": "open"},
            ],
            "joins": [
                {
                    "preview": False,
                    "pairs": [[["Ear", 1, i], ["Body", 1, i]] for i in range(1, 5)],
                }
            ],
        }
        rows = {"Body": [points.copy()], "Ear": [cap.copy()]}
        moved, report = form(plan, rows, 1)
        self.assertLess(report["core_error_after_mm"], report["core_error_before_mm"])
        self.assertEqual(report["pinned_stitches"], 4)
        self.assertTrue(np.isfinite(moved["Ear"][0]).all())
        np.testing.assert_allclose(moved["Ear"][0][:, 1], 3, atol=1e-4)
        np.testing.assert_array_equal(rows["Body"][0], points)
        self.assertEqual(moved["Body"][0].shape, (4, 3))
        plan["bounds_cm"] = [[-2, 0, -2], [2, 2.75, 2]]
        bounded, _ = form(plan, rows, 1)
        self.assertLess(bounded["Ear"][0][:, 1].max(), 2.75)
