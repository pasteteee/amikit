"""Colour placement tests independent of silhouette accuracy."""

import json
import unittest

import numpy as np

from .scan_colour_audit import measure_colours


def _plan(*pairs):
    return {
        "palette": {"a": "#FFCC88", "b": "#123456", "c": "#ffcc88"},
        "pieces": [
            {"name": k, "rows": [{"colors": list(shades)}]} for k, shades in pairs
        ],
    }


class ColourAuditTests(unittest.TestCase):
    def test_exact_match_and_dye_aliases(self):
        plan = _plan(("Body", "acb"))
        model = {
            "Body": [np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0]])]
        }
        report = measure_colours(plan, model, model, 0.4)
        self.assertEqual(report["front_iou"], 1.0)
        self.assertEqual(len(report["view_iou"]), 10)
        self.assertEqual(min(report["view_iou"].values()), 1.0)
        self.assertEqual(report["front_by_colour"], {"#ffcc88": 1.0, "#123456": 1.0})
        json.dumps(report, allow_nan=False)

    def test_same_silhouette_different_colours(self):
        plan = _plan(("Body", "ab"))
        pts = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        report = measure_colours(plan, {"Body": [pts]}, {"Body": [pts[::-1]]}, 0.4)
        self.assertEqual(report["front_iou"], 0.0)
        self.assertEqual(report["view_iou"]["180"], 0.0)

    def test_frontmost_of_different_pieces_wins(self):
        plan = _plan(("Nose", "b"), ("Head", "a"))
        goal = {
            "Head": [np.array([[0.0, 0.0, 0.0]])],
            "Nose": [np.array([[0.0, 0.0, 1.0]])],
        }
        site = {"Nose": [np.array([[0.0, 0.0, -1.0]])], "Head": goal["Head"]}
        report = measure_colours(plan, goal, site, 0.4)
        self.assertEqual(report["front_by_colour"], {"#ffcc88": 0.0, "#123456": 0.0})
        self.assertEqual(report["front_iou"], 0.0)
        self.assertEqual(
            measure_colours(plan, goal, goal, 0.4)["front_by_colour"], {"#123456": 1.0}
        )

    def test_tiny_unrelated_dot_does_not_dominate_large_regions(self):
        plan = _plan(("Body", "a" * 120 + "b"))
        pts = np.column_stack([np.arange(121), np.zeros((121, 2))])
        other = pts.copy()
        other[-1, 1] += 1
        report = measure_colours(plan, {"Body": [pts]}, {"Body": [other]}, 0.4)
        self.assertEqual(report["front_by_colour"], {"#ffcc88": 1.0})

    def test_bad_inputs_are_not_silently_shifted(self):
        self.assertEqual(
            measure_colours({"pieces": [{"name": "Body"}]}, {}, {}, 0.4), {}
        )
        plan = _plan(("Body", "aa"))
        x = {"Body": [np.zeros((2, 3))]}
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            measure_colours(plan, x, {"Body": [np.zeros((1, 3))]}, 0.4)
        with self.assertRaisesRegex(ValueError, "Out-of-range"):
            measure_colours(plan, x, {"Body": [np.full((2, 3), 1e5)]}, 0.4)
