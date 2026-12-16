import json
import unittest

import numpy as np

from .surface_audit import audit_surface


def _grid(n, origin=(0, 0, 0), length=2):
    x, y = np.meshgrid(np.linspace(0, length, n), np.linspace(0, length, n))
    v = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)] + origin
    corners = np.arange(n * n).reshape(n, n)[:-1, :-1].flatten()
    triangles = np.concatenate(
        [corners[:, None] + [0, 1, n], corners[:, None] + [1, n + 1, n]]
    )
    return v, triangles


class SurfaceTests(unittest.TestCase):
    def test_area_sampling_and_thickness(self):
        a, f = _grid(2)
        b, g = _grid(24, [4, 0, 0], 1)
        yarn, _ = _grid(31)
        v, t = np.vstack([a, b]), np.vstack([f, g + len(a)])
        report = audit_surface(v, t, yarn, 0.05)
        self.assertAlmostEqual(report["surface_area_cm2"], 5)
        self.assertAlmostEqual(report["coverage"], 0.8, places=4)
        self.assertGreater(report["surface_gap_mm"]["p95"], 20)
        self.assertEqual(len(report["silhouette_iou"]), 10)
        self.assertEqual(report, audit_surface(v, t, yarn, 0.05))
        json.dumps(report, allow_nan=False)

    def test_occluded_layer_lowers_coverage_but_not_front_iou(self):
        v, f = _grid(2)
        yarn, _ = _grid(41)
        report = audit_surface(
            np.vstack([v, v - [0, 0, 1]]), np.vstack([f, f + 4]), yarn, 0.04
        )
        self.assertAlmostEqual(report["coverage"], 0.5, places=4)
        self.assertAlmostEqual(report["surface_gap_mm"]["p95"], 9.6, delta=0.02)
        self.assertGreater(report["silhouette_iou"]["0"], 0.88)
        self.assertEqual(report["silhouette_iou"]["0"], report["silhouette_iou"]["180"])
        self.assertLess(report["silhouette_iou"]["90"], 0.1)

    def test_no_translation_or_scale_fitting(self):
        v, f = _grid(2)
        yarn, _ = _grid(31, [0.2, 0.4, 0.6])
        report = audit_surface(v, f, yarn, 0.1)
        self.assertEqual(report["coverage"], 0)
        self.assertEqual(report["bounds_mm"]["mesh"], [20, 20, 0])
        self.assertEqual(report["bounds_mm"]["yarn"], [22, 22, 2])
        self.assertEqual(report["bounds_mm"]["delta"], [2, 2, 2])
        self.assertEqual(report["bounds_mm"]["min_delta"], [1, 3, 5])
        self.assertEqual(report["bounds_mm"]["max_delta"], [3, 5, 7])

    def test_mask_does_not_bridge_unconnected_yarn_samples(self):
        v, f = _grid(2)
        thin = audit_surface(v, f, v, 0.08)
        thick = audit_surface(v, f, v, 0.24)
        self.assertLess(thin["silhouette_iou"]["0"], 0.01)
        self.assertGreater(thick["coverage"], thin["coverage"])
        self.assertGreater(thick["silhouette_iou"]["0"], thin["silhouette_iou"]["0"])

    def test_invalid_or_unused_geometry(self):
        v, f = _grid(2)
        unused = np.vstack([v, [99.0, 99.0, 99.0]])
        self.assertEqual(
            audit_surface(v, f, v, 0.1),
            audit_surface(unused, np.vstack([f, [4, 4, 4]]), v, 0.1),
        )
        for face, yarn, radius in (
            ([[-1, 0, 1]], v, 0.1),
            ([[0, 1, 1]], v, 0.1),
            (f, [], 0.1),
            (f, v, 0),
            (f, [[0, 1, np.inf]], 0.2),
        ):
            with self.assertRaises(ValueError):
                audit_surface(v, face, yarn, radius)
