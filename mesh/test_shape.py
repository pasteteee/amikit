"""Small analytic sections for exercising the stitch fitter without GLBs."""

import unittest

import numpy as np

from .core import round_ops
from .forming import form
from .sculpt import allowance, cheek_ops, tension
from .shape import fit, shape_ops


def ellipse(n, rx, rz, y=0):
    theta = ((np.arange(n) + 0.5) / n - 0.5) * (2 * np.pi)
    return np.column_stack(
        (0.8 + rx * np.sin(theta), np.full(n, y), -0.35 + rz * np.cos(theta))
    )


class ShapeTests(unittest.TestCase):
    def test_cheeks_use_paired_front_changes_only(self):
        m = {
            "height": 14,
            "cheek_y": 8.5,
            "eye_y": 9.7,
            "cheek_width": 1.0,
            "cheek_x": 2.9,
        }
        peak = ellipse(52, 4.4, 4.1, 8.5)
        lower = ellipse(48, 4, 4, 7.9)
        upper = ellipse(48, 4, 4, 9.1)
        for r0, r1, op in [(lower, peak, "inc"), (peak, upper, "dec")]:
            ops = round_ops(len(r0), len(r1), 0)
            shaped = cheek_ops(r0, r1, ops, m, 1)
            self.assertEqual(shaped, shaped[::-1])
            self.assertEqual(shaped.count(op), 4)
            self.assertTrue(np.all(lower[np.array(shaped) == op, 2] > 0))
        plain = np.array([48.0, 48.0, 48.0])
        np.testing.assert_allclose(
            allowance([lower, peak, upper], m, plain, plain + 3), [48, 51, 48]
        )
        np.testing.assert_allclose(
            allowance([lower, ellipse(48, 4, 4, 8.5), upper], m, plain, plain + 3),
            plain,
        )

    def test_internal_thread_tension_reduces_eye_to_nape_distance(self):
        points = ellipse(20, 4, 4, 5)
        rows = {"Body": [points]}
        refs = [["Body", 1, i] for i in (1, 10, 11, 20)]
        plan = {
            "gauge": [0.5, 0.445],
            "joins": [],
            "pieces": [
                {"name": "Body", "kind": "closed", "surface_cm": [points.tolist()]}
            ],
        }
        plain, _ = form(plan, rows, 1)
        plan["sculpting"] = [{"kind": "lower_eye_to_nape", "refs": refs}]
        shaped, _ = form(plan, rows, 1)
        loads = tension(plan, {tuple(r): r[2] - 1 for r in refs}, points)
        np.testing.assert_allclose(loads.sum(0), 0, atol=1.0e-8)

        def depth(a):
            path = a["Body"][0]
            return np.linalg.norm(path[0] - path[9])

        self.assertLess(depth(shaped), depth(plain))
        self.assertGreater(depth(shaped), depth(plain) - 0.5)

    def test_ellipse_favors_both_ends_of_actual_long_axis(self):
        for rx, rz, axis in [(4, 2, 0), (2, 4, 2)]:
            ring = ellipse(72, rx, rz)
            position = ring[:, axis] - ring[:, axis].mean()
            for before, after, action in [(72, 80, "inc"), (80, 72, "dec")]:
                with self.subTest(axis=axis, action=action):
                    plain = round_ops(before, after, 0)
                    result = shape_ops(ring, before, after, plain)
                    self.assertEqual(len(result) + result.count("inc"), after)
                    self.assertEqual(len(result) + result.count("dec"), before)
                    self.assertEqual(result, result[::-1])
                    self.assertEqual(result.count(action), 8)
                    change = position[np.array(result) == action]
                    self.assertEqual((change > 0).sum(), 4)
                    self.assertGreater(np.mean(change**2), np.mean(position**2))
                    moved = ring + [10, -5, 2]
                    self.assertEqual(result, shape_ops(moved, before, after, plain))

    def test_fallbacks_preserve_original_operations(self):
        for before, after, rx, rz in [
            (48, 54, 2, 2),
            (48, 42, 2, 2.04),
            (32, 32, 3, 1),
            (8, 12, 3, 1),
            (27, 31, 3, 1),
            (34, 29, 3, 1),
            (40, 45, 3, 1),
            (24, 48, 5, 1),
        ]:
            with self.subTest(before=before, after=after):
                ring = ellipse(min(before, after), rx, rz)
                ops = round_ops(before, after, 1)
                self.assertEqual(shape_ops(ring, before, after, ops), ops)

    def test_fit_preserves_neck_and_reachable_elliptic_courses(self):
        # Dense reference cloud with known section heights, offset and aspect.
        counts = [6, 10, 14, 18, 22, 26, 30, 30, 28, 24, 20, 16]
        heights = np.arange(len(counts)) * 0.45
        cloud = np.vstack(
            [ellipse(192, n * 0.10, n * 0.06, y) for n, y in zip(counts, heights)]
        )
        labels = np.ones(len(cloud), dtype=int)
        for aspect in (0.70, 0.89, 1.05):
            with self.subTest(aspect=aspect):
                data = {"counts": counts.copy(), "target": counts.copy(), "y": heights}
                rings = fit(cloud, labels, (0.5, 0.5 * aspect), False, data, "Body")
                self.assertEqual(len(rings), len(counts))
                fitted = data["counts"]
                self.assertEqual((fitted[0], fitted[-1]), (6, counts[-1]))
                delta = max(4, 2 * round(np.pi * aspect))
                self.assertTrue(np.all(np.abs(np.diff(fitted)) <= delta))
                for i, ring in enumerate(rings):
                    self.assertEqual(ring.shape, (fitted[i], 3))
                    self.assertTrue(np.isfinite(ring).all())
                    np.testing.assert_allclose(ring[:, 1], heights[i])
                    if i:
                        before, after = fitted[i - 1 : i + 1]
                        self.assertLessEqual(max(before, after), 2 * min(before, after))
                # Mid-body geometry should retain the off-axis centre and
                # unequal radii. Uniform chord lengths approximate equal arcs.
                section = rings[6]
                np.testing.assert_allclose(
                    section.mean(0), [0.8, heights[6], -0.35], atol=0.02
                )
                np.testing.assert_allclose(
                    np.ptp(section, axis=0)[[0, 2]], [6, 3.6], atol=0.15
                )
                step = np.linalg.norm(np.roll(section, 1, axis=0) - section, axis=1)
                self.assertLess(step.max() / step.min(), 1.05)
