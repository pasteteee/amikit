"""Geometry checks for measured rounds, independent of external assets."""

import unittest

import numpy as np

from .contour import courses


def _ring(y, centre=0.4):
    a = np.linspace(-np.pi, np.pi, 1200, endpoint=False)
    return np.c_[centre + 3 * np.sin(a), np.full(len(a), y), 2 * np.cos(a) - 0.2]


def _part(ys, name="Head"):
    return {"name": name, "rows": [{"colors": ["fur"] * 48} for _ in ys], "y": ys}


class ContourTests(unittest.TestCase):
    def test_arc_length_order_and_front(self):
        xyz = _ring(2)
        lab = np.ones(len(xyz))
        (head,) = courses(xyz, lab, _part([2]), False)
        (body,) = courses(xyz, lab, _part([2], "Body"), False)
        np.testing.assert_allclose(head, body[::-1], atol=1e-10)
        self.assertEqual(head.shape, (48, 3))
        self.assertLess(head[23, 0], 0.4)
        self.assertGreater(head[24, 0], 0.4)
        self.assertGreater(head[24, 2], 1.75)
        self.assertLess(head[0, 2], -2.15)
        gaps = np.linalg.norm(head - np.roll(head, 1, axis=0), axis=1)
        self.assertLess(gaps.max() / gaps.min(), 1.02)

    def test_missing_sector_outlier_and_accessory(self):
        xyz = _ring(2)
        partial = xyz[xyz[:, 0] < 2.5]
        cloud = np.vstack((partial, [[36, 2, 27]], xyz * [3, 1, 4]))
        labels = np.r_[np.ones(len(partial) + 1), np.full(len(xyz), 200)]
        (ring,) = courses(cloud, labels, _part([2]), False)
        (full,) = courses(xyz, np.ones(len(xyz)), _part([2]), False)
        np.testing.assert_allclose(ring, full, atol=0.03)

    def test_hidden_row_interpolates_moving_centre(self):
        xyz = np.vstack((_ring(3, -0.5), _ring(5, 0.5)))
        rows = courses(xyz, np.ones(len(xyz)), _part([3, 4, 5]), False)
        for row, x, y in zip(rows, [-0.5, 0, 0.5], [3, 4, 5]):
            np.testing.assert_allclose(row.mean(axis=0), [x, y, -0.2], atol=0.02)

    def test_panda_tail_and_base_do_not_inflate_body(self):
        xyz = np.vstack((_ring(2), _ring(2) * [4, 1, 4], [[0, 0, 0], [0, 14, 0]]))
        labels = np.r_[np.ones(1200), np.full(1200, 100), 300, 200]
        (ring,) = courses(xyz, labels, _part([2], "Body"), True)
        self.assertLess(np.ptp(ring[:, 0]), 4.7)
        self.assertGreater(np.ptp(ring[:, 2]), 3.8)
