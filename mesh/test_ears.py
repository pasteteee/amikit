"""A folded inner ear must retain its depression and its winding."""

import unittest

import numpy as np

from .ears import _align, _slice, winding


class EarTests(unittest.TestCase):
    def test_folded_wall(self):
        t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        u = np.sin(t)
        z = np.cos(t)
        z[z > 0] -= 0.67 * np.exp(-10 * u[z > 0] ** 2)
        lower = np.stack([np.zeros_like(t), u, z], axis=1)
        upper = lower + [1, 0, 0]
        faces = []
        for i in range(len(t)):
            faces.extend(
                [
                    [lower[i - 1], lower[i], upper[i]],
                    [lower[i - 1], upper[i], upper[i - 1]],
                ]
            )
        cut = _slice(np.asarray(faces), 0.5, 0.18)
        self.assertGreater(cut[21, 1] - cut[48, 1], 0.19)
        self.assertTrue(np.all(cut[:96, 1] > cut[96:, 1][::-1]))

    def test_winding_and_phase(self):
        t = np.arange(12) * np.pi / 6
        a = np.column_stack([np.sin(t), np.cos(t), np.zeros_like(t)])
        b = np.roll(a[::-1], 3, 0)
        np.testing.assert_allclose(a[_align(a, b)], b)
        plan = {"pieces": [{"name": "Ear L", "kind": "open"}]}
        report = winding({"Ear L": [a, b, np.zeros_like(a)]}, plan)["Ear L"]
        self.assertEqual(report["possible_reversals"], [2])
        self.assertEqual(report["degenerate_rounds"], [3])
