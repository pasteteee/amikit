import unittest

import numpy as np

from .sections import Sections


class SectionTests(unittest.TestCase):
    def setUp(self):
        n = 24
        a = 2 * np.pi * np.arange(n) / n
        self.ring = np.c_[np.cos(a), np.zeros(n), np.sin(a)]
        top = self.ring * [1.1, 1, 1] + [0, 1, 0]
        vertices = np.vstack([top - [0, 2, 0], top])
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces.extend([[i, j, i + n], [j, i + n, j + n]])
        self.s = Sections(vertices, np.array(faces), np.ones(2 * n), 0.5)

    def test_elliptical_wall(self):
        (a,) = self.s.refine([self.ring], "head")
        self.assertAlmostEqual(max(a[:, 0]), 1.1, delta=0.014)
        self.assertAlmostEqual(max(a[:, 2]), 1.0, delta=0.014)
        self.assertEqual(
            self.s.report["parts"]["head"]["covered_fraction_by_row"], [1.0]
        )
        self.assertTrue(np.all(a[:, 1] == 0))

    def test_edges_and_missing_surfaces(self):
        self.assertEqual(len(self.s.segments(-1)), 24)
        self.assertEqual(len(self.s.segments(1)), 0)
        high = self.ring + [0, 2, 0]
        (a,) = self.s.refine([high], "outside")
        np.testing.assert_array_equal(high, a)
        self.assertEqual(
            self.s.report["parts"]["outside"]["covered_fraction_by_row"], [0.0]
        )
