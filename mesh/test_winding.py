"""Ensure that winding repairs keep the sewn courses and addresses fixed."""

import copy
import unittest

import numpy as np

from .ears import winding
from .panda_fit import _paw
from .winding import repair_free


def _ring(count, radius, z):
    a = 2 * np.pi * (np.arange(count) + 0.5) / count
    return np.column_stack(
        (radius * np.cos(a), 0.8 * radius * np.sin(a), np.full_like(a, z))
    )


class WindingTests(unittest.TestCase):
    def assert_unfolded(self, rows, name):
        plan = {"pieces": [{"name": name, "kind": "open"}]}
        report = winding({name: rows}, plan)[name]
        self.assertEqual(report["possible_reversals"], [])
        self.assertEqual(report["degenerate_rounds"], [])

    def test_grip(self):
        plan = {"joins": [{"pairs": [[["Arm R", 1, 3], ["Seed", 8, 4]]]}]}
        original = copy.deepcopy(plan)
        for collapsed in (False, True):
            rings = [_ring(6, 0 if collapsed else 0.2, 0), _ring(12, 0.4, 0.3)[::-1]]
            rings.extend(_ring(18, 0.6, 0.3 * i) for i in range(2, 8))
            before = [r.copy() for r in rings]
            repair_free(plan, {"Arm R": rings})
            self.assert_unfolded(rings, "Arm R")
            np.testing.assert_array_equal(before[0][2], rings[0][2])
            np.testing.assert_array_equal(before[2:], rings[2:])
            self.assertEqual(original, plan)

    def test_hind_paw_from_fixed_rim(self):
        for side in (-1, 1):
            rings = [np.zeros((n, 3)) for n in (6, 12, 18, 20, 20, 20)]
            rim = _ring(16, 0.9, 0)[::side] + [3.0 * side, 1.5, 0]
            rings.append(rim.copy())
            _paw(rings, [side * 3.8, 1.58, 3.07], 0.38, False)
            self.assert_unfolded(rings, "Foot L")
            np.testing.assert_array_equal(rim, rings[-1])
