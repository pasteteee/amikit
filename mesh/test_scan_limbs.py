"""Limb girth and depth under partial occlusion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .scan_limbs import shape, wrist_arc


def rings(distance, radius):
    a = np.linspace(0, 2 * np.pi, 112, endpoint=False)
    x, y = np.cos(a), np.sin(a)
    return np.stack(
        [
            np.c_[radius * x, radius * y, np.full(len(x), z)]
            for z in np.linspace(distance, 0, 73)
        ]
    )


class FitTests(unittest.TestCase):
    def test_paired_wrist_arcs_require_support_from_both_sides(self):
        # Projection of a simple toy at twenty pixels per centimetre.
        y, x = np.indices((360, 360))
        rgba = np.zeros((360, 360, 4), np.uint8)
        rgba[20:341, 60:301] = (106, 75, 45, 255)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cutout.png"
            for side in (-1, 1):
                palm = (x - 180 - side * 48) ** 2 + (y - 260) ** 2 < 20**2
                rgba[palm, :3] = (234, 208, 176)
                Image.fromarray(rgba).save(path)
                hit = wrist_arc(path, 16, (4, 2), 2, 1)
                if side < 0:
                    self.assertIsNone(hit)
                else:
                    self.assertIsNotNone(hit)
                    np.testing.assert_allclose(hit[:2], (2.4, 4), atol=0.2)

    def test_arm_tapers_to_smaller_shoulder(self):
        xyz = shape(rings(5, 2.0), "Arm", 2, 0.4)
        girth = np.linalg.norm(np.roll(xyz, -1, axis=1) - xyz, axis=2).sum(1)
        self.assertLess(girth.max(), np.pi * 2)
        self.assertLess(girth[-1], 0.8 * girth[0])
        self.assertLess(np.ptp(xyz[:, :, 2]), 4)

    def test_heel_is_trimmed_behind_sole(self):
        xyz = shape(rings(8, 2), "Foot", 3.8, 0.4)
        self.assertAlmostEqual(xyz[0, :, 2].mean(), 8, delta=0.22)
        self.assertLess(np.ptp(xyz[:, :, 2]), 5.5)

    def test_narrow_wrist_not_inflated(self):
        xyz = shape(rings(3, 0.52), "Arm", 2, 0.4)
        self.assertLessEqual(np.ptp(xyz[:, :, 0]), 1.04)
        self.assertGreater(np.ptp(xyz[:, :, 0]), 1)
