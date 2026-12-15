"""Check reference measurements, mirrored colour runs and mesh-only input."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .face import colours, measure
else:
    from face import colours, measure


INPUTS = Path(os.getenv("FIDELITY_CONCEPTS", ""))
REFERENCE = unittest.skipUnless(
    all((INPUTS / name).is_file() for name in ("hamster.png", "red_panda.png")),
    "Set FIDELITY_CONCEPTS for PNG checks",
)


def cloud(height=14):
    return np.array([[0, 0, 0], [0, height, 0]]), np.zeros((2, 3)), np.ones(2)


def ring(info, y, panda, count=64):
    t = np.arange(count) * (2 * np.pi / count) - np.pi
    points = np.column_stack([4.2 * np.sin(t), np.full(count, y), 4.2 * np.cos(t)])
    return colours(points, info, panda)


class FaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hamster = measure(*cloud(), INPUTS / "hamster.png", False)
        cls.panda = measure(*cloud(), INPUTS / "red_panda.png", True)

    @REFERENCE
    def test_reference_landmarks(self):
        for info, eye_y, eye_x, cheek_x in [
            (self.hamster, 9.89, 1.76, 2.85),
            (self.panda, 8.16, 1.63, 2.45),
        ]:
            self.assertEqual(info["source"], "concept+mesh")
            self.assertAlmostEqual(info["eye_y"], eye_y, delta=0.06)
            self.assertAlmostEqual(info["eye_x"], eye_x, delta=0.06)
            self.assertAlmostEqual(info["cheek_x"], cheek_x, delta=0.06)
            self.assertIn(info["eye_mm"], [11, 12])
            self.assertGreater(info["brow_y"], eye_y)
            self.assertLess(info["smile_y"], info["nose_y"])
            self.assertGreater(info["smile_width"], info["nose_width"])
            self.assertGreater(info["smile_depth"], 0)
            self.assertGreater(len(info["mask"]), 8)
            json.dumps(info, allow_nan=False)

    @REFERENCE
    def test_face_is_symmetric_and_front_only(self):
        for panda, info in [(True, self.panda), (False, self.hamster)]:
            for y in np.arange(0.5, 13, 0.25):
                row = ring(info, y, panda)
                self.assertEqual(row[1:], row[:0:-1])
                self.assertEqual(set(row[:16] + row[-15:]), {"fur"})
            cheeks = ring(info, info["cheek_y"], panda)
            self.assertEqual(cheeks[32], "cream")
            self.assertEqual("blush" in cheeks, panda)
            self.assertEqual(ring(info, info["nose_y"], panda)[32], "cream")
            self.assertEqual(ring(info, 3, panda)[32], "cream")

    @REFERENCE
    def test_panda_mask_has_two_lobes_up_to_brows(self):
        row = ring(self.panda, self.panda["brow_y"], True)
        self.assertEqual(row[32], "fur")
        self.assertEqual(row[28], "cream")
        self.assertEqual(row[36], "cream")
        self.assertNotIn("cream", ring(self.hamster, self.hamster["brow_y"], False))

    def test_mesh_only_reads_cream_and_cheek_data_without_leaking_from_back(self):
        xyz, rgb, _labels = cloud()
        y = np.linspace(8.1, 9.1, 64)
        xyz = np.vstack(
            (
                xyz,
                [[2.31, 3.0, 2]] * 48,
                [[4, 3.0, -3]] * 48,
                np.column_stack([y * 0 + 2.7, y, y * 0 + 3]),
            )
        )
        rgb = np.vstack((rgb, [[231, 205, 169]] * 96, [[241, 169, 122]] * 64))
        info = measure(xyz, rgb, np.ones(len(xyz)), None, False)
        self.assertEqual(info["source"], "mesh+priors")
        self.assertEqual(info["chest_span"], 2.31)
        self.assertEqual(info["cheek_x"], 2.7)
        self.assertEqual(info["cheek_y"], 8.6)
        self.assertIn("cream", ring(info, 8.6, False))
        self.assertEqual(colours([], info, False), [])

    @REFERENCE
    def test_scale_follows_centimetres(self):
        half = measure(*cloud(7), INPUTS / "hamster.png", False)
        for k in ["eye_x", "eye_y", "nose_y", "cheek_width", "smile_width"]:
            self.assertAlmostEqual(2 * half[k], self.hamster[k], delta=0.002)
        self.assertEqual(half["eye_mm"], 6)


if __name__ == "__main__":
    unittest.main()
