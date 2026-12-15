"""Analytic front portraits for the one-piece loft."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .portrait_input import generate, reconstruct
from .shell import load


class PortraitTests(unittest.TestCase):
    def test_rotational_profile_and_front_landmarks(self):
        y, x = np.mgrid[-120:121, -120:121]
        pixels = np.full((*y.shape, 3), 255, np.uint8)
        pixels[(x / 94) ** 2 + (y / 100) ** 2 <= 1] = [55, 65, 130]
        pixels[(x / 64) ** 2 + (y / 72) ** 2 <= 1] = [242, 220, 190]
        pixels[(abs(x) - 25) ** 2 + (y + 18) ** 2 <= 7**2] = [31, 25, 22]
        pixels[(abs(x) - 40) ** 2 + y**2 <= 8**2] = [240, 130, 100]
        pixels[abs(x) + abs(y) < 11] = [245, 160, 13]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bird.png"
            Image.fromarray(pixels).save(path)
            before = path.read_bytes()
            data = generate(path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(
                data, json.loads(path.with_suffix(".portrait.json").read_text())
            )
            xyz, mesh = load(path.with_suffix(".glb"), 14)
            self.assertTrue(mesh.is_volume)
            self.assertEqual(mesh.euler_number, 2)
            self.assertAlmostEqual(np.ptp(xyz[:, 1]), 14)
            self.assertAlmostEqual(
                np.ptp(xyz[:, 2]) / np.ptp(xyz[:, 0]), 0.85, places=4
            )
            self.assertEqual(len(data["eyes"]), 2)
            self.assertEqual(len(data["cheeks"]), 2)
            from .api import generate as compile_pattern

            plan = compile_pattern(
                path.with_suffix(".glb"),
                Path(work) / "toy",
                portrait=path.with_suffix(".portrait.json"),
            )
            self.assertEqual(len(plan["eyes"]["refs"]), 2)
            pigments = plan["palette"]
            cheeks = [
                v
                for ring, row in zip(
                    plan["pieces"][0]["surface_cm"], plan["pieces"][0]["rows"]
                )
                for v, c in zip(ring, row["colors"])
                if pigments[c] == "#f08264"
            ]
            self.assertTrue(cheeks)
            for x, y, z in cheeks:
                self.assertLess(abs(y - 7), 1.0)
                self.assertGreater(z, 0)
            self.assertIsNone(data["smile"])
            self.assertAlmostEqual(data["beak"]["y"], 7, places=3)
            for eye in data["eyes"]:
                self.assertAlmostEqual(abs(eye["x"]), 25 * 14 / 201, places=3)
                self.assertAlmostEqual(eye["y"], 7 + 18 * 14 / 201, places=3)
            for front in (True, False):
                ids = np.flatnonzero((xyz[:, 2] > 0) == front)
                tree = cKDTree(xyz[ids, :2])
                for feature in data["eyes"]:
                    idx = ids[tree.query([feature["x"], feature["y"]])[1]]
                    expected = [242, 220, 190] if front else [55, 65, 130]
                    np.testing.assert_array_equal(
                        mesh.visual.vertex_colors[idx, :3], expected
                    )

    def test_green_body_and_smile(self):
        y, x = np.mgrid[-120:121, -120:121]
        pixels = np.full((*y.shape, 3), 255, np.uint8)
        pixels[x * x + y * y <= 90**2] = [180, 210, 40]
        pixels[(abs(x) < 10) & (y < -85) & (y > -110)] = [94, 57, 23]
        pixels[(abs(x) < 22) & (abs(y - 12 + x * x * 0.02) < 2)] = [28, 26, 17]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "fruit.png"
            Image.fromarray(pixels).save(path)
            mesh, data = reconstruct(path)
            self.assertTrue(mesh.is_volume)
            self.assertIsNone(data["beak"])
            curve = data["smile"]["points"]
            self.assertLess(curve[4][1], curve[0][1])
            self.assertEqual(len(np.unique(mesh.visual.vertex_colors, axis=0)), 2)

    def test_empty(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "empty.png"
            Image.new("RGB", (256, 256), "white").save(path)
            with self.assertRaisesRegex(ValueError, "silhouette"):
                reconstruct(path)
