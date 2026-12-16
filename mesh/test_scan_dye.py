"""Regression fixtures for seated scans with studio light and dark face markings."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from . import scan, scan_dye, scan_face, scan_rgb, shell


class DyeTests(unittest.TestCase):
    def test_white_and_lilac_remain_different(self):
        ramp = np.linspace(0.74, 1, 400)[:, None]
        pixels = np.concatenate(
            [ramp * c for c in [[246, 239, 231], [210, 185, 216], [54, 161, 168]]]
        )
        _, idx = scan_dye.yarns(pixels)
        self.assertEqual(len(set(idx[[360, 760, 1160]])), 3)
        self.assertEqual(idx[35], idx[360])

    def test_projected_glb_keeps_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, cut, out = [Path(tmp) / f for f in ("in.glb", "cut.png", "out.glb")]
            mesh = trimesh.creation.icosphere(subdivisions=3)
            mesh.export(src)
            rgba = np.zeros((124, 124, 4), np.uint8)
            rgba[10:114, 10:114] = [120, 185, 216, 255]
            Image.fromarray(rgba).save(cut)
            scan_dye.project_mesh(src, cut, out)
            _, result = shell.load(out, 16)
            np.testing.assert_allclose(result.vertices, mesh.vertices, atol=1e-6)
            np.testing.assert_allclose(
                np.median(scan_rgb._colours(result), axis=0), [120, 185, 216], atol=3
            )

    def test_eye_glints_require_dark_surround_and_a_pair(self):
        rgba = np.full((200, 200, 4), 255, np.uint8)
        rgba[60:130, 34:88, :3] = 20
        rgba[60:130, 112:166, :3] = 20
        rgba[94:99, 57:62, :3] = 239
        bounds = [[0, 0], [200, 200]]
        self.assertIsNone(scan_face._marks(rgba, bounds))
        rgba[94:99, 137:142, :3] = 239
        eyes, _ = scan_face._marks(rgba, bounds)
        self.assertEqual(len(eyes), 2)

    def test_shadow_is_not_a_scarf(self):
        head = scan.Patch("Head", [0, 10, 0], [4, 4, 4])
        v = np.repeat([[0, 12, 3], [0, 7, 3], [0, 5, 3]], 40, axis=0)
        masks = v[:, 1] == 7, v[:, 1] == 5
        rgb = np.repeat([[220, 160, 120], [110, 80, 60], [165, 120, 90]], 40, axis=0)
        self.assertIsNone(scan._scarf_dye(v, rgb, masks, head, 3))
        rgb[40:] = [50, 160, 171]
        np.testing.assert_array_equal(scan._scarf_dye(v, rgb, masks, head, 3), rgb[-1])
