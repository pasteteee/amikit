"""Regression tests for embedded-colour transfer without a concept image."""

import copy
import unittest

import numpy as np
import trimesh
from PIL import Image

from .core import validate
from .loft import make
from .scan_rgb import _colours, _palette, apply


def fixture(zscale=1):
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=3)
    mesh.apply_scale([1, 1, zscale])
    plan = {
        "gauge": [0.36, 0.32],
        "pieces": [],
        "palette": {"fur": "#aa6611"},
        "joins": [],
        "scan": {"vertex_labels": {"1": "Head", "2": "Body"}},
    }
    profile = [
        [0, -3 * np.cos(t), 0, 3 * np.sin(t), 3 * zscale * np.sin(t)]
        for t in np.linspace(0, np.pi, 24)
    ]
    head = make(plan, "Head", "Голова", profile, "fur")
    return plan, mesh, head, np.ones(len(mesh.vertices), int)


class ScanRGBTests(unittest.TestCase):
    def test_uncoloured_glb_keeps_original_plan(self):
        p, m, _, labels = fixture()
        untouched = copy.deepcopy(p)
        self.assertFalse(apply(p, m.vertices, m, labels))
        self.assertEqual(p, untouched)

    def test_small_palette_preserves_similar_discrete_accents(self):
        rgb = np.array(
            [[228, 151, 121], [223, 129, 108], [228, 151, 121]], dtype=np.uint8
        )
        self.assertEqual(_palette(rgb).tolist(), rgb[:2].tolist())

    def test_pbr_factor_modulates_texture_in_linear_space(self):
        m = trimesh.creation.box()
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (1, 1), (255, 255, 255)),
            baseColorFactor=np.array([109, 37, 13, 255], dtype=np.uint8),
        )
        m.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(m.vertices), 2)), material=mat
        )
        self.assertEqual(_colours(m)[0].tolist(), [175, 106, 64])

    def test_uv_image_already_in_srgb(self):
        m = trimesh.creation.box()
        uv = np.zeros((len(m.vertices), 2))
        uv[1::2, 0] = 1
        image = Image.fromarray(np.array([[[109, 92, 57], [240, 232, 150]]], np.uint8))
        m.visual = trimesh.visual.TextureVisuals(uv=uv, image=image)
        self.assertEqual(_colours(m).tolist(), [[109, 92, 57], [240, 232, 150]] * 4)

    def test_front_does_not_cross_thin_ear_or_other_part(self):
        p, m, head, labels = fixture(0.08)
        x, _, z = m.vertices.T
        labels[x < 0] = 2
        rgb = np.zeros((len(x), 4), np.uint8)
        rgb[:] = [109, 37, 13, 255]
        rgb[z > 0] = [239, 171, 92, 255]
        rgb[labels == 2] = [0, 255, 0, 255]
        m.visual.vertex_colors = rgb
        self.assertTrue(apply(p, m.vertices, m, labels))
        self.assertNotIn("#00ff00", p["palette"].values())
        i = min(range(len(head["y"])), key=lambda j: abs(head["y"][j]))
        xyz = np.array(head["surface_cm"][i])

        def color(z):
            j = np.argmin(np.linalg.norm(xyz - [1.5, 0, z], axis=1))
            return p["palette"][head["rows"][i]["colors"][j]]

        self.assertEqual(color(0.20), "#f8d6a2")
        self.assertEqual(color(-0.20), "#af6a40")
        validate(p)

    def test_eye_pair_registers_to_front_posts_only(self):
        p, m, head, labels = fixture()
        x, y, z = m.vertices.T
        eye = (np.hypot(abs(x) - 1.1, y - 0.15) < 0.42) & (z > 0)
        colors = np.where(eye[:, None], [4, 2, 1, 255], [109, 37, 13, 255])
        m.visual.vertex_colors = colors.astype(np.uint8)
        geometry = copy.deepcopy(head["surface_cm"])
        self.assertTrue(apply(p, m.vertices, m, labels))
        self.assertEqual(head["surface_cm"], geometry)
        self.assertEqual(len(p["eyes"]["refs"]), 2)
        self.assertIn(p["eyes"]["mm"], range(7, 10))
        for name, r, j in p["eyes"]["refs"]:
            self.assertEqual(name, "Head")
            self.assertGreater(head["surface_cm"][r - 1][j - 1][2], 2)
        self.assertEqual({c for row in head["rows"] for c in row["colors"]}, {"scan0"})
        validate(p)

    def test_reject_misaligned_vertex_labels(self):
        p, m, _, labels = fixture()
        m.visual.vertex_colors = [120, 40, 15, 255]
        with self.assertRaisesRegex(ValueError, "aligned"):
            apply(p, m.vertices, m, labels[:-1])
