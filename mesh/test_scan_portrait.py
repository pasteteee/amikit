"""Geometry tests for the seated scan, independent of the image pipeline."""

import unittest
from types import SimpleNamespace

import numpy as np

from . import scan_portrait


def _dome(x_radius, y_radius, z_radius, center):
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    p = np.linspace(0, np.pi / 2, 32)[:, None]
    return np.dstack(
        (
            x_radius * np.sin(a) * np.sin(p),
            -y_radius * np.cos(a) * np.sin(p),
            z_radius * np.cos(p) + 0 * a,
        )
    ) + np.asarray(center)


class PortraitGeometryTests(unittest.TestCase):
    def test_short_stem_retains_shared_fork_when_posts_coincide(self):
        from .scan_face import _register

        part = {"name": "Muzzle", "surface_cm": [[[0, 0, 1], [0.4, 0, 1], [0, 0.4, 1]]]}
        path = [[0, 0.18], [0, 0.01]]
        refs, xy = _register(part, lambda xyz: xyz[:, :2], path, [0.4, 0.4], stem=True)
        self.assertEqual(refs, [["Muzzle", 1, 3], ["Muzzle", 1, 1]])
        np.testing.assert_allclose(xy, path)

    def test_embroidery_uses_thread_pigment(self):
        from .scan_face import _thread_colour

        photo = np.full((32, 32, 4), 255, dtype=np.uint8)
        photo[14:18, :, :3] = [161, 83, 108]
        plan = {"palette": {"dark": "#60341e"}}
        key = _thread_colour(
            plan, photo, [[[5, 16], [15, 16], [25, 16]]], "Muzzle", "dark"
        )
        self.assertEqual(plan["palette"][key], "#a1536c")

    def test_sloping_chin_does_not_lift_embroidery_into_air(self):
        from .model import _thread_surface

        # At the same projected height as a post, the much higher post
        # one row above must not decide where the thread lies.
        face = np.array([[0, 0, 0], [0, 1, 2], [0, 2, 4.0]])
        depth = _thread_surface(face, np.array([[0, 1, 4], [4, 1, 0]]), 1)
        np.testing.assert_allclose(depth, [0.63, 4.63])

    def test_hardware_pair_chooses_level_stitches(self):
        from .scan_face import _eye_pair

        head = {
            "name": "Head",
            "surface_cm": [
                [[-2, -0.21, 1], [2, 0.21, 1]],
                [[-2, 0.24, 1], [2, 0.24, 1]],
            ],
        }
        pair = _eye_pair(head, lambda p: p[:, :2], [[-2, 0], [2, 0]], [0.4, 0.4])
        anchors = [head["surface_cm"][r - 1][s - 1][1] for _, r, s in pair[0]]
        self.assertLess(abs(anchors[0] - anchors[1]), 0.04)

    def test_whisker_pairs_require_both_sides(self):
        from PIL import Image, ImageDraw

        from .scan_face import _whiskers

        photo = Image.new("RGBA", (300, 200), "white")
        draw = ImageDraw.Draw(photo)
        eyes = [[100, 50], [200, 50]]
        for sign in (-1, 1):
            for k in (-1, 0, 1):
                draw.line(
                    [(150 + 65 * sign, 85 + 8 * k), (150 + 101 * sign, 85 + 15 * k)],
                    fill="black",
                    width=2,
                )
            detected = _whiskers(np.asarray(photo), eyes)
            self.assertEqual(len(detected), 0 if sign == -1 else 6)

    def setUp(self):
        self.head = SimpleNamespace(
            name="Head", r=np.array([4.0, 4.0, 4.0]), c=np.array([0.0, 10.0, 0.0])
        )
        self.muzzle = SimpleNamespace(name="Muzzle")
        self.nose = SimpleNamespace(
            name="Nose", c=np.array([0.0, 9.0, 4.0]), r=np.array([0.6, 0.45, 0.36])
        )
        self.patches = {"Head": self.head, "Muzzle": self.muzzle, "Nose": self.nose}
        self.plan = {
            "scan": {},
            "gauge": [0.4, 0.4],
            "pieces": [{"name": "Head", "surface_cm": _dome(4, 4, 4, [0, 10, 0])}],
        }

    def test_low_surface_is_bounded_and_meets_host(self):
        scan_portrait.prepare(self.plan, self.patches, 1, None, None, None)
        raw = _dome(1.4, 2.4, 1.5, [0, 7.4, 3])
        result = scan_portrait.shape(self.plan, self.muzzle, raw, 1)
        self.assertLess(np.ptp(result[..., 1]), 2.6)
        self.assertGreater(result[..., 1].min(), 6.7)
        np.testing.assert_allclose(
            np.linalg.norm(result[-1] - self.head.c, axis=1), 4, atol=0.25
        )

    def test_tall_dark_patch_controls_orientation(self):
        xy = np.indices((40, 50)).reshape(2, -1).T / 20 - [1, 1.25]
        xy = xy[np.linalg.norm(xy / [0.92, 1.2], axis=1) < 1]
        v = np.column_stack((xy, np.zeros(len(xy)))) + self.nose.c
        scan_portrait.prepare(
            self.plan, self.patches, 1, v, np.zeros_like(v), np.zeros(len(v))
        )
        self.assertTrue(self.plan["scan"]["portrait"]["vertical"])
        cap = scan_portrait.shape(
            self.plan, self.muzzle, _dome(1.4, 1, 1, [0, 9, 3]), 1
        )
        self.plan["pieces"].append({"name": "Muzzle", "surface_cm": cap})
        nose = scan_portrait.shape(
            self.plan, self.nose, _dome(0.64, 0.4, 0.4, [0, 9, 4]), 1
        )
        self.assertGreater(np.ptp(nose[..., 1]), np.ptp(nose[..., 0]))

    def test_ear_cup_keeps_rear_wall_and_seams(self):
        scan_portrait.prepare(self.plan, self.patches, 1, None, None, None)
        xyz = _dome(1, 0.7, 2, [0, 0, 0])[:, :, [0, 2, 1]]
        cupped = scan_portrait.shape(
            self.plan, SimpleNamespace(name="Ear L"), xyz.copy(), 1
        )
        np.testing.assert_allclose(cupped[[0, -1]], xyz[[0, -1]])
        np.testing.assert_allclose(cupped[..., 2].min(1), xyz[..., 2].min(1))
        self.assertGreater(np.max(xyz[..., 2] - cupped[..., 2]), 0.1)
