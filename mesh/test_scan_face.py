"""Projection and registration on a front/back stitch lattice."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .scan_face import apply


def _piece(name, center, width, height):
    rows = []
    for y in np.arange(-height, height + 0.01, 0.25):
        rows.append(
            [
                [x, y + center, z]
                for z in (-1, 1)
                for x in np.arange(-width, width + 0.01, 0.25)
            ]
        )
    return {"name": name, "surface_cm": rows}


class ScanFaceTests(unittest.TestCase):
    def _run(self, scale, center, opaque=True):
        plan = {
            "pieces": [_piece("Head", 0, 5, 4), _piece("Muzzle", -1.75, 2, 1.25)],
            "gauge": [0.25, 0.25],
            "palette": {"dark": "#482d1c"},
        }

        def project(p):
            return p[:, :2] * [scale, -scale] + center

        x, y = center
        image = Image.new("RGBA", (620, 490))
        draw = ImageDraw.Draw(image)
        color = (37, 24, 15, 255 if opaque else 0)

        def point(u, v):
            return round(x + u * scale), round(y + v * scale)

        def disc(cx, cy, size):
            draw.ellipse(
                [point(cx - size, cy - size), point(cx + size, cy + size)], fill=color
            )

        def line(points):
            draw.line([point(*p) for p in points], fill=color, width=round(scale / 10))

        for sign in (-1, 1):
            disc(sign * 2, 0.35, 0.5)
            line([(sign * 1.5, -1), (sign * 2, -1.2), (sign * 2.5, -0.95)])
            line([(0, 2.25), (sign * 0.45, 2.4), (sign * 1, 2.05)])
        disc(0, 1.25, 0.5)
        line([(0, 1.5), (0, 2.25)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.png"
            image.save(path)
            self.assertEqual(apply(plan, path, project), opaque)
        return plan

    def test_translated_scaled_front_uses_visible_posts_only(self):
        for scale, center in [(24, [240, 140]), (40, [352, 260])]:
            with self.subTest(scale=scale):
                plan = self._run(scale, center)
                eyes = plan["eyes"]
                self.assertEqual(eyes["mm"], 10)
                np.testing.assert_allclose(
                    eyes["xy_cm"], [[-2, -0.35], [2, -0.35]], atol=0.03
                )
                self.assertEqual(len(plan["embroidery"]), 5)
                stem, left, right = plan["embroidery"][2:]
                self.assertEqual(stem["refs"][-1], left["refs"][0])
                self.assertEqual(left["refs"][0], right["refs"][0])
                surfaces = {
                    piece["name"]: piece["surface_cm"] for piece in plan["pieces"]
                }
                for mark in [eyes, *plan["embroidery"]]:
                    refs = mark["refs"]
                    self.assertEqual(len(refs), len(mark["xy_cm"]))
                    self.assertTrue(all(a != b for a, b in itertools.pairwise(refs)))
                    for name, i, j in refs:
                        self.assertEqual(surfaces[name][i - 1][j - 1][2], 1)

    def test_transparent_threads_are_not_features(self):
        plan = self._run(40, [275, 260], opaque=False)
        self.assertNotIn("eyes", plan)
        self.assertNotIn("embroidery", plan)
