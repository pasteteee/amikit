"""The studio render reads as single crochet: rounds as horizontal rows of stitches (never knit-like columns), a
pole (mr 6, a closing) gathered softly, floss legible on dark yarn.

    python -m unittest amikit.test_render
"""
from __future__ import annotations
import unittest

import numpy as np

from .render import STITCH, stitch_aspect
from .toy import Toy


def _tube(colour="#d9b48c"):
    return {"name": "tube", "colours": {"c": colour},
            "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 20", "dec 6 to 6"], "colour": "c"}],
            "assembly": [{"part": "body"}]}


def _yarn_piece(spec):
    return [p for p in Toy(spec).build() if p.get("AMP") is not None and p.get("NB") is not None][0]


class TestStitchShape(unittest.TestCase):
    def test_two_strands_side_by_side(self):
        """The V is two plump strands that touch: together about as wide as the stitch, a hole only at their feet."""
        width = 2 * (STITCH["TOP"] + STITCH["W"])
        self.assertGreater(width, 1.0)                                    # neighbours press on each other
        self.assertLess(width, 1.3)
        self.assertLess(STITCH["TOP"], 1.3 * STITCH["W"])                 # no gap between a V's own two strands

    def test_rounds_interlock(self):
        """A foot starts at the top of the round below, dives under it and shows a hole there; a top bends back
        under the next round: the border between two rounds is no straight crease."""
        self.assertLess(STITCH["BOT"] - STITCH["W"], -0.15)               # a foot reaches into the round below
        self.assertGreater(STITCH["END"] + STITCH["W"], 1.05)             # a top reaches up to the next one's feet
        self.assertGreater(STITCH["DIVE"], 0.4)
        self.assertGreater(STITCH["TUCK"], 0.4)
        self.assertLess(STITCH["HOLE"], STITCH["BACK"])


class TestStitchAspect(unittest.TestCase):
    def test_body_and_pole(self):
        """About 1 over the fabric, falling towards 0 at the magic ring's centre."""
        p = _yarn_piece(_tube())
        a = stitch_aspect(p["V"], p["UV"], p["F"], p["AMP"] > 0)
        T = p["UV"][:, 1]
        body = (T > 10) & (T < 26)
        self.assertGreater(float(np.median(a[body])), 0.85)
        self.assertLess(float(np.median(a[np.abs(T) < 0.05])), 0.2)
        self.assertTrue(np.all(np.isfinite(a)))

    def test_no_stitch_coordinates(self):
        V = np.random.default_rng(0).normal(size=(5, 3))
        a = stitch_aspect(V, np.zeros((5, 2)), np.array([[0, 1, 2], [2, 3, 4]]), np.zeros(5, bool))
        np.testing.assert_array_equal(a, np.ones(5))


class TestRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from .render import Renderer
            cls.r = Renderer(400, 1)
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            raise unittest.SkipTest(f"no OpenGL: {ex}")

    @classmethod
    def tearDownClass(cls):
        cls.r.release()

    def test_ao_feedback_matches_cpu_at_the_horizon(self):
        """An odd pass count selects the other buffer. At 50 rays one is exactly on the floor cutoff."""
        from unittest.mock import patch
        import moderngl
        self.r.set_scene(Toy(_tube()).build(ku=4, kv=3), ao_dirs=0)
        for count in (17, 50):
            with self.subTest(count=count):
                actual = self.r._bake_ao(count, res=256)
                with patch.object(self.r, "_ao_feedback", side_effect=moderngl.Error("unavailable")):
                    reference = self.r._bake_ao(count, res=256)
                self.assertTrue(np.isfinite(actual).all())
                self.assertLess(float(np.mean(np.abs(actual - reference))), 5e-5)

    def test_a_bare_scene_is_the_toys_outline(self):
        """ao_dirs=0 is for measuring: the transparent picture holds the toy alone, no loose fibres round it and no
        shadow under it; a fur toy keeps its coat."""
        from scipy.ndimage import binary_dilation
        spec = _tube()
        parts = Toy(spec).build(ku=4, kv=3)
        self.r.set_scene(parts, ao_dirs=0)
        self.assertIsNone(self.r.hairs)
        a = np.asarray(self.r.render(0, 8, transparent=True))[..., 3]
        solid = a > 250
        self.assertGreater(int(solid.sum()), 2000)
        self.assertEqual(int(a[~binary_dilation(solid, iterations=2)].max()), 0)
        self.r.set_scene(parts, ao_dirs=8)
        self.assertIsNotNone(self.r.hairs)
        dressed = np.asarray(self.r.render(0, 8, transparent=True))[..., 3]
        self.assertGreater(int((dressed[~binary_dilation(solid, iterations=2)] > 0).sum()), 500, "fibres and a shadow")
        self.r.set_scene(Toy({**spec, "yarn": {**spec.get("yarn", {}), "fibre": "fur"}}).build(ku=4, kv=3), ao_dirs=0)
        coat = np.asarray(self.r.render(0, 8, transparent=True))[..., 3] > 128
        self.assertGreater(int(coat.sum()), 1.05 * int(solid.sum()))

    def test_rows_read_horizontal(self):
        """On a tube's side the stitch pattern varies more down the image (round after round) than across it
        (stitch after stitch): the fabric reads as stacked rounds of Vs, never as knitting's columns. (The strands
        of a V and the holes at their feet show across a round too, as on a real toy: about a third as much.)"""
        from scipy.ndimage import uniform_filter1d
        self.r.set_scene(Toy(_tube()).build(), ao_dirs=16)
        im = np.asarray(self.r.render(0, 0, fit=0.35).convert("L")).astype(float)
        c = im[100:300, 100:300]

        def ripple(p):
            return float(np.std(p - uniform_filter1d(p, 31, mode="nearest")))
        rows, cols = ripple(c.mean(1)), ripple(c.mean(0))
        self.assertGreater(rows, 2.0 * cols, (rows, cols))

    def test_pole_is_soft(self):
        """The magic ring seen end-on: no dark radial star - the centre's stitch shading is no busier than the
        fabric a few rounds out."""
        spec = _tube()
        spec["assembly"] = [{"part": "body", "axis": [0, 0, 1]}]
        self.r.set_scene(Toy(spec).build(), ao_dirs=16)
        im = np.asarray(self.r.render(0, 0, fit=0.3).convert("L")).astype(float)
        h, w = im.shape
        yy, xx = np.mgrid[0:h, 0:w]
        rr = np.hypot(xx - w / 2, yy - h / 2)
        gy, gx = np.gradient(im)
        g = np.hypot(gx, gy)
        centre = float(g[rr < 0.05 * w].mean())
        ring = float(g[(rr > 0.20 * w) & (rr < 0.30 * w)].mean())
        self.assertLess(centre, ring, (centre, ring))

    def test_black_floss_on_dark_yarn(self):
        """A black satin nose on a charcoal muzzle keeps a lit sheen on its strands (it is not a flat black
        hole)."""
        spec = {"name": "muzzle", "colours": {"dark": "#2a2725", "black": "#111111"},
                "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"], "colour": "dark"}],
                "assembly": [{"part": "head"}],
                "face": [{"type": "satin", "on": "head", "at": {"round": 9, "az": 0}, "width_mm": 10,
                          "height_mm": 7, "shape": "triangle", "colour": "black", "thickness_mm": 1.3}]}
        self.r.set_scene(Toy(spec).build(), ao_dirs=16)
        im = np.asarray(self.r.render(0, 4, fit=0.5).convert("L")).astype(float)
        # where the nose is: the same toy with a green nose
        spec["colours"]["black"] = "#00ff00"
        self.r.set_scene(Toy(spec).build(), ao_dirs=16)
        g = np.asarray(self.r.render(0, 4, fit=0.5)).astype(float)
        nose = g[..., 1] > g[..., 0] + 40
        self.assertGreater(int(nose.sum()), 2000)
        vals = im[nose]
        # the strands' crowns catch the light: the brightest of the nose is well above its darkest (a flat black
        # nose spread 14 levels, its sheen now ~50)
        self.assertGreater(float(np.percentile(vals, 95) - np.percentile(vals, 10)), 30.0)

if __name__ == "__main__":
    unittest.main()
