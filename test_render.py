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
    def test_rounds_are_rows(self):
        """A V a little wider than tall, its legs splayed, and the crease between rounds deeper than the dip
        between two stitches of a round."""
        width = 2 * (STITCH["TOP"] + STITCH["W"])
        height = STITCH["END"] - STITCH["BOT"] + 2 * STITCH["W"]
        self.assertGreaterEqual(width, height * 0.95)
        # the crease between rounds takes over half of the height there; the dip between legs keeps the back level
        self.assertGreater(STITCH["ROWG"], 0.5)
        self.assertLess(STITCH["BARH"], 1.0)        # the top-loop strand lies under the Vs' crowns
        self.assertGreater(STITCH["BARH"], STITCH["BACK"])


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

    def test_rows_read_horizontal(self):
        """On a tube's side the stitch pattern varies far more down the image (round after round) than across it
        (stitch after stitch): the shading averaged along each image row keeps the crease between rounds, the
        shading averaged down each column is nearly flat."""
        from scipy.ndimage import uniform_filter1d
        self.r.set_scene(Toy(_tube()).build(), ao_dirs=16)
        im = np.asarray(self.r.render(0, 0, fit=0.35).convert("L")).astype(float)
        c = im[100:300, 100:300]

        def ripple(p):
            return float(np.std(p - uniform_filter1d(p, 31, mode="nearest")))
        rows, cols = ripple(c.mean(1)), ripple(c.mean(0))
        self.assertGreater(rows, 4.0 * cols, (rows, cols))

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
