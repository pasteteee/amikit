"""The studio render reads as single crochet: rounds as horizontal rows of stitches (never knit-like columns), a
pole (mr 6, a closing) gathered softly, floss legible on dark yarn.

    python -m unittest amikit.test_render
"""
from __future__ import annotations
import unittest

import numpy as np

from .piece import stitch_height
from .render import STITCH, STITCH_GLSL, stitch_aspect
from .toy import Toy


def _tube(colour="#d9b48c"):
    return {"name": "tube", "colours": {"c": colour},
            "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 20", "dec 6 to 6"], "colour": "c"}],
            "assembly": [{"part": "body"}]}


def _white_ball():
    return {"name": "ball", "colours": {"white": "#fbfaf7"},
            "parts": [{"id": "ball", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"], "colour": "white",
                       "stuff": "firm"}], "assembly": [{"part": "ball"}]}


def _smooth_ball(radius):
    """The mesh of a plain ball that lies on the floor."""
    down, round_ = np.linspace(0.0, np.pi, 61), np.linspace(0.0, 2 * np.pi, 121)
    N = np.stack([np.outer(np.sin(down), np.cos(round_)), np.outer(np.cos(down), np.ones(121)),
                  np.outer(np.sin(down), np.sin(round_))], -1).reshape(-1, 3)
    i = np.arange(61 * 121).reshape(61, 121)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    F = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (a, c, d))])
    return {"V": radius * (N + [0.0, 1.0, 0.0]), "N": N, "C": np.full((len(N), 3), 0.8), "H": np.ones(len(N)), "mat": 2, "F": F}


def _yarn_piece(spec):
    return [p for p in Toy(spec).build() if p.get("AMP") is not None and p.get("NB") is not None][0]


class TestStitchShape(unittest.TestCase):
    def test_an_arch_on_two_feet(self):
        """A stitch is two plump strands that meet at its top and stand apart at its feet, a small hole between them."""
        foot = STITCH["W"] * STITCH["WFOOT"]
        self.assertLess(STITCH["TOP"], 0.6 * STITCH["W"])                 # they lie over each other at the top
        self.assertGreater(STITCH["FOOT"], 2.0 * STITCH["TOP"])
        self.assertGreater(STITCH["FOOT"], foot)                          # the hole
        self.assertGreater(STITCH["FOOT"] + foot, 0.45)                   # neighbours press on each other

    def test_every_stitch_is_a_bead_of_its_own(self):
        """Along a round the relief falls between two stitches too: the rim of an ear is bumpy, not smooth as a coin."""
        fu = np.linspace(0.0, 1.0, 101)
        row = stitch_height(fu, np.full_like(fu, 0.55))
        self.assertLess(row[[0, -1]].max(), 0.4 * row.max())
        self.assertGreater(row[30:71].min(), 0.6 * row.max())

    def test_rounds_interlock(self):
        """A foot comes out from behind the top of the round below, a top reaches the feet of the next round: the border
        between two rounds is no straight crease."""
        self.assertLess(STITCH["BOT"] - STITCH["W"], -0.10)
        self.assertGreater(STITCH["END"] + STITCH["W"], 1.05)
        self.assertGreater(STITCH["DIVE"], 0.4)
        self.assertLess(STITCH["HOLE"], STITCH["BACK"])


class TestStitchField(unittest.TestCase):
    """The shader's stitch by itself, over a flat sheet of rounds."""
    SIZE = 256

    @classmethod
    def setUpClass(cls):
        try:
            import moderngl
            cls.ctx = moderngl.create_standalone_context()
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            raise unittest.SkipTest(f"no OpenGL: {ex}")
        prog = cls.ctx.program(
            vertex_shader="#version 330\nin vec2 p; out vec2 q; void main(){ q = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }",
            fragment_shader="#version 330\nuniform vec4 cnt; uniform bool turned; uniform vec3 down; in vec2 q; out vec4 o;\n"
            + STITCH_GLSL + """
            void main(){
              vec2 who, slope;
              float furrow;
              vec4 s = stitch_yarn(vec2(3.0, cnt.x) + vec2(8.0, 1.0) * q, cnt, turned, down, vec2(1.05, 1.0), 0.0, 0.25,
                                   who, slope, furrow);
              o = vec4(s.x, slope, s.w);
            }""")
        cls.prog = prog
        quad = cls.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        cls.vao = cls.ctx.vertex_array(prog, [(quad, "2f", "p")])

    @classmethod
    def tearDownClass(cls):
        cls.ctx.release()

    def field(self, cnt=(5, 36, 36, 36), down=(0, 0, 0), turned=False):
        import moderngl
        self.prog["cnt"].value, self.prog["down"].value = tuple(map(float, cnt)), tuple(map(float, down))
        self.prog["turned"].value = turned
        tex = self.ctx.texture((self.SIZE, self.SIZE), 4, dtype="f4")
        fbo = self.ctx.framebuffer([tex])
        fbo.use()
        self.vao.render(moderngl.TRIANGLE_STRIP)
        out = np.frombuffer(fbo.read(components=4, dtype="f4"), "f4").reshape(self.SIZE, self.SIZE, 4).copy()
        fbo.release(); tex.release()
        return out

    def _middle(self, f):
        """The height up the middles of the eight stitches, low and high in the round."""
        u = (np.arange(self.SIZE) + 0.5) / self.SIZE * 8.0
        v = (np.arange(self.SIZE) + 0.5) / self.SIZE
        # (a round leans: its stitches' middles shift with the height)
        at = np.array([[np.argmin(np.abs(u - (k + 0.5))) for k in range(8)]])
        h = f[:, at[0], 0]
        return float(h[(v > 0.08) & (v < 0.28)].mean()), float(h[(v > 0.55) & (v < 0.80)].mean())

    def test_the_cap_is_up_and_the_hole_between_the_feet(self):
        low, high = self._middle(self.field())
        self.assertGreater(high, 0.75)
        self.assertLess(low, 0.6 * high)

    def test_worked_downwards_it_stands_on_its_feet_too(self):
        """A round worked downwards runs along the piece the other way: drawn upside down there, it stands upright."""
        top, foot = self._middle(self.field(down=(1, 1, 1)))
        self.assertGreater(top, 0.75)
        self.assertLess(foot, 0.6 * top)

    def test_turned_rows_stand_on_their_feet(self):
        """Worked flat, every other row is seen from behind: left and right change places, up and down do not. (Feet to
        feet, two rows closed round big square holes: a bib was a ladder.)"""
        seen = [self.field(cnt=(row, 36, 36, 36), turned=True) for row in (4, 5)]
        for f in seen:
            low, high = self._middle(f)
            self.assertGreater(high, 0.75)
            self.assertLess(low, 0.6 * high)
        holes = [float((f[..., 0] < 0.2).mean()) for f in (*seen, self.field())]
        self.assertLess(max(holes[:2]), 1.2 * holes[2])

    def test_the_middle_of_a_magic_ring_is_a_sole(self):
        """Its strands lie side by side whatever the next round is: the ears of a finger puppet (6 stitches, then 6 again)
        had a star of six slits."""
        lower = [self.field(cnt=(0, -2, 6, above))[:self.SIZE // 2, :, 0] for above in (12, 6)]
        slits = [float((h < 0.3).mean()) for h in lower]
        self.assertLess(slits[1], slits[0] + 0.03, slits)

    def test_no_two_neighbours_lean_apart(self):
        """Stitches differ in width, not in the gaps between them: where the same two leaned apart in round after round, a
        dark line ran down the front of a toy."""
        u = (np.arange(self.SIZE) + 0.5) / self.SIZE * 8.0
        up = slice(int(0.45 * self.SIZE), int(0.70 * self.SIZE))
        low = []
        for row in range(2, 32):
            side = self.field(cnt=(row, 36, 36, 36))[up, :, 0].mean(axis=0)
            low += [float(side[np.abs(u - k) < 0.5].min()) for k in range(1, 8)]
        self.assertGreater(min(low), 0.42)
        self.assertGreater(np.std(low), 0.02)                             # (hand-made all the same)

    def test_the_slope_is_the_heights(self):
        """The light uses the slope the stitch gives, not the height's difference between two pixels."""
        f = self.field()
        h = f[..., 0]
        num = np.stack([np.gradient(h, axis=1) * self.SIZE / 8.0, np.gradient(h, axis=0) * self.SIZE], -1)
        crease = np.abs(np.gradient(num[..., 0], axis=1)) + np.abs(np.gradient(num[..., 1], axis=0))
        ok = (crease < np.percentile(crease, 70)) & (h > 0.15)
        a, b = f[..., 1:3][ok], num[ok]
        same = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-6)
        self.assertGreater(float(np.median(same)), 0.95)


class TestWorkedDown(unittest.TestCase):
    def down(self, spec, part):
        mesh = next(p for p in Toy(spec).build(ku=4, kv=3) if p.get("DOWN") is not None and p["name"] == part)
        real = mesh["CNT"][:, 0] > -0.5
        return mesh["DOWN"][real], mesh

    def test_a_head_and_a_body(self):
        """A piece hung with its start up shows its stitches upside down as they were made: all its rounds are turned."""
        spec = _tube()
        self.assertEqual(float(self.down(spec, "body")[0].max()), 0.0)
        spec["assembly"] = [{"part": "body", "axis": [0, -1, 0]}]
        turned, mesh = self.down(spec, "body")
        rounds = np.floor(mesh["CNT"][mesh["CNT"][:, 0] > -0.5, 0] + 0.01)
        self.assertTrue(np.all(turned[(rounds > 1) & (rounds < 20)] == 7.0))

    def test_lying_it_has_no_up(self):
        spec = _tube()
        spec["assembly"] = [{"part": "body", "axis": [0, 0, 1]}]
        self.assertEqual(float(self.down(spec, "body")[0].max()), 0.0)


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
                for bake in (self.r._bake_ao, self.r._bake_table):
                    actual = bake(count, res=256)
                    with patch.object(self.r, "_ao_feedback", side_effect=moderngl.Error("unavailable")):
                        reference = bake(count, res=256)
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
        (stitch after stitch): the fabric reads as stacked rounds of stitches, never as knitting's columns. (The strands
        of an arch and the hole between its feet show across a round too, as on a real toy: about a third as much.)"""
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

    def test_holes_hide_at_a_slant(self):
        """Looking down along the fabric one sees the strands' upper sides, not the holes behind them: the top of a head is
        lighter and softer than its front, and a stitch still a stitch there."""
        parts = Toy(_tube()).build()
        self.r.set_scene(parts, ao_dirs=16)
        V = np.concatenate([p["V"] for p in parts])
        side = np.array([0.0, 0.5 * (V[:, 1].min() + V[:, 1].max()), V[:, 2].max()])

        def holes(elev):
            im = np.asarray(self.r.render(0, elev, target=side, radius=0.3 * self.r.radius).convert("L")).astype(float)
            cloth = im[160:240, 120:280]
            return float((cloth < 0.8 * np.median(cloth)).mean())
        front, slant, steep = holes(0), holes(40), holes(60)
        self.assertGreater(front, 0.12)
        self.assertGreater(slant, 0.4 * front, (front, slant))
        self.assertLess(steep, 0.3 * front, (front, steep))

    def test_no_bright_wires_under_a_white_belly(self):
        """Where the fabric turns down, the edges of its strands that face the lamp by themselves lie in its shade."""
        self.r.set_scene(Toy(_white_ball()).build(), floor=False, ao_dirs=24)
        lum = np.asarray(self.r.render(0, 2, fit=1.0).convert("RGB")).astype(float) @ [0.3, 0.59, 0.11]
        front, under = lum[150:200, 150:250], lum[284:297, 180:220]                     # (the last rounds of the ball)
        self.assertLess(np.percentile(under, 95), 0.82 * np.median(front))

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

    def test_black_floss_is_black(self):
        """The palettes' black is a violet grey: a nose in it is as black as the yarn of the same colour."""
        spec = {"name": "muzzle", "colours": {"light": "#f5e8d3", "black": "#2f2c34"},
                "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"], "colour": "light"}],
                "assembly": [{"part": "head"}],
                "face": [{"type": "satin", "on": "head", "at": {"round": 9, "az": 0}, "width_mm": 14,
                          "height_mm": 10, "shape": "oval", "colour": "black", "thickness_mm": 1.3}]}
        self.r.set_scene(Toy(spec).build(), ao_dirs=16)
        im = np.asarray(self.r.render(0, 4, fit=0.5).convert("RGB")).astype(float)
        nose = np.median(im[im.max(axis=-1) < 110], axis=0)
        self.assertLess(nose.max(), 60.0, nose)
        self.assertLess(np.ptp(nose), 7.0, nose)


class TestTable(unittest.TestCase):
    """The table a toy stands on: its shade, and the light it throws up at the toy."""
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

    def _picture(self, parts, **kw):
        self.r.set_scene(parts, ao_dirs=24, **kw)
        return np.asarray(self.r.render(0, 8, fit=1.0).convert("RGB")).astype(float)

    def test_how_much_of_the_sky_a_ball_hides(self):
        """From a spot of the table `q` radii away from where the ball touches it: (1 + q^2)^-1.5 of the light."""
        from .render import REACH
        self.r.set_scene([_smooth_ball(20.0)], ao_dirs=8)
        hidden = self.r._under
        x = ((np.arange(len(hidden)) + 0.5) / len(hidden) * 2 - 1) * self.r.radius * REACH[1] / 20.0
        q = np.hypot(x, x[:, None])
        np.testing.assert_allclose(hidden[q < 1.5], ((1 + q ** 2) ** -1.5)[q < 1.5], atol=0.06)

    def test_the_shade_grows_with_the_toy(self):
        """A toy three times as big looks the same in its picture: a small foot has a thin line of shade, a big one a wide."""
        small, big = (self._picture([_smooth_ball(r)]) for r in (20.0, 60.0))
        self.assertLess(float((np.abs(small - big).max(axis=-1) > 8).mean()), 1e-3)

    def test_the_shade_is_warm_and_falls_to_the_right(self):
        im = self._picture([_smooth_ball(20.0)])
        table = im[395, 5]
        rows = im[:, 198:203].mean(axis=1)
        line = rows[np.argmin(rows.sum(axis=1))]                       # (where they touch)
        self.assertLess(line[0], 0.45 * table[0])
        self.assertGreater(line[0] / table[0], 1.3 * line[2] / table[2])
        y = int(np.argmin(rows.sum(axis=1)))
        left, right = im[y - 14:y - 6, 40:60].mean(axis=(0, 1)), im[y - 14:y - 6, 340:360].mean(axis=(0, 1))
        self.assertLess(right.sum(), 0.93 * left.sum())
        np.testing.assert_allclose(im[395], np.tile(table, (400, 1)), atol=4.0)     # (none of it in front of the picture)

    def test_what_stands_on_a_saucer_is_not_in_the_dark_under_it(self):
        """The bottom of a cup was brown up to its third round: to what stands on a flat thing that is the table."""
        ball, plate = _smooth_ball(20.0), _smooth_ball(20.0)
        plate["V"] = plate["V"] * [1.8, 0.05, 1.8]
        ball["V"] = ball["V"] - [0.0, ball["V"][:, 1].min() - plate["V"][:, 1].max(), 0.0]
        n = len(ball["V"])

        def hidden(*parts):
            self.r.set_scene(list(parts), ao_dirs=8)
            return self.r.TABLE[:n, 1].copy()

        alone, on_it = hidden(ball), hidden(ball, plate)
        self.assertLess((on_it - alone).max(), 0.25)
        under_both = self.r._under_vertices(self.r.V[:n], self.r.N[:n], self.r._under)
        self.assertGreater((under_both - on_it)[ball["V"][:, 1] < 10.0].mean(), 0.2)
        self.assertEqual(self.r._mats([ball, plate]).tolist(), [False] * n + [True] * len(plate["V"]))
        self.assertTrue(np.isfinite(hidden(plate)).all())                              # (a coaster is the whole toy)
        self.assertFalse(self.r._mats([plate]).any())

    def test_a_white_bottom_is_not_grey(self):
        """The bright table lights a white ball from below, warm the nearer to it."""
        parts = Toy(_white_ball()).build()
        on, off = (self._picture(parts, floor=f) for f in (True, False))
        front, low, air = (np.median(a, axis=(0, 1)) for a in (on[150:200, 150:250], on[276:294, 180:220], off[276:294, 180:220]))
        self.assertGreater(low[0], 0.80 * front[0])
        self.assertGreater(low[0], air[0] + 25)
        self.assertGreater(low[0] / front[0], low[2] / front[2] + 0.04)


if __name__ == "__main__":
    unittest.main()
