"""What makes a toy look like a real crocheted one: a colour per stitch, the stitch counts its strands are drawn with,
loose fibres, rubbed blush, floss and cords, garments and muzzles that lie on the toy instead of in it.

    python -m unittest amikit.test_look
"""
from __future__ import annotations
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from .fuzz import FUZZ, fibres
from .toy import BOW_TURNS, Toy, chain_mesh, floss_mesh, hex_rgb, ribbon_mesh, rubbed, yarn_strand

YARN = {"weight": "DK", "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
TOY = {
    "name": "look", "yarn": YARN,
    "colours": {"cream": "#f3e2c3", "red": "#c8423b", "blue": "#7fa8d0", "black": "#222222"},
    "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 9", "dec 6 to 18"], "colour": "cream", "end": "open",
         "stuff": "firm", "colours": [{"rounds": [8, 9], "colour": "red"}]},
        {"id": "head", "rounds": ["mr 6", "inc 6 to 42", "even 9", "dec 6 to 6"], "colour": "cream", "stuff": "firm"},
        {"id": "skirt", "rounds": ["ring 36", "inc 6 to 60", "even 4"], "colour": "blue", "end": "open",
         "stuff": "none"},
        {"id": "leg", "rounds": ["mr 6", "12", "even 6"], "colour": "cream", "end": "open", "stuff": "firm"},
    ],
    "assembly": [
        {"part": "body", "axis": [0, 1, 0]},
        {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 4},
        {"part": "skirt", "on": "body", "around": True, "at": {"round": 12}, "dir": [0, -1, 0]},
        {"part": "leg", "on": "body", "at": {"round": 5, "az": 35}, "dir": [0.25, -0.2, 1], "mirror": True},
    ],
    "face": [
        {"type": "safety_eye", "on": "head", "at": {"round": 12, "az": 28}, "size_mm": 9, "mirror": True},
        {"type": "blush", "on": "head", "at": {"round": 14, "az": 45}, "size_mm": 10, "mirror": True},
        {"type": "stitch", "on": "head", "colour": "black", "points": [[15, -8], [16, 0], [15, 8]]},
    ],
}


def _arc(n=40, r=20.0):
    """A path over the top of a ball, with its normals."""
    a = np.linspace(-0.8, 0.8, n)
    N = np.stack([np.sin(a), np.zeros(n), np.cos(a)], 1)
    return r * N, N


class Stitches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = Toy(TOY)
        cls.parts = {p["name"]: p for p in cls.toy.build(ku=6, kv=5)}

    def test_every_vertex_knows_the_counts_round_it(self):
        body, counts = self.parts["body"], [6, 12, 18, 24, 30, 36] + [36] * 9 + [30, 24, 18]
        for b, n in enumerate(counts):
            cnt = body["CNT"][body["ROW"] == b]
            self.assertTrue(len(cnt))
            below = counts[b - 1] if b else -2.0                    # (a magic ring has no edge)
            above = counts[b + 1] if b + 1 < len(counts) else -1.0  # (an open edge shows its loops)
            np.testing.assert_allclose(np.unique(cnt, axis=0), [[b, below, n, above]])

    def test_a_stitch_has_one_colour(self):
        chart = self.parts["body"]["CHART"]
        self.assertEqual([len(r) for r in chart], [6, 12, 18, 24, 30, 36] + [36] * 9 + [30, 24, 18])
        for b, row in enumerate(chart, 1):
            want = hex_rgb("#c8423b" if b in (8, 9) else "#f3e2c3")
            np.testing.assert_allclose(row, np.tile(want, (len(row), 1)), atol=1e-6)

    def test_an_eye_sits_in_its_own_shade(self):
        head, eye = self.parts["head"], next(p for p in self.parts.values() if p.get("EYE"))
        E = eye["V"][:eye["EYE"]["n_dome"]]
        r = np.linalg.norm(E - E.mean(0), axis=1).max()
        d = np.linalg.norm(head["V"][:, None] - E[None, ::7], axis=2).min(1) / r
        dark = (head["C"] / head["C0"]).mean(1)
        self.assertLess(dark[d < 0.08].mean(), 0.85)
        self.assertGreater(dark[(d > 1.0) & (d < 1.4) & (head["V"][:, 1] > E[:, 1].max())].mean(), 0.97)


class Fuzz(unittest.TestCase):
    """The yarn's loose fibres: a soft halo close to the fabric, and never a hair across an eye."""

    @classmethod
    def setUpClass(cls):
        parts = {p["name"]: p for p in Toy(TOY).build(ku=4, kv=3)}
        cls.head, cls.eye = parts["head"], next(p for p in parts.values() if p.get("EYE"))["V"]
        cls.hairs = cls.grow(cls.eye)

    @classmethod
    def grow(cls, clear=None, N=None):
        h = cls.head
        return fibres(h["V"], h["NB"] if N is None else N, h["C"], np.ones(len(h["V"])), h["F"], YARN["round_mm"],
                      clear=clear)

    def test_they_stay_by_the_fabric(self):
        d = cKDTree(self.head["V"]).query(self.hairs["P"])[0] / YARN["round_mm"]
        self.assertLess(d.mean(), 0.25)
        self.assertLess(d.max(), 1.6 * FUZZ["cotton"]["LENGTH"] * FUZZ["cotton"]["LONG_X"])

    def test_none_crosses_an_eye(self):
        def nearest(h):
            return float(cKDTree(self.eye).query(h["P"])[0].min()) / YARN["round_mm"]
        self.assertLess(nearest(self.grow()), 0.5 * FUZZ["cotton"]["CLEAR"])
        self.assertGreater(nearest(self.hairs), FUZZ["cotton"]["CLEAR"] - 1e-3)

    def test_a_single_fibre_of_black_yarn_is_grey(self):
        """One hair lets light through: without it the black fabric of a panda's ear looks like leather."""
        def grown(colour):
            h = self.head
            C = np.tile(np.float32(hex_rgb(colour)), (len(h["V"]), 1))
            return fibres(h["V"], h["NB"], C, np.ones(len(h["V"])), h["F"], YARN["round_mm"])["C"].max(axis=1)
        self.assertGreater(np.median(grown("#101010")), max(hex_rgb("#101010")) + 0.08)
        self.assertAlmostEqual(float(np.median(grown("#8a5a35"))), max(hex_rgb("#8a5a35")), delta=0.02)

    def test_the_same_toy_has_the_same_ones(self):
        np.testing.assert_array_equal(self.grow(self.eye)["P"], self.hairs["P"])

    def test_a_point_without_a_normal_grows_none(self):
        N = self.head["NB"].copy()
        N[::2] = 0.0
        h = self.grow(N=N)
        self.assertTrue(all(np.isfinite(h[k]).all() for k in ("P", "T", "N", "C")))
        self.assertIsNone(self.grow(N=np.zeros_like(N)))


class Muzzle(unittest.TestCase):
    def test_no_slit_between_its_rim_and_its_front(self):
        """A shallow cup on a rounder head: its wall lies on the head instead of dipping into it."""
        toy = Toy({
            "name": "muzzle", "yarn": YARN, "colours": {"tan": "#b98a5a", "cream": "#f3e2c3"},
            "parts": [
                {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 4",
                                          "dec 6 to 48 every 2", "dec 6 to 6"], "colour": "tan", "stuff": "firm"},
                {"id": "muzzle", "rounds": ["ch 6", "18", "24", "even 2"], "colour": "cream", "end": "open",
                 "stuff": "light"},
            ],
            "assembly": [
                {"part": "head", "axis": [0, 1, 0]},
                {"part": "muzzle", "on": "head", "at": {"round": 15.0, "az": 0}, "dir": [0, -0.12, 1], "sink": 1},
            ]})
        inst, head = toy.inst["muzzle"], toy.inst["head"]
        T, TH = np.meshgrid(np.linspace(0.0, inst.p.M - 1.0, 24), np.linspace(0, 2 * np.pi, 48), indexing="ij")

        def over():
            """How far its wall stands proud of the head, all round and up to a round from its rim."""
            return head.signed_distance(inst.base(T, TH).reshape(-1, 3))[0]
        self.assertGreater(float(over().min()), 0.3 * inst.p.thick)
        inst.dips = None
        inst.invalidate()
        self.assertLess(float(over().min()), 0.0)


class Bow(unittest.TestCase):
    """A strip of rows gathered in the middle and wrapped with yarn: two soft loops, not a sticker."""

    @classmethod
    def setUpClass(cls):
        spec = copy.deepcopy(TOY)
        spec["parts"].append({"id": "bow", "colour": "red", "flat": {"width_st": 9, "rows": 5}, "pinch": 0.7})
        spec["parts"].append({"id": "patch", "colour": "red", "flat": {"width_st": 9, "rows": 5}})
        spec["assembly"].append({"part": "bow", "on": "body", "at": {"round": 13, "az": 0}, "lift": 1})
        spec["assembly"].append({"part": "patch", "on": "body", "at": {"round": 13, "az": 180}, "lift": 1,
                                 "conform": True})
        cls.toy = Toy(spec)
        cls.parts = cls.toy.build(ku=4, kv=3)
        cls.by = {p["name"]: p for p in cls.parts}

    def off(self, name, stitch, row):
        """How far the strip's front stands off the body, mm, at a place of its own grid."""
        m = self.by[name]
        front = slice(0, len(m["V"]) // 2)
        at = int(np.argmin(np.abs(m["UV"][front] - [stitch, row]).sum(1)))
        return float(self.toy.inst["body"].signed_distance(m["V"][front][at][None])[0][0])

    def test_its_loops_are_puffed_and_its_middle_is_gathered(self):
        for stitch in (2.5, 6.5):
            bow, patch = (self.off(name, stitch, 2.5) - self.off(name, stitch, 0.5) for name in ("bow", "patch"))
            self.assertGreater(bow, patch + 2.0)
        bow = self.by["bow"]["V"]
        x = bow[:, 0] - bow[:, 0].mean()
        knot, loop = bow[np.abs(x) < 1.0], bow[np.abs(np.abs(x) - 0.6 * x.max()) < 1.0]
        self.assertLess(np.ptp(knot[:, 1]), 0.6 * np.ptp(loop[:, 1]))

    def test_yarn_is_wrapped_round_the_knot(self):
        wraps = [p for p in self.parts if p["name"] == "wrap@bow"]
        self.assertEqual(len(wraps), BOW_TURNS)
        self.assertFalse([p for p in self.parts if p["name"] == "wrap@patch"])
        mid = np.vstack([w["V"] for w in wraps])
        self.assertLess(abs(mid[:, 0].mean() - self.by["bow"]["V"][:, 0].mean()), 0.5)

    def test_a_puffy_one_is_drawn_in_too(self):
        """Crocheted in the round, it is wound tightly in the middle as well: left as wide as its stitches it was a barrel."""
        spec = copy.deepcopy(TOY)
        spec["parts"].append({"id": "tie", "colour": "red", "stuff": "light", "flatten": 0.35,
                              "rounds": ["mr 6", "12", "even 1", "9", "6", "9", "12", "even 1", "6"]})
        spec["assembly"].append({"part": "tie", "on": "body", "at": {"round": 13, "az": 0}, "across": True, "sink": 1.5})
        parts = Toy(spec).build(ku=4, kv=3)
        tie = next(p["V"] for p in parts if p["name"] == "tie")
        knot = np.vstack([p["V"] for p in parts if p["name"] == "wrap@tie"])
        self.assertLess(np.ptp(knot[:, 1]), 0.62 * np.ptp(tie[:, 1]))
        self.assertGreater(np.ptp(knot[:, 1]), 0.9 * np.ptp(knot[:, 2]))                 # (a round bundle)

    def test_it_lies_on_the_toy(self):
        self.assertFalse([f for f in self.toy.flags if "bow" in f and "floats" in f])

    def test_the_viewer_switches_the_wraps_with_the_bow(self):
        from .pattern_text import pattern_model
        groups = pattern_model(self.toy)["groups"]
        self.assertTrue(any({"bow", "wrap@bow"} <= set(g["instances"]) for g in groups), groups)


class Garments(unittest.TestCase):
    """A garment is laid on the toy: over what is under it, as one piece of fabric."""

    @staticmethod
    def _inside(toy, garment, piece):
        i = toy.inst[garment]
        T, TH = np.meshgrid(np.linspace(0, i.p.M, 40), np.linspace(0, 2 * np.pi, 120, endpoint=False), indexing="ij")
        return float(toy.inst[piece].signed_distance(i.base(T, TH).reshape(-1, 3))[0].min())

    def test_a_skirt_lies_on_the_body(self):
        self.assertGreater(self._inside(Toy(TOY), "skirt", "body"), 0.5)

    def test_a_collar_goes_over_the_arms_and_stays_out_of_the_body(self):
        toy = copy.deepcopy(TOY)
        toy["parts"][2] = {"id": "collar", "rounds": ["ring 24", "inc 6 to 36", "even 2"], "colour": "blue",
                           "end": "open", "stuff": "none"}
        toy["parts"].append({"id": "arm", "rounds": ["mr 6", "12", "even 7"], "colour": "cream", "end": "open",
                             "stuff": "firm"})
        toy["assembly"][2] = {"part": "collar", "on": "body", "around": True, "at": {"round": 16}, "dir": [0, -1, 0]}
        toy["assembly"].append({"part": "arm", "on": "body", "at": {"round": 14, "az": 80}, "dir": [0.6, -0.8, 0.1],
                                "mirror": True})
        # (the arms pushed it 2.6 mm into the body)
        self.assertGreater(self._inside(Toy(toy), "collar", "body"), 0.0)

    KING = {"name": "king", "yarn": YARN, "colours": {"main": "#a8a8b0", "cape": "#c0242c", "trim": "#ffffff"},
            "parts": [
                {"id": "body", "colour": "main", "end": "open",
                 "rounds": ["mr 6", "inc 6 to 48", "blo 48", "even 5", "42", "even 3", "36"]},
                {"id": "head", "colour": "main", "rounds": ["mr 6", "inc 6 to 60", "even 4", "dec 6 to 6"]},
                {"id": "cape", "colour": "cape", "motif": {"kind": "half_circle", "rows": 14},
                 "colours": [{"rounds": [13, 14], "colour": "trim"}]}],
            "assembly": [
                {"part": "body", "axis": [0, 1, 0]},
                {"part": "head", "on": "body", "at": {"round": "end"}, "dir": [0, 1, 0], "sink": 14, "sink_dir": "axis"},
                {"part": "cape", "on": "body", "at": {"round": 19, "az": 180}, "applique": True, "drape": True,
                 "drape_over": True, "thick": 1.0}]}

    def test_a_cape_hangs_with_its_curve_down(self):
        """The head sunk in the body bent the body's last rounds outward: they faced down, and so did the cape's top."""
        toy = Toy(copy.deepcopy(self.KING))
        cape = next(m for m in toy.build(ku=3, kv=3) if m["name"] == "cape")
        trim = np.asarray(cape["C"], float).min(1) > 0.5
        neck = float(toy.inst["body"].base(np.array([toy.inst["body"].p.M - 0.1]), np.array([0.0]))[0, 1])
        back = (np.abs(cape["V"][:, 0]) < 12.0) & (cape["V"][:, 1] < neck - 4.0)
        self.assertTrue((back & trim).any(), "its trim is under the head")
        self.assertLess(cape["V"][back & trim][:, 1].max(), cape["V"][back & ~trim][:, 1].min() + 4.0)
        self.assertLess(float(toy.inst["cape"].R[2, 2]), -0.7, "it lies on the back")

    def test_a_cape_hangs_by_its_straight_edge(self):
        """With its middle at the neck half of it was inside the head: it covered half of the back, and the pattern had
        the reader sew it there."""
        toy = Toy(copy.deepcopy(self.KING))
        cape, body = toy.inst["cape"], toy.inst["body"]
        seat = next(e for e in toy.entries if e["part"] == "cape")["at"]
        self.assertLess(seat["round"], 16.5)
        T, TH = np.meshgrid(np.linspace(0.1, cape.p.M - 0.1, 40), np.linspace(0, 2 * np.pi, 96, endpoint=False), indexing="ij")
        on = cape._drape_past(cape.p.flat_points_m(T, TH, mirror=cape.mirror)[0].reshape(-1)) == 0
        y = cape.base(T, TH).reshape(-1, 3)[on][:, 1]
        self.assertLess(float(y.min()), 0.35 * float(y.max()), "down to the lower back")
        self.assertGreater(float(y.min()), 4.0, "and not under the toy")
        # the round it states gives the same toy
        spec = copy.deepcopy(self.KING)
        spec["assembly"][2]["at"] = dict(seat)
        again = Toy(spec)
        self.assertEqual(next(e for e in again.entries if e["part"] == "cape")["at"], seat)
        self.assertLess(float(np.abs(again.inst["cape"].base(T, TH) - cape.base(T, TH)).max()), 1e-6)

    def test_a_cape_longer_than_the_back_goes_in_under_the_head(self):
        """Its rows past the body's end lay on one another round the neck and came through each other."""
        toy = Toy(copy.deepcopy(self.KING))
        cape, body = toy.inst["cape"], toy.inst["body"]
        T, TH = np.meshgrid(np.linspace(0.1, cape.p.M - 0.1, 40), np.linspace(0, 2 * np.pi, 96, endpoint=False), indexing="ij")
        past = cape._drape_past(cape.p.flat_points_m(T, TH, mirror=cape.mirror)[0].reshape(-1))
        self.assertGreater(float(past.max()), 8.0, "it is longer than the back")
        ring = body.base(np.full(24, body.p.M - 0.02), 2 * np.pi * np.arange(24) / 24)
        off = np.linalg.norm(cape.base(T, TH).reshape(-1, 3) - ring.mean(0), axis=1)
        for a, b in ((2.0, 4.0), (6.0, 8.0)):
            m = (past > a) & (past < b)
            self.assertLess(float(off[m].max()), float(off[past == 0].min()) + 3.0 - a, f"{a:g}-{b:g} mm past the end")

    def test_a_slipper_does_not_pull_the_hem_beside_it(self):
        gown = {
            "name": "gown", "yarn": YARN, "colours": TOY["colours"],
            "parts": [
                {"id": "body", "rounds": ["mr 6", "inc 6 to 48", "blo 48", "even 4", "dec 6 to 36 every 2"],
                 "colour": "red", "end": "open", "stuff": "firm"},
                {"id": "hem", "rounds": ["ring 48", "54", "60", "even 1"], "colour": "red", "end": "open",
                 "stuff": "none"},
                {"id": "boot", "rounds": ["ch 3", "inc 6 to 18", "even 2", "15"], "oval_axis": "front",
                 "colour": "blue", "end": "open", "stuff": "firm"},
            ],
            "assembly": [
                {"part": "body", "axis": [0, 1, 0]},
                {"part": "hem", "on": "body", "at": {"round": 9}, "around": True},
                {"part": "boot", "on": "body", "at": {"round": 5, "az": 28}, "dir": [0.2, 0.15, 1], "mirror": True},
            ],
            "face": [],
        }
        bare = copy.deepcopy(gown)
        bare["assembly"].pop()
        T, TH = np.meshgrid(np.linspace(0, 4, 17), np.radians(np.arange(60, 121, 4)), indexing="ij")
        with_, without = (Toy(t).inst["hem"].base(T, TH) for t in (gown, bare))
        off = with_ - without
        # (the toy with slippers may stand higher)
        self.assertLess(float(np.linalg.norm(off - np.median(off, axis=(0, 1)), axis=2).max()), 0.5)

    def test_a_laid_ring_keeps_its_rounds_apart(self):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        P0 = np.stack([np.stack([20 * np.cos(a), np.full(48, -3.6 * k), 20 * np.sin(a)], 1) for k in range(6)])
        P = P0.copy()
        P[2, :12] *= 1.5                                            # one round pushed out over something
        for _ in range(8):
            P = Toy._keep_fabric(P, P0)
        h = np.linalg.norm(np.diff(P, axis=0), axis=2)
        self.assertGreater(h.min(), 0.8 * 3.6)
        self.assertLess(h.max(), 1.35 * 3.6)


class Blush(unittest.TestCase):
    def test_reads_pink_on_every_yarn(self):
        pink = hex_rgb("#f59d93")
        for yarn in ("#8cc084", "#7fa8d0", "#f3e2c3", "#e0862f", "#7a4e2e"):
            out = rubbed(hex_rgb(yarn)[None], pink, np.array([[0.8]]))[0]
            self.assertEqual(int(np.argmax(out)), 0, yarn)
            # (brown would be as green as it is red)
            self.assertGreater(out[0] - out[1], 0.12, yarn)

    def test_nothing_rubbed_changes_nothing(self):
        yarn = np.random.default_rng(1).random((5, 3))
        np.testing.assert_allclose(rubbed(yarn, hex_rgb("#f59d93"), np.zeros((5, 1))), yarn)

    def test_thins_out_without_an_edge(self):
        head = {p["name"]: p for p in Toy(TOY).build(ku=6, kv=5)}["head"]
        a = np.sort(head["TINT"][:, 3])
        self.assertGreater(a[-1], 0.3)
        # every strength between none and full is there: no step
        self.assertLess(np.diff(a[a > 0]).max(), 0.12)

    def test_a_dark_marking_takes_little_of_it(self):
        """(it was a red bruise on a raccoon's mask); a coat that is dark all over is rubbed as any other"""
        def cheeks(colour, *zones):
            spec = copy.deepcopy(TOY)
            next(p for p in spec["parts"] if p["id"] == "head").update(colour=colour, colours=list(zones))
            m = {p["name"]: p for p in Toy(spec).build(ku=4, kv=3)}["head"]
            return [m["TINT"][side * m["V"][:, 0] > 1, 3].max() for side in (1, -1)]

        light, plain = cheeks("cream")
        self.assertAlmostEqual(light, plain, delta=0.03)
        masked, bare = cheeks("cream", {"rounds": [1, 99], "az": [0, 180], "colour": "black"})
        self.assertAlmostEqual(bare, plain, delta=0.03)
        self.assertLess(masked, 0.4 * plain)
        self.assertGreater(min(cheeks("black")), 0.9 * plain)


class Strands(unittest.TestCase):
    def _outward(self, m, P):
        """Every triangle faces away from the path it was wound round."""
        c = m["V"][m["F"]].mean(1)
        e = m["V"][m["F"]]
        n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])
        near = P[np.linalg.norm(c[:, None] - P[None], axis=2).argmin(1)]
        big = np.linalg.norm(n, axis=1) > 1e-3
        self.assertGreater((np.einsum("ij,ij->i", n, c - near)[big] > 0).mean(), 0.97)

    def test_a_chain_has_whole_links(self):
        P, N = _arc()
        m = chain_mesh(P, N, 1.4, 3.2)
        links = m["UV"][:, 1].max()
        self.assertEqual(links, round(links))
        self.assertAlmostEqual(links, 32.0 / 3.2, delta=1)
        self._outward(m, P)

    def test_floss_goes_into_the_fabric_at_its_ends(self):
        P, N = _arc()
        m = floss_mesh(P, N, 0.65)
        height = np.linalg.norm(m["V"], axis=1).reshape(-1, 13).mean(1) - 20.0
        self.assertLess(max(height[0], height[-1]), -0.6)
        self.assertAlmostEqual(height[len(height) // 2], 0.0, delta=0.05)
        self._outward(m, P)

    def test_a_line_goes_over_the_patch_it_is_drawn_on(self):
        """(a panda's closed eyes lay under its eye patches)"""
        spec = copy.deepcopy(TOY)
        spec["parts"].append({"id": "patch", "rounds": ["mr 6", "inc 6 to 18"], "colour": "black", "end": "open", "stuff": "none"})
        spec["assembly"].append({"part": "patch", "on": "head", "at": {"round": 12, "az": 28}, "applique": True, "mirror": True})
        lid = {"type": "stitch", "on": "head", "colour": "cream", "thickness_mm": 1.8, "mirror": True,
               "points": [[11.7, 17], [12.3, 28], [11.7, 39]]}
        spec["face"] = [lid, {**lid, "points": [[14, 4], [14.2, 12], [14, 20]]}]
        parts = Toy(spec).build(ku=4, kv=3)
        out = np.array([0.0, 0.0, 1.0])
        patch = next(p for p in parts if p["name"] == "patch_L")
        over, beside = (p for p in parts if p["name"] == "thread@head" and p["V"][:, 0].mean() > 0)
        middle = over["V"][abs(over["V"][:, 0] - over["V"][:, 0].mean()) < 3]
        near = patch["V"][np.linalg.norm(patch["V"][:, None] - middle[None], axis=2).min(axis=1) < 2.0]
        self.assertGreater((middle @ out).max(), (near @ out).max() + 0.4)
        # (one that only runs in under the edge of a patch stays on the piece it is drawn on)
        alone = Toy({**spec, "face": [spec["face"][1]], "assembly": spec["assembly"][:-1]}).build(ku=4, kv=3)
        alone = next(p for p in alone if p["name"] == "thread@head" and p["V"][:, 0].mean() > 0)
        self.assertLess(np.linalg.norm(alone["V"] - beside["V"], axis=1).max(), 0.6)
        # (a flower is sewn on last, over a brow it covers)
        brow = {**lid, "points": [[12.7, 20], [13.3, 28], [12.7, 36]]}
        spec["parts"][-1] = {"id": "patch", "motif": {"kind": "lobed", "lobes": 5, "tall": "tr", "stitches": 5}, "colour": "red"}
        spec["assembly"][-1]["at"] = {"round": 11, "az": 28}
        covered, plain = (next(p for p in Toy({**spec, "face": [brow], "assembly": a}).build(ku=4, kv=3)
                               if p["name"] == "thread@head" and p["V"][:, 0].mean() > 0)
                          for a in (spec["assembly"], spec["assembly"][:-1]))
        self.assertLess((covered["V"] @ out).max(), (plain["V"] @ out).max())

    def test_a_loose_strand_is_marked_by_its_radius(self):
        P, N = _arc()
        m = yarn_strand(P, N, 0.9)
        np.testing.assert_allclose(m["AMP"], -0.9)
        self._outward(m, P)

    def test_a_ribbon_has_its_rows_on_both_faces(self):
        P, N = _arc()
        m = ribbon_mesh(P, N, 10.8, 1.6)
        row = m["UV"][:-2, 1].reshape(-1, 2, 9)                     # (along it, front or back, across it)
        np.testing.assert_allclose(row.min(axis=2), 0.0, atol=1e-9)
        np.testing.assert_allclose(row.max(axis=2), 3.0)

    def test_cords_show_their_stitches_in_plain_colours(self):
        """The grooves go into the GLB's colours, for a viewer that draws no yarn: enough points for every stitch."""
        P, N = _arc()
        # (mesh, which of its coordinates runs along the cord, stitches along it)
        for m, along, stitches in ((chain_mesh(P, N, 1.4, 3.2), 1, 10), (ribbon_mesh(P, N, 10.8, 1.6), 0, 8)):
            self.assertLess(m["H"].min(), 0.40)
            self.assertGreater(m["H"].max(), 0.80)
            self.assertGreaterEqual(len(np.unique(m["UV"][:, along].round(6))), 5 * stitches)


if __name__ == "__main__":
    unittest.main()
