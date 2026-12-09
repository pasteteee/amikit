"""v6 smooth organic geometry: baby-cheeked heads, pillow muzzles, soft ear tips, smooth horns, cushion noses.

    python -m pytest amikit/test_smooth.py -q
"""
import copy
import unittest

import numpy as np

from . import presets
from .piece import PieceDef
from .rounds import counts, expand
from .toy import satin_half

YARN = {"stitch_mm": 3.8, "round_mm": 3.6, "thickness_mm": 1.8}


def _dims(steps, **kw):
    p = PieceDef("p", {"rounds": steps, **kw}, YARN)
    r, z = np.asarray(p.rb), np.asarray(p.zb)
    return p, r, z


class PlushHead(unittest.TestCase):
    def test_rounds_are_valid_and_keep_the_asked_size(self):
        for M, ch, n in ((54, 0, None), (60, 0, 31), (64, 8, 26), (50, 7, 25), (54, 3, 25), (36, 0, None)):
            st = presets.plush_head_rounds(M, chain=ch, rounds=n)
            c = counts(st)
            expand(st)
            self.assertEqual(max(c), M if not ch else 2 * ch + 6 * round((M - 2 * ch) / 6))
            if n:
                self.assertEqual(len(c), n, st)
            self.assertTrue(all(abs(b - a) <= 6 for a, b in zip(c, c[1:])), st)

    def test_widest_round_sits_low_and_head_is_not_tall(self):
        sym = ["mr 6", "inc 6 to 60", "even 10", "dec 6 to 6"]
        new = presets.plush_head_rounds(60, rounds=len(counts(sym)))
        for st, lo, hi in ((sym, 0.42, 0.56), (new, 0.56, 0.72)):
            _, r, z = _dims(st)
            at = (z[int(np.argmax(r))] - z.min()) / (z.max() - z.min())
            self.assertTrue(lo <= at <= hi, (st, at))
        _, r, z = _dims(presets.plush_head_rounds(54))
        self.assertGreaterEqual(2 * r.max() / (z.max() - z.min()), 1.0)       # width >= height
        # the forehead is narrower than the cheeks at the same distance from the widest round
        c = counts(new)
        i = c.index(max(c))
        self.assertLess(c[i - 3], c[i])

    def test_cheeks_zero_is_the_plain_head_and_the_preset_opts_in(self):
        self.assertEqual(presets.plush_head_rounds(54, cheeks=0)[1], "inc 6 to 54")
        base = {"parts": [{"id": "head", "preset": "cute_head", "max": 54}], "assembly": []}
        self.assertEqual(presets.expand(copy.deepcopy(base))["parts"][0]["rounds"], presets.head_rounds(54))
        ck = {"parts": [{"id": "head", "preset": "cute_head", "max": 54, "cheeks": 0.6}], "assembly": []}
        got = presets.expand(ck)["parts"][0]
        self.assertEqual(got["rounds"], presets.plush_head_rounds(54, cheeks=0.6))
        self.assertNotIn("cheeks", got)
        ob = presets.plush_head_rounds(54, oblate=0.8)
        self.assertLess(len(counts(ob)), len(counts(presets.plush_head_rounds(54))))


class TracedMuzzle(unittest.TestCase):
    """A muzzle whose rounds follow a snout outline measured off a concept (depth behind the tip -> half height)."""
    BULLET = [[0, 2.1], [1, 3.8], [2, 5.2], [3, 5.9], [4, 7.2], [5, 8.3], [6, 9.0], [7, 9.4], [8, 10.0], [9, 10.3],
              [10, 10.4], [12, 10.8], [14, 11.1], [16, 11.5]]
    CONE = [[s, 1.0 + 0.6 * s] for s in range(0, 17)]

    def test_the_outline_is_walked_along_its_surface(self):
        sp = presets.snout_profile(self.CONE)
        self.assertAlmostEqual(sp["half_mm"], 10.6, places=2)
        self.assertAlmostEqual(sp["arc_mm"], 1.0 + 16 * (1 + 0.36) ** 0.5, places=1)     # the tip's flat end + the side
        us, rs = zip(*sp["profile"])
        self.assertEqual((us[0], us[-1], rs[-1]), (0.0, 1.0, 1.0))
        self.assertTrue(all(b >= a for a, b in zip(rs, rs[1:])))
        self.assertIsNone(presets.snout_profile([[0, 1], [1, 2]]))

    def test_the_rounds_follow_the_form(self):
        bullet, cone = (presets.snout_profile(c)["profile"] for c in (self.BULLET, self.CONE))
        for ch, w, n in ((3, 20, 6), (4, 26, 7), (5, 28, 6)):
            cb, cc = counts(presets.snout_rounds(w, n, ch, profile=bullet)), counts(presets.snout_rounds(w, n, ch, profile=cone))
            for c in (cb, cc):
                expand(presets.snout_rounds(w, n, ch, profile=bullet))
                self.assertEqual((len(c), c[0], c[-1]), (n, 2 * ch, w))
                d = [b - a for a, b in zip(c, c[1:])]
                self.assertTrue(all(0 <= x <= 6 for x in d), c)                       # real crochet: no ruffle
            # a cushion is plumper than a cone of the same size half way along
            self.assertGreater(cb[n // 2], cc[n // 2])

    def test_a_longer_snout_keeps_its_form(self):
        prof = presets.snout_profile(self.BULLET)["profile"]
        short = counts(presets.snout_rounds(20, 6, 3, profile=prof, span=6))
        long_ = counts(presets.snout_rounds(20, 9, 3, profile=prof, span=6))
        self.assertEqual(long_[:5], short[:5])                    # the same tip ...
        self.assertEqual(long_[5:], [20] * 4)                     # ... and straight rounds, not a thinner cone

    def test_a_resize_keeps_the_measured_form(self):
        prof = presets.snout_profile(self.BULLET)["profile"]
        part = {"rounds": presets.snout_rounds(20, 6, 3, profile=prof), "soft": {"form": "muzzle", "w": 20,
                                                                              "profile": prof, "span": 6}}
        part["rounds"] = ["ch 3", "10", "12", "14", "16", "18", "20", "22", "24"]          # (an edit's plain resample)
        self.assertTrue(presets.reshape(part, 1.2))
        c = counts(part["rounds"])
        self.assertEqual((len(c), c[-1]), (9, 24))
        self.assertEqual(part["soft"]["profile"], prof)
        self.assertEqual(c, counts(presets.snout_rounds(24, 9, 3, profile=prof, span=6)))


class NoseOverTheTip(unittest.TestCase):
    """An embroidered nose is measured ALONG the surface it is worked over (a muzzle's tip is strongly curved)."""

    def test_a_drawing_is_wrapped_round_a_ball(self):
        from amikit.toy import Toy
        R = 8.0
        rng = np.random.default_rng(1)
        V = rng.normal(size=(60000, 3))
        V = R * V / np.linalg.norm(V, axis=1, keepdims=True)
        P, n = np.array([0.0, 0.0, R]), np.array([0.0, 0.0, 1.0])
        xs = np.array([0.0, 4.0, 8.0, 0.0, 0.0])
        ys = np.array([0.0, 0.0, 0.0, -6.0, 6.0])
        pts, nn = Toy._wrap_drawing(None, {"V": V}, P, n, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), xs, ys)
        self.assertTrue(np.allclose(np.linalg.norm(pts, axis=1), R, atol=0.35))            # on the ball
        arc = R * np.arccos(np.clip(pts @ n / R, -1, 1))
        self.assertTrue(np.allclose(arc, np.hypot(xs, ys), atol=0.6), arc)                 # as far as drawn
        # (projected flat along n, the 8 mm point would sit at the ball's equator: 12.6 mm of surface away)
        self.assertTrue(np.all(np.einsum("ij,ij->i", nn, pts / R) > 0.9))                  # the surface's own normals


class ArrowTailTip(unittest.TestCase):
    SPEC = {"yarn": {"stitch_mm": 3.8, "round_mm": 3.4}, "colours": {"main": "#9fd3bf"},
            "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 8", "dec 6 to 6"], "colour": "main",
                       "end": "closed", "stuff": "firm"},
                      {"id": "tail", "rounds": ["mr 6", "9", "even 3", "12", "even 6"], "colour": "main", "end": "open",
                       "stuff": "light", "tip": {"kind": "arrow"}}],
            "assembly": [{"part": "body"}, {"part": "tail", "on": "body", "at": {"round": 4, "az": 180},
                                            "dir": [0, 0, -1]}]}

    def test_an_arrow_is_a_small_triangle_sewn_by_its_chain(self):
        import copy
        out = presets.expand(copy.deepcopy(self.SPEC))
        tip = next(p for p in out["parts"] if p["id"] == "tail_tip")
        self.assertEqual(tip["motif"], {"kind": "triangle", "width": 5, "every": 2, "sew": "base"})
        ent = next(e for e in out["assembly"] if e.get("part") == "tail_tip")
        self.assertEqual((ent["on"], ent["at"], ent["attach"]), ("tail", {"round": "start"}, "edge"))
        self.assertNotIn("tip", next(p for p in out["parts"] if p["id"] == "tail"))

    def test_the_arrow_builds_and_stands_past_the_tails_end(self):
        import copy
        from amikit.toy import Toy
        toy = Toy(copy.deepcopy(self.SPEC))
        toy.build() if hasattr(toy, "build") else None
        self.assertIn("tail_tip", toy.inst)


class SideKnot(unittest.TestCase):
    """A bandana tied at the side of the neck: a small knot with two short tips beside it (a kerchief's corners),
    not a ball with two long strings down the flank."""

    def _toy(self, pos):
        from .test_merged_geometry import _m
        from .toy import Toy
        spec = _m("corgi_bandana_preset")
        next(p for p in spec["parts"] if p["id"] == "bandana")["tie_pos"] = pos
        return Toy(spec)

    def test_side_ends_are_short_and_do_not_hang(self):
        side, back = self._toy("side"), self._toy("back")
        self.assertEqual(side.flags, [])
        ch = lambda t: int(next(p for p in t.spec["parts"] if p["id"] == "bandana_tie")["motif"]["chain"])
        self.assertEqual(ch(side), presets.BANDANA_TIE_SIDE_CH)
        self.assertLess(ch(side), ch(back))
        K = side.inst["bandana_knot"].samples(per_round=3, per_stitch=1.0)[0]
        c, top = K.mean(0), float(K[:, 1].max())
        for nm in ("bandana_tie", "bandana_tie2"):
            T = side.inst[nm].samples(per_round=3, per_stitch=1.0)[0]
            self.assertLess(float(np.linalg.norm(T - c, axis=1).max()), 26.0, nm + " is a short tip")
            # (the long ends used to run 15 mm and more down the flank under the knot)
            self.assertGreater(float(T[:, 1].min()), float(K[:, 1].min()) - 8.0, nm + " does not hang")
            self.assertLess(float(T[:, 1].max()), top + 8.0)


class PillowMuzzle(unittest.TestCase):
    def test_tip_thins_out_and_base_flares(self):
        for w, n, ch in ((22, 9, 5), (26, 8, 4), (32, 10, 4), (14, 4, 4), (20, 5, 4), (22, 8, 3), (24, 7, 6)):
            st = presets.snout_rounds(w, n, ch)
            c = counts(st)
            expand(st)
            self.assertEqual(len(c), n, st)
            self.assertGreater(c[-1], w)                                      # the skirt runs out past the width
            self.assertLessEqual(c[-1], 1.2 * w + 1, st)                      # ... into the cheeks, not into a brim
            self.assertIn(w - 2, c)
            d = [b - a for a, b in zip(c, c[1:])]
            self.assertTrue(all(x >= 0 for x in d), st)
            # a soft cone, not a tube: never three rounds of the same count (a barrel between two grooves)
            self.assertFalse(any(a == b == 0 for a, b in zip(d, d[1:])), st)
            # the tip is a cushion (its first step the biggest), the base widens faster than the body before it
            self.assertEqual(d[0], max(d[:-2] or d), st)
            if n >= 6:
                self.assertGreater(min(d[-2:]), max(d[2:-2] or [0]) - 1, st)
                self.assertLess(c[1], 0.85 * (w - 2) + 1, st)                 # the tip is slimmer than the body

    def test_soft_cone_has_no_barrel_and_no_neck(self):
        # stuffed, the muzzle's radius grows all the way from the tip to the seam: no bulge past a later round
        # (a ball on a neck) and no straight tube
        for w, n, ch in ((22, 8, 3), (26, 8, 4), (24, 7, 6), (32, 10, 4)):
            _, r, _ = _dims(presets.snout_rounds(w, n, ch), end="open", stuff="light")
            self.assertTrue(all(b > a + 0.3 for a, b in zip(r, r[1:])), (w, n, ch, r))

    def test_soft_cone_reads_as_a_flared_rim(self):
        from .toy import default_seat
        for w, n, ch in ((22, 8, 3), (26, 8, 4), (24, 7, 6), (32, 10, 4), (22, 9, 5), (14, 5, 4)):
            p = PieceDef("p", {"rounds": presets.snout_rounds(w, n, ch), "end": "open", "stuff": "light"}, YARN)
            self.assertEqual(default_seat(p), "curve", (w, n, ch))
        for st in (["mr 6", "inc 6 to 24", "even 4"], ["mr 6", "12", "18", "24"], ["mr 5", "6", "7", "8", "9", "10"]):
            self.assertEqual(default_seat(PieceDef("p", {"rounds": st, "end": "open"}, YARN)), "mid", st)

    def test_flared_rim_is_eased_onto_a_curved_head(self):
        # sewn low on a round head with its axis level, the skirt's lower edge reaches further for the head than
        # its upper edge: it is eased on over more rounds than a straight rim (no lip folded under the muzzle)
        from .toy import Toy
        spec = {"name": "t", "yarn": dict(YARN), "colours": {"main": "#e8a05a"},
                "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 60", "even 10", "dec 6 to 6"], "colour": "main"},
                          {"id": "muzzle", "rounds": presets.snout_rounds(26, 8, 4), "colour": "main", "end": "open",
                           "stuff": "light"}],
                "assembly": [{"part": "head", "axis": [0, 1, 0]},
                             {"part": "muzzle", "on": "head", "at": {"round": 21, "az": 0}, "dir": [0, 0.05, 1]}],
                "face": []}
        toy = Toy(spec)
        mz, head = toy.inst["muzzle"], toy.inst["head"]
        span = mz.corrections[-1][1]
        self.assertGreater(span, 1.6)
        self.assertLessEqual(span, 0.45 * mz.p.N + 1e-6)
        ths = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        sd, _, _ = head.signed_distance(mz.base(np.full_like(ths, float(mz.p.N)), ths))
        self.assertLess(float(np.abs(sd + 0.25 * mz.p.w).max()), 0.6)        # the whole rim lies on the head

        self.assertEqual(counts(presets.snout_rounds(22, 9, 5, flare=False))[-1], 22)
        for w, n in ((22, 9), (22, 5), (26, 8), (32, 10)):
            once = {"rounds": presets.snout_rounds(w, n, 5), "soft": "muzzle"}
            self.assertFalse(presets.reshape(once), (w, n))                  # stable: a second pass changes nothing
            self.assertEqual(once["soft"]["w"], w)

    def test_a_short_muzzle_made_longer_keeps_its_width(self):
        from . import custom
        spec = {"name": "t", "yarn": dict(YARN), "colours": {"main": "#e8a05a"},
                "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 60", "even 10", "dec 6 to 6"], "colour": "main"},
                          {"id": "muzzle", "rounds": presets.snout_rounds(22, 5, 5), "colour": "main", "end": "open",
                           "stuff": "light", "soft": {"form": "muzzle", "w": 22}}],
                "assembly": [{"part": "head", "axis": [0, 1, 0]},
                             {"part": "muzzle", "on": "head", "at": {"round": 19, "az": 0}, "dir": [0, 0.05, 1]}],
                "face": []}
        for k in (1.4, 1.3, 0.8, 1.25):
            custom.apply_op(spec, {"op": "shape", "target": "muzzle", "length": k})
        c = counts(spec["parts"][1]["rounds"])
        self.assertEqual(c, counts(presets.snout_rounds(22, len(c), 5)))
        self.assertGreater(len(c), 5)

    def test_preset_seats_on_the_curve(self):
        spec = {"parts": [{"id": "head", "preset": "cute_head", "max": 54},
                          {"id": "muzzle", "preset": "muzzle", "max": 22, "length": 8}],
                "assembly": [{"part": "head"}, {"part": "muzzle", "on": "head", "at": {"round": 15, "az": 0}}]}
        out = presets.expand(spec)
        mz = next(p for p in out["parts"] if p["id"] == "muzzle")
        self.assertEqual(mz["end"], "open")
        self.assertEqual(len(counts(mz["rounds"])), 8)
        e = next(a for a in out["assembly"] if a.get("part") == "muzzle")
        self.assertEqual(e["seat"], "curve")


class SoftEarsAndHorns(unittest.TestCase):
    def test_soft_ear_tip_is_neither_spike_nor_paddle(self):
        for M, n in ((27, 14), (21, 10), (15, 7), (30, 16)):
            st = presets.soft_ear_rounds(M, n)
            c = counts(st)
            self.assertEqual((c[0], max(c), len(c)), (6, M, n), st)
            self.assertLess(c[1], 12)                                         # not a paddle: no 6 -> 12 jump
            # rounder than a straight-sided spike: half way down the widening rounds it is past half the width
            k = c.index(M)
            if M >= 21:
                self.assertGreaterEqual(c[k // 2], 6 + 0.5 * (M - 6) - 0.5, st)
        out = presets.expand({"parts": [{"id": "head", "preset": "cute_head", "max": 54},
                                        {"id": "ear", "preset": "ear", "kind": "upright", "max": 24}],
                              "assembly": [{"part": "head"},
                                           {"part": "ear", "on": "head", "at": {"round": 6, "az": 60}, "mirror": True}]})
        ear = next(p for p in out["parts"] if p["id"] == "ear")
        self.assertEqual((ear["stuff"], ear["cup"]), ("light", 0.78))
        self.assertEqual(next(a for a in out["assembly"] if a.get("part") == "ear")["seat"], "curve")

    def test_horn_is_a_smooth_taper(self):
        for M, n, rib in ((10, 9, False), (12, 9, True), (8, 5, False), (14, 12, False), (8, 8, True)):
            c = counts(presets.horn_rounds(M, n, rib))
            self.assertEqual((c[0], c[-1], len(c)), (5, M, n))
            self.assertTrue(all(0 <= b - a <= 2 for a, b in zip(c, c[1:])))
        # no barrels: the stuffed radius never shrinks toward the base, and no round bulges past the next
        _, r, _ = _dims(presets.horn_rounds(10, 9, False), end="open", stuff="firm")
        self.assertTrue(all(b >= a - 0.15 for a, b in zip(r[1:], r[2:])), r)


class SoftFormSurvivesResize(unittest.TestCase):
    def _spec(self):
        return {"name": "t", "yarn": dict(YARN), "colours": {"main": "#e8a05a", "cream": "#f3e8d4"},
                "parts": [{"id": "head", "rounds": presets.plush_head_rounds(60, rounds=31), "colour": "main",
                           "soft": "head"},
                          {"id": "muzzle", "rounds": presets.snout_rounds(22, 9, 5), "colour": "cream", "end": "open",
                           "stuff": "light", "soft": "muzzle"},
                          {"id": "ear", "rounds": presets.soft_ear_rounds(27, 14), "colour": "main", "end": "open",
                           "stuff": "light", "spoon": 0.36, "soft": "ear"}],
                "assembly": [{"part": "head", "axis": [0, 1, 0]},
                             {"part": "muzzle", "on": "head", "at": {"round": 19, "az": 0}, "dir": [0, 0.05, 1],
                              "seat": "curve"},
                             {"part": "ear", "on": "head", "at": {"round": 8, "az": 80}, "dir": [0.5, 1, 0],
                              "seat": "curve", "mirror": True}],
                "face": [{"type": "safety_eye", "on": "head", "at": {"round": 15, "az": 25}, "size_mm": 12,
                          "mirror": True}]}

    def test_shape_ops_keep_the_soft_forms(self):
        from . import custom
        from .toy import Toy
        spec = self._spec()
        for op in ({"op": "shape", "target": "head", "size": 1.08}, {"op": "shape", "target": "head", "length": 0.9},
                   {"op": "shape", "target": "muzzle", "length": 1.35}, {"op": "shape", "target": "ear", "length": 1.25},
                   {"op": "shape", "target": "ear", "size": 0.9}):
            custom.apply_op(spec, op)
        by = {p["id"]: p for p in spec["parts"]}
        ch, cm, ce = (counts(by[k]["rounds"]) for k in ("head", "muzzle", "ear"))
        self.assertEqual(by["head"]["rounds"], presets.plush_head_rounds(max(ch), rounds=len(ch)))
        self.assertEqual(by["ear"]["rounds"], presets.soft_ear_rounds(max(ce), len(ce)))
        self.assertGreater(cm[-1], cm[-3])                                   # the muzzle still ends in its skirt
        self.assertGreater(len(cm), 9)                                       # ... and did get longer
        self.assertTrue(all(abs(b - a) <= 6 for a, b in zip(ch, ch[1:])), ch)
        toy = Toy(spec)                                                       # builds, and the audit stays clean
        self.assertFalse([f for f in toy.flags if "unknown" in f.lower()], toy.flags)

    def test_unmarked_pieces_are_left_alone(self):
        p = {"id": "head", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"]}
        self.assertFalse(presets.reshape(p))
        self.assertEqual(p["rounds"], ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"])


class SmoothCounts(unittest.TestCase):
    def test_a_curve_is_built_by_more_rounds_not_a_crease(self):
        # a flat +6 disc that wants to stop dead at 72 (a saucer's sharp rim): the increases thin out instead
        want = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 72, 72, 72, 72, 72, 70, 66, 60]
        c = presets.smooth_counts(6, want, 72, peak=True)
        d = np.diff(c)
        self.assertEqual(max(c), 72)
        self.assertTrue(all(abs(x) <= 6 for x in d), c)
        self.assertTrue(all(abs(int(y) - int(x)) <= presets.smooth_kink(72) for x, y in zip(d, d[1:])), c)

    def test_small_pieces_may_turn_faster(self):
        self.assertGreater(presets.smooth_kink(24), presets.smooth_kink(72))
        self.assertLessEqual(presets.smooth_kink(6), 6)


class TracedBody(unittest.TestCase):
    PROFILE = [[0.0, 0.0], [0.15, 0.28], [0.3, 0.55], [0.45, 0.79], [0.6, 0.94], [0.72, 1.0], [0.85, 0.95],
               [0.93, 0.84], [1.0, 0.78]]

    def test_rounds_are_real_crochet(self):
        steps = presets.traced_body_rounds(72, 20, self.PROFILE)
        c = counts(steps)
        self.assertEqual(len(c), 20)
        self.assertEqual(c[0], 6)
        self.assertEqual(max(c), 72)
        self.assertTrue(all(abs(b - a) <= 6 for a, b in zip(c, c[1:])), c)
        d = np.diff(c)
        self.assertTrue(all(abs(int(y) - int(x)) <= presets.smooth_kink(72) for x, y in zip(d, d[1:])), c)   # no crease

    def test_open_edge_is_a_wide_neck(self):
        # (24 rounds: a smooth shoulder needs room - 20 rounds to 72 stitches cannot both round off and narrow)
        c = counts(presets.traced_body_rounds(72, 24, self.PROFILE))
        self.assertAlmostEqual(c[-1] / 72.0, 0.78, delta=0.06)                # as wide as the join, not pinched
        pd = PieceDef("body", {"rounds": presets.traced_body_rounds(72, 24, self.PROFILE), "end": "open",
                               "stuff": "firm"}, YARN)
        rb, zb = np.asarray(pd.rb), np.asarray(pd.zb)
        k = int(np.argmax(rb))
        self.assertGreater(zb[k] - zb[0], 0.35 * (zb[-1] - zb[0]))            # the widest row is up the side: a pear

    def test_resize_keeps_the_traced_form(self):
        p = {"id": "body", "rounds": ["mr 6", "inc 6 to 60", "even 6", "dec 6 to 36"], "end": "open",
             "soft": {"form": "body", "profile": self.PROFILE}}                # (what a resize leaves)
        n = len(counts(p["rounds"]))
        self.assertTrue(presets.reshape(p))
        self.assertEqual(p["rounds"], presets.traced_body_rounds(60, n, self.PROFILE))


class TracedHead(unittest.TestCase):
    PROFILE = [[0.0, 0.0], [0.15, 0.6], [0.3, 0.92], [0.45, 1.0], [0.62, 0.97], [0.78, 0.84], [0.9, 0.45], [1.0, 0.0]]

    def test_rounds_are_real_crochet(self):
        for ch in (0, 4):
            steps = presets.traced_head_rounds(60, 24, ch, self.PROFILE)
            c = counts(steps)
            self.assertEqual(len(c), 24)
            self.assertEqual(c[0], 2 * ch if ch else 6)
            self.assertEqual(max(c), 60)
            self.assertLessEqual(c[-1], 8)
            self.assertTrue(all(abs(b - a) <= 6 for a, b in zip(c, c[1:])), c)
            self.assertGreater(c[1], c[0])                                    # no dimple round at the crown

    def test_widest_row_follows_the_profile(self):
        low = [[u, r] for u, r in self.PROFILE]
        high = [[0.0, 0.0], [0.12, 0.7], [0.25, 1.0], [0.45, 0.95], [0.7, 0.8], [0.9, 0.45], [1.0, 0.0]]
        eq = []
        for prof in (high, low):
            pd = PieceDef("head", {"rounds": presets.traced_head_rounds(54, 22, 0, prof), "end": "closed",
                                   "stuff": "firm"}, YARN)
            rb, zb = np.asarray(pd.rb), np.asarray(pd.zb)
            eq.append(float(np.mean(np.abs(zb[rb >= 0.985 * rb.max()] - zb[0]))))
        self.assertLess(eq[0], eq[1])                                         # an earlier widest row sits higher

    def test_resize_keeps_the_traced_form(self):
        p = {"id": "head", "rounds": presets.traced_head_rounds(60, 24, 0, self.PROFILE), "end": "closed",
             "soft": {"form": "head", "profile": self.PROFILE}}
        p["rounds"] = ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"]         # (what a resize leaves: a plain ball)
        self.assertTrue(presets.reshape(p))
        self.assertEqual(p["rounds"], presets.traced_head_rounds(48, len(counts(p["rounds"])), 0, self.PROFILE))


class CushionNose(unittest.TestCase):
    def test_soft_shapes(self):
        for shape in ("rounded_triangle", "soft_oval"):
            hw = [satin_half(shape, s) for s in np.linspace(0.02, 0.98, 49)]
            self.assertLessEqual(max(hw), 1.05)
            self.assertGreater(max(hw), 0.9)
            self.assertLess(hw[0], 0.6)                                       # a round top corner, not a square one
            self.assertLess(hw[-1], 0.6)                                      # a blunt round chin
        tri = [satin_half("rounded_triangle", s) for s in np.linspace(0.02, 0.98, 49)]
        self.assertLess(int(np.argmax(tri)), 24)                              # widest above the middle
        self.assertGreater(tri[-6], 0.25)                                     # ... and never a razor point


if __name__ == "__main__":
    unittest.main()
