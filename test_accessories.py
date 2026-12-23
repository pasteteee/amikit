"""Ready-made accessories (presets wings, head_top, backpack, headphones, a collar's charm) on toys of four builds: with a
neck, with a big head, in one piece, lying down. Each sits where a crocheter puts it and is seen from the front, and the
written pattern gives the same toy back.

    python -m unittest amikit.test_accessories
"""
from __future__ import annotations

import copy
import unittest

import numpy as np

from . import presets, starter
from .pattern_text import pattern_model, render_markdown
from .reverse import to_spec
from .roundtrip import compare
from .toy import Toy

BUILDS = (("bear", "classic"), ("cat", "chibi"), ("cat", "mochi"), ("cat", "loaf"))


def dressed(species, style, part=None, on=None):
    """A starter toy without its bow, with one more part."""
    spec = copy.deepcopy(starter.make(species, style)["spec"])
    spec["parts"] = [p for p in spec["parts"] if p["id"] != "bow"]
    spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "bow"]
    if part:
        heads = {p["id"] for p in spec["parts"]} & {"head"}
        spec["parts"].append(dict(part))
        spec["assembly"].append({"part": part["id"], "on": on or ("head" if heads else "body")})
    return spec


def points(toy, name):
    return toy.inst[name].samples(per_round=2, per_stitch=1.0)[0]


def rim(toy, name):
    """The edge of a flat piece, all round it."""
    piece = toy.inst[name]
    return piece.base(np.full(1440, float(piece.p.N)), np.linspace(0.0, 2.0 * np.pi, 1440))


def outside(toy, name, *others):
    """How far the points of a piece are outside the others (mm; negative: inside)."""
    P = points(toy, name)
    return np.min([toy.inst[o].signed_distance(P)[0] for o in others], axis=0)


class AccessoryBase(unittest.TestCase):
    def flags(self, toy, species, style):
        base = set(Toy(dressed(species, style)).flags)
        return [f for f in toy.flags if f not in base and "soft piece laid" not in f]

    def pattern(self, spec, lang="en"):
        return render_markdown(pattern_model(Toy(copy.deepcopy(spec))), lang)

    def assert_rebuilds(self, spec, mm=1.0):
        spec2, _ = to_spec(self.pattern(spec), name=spec.get("name"))
        res, _, _ = compare(spec, spec2)
        self.assertTrue(res["counts_ok"], res["pieces"])
        self.assertTrue(res["colours_ok"], res["pieces"])
        self.assertLess(res["max_mm"], mm, res["pieces"])


class TestWings(AccessoryBase):
    def test_they_are_seen_from_the_front_and_stay_over_the_table(self):
        for species, style in BUILDS:
            for kind in presets.WING_KINDS:
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy = Toy(dressed(species, style, {"id": "wings", "preset": "wings", "kind": kind}, "body"))
                    self.assertEqual(self.flags(toy, species, style), [])
                    wide = max(float(points(toy, n)[:, 0].max()) for n in ("body", "head") if n in toy.inst)
                    floor = min(float(points(toy, n)[:, 1].min()) for n in toy.inst if not n.startswith("wings"))
                    left, right = rim(toy, "wings_L"), rim(toy, "wings_R")
                    self.assertGreater(float(left[:, 0].max()), 1.25 * wide)           # beside the head and the body ...
                    self.assertLess(float(left[:, 0].max()), 2.2 * wide)               # ... and still a toy's wings
                    np.testing.assert_allclose([left[:, 0].max(), left[:, 1].min(), left[:, 1].max()],
                                               [-right[:, 0].min(), right[:, 1].min(), right[:, 1].max()], atol=0.5)
                    self.assertGreaterEqual(min(float(rim(toy, n)[:, 1].min()) for n in toy.inst if n.startswith("wings")), floor)

    def test_an_angel_wing_hangs_from_its_upper_edge_on_both_sides(self):
        toy = Toy(dressed("cat", "chibi", {"id": "wings", "preset": "wings", "kind": "angel"}, "body"))
        self.assertEqual(toy.inst["wings_L"].p.sew, "corner")
        for name in ("wings_L", "wings_R"):
            P = points(toy, name)
            half = np.abs(P[:, 0]) > np.median(np.abs(P[:, 0]))
            root = P[np.argmin(np.abs(P[:, 0]))]
            self.assertGreater(float(P[half, 1].max()), float(root[1]) + 5.0, name)     # it rises to its tip ...
            low = P[np.argmin(P[:, 1])]
            self.assertLess(float(low[1]), float(root[1]) - 10.0, name)                 # ... and the feathers hang down

    def test_the_size_keys_are_kept(self):
        def motif(**keys):
            return Toy(dressed("cat", "chibi", {"id": "wings", "preset": "wings", **keys}, "body")).inst["wings_L"].p.m
        self.assertEqual(motif(kind="angel", rows=5)["rows"], 5)
        self.assertEqual(motif(kind="bat", rows=3, fingers=4)["fingers"], 4)
        self.assertEqual(motif(kind="bee", length=6)["chain"], 6)
        self.assertEqual(motif(kind="fairy", length=9)["chain"], 9)
        self.assertGreater(motif(kind="bee", size=1.2)["chain"], motif(kind="bee", size=0.7)["chain"])

    def test_the_pattern_gives_them_back(self):
        for kind in presets.WING_KINDS:
            with self.subTest(kind=kind):
                spec = dressed("cat", "chibi", {"id": "wings", "preset": "wings", "kind": kind}, "body")
                self.assert_rebuilds(spec)
        self.assertIn("by one end of its straight edge", self.pattern(dressed(
            "cat", "chibi", {"id": "wings", "preset": "wings", "kind": "angel"}, "body")))


class TestHeadTops(AccessoryBase):
    def top(self, species, style, kind, **keys):
        spec = dressed(species, style, {"id": "top", "preset": "head_top", "kind": kind, **keys})
        toy = Toy(spec)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy, spec, toy.inst["head" if "head" in toy.inst else "body"]

    def test_a_flower_lies_by_the_ear_clear_of_the_eye(self):
        for species, style in BUILDS:
            with self.subTest(toy=f"{species} {style}"):
                toy, _, head = self.top(species, style, "flower")
                P = points(toy, "top")
                middle = P.mean(0)
                self.assertGreater(float(middle[0]), 0.25 * float(points(toy, head.p.id)[:, 0].max()))      # on the left ...
                eye = next(f for f in toy.spec["face"] if f["type"] == "safety_eye")
                E, _ = head.point(eye["at"]["round"], eye["at"]["az"])
                E = E * [np.sign(E[0]), 1.0, 1.0]                                                            # (the left one)
                self.assertGreater(float(np.linalg.norm(points(toy, "top") - E, axis=1).min()), 0.5 * eye["size_mm"])
                self.assertGreater(float(np.median(outside(toy, "top", head.p.id))), 0.3)                   # ... on the outside
                self.assertGreater(float(points(toy, "top_centre").mean(0) @ np.array([0, 0, 1.0])), float(middle[2]) - 0.5)

    def test_what_stands_on_a_head_stands_on_its_top(self):
        """A toy in one piece is worked from its base up: the top of its head is the last round, not the magic ring."""
        for species, style in BUILDS:
            for kind in ("sprout", "halo", "crown", "orange"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy, _, head = self.top(species, style, kind)
                    H = points(toy, head.p.id)
                    mine = np.vstack([points(toy, n) for n in toy.inst if n.startswith("top")])
                    self.assertGreater(float(mine[:, 1].max()), float(H[:, 1].max()) + 5.0)
                    self.assertGreater(float(mine[:, 1].min()), 0.5 * float(H[:, 1].min() + H[:, 1].max()))
                    self.assertAlmostEqual(float(points(toy, "top")[:, 0].mean()), 0.0, delta=1.0)

    def test_a_crown_has_its_points_all_round_and_a_gem_in_front(self):
        toy, spec, _ = self.top("cat", "chibi", "crown", points=7)
        peaks = [points(toy, n).mean(0) for n in toy.inst if n.startswith("top_point")]
        self.assertEqual(len(peaks), 7)
        turn = np.sort(np.degrees(np.arctan2([p[0] for p in peaks], [p[2] for p in peaks])) % 360)
        self.assertLess(float(np.diff(turn).max()), 80.0)
        gem = next(f for f in toy.spec["face"] if f.get("id") == "top_gem")
        self.assertEqual(gem["at"]["az"], 0.0)
        self.assert_rebuilds(spec)

    def test_a_halo_floats_over_the_head_and_tips_to_the_front(self):
        toy, _, head = self.top("bear", "classic", "halo")
        ring = next(m["V"] for m in toy.build(ku=2, kv=2) if m["name"] == "top_ring")
        H = points(toy, head.p.id)
        self.assertGreater(float(ring[:, 1].mean()), float(H[:, 1].max()) + 3.0)
        front, back = ring[ring[:, 2] > np.median(ring[:, 2])], ring[ring[:, 2] <= np.median(ring[:, 2])]
        self.assertLess(float(front[:, 1].mean()), float(back[:, 1].mean()) - 2.0)

    def test_the_pattern_gives_them_back(self):
        for style, kind in (("chibi", "flower"), ("mochi", "crown"), ("loaf", "sprout"), ("chibi", "halo")):
            with self.subTest(style=style, kind=kind):
                _, spec, _ = self.top("cat", style, kind)
                self.assert_rebuilds(spec)


class TestCharms(AccessoryBase):
    def test_a_charm_lies_on_its_band_not_in_the_chest(self):
        """A heart and a name tag were for the most part inside the body under the collar."""
        for species, style, charm in (("bear", "classic", "heart"), ("cat", "chibi", "tag"), ("cat", "chibi", "bell"),
                                      ("dog", "realistic", "heart")):
            with self.subTest(toy=f"{species} {style}", charm=charm):
                spec = dressed(species, style, {"id": "collar", "preset": "collar", "charm": charm}, "body")
                toy = Toy(spec)
                self.assertEqual(self.flags(toy, species, style), [])
                far = outside(toy, "collar_charm", "body", "collar")
                self.assertGreater(float(np.mean(far > 0.0)), 0.6 if charm == "bell" else 0.85)
                P, body = points(toy, "collar_charm"), points(toy, "body")
                self.assertAlmostEqual(float(P[:, 0].mean()), 0.0, delta=1.0)
                self.assertGreater(float(P[:, 2].mean()), float(body[:, 2].mean()))
        self.assert_rebuilds(spec)


class TestBackpack(AccessoryBase):
    def test_it_is_a_pack_with_a_flap_and_a_button_on_the_back(self):
        for species, style in BUILDS:
            with self.subTest(toy=f"{species} {style}"):
                spec = dressed(species, style, {"id": "pack", "preset": "backpack"}, "body")
                toy = Toy(spec)
                self.assertEqual(self.flags(toy, species, style), [])
                pack, flap = points(toy, "pack"), points(toy, "pack_flap")
                away = np.array([0.0, 1.0, 0.0]) if style == "loaf" else np.array([0.0, 0.0, -1.0])
                self.assertGreater(float((pack - points(toy, "body").mean(0)).mean(0) @ away), 10.0)
                self.assertGreater(float((flap.mean(0) - pack.mean(0)) @ away), 0.0)
                button = next(f for f in toy.spec["face"] if f.get("id") == "pack_button")
                self.assertEqual((button["type"], button["on"]), ("button", "pack_flap"))
                at, out = toy.inst["pack_flap"].point(button["at"]["round"], button["at"]["az"])
                self.assertGreater(float(out @ away), 0.7)
                self.assertGreater(float((at - pack.mean(0)) @ away), 0.0)
                straps = [f for f in toy.spec["face"] if f.get("id") == "pack_strap"]
                self.assertEqual([(f["type"], f["on"], f["mirror"]) for f in straps], [("strap", "body", True)])

    def test_the_pattern_says_how_to_hold_it_and_gives_it_back(self):
        spec = dressed("cat", "chibi", {"id": "pack", "preset": "backpack"}, "body")
        self.assertIn("Stand the piece upright against this point by the middle of its side, its magic ring down",
                      self.pattern(spec))
        self.assertIn("серединой боковой стороны, кольцом амигуруми вниз", self.pattern(spec, "ru"))
        self.assert_rebuilds(spec)
        self.assertIn("by the middle of its underside", self.pattern(dressed(
            "cat", "loaf", {"id": "pack", "preset": "backpack"}, "body")))


class TestHeadphones(AccessoryBase):
    def test_the_band_goes_over_the_top_of_the_head(self):
        for species, style in BUILDS[:3]:
            with self.subTest(toy=f"{species} {style}"):
                toy = Toy(dressed(species, style, {"id": "phones", "preset": "headphones"}))
                self.assertEqual(self.flags(toy, species, style), [])
                head = toy.inst["head" if "head" in toy.inst else "body"]
                band = next(f for f in toy.spec["face"] if f.get("id") == "phones_band")
                top = max(float(head.point(rnd, az)[0][1]) for rnd, az in band["points"])
                self.assertGreater(top, float(points(toy, head.p.id)[:, 1].max()) - 4.0)
                cup = points(toy, "phones_L").mean(0)
                self.assertGreater(float(cup[0]), 0.7 * float(points(toy, head.p.id)[:, 0].max()))


if __name__ == "__main__":
    unittest.main()
