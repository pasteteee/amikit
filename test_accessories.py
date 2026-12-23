"""Ready-made accessories (presets wings, head_top, backpack, headphones, collar and its charm, bandana, scarf, bow) on toys of
different builds: with a neck, with a big head, in one piece, lying down. Each sits where a crocheter puts it and is seen
from the front, and the written pattern gives the same toy back.

    python -m unittest amikit.test_accessories
"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import custom, presets, starter
from .pattern_text import write_patterns
from .reverse import to_spec
from .roundtrip import compare
from .toy import Toy

BUILDS = (("bear", "classic"), ("cat", "chibi"), ("cat", "mochi"), ("cat", "loaf"))
# toys whose head and body are one piece: standing ones (a slice of toast among them), and ones that lie on their belly
GHOST = ("bear", "spooky")                      # (its body is worked from the top of the head down)
UPRIGHT = (("cat", "mochi"), ("bunny", "mini"), ("bear", "food"), ("frog", "weighted"), ("penguin", "jumbo"), GHOST)
LYING = (("dog", "loaf"), ("cat", "sprawl"))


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
        with tempfile.TemporaryDirectory() as folder:
            write_patterns(Toy(copy.deepcopy(spec)), folder)
            return (Path(folder) / f"PATTERN_{lang.upper()}.md").read_text(encoding="utf8")

    def assert_rebuilds(self, spec, mm=1.0):
        spec2, _ = to_spec(self.pattern(spec), name=spec.get("name"))
        res, _, _ = compare(spec, spec2)
        self.assertTrue(res["counts_ok"], res["pieces"])
        self.assertTrue(res["colours_ok"], res["pieces"])
        self.assertLess(res["max_mm"], mm, res["pieces"])


class TestWings(AccessoryBase):
    def test_they_are_seen_from_the_front_and_stay_over_the_table(self):
        for species, style in BUILDS + (GHOST,):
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

    def test_a_tall_toy_in_one_piece_has_them_on_its_back(self):
        """(the upper half of a ghost is its head)"""
        for preset in ("wings", "backpack"):
            toy = Toy(dressed(*GHOST, {"id": "worn", "preset": preset}, "body"))
            body = points(toy, "body")
            tall = float(np.ptp(body[:, 1]))
            for name in (n for n in toy.inst if n in ("worn", "worn_L", "worn_R")):
                mine = points(toy, name)
                at = mine[mine[:, 1] > mine[:, 1].max() - 3.0] if preset == "backpack" else mine[np.argsort(np.abs(mine[:, 0]))[:20]]
                self.assertLess(float(at.mean(0)[2]), 0.0, name)
                self.assertGreater(float(at[:, 1].mean() - body[:, 1].min()), 0.35 * tall, name)
                self.assertLess(float(at[:, 1].mean() - body[:, 1].min()), 0.75 * tall, name)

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
                self.assertGreater(float(middle[0]), 0.2 * float(points(toy, head.p.id)[:, 0].max()))       # on the left ...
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
                    pole = head.base(0.0 if "head" in toy.inst else float(head.p.M), 0.0)           # (heads lean to a side)
                    self.assertAlmostEqual(float(points(toy, "top")[:, 0].mean()), float(np.ravel(pole)[0]), delta=1.0)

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

    def test_crowns_and_halos_go_with_big_ears_and_with_eyes_on_top(self):
        for species in ("elephant", "monkey", "frog"):
            for kind in ("crown", "halo"):
                with self.subTest(species=species, kind=kind):
                    toy, _, _ = self.top(species, "chibi", kind)
                    if kind == "crown":
                        band = points(toy, "top")
                        for name in (n for n in toy.inst if n.startswith("top_point")):
                            near = np.linalg.norm(points(toy, name)[:, None] - band[None], axis=2).min()
                            self.assertLess(float(near), 3.0, name)                 # each point is sewn to the band
                    ring = np.vstack([m["V"] for m in toy.build(ku=2, kv=2) if m["name"] in ("top", "top_ring")])
                    for name in (n for n in toy.inst if n.lower().startswith(("eye", "ear"))):
                        inside = toy.inst[name].signed_distance(ring)[0] < -1.5
                        self.assertLess(float(np.mean(inside)), 0.02, name)

    def test_the_pattern_gives_them_back(self):
        for style, kind in (("chibi", "flower"), ("mochi", "crown"), ("loaf", "sprout"), ("chibi", "halo")):
            with self.subTest(style=style, kind=kind):
                _, spec, _ = self.top("cat", style, kind)
                self.assert_rebuilds(spec)


class TestCharms(AccessoryBase):
    def test_a_charm_hangs_from_the_front_of_its_band(self):
        """A heart and a name tag were for the most part inside the body under the collar, then lay on the band as a patch."""
        for species, style, charm in (("bear", "classic", "heart"), ("cat", "chibi", "tag"), ("cat", "chibi", "bell"),
                                      ("dog", "realistic", "heart")):
            with self.subTest(toy=f"{species} {style}", charm=charm):
                spec = dressed(species, style, {"id": "collar", "preset": "collar", "charm": charm}, "body")
                toy = Toy(spec)
                self.assertEqual(self.flags(toy, species, style), [])
                far = outside(toy, "collar_charm", "body", "collar")
                self.assertGreater(float(np.mean(far > 0.0)), 0.6 if charm == "bell" else 0.85)
                P, body, band = (points(toy, n) for n in ("collar_charm", "body", "collar"))
                self.assertAlmostEqual(float(P[:, 0].mean()), 0.0, delta=1.0)
                self.assertGreater(float(P[:, 2].mean()), float(body[:, 2].mean()))
                front = band[(np.abs(band[:, 0]) < 4.0) & (band[:, 2] > np.median(band[:, 2]))]
                self.assertLess(float(np.median(P[:, 1])), float(front[:, 1].min()))        # it is below the band ...
                self.assertGreater(float(P[:, 1].max()), float(front[:, 1].min()) - 2.0)    # ... and hangs on it
        self.assertIn("Hang the motif from this point and sew it on by", self.pattern(spec))
        self.assertIn("Подвесьте мотив к этому месту", self.pattern(spec, "ru"))
        self.assert_rebuilds(spec)

    def test_a_charm_may_be_named_or_described(self):
        for charm in ("heart", {"kind": "heart"}):
            spec = dressed("cat", "chibi", {"id": "collar", "preset": "collar", "charm": charm}, "body")
            part = next(p for p in Toy(spec).spec["parts"] if p["id"] == "collar_charm")
            self.assertEqual(part["motif"]["kind"], "heart")

    def test_under_a_low_chin_it_does_not_lift_the_toy_off_the_table(self):
        for species, style in (("cat", "mochi"), ("bunny", "mini"), ("bear", "food"), ("cat", "loaf")):
            for charm in ("bell", "heart", "tag"):
                with self.subTest(toy=f"{species} {style}", charm=charm):
                    toy = Toy(dressed(species, style, {"id": "collar", "preset": "collar", "charm": charm}, "body"))
                    self.assertEqual(self.flags(toy, species, style), [])
                    low = {m["name"]: float(m["V"][:, 1].min()) for m in toy.settled(ku=2, kv=2)}
                    own = min(v for n, v in low.items() if not n.startswith("collar"))
                    if style == "loaf":                         # (it lies on its band, and the bell on the table before it)
                        self.assertLess(own, min(low.values()) + 2.0)
                    else:
                        self.assertLess(own, min(low.values()) + 0.6)
                        self.assertGreater(low["collar_charm"], own + 0.2)


class TestOverAStripedCoat(AccessoryBase):
    def test_the_stripes_of_a_tabby_do_not_move_what_it_wears(self):
        """Stripes on its forehead and its cheeks pushed a hat up its head and a bell under its body, as brows and cheeks do."""
        for style, kind in (("chibi", "beanie"), ("mochi", "beanie"), ("loaf", "collar"), ("mochi", "collar")):
            with self.subTest(style=style, kind=kind):
                worn = []
                for marks in (True, False):
                    spec = dressed("cat", style)
                    custom.apply_op(spec, {"op": "marking", "kind": "stripes", "colour": "#5a4a3c"})
                    self.assertTrue([f for f in spec["face"] if str(f.get("id", "")).startswith("tabby_")])
                    if not marks:
                        spec["face"] = [f for f in spec["face"] if not str(f.get("id", "")).startswith("tabby_")]
                    on = "body" if kind == "collar" or style in ("mochi", "loaf") else "head"
                    spec["parts"].append({"id": "worn", "preset": kind, "colour": "red", **({"charm": "bell"} if kind == "collar" else {})})
                    spec["assembly"].append({"part": "worn", "on": on})
                    toy = Toy(spec).spec
                    worn.append([[p["rounds"] for p in toy["parts"] if p["id"].startswith("worn")],
                                 [e["at"] for e in toy["assembly"] if e["part"].startswith("worn")]])
                self.assertEqual(*worn)


class TestLowNeck(AccessoryBase):
    """A toy in one piece has no neck: what is worn there was a cap on its crown or a mask over its face."""

    def worn(self, species, style, kind, **keys):
        spec = dressed(species, style, {"id": "wear", "preset": kind, **keys}, "body")
        return Toy(spec), spec

    def test_it_goes_under_the_face_and_stays_off_the_table(self):
        for species, style in UPRIGHT:
            for kind in ("collar", "bandana", "scarf"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy, _ = self.worn(species, style, kind)
                    self.assertEqual(self.flags(toy, species, style), [])
                    body, band = toy.inst["body"], points(toy, "wear")
                    face = np.array([body.point(r, az)[0] for f in toy.spec["face"] if f.get("on") == "body"
                                     for r, az in f.get("points") or [(f["at"]["round"], f["at"].get("az", 0.0))]])
                    face = face[face[:, 2] > 0.0]
                    front = band[(band[:, 2] > 0.0) & (np.abs(band[:, 0]) < np.abs(face[:, 0]).max() + 2.0)]
                    self.assertGreater(float(face[:, 1].min() - front[:, 1].max()), -1.0)       # below the eyes and mouth ...
                    self.assertGreater(float(band[band[:, 2] < 0.0][:, 1].max()), float(front[:, 1].max()) + 2.0)
                    floor = min(float(points(toy, n)[:, 1].min()) for n in toy.inst if not n.startswith("wear"))
                    mine = min(float(points(toy, n)[:, 1].min()) for n in toy.inst if n.startswith("wear"))
                    self.assertGreater(mine, floor - 1.2)                                       # ... and above the floor

    def test_it_lies_on_the_body_all_round(self):
        for species, style in UPRIGHT + LYING:
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.worn(species, style, "collar")
                band = toy.inst["wear"]
                self.assertGreater(float(outside(toy, "wear", "body").min()), 0.4 * band.p.thick)
                edge = band.base(np.zeros(181), np.linspace(0.0, 2.0 * np.pi, 181))
                self.assertLess(float(toy.inst["body"].signed_distance(edge)[0].max()), 2.6 * band.p.thick)
                step = np.linalg.norm(np.diff(edge, axis=0), axis=1)
                self.assertLess(float(step.max()), 1.7 * float(np.median(step)))                # (no gap at a slice's thin side)

    def test_a_lying_toy_wears_it_behind_its_ears(self):
        for species, style in LYING:
            for kind in ("collar", "bandana", "scarf"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy, _ = self.worn(species, style, kind)
                    self.assertEqual(self.flags(toy, species, style), [])
                    band, ear = points(toy, "wear"), points(toy, "ear_L")
                    self.assertLess(float(band[:, 2].max()), float(ear[:, 2].max()))
                    self.assertGreater(float(band[:, 2].min()), float(points(toy, "body")[:, 2].min()) + 15.0)

    def test_a_triangle_hangs_where_there_is_room_for_it(self):
        toy, _ = self.worn("frog", "weighted", "bandana")
        self.assertGreater(float(points(toy, "wear_bib")[:, 2].mean()), 0.0)
        toy, _ = self.worn("dog", "loaf", "bandana")                                            # (on its back)
        self.assertGreater(float(points(toy, "wear_bib")[:, 1].mean()), float(points(toy, "body")[:, 1].mean()) + 10.0)
        toy, _ = self.worn("cat", "mochi", "bandana")                                           # (its chin is on the floor)
        self.assertNotIn("wear_bib", toy.inst)
        self.assertLess(float(points(toy, "wear_knot")[:, 0].mean()),
                        float(points(self.worn("cat", "mochi", "bandana", side="left")[0], "wear_knot")[:, 0].mean()) + 0.1)
        other = self.worn("cat", "mochi", "bandana", side="right")[0]
        self.assertLess(float(points(other, "wear_knot")[:, 0].mean()), -5.0)

    def test_a_round_that_is_given_is_kept(self):
        spec = dressed("cat", "mochi", {"id": "wear", "preset": "collar", "ring": 60}, "body")
        spec["assembly"][-1]["at"] = {"round": 12}
        entry = next(e for e in Toy(spec).spec["assembly"] if e["part"] == "wear")
        self.assertEqual((entry["at"]["round"], entry.get("dir", [0, -1, 0])), (12, [0, -1, 0]))

    def test_wings_go_under_the_band(self):
        """A penguin's wings are sewn on before it: they came out through it."""
        toy, _ = self.worn("penguin", "jumbo", "collar")
        band, axis = points(toy, "wear"), points(toy, "body").mean(0)

        def polar(P):
            return np.degrees(np.arctan2(P[:, 0] - axis[0], P[:, 2] - axis[2])), np.hypot(P[:, 0] - axis[0], P[:, 2] - axis[2])
        turn, far = polar(band)
        met = 0
        for name in ("wing_L", "wing_R"):
            wing = points(toy, name)
            for y, a, r in zip(wing[:, 1], *polar(wing)):
                near = (np.abs(band[:, 1] - y) < 2.5) & (np.abs((turn - a + 180.0) % 360.0 - 180.0) < 4.0)
                if near.any():
                    met += 1
                    self.assertGreater(float(far[near].max()), float(r) - 0.6, name)
        self.assertGreater(met, 10)

    def test_the_pattern_says_how_it_sits_and_gives_it_back(self):
        for species, style, part in (("cat", "mochi", {"preset": "bandana"}), ("dog", "loaf", {"preset": "bandana"}),
                                     ("bear", "food", {"preset": "scarf", "stripe": "cream"}),
                                     ("bunny", "mini", {"preset": "collar", "charm": "bell"}),
                                     ("frog", "weighted", {"preset": "collar", "charm": "heart"})):
            with self.subTest(toy=f"{species} {style}", **part):
                self.assert_rebuilds(dressed(species, style, {"id": "wear", **part}, "body"))
        spec = dressed("bunny", "mini", {"id": "wear", "preset": "bandana"}, "body")
        en, ru = self.pattern(spec), self.pattern(spec, "ru")
        self.assertRegex(en, r"The ring sits at a slant: along round \d+ at the front, along round \d+ at the back\.")
        self.assertRegex(ru, r"Кольцо сидит с наклоном: спереди идёт по \d+-му ряду, сзади — по \d+-му\.")
        self.assertIn("Наденьте его до того, как пришить", ru)
        for no in (1, 2):
            self.assertIn(f"**Bandana tie end (no. {no}) → Bandana neckband**", en)
        lying = self.pattern(dressed("dog", "loaf", {"id": "wear", "preset": "bandana"}, "body"))
        self.assertNotIn("The ring sits at a slant", lying)
        self.assertRegex(lying, r"Sew it flat all round its edge; it covers rounds \d+–\d+ of the body, about 1\d st wide")


class TestBow(AccessoryBase):
    """A ready-made bow whose entry only says `on`: the preset finds its place."""

    def bow(self, species, style, where, **keys):
        spec = dressed(species, style, {"id": "tie", "preset": "bow", "where": where, **keys})
        toy = Toy(spec)
        toy.settled(ku=2, kv=2)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy, spec

    def eyes(self, toy):
        out = []
        for f in (f for f in toy.spec["face"] if str(f.get("id", f["type"])).startswith(("eye", "safety_eye"))):
            r, a = f.get("points", [None])[0] or (f["at"]["round"], f["at"].get("az", 0.0))
            for side in (1.0, -1.0) if f.get("mirror") else (1.0,):
                out.append((toy.inst[f.get("on", "head")].point(r, side * a)[0], f.get("size_mm", 0.0)))
        return out

    def test_at_the_neck_it_is_in_front_under_the_eyes_and_off_the_table(self):
        for species, style in BUILDS + (GHOST, ("bear", "blind"), ("cat", "food"), ("cat", "sleepy"),
                                        ("dog", "micro"), ("cat", "pocket"), ("fox", "jointed")):
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.bow(species, style, "neck")
                mine = points(toy, "tie")
                rest = np.vstack([points(toy, n) for n in toy.inst if n != "tie"])
                self.assertGreater(float(mine[:, 2].mean()), 0.0)
                self.assertLess(abs(float(mine[:, 0].mean())), 3.0)
                self.assertGreater(float(mine[:, 1].min()), float(rest[:, 1].min()) - 1.0)
                for e, _ in self.eyes(toy):
                    self.assertLess(float(mine[:, 1].max()), float(e[1]))
                self.assertGreater(np.ptp(mine[:, 0]), 1.1 * np.ptp(mine[:, 1]))        # (it lies across, not down the chest)

    def test_a_face_that_ends_at_the_table_has_it_by_the_ear(self):
        for species, style in (("cat", "mini"), ("bunny", "weighted")):
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.bow(species, style, "neck")
                self.assertGreater(float(points(toy, "tie")[:, 1].mean()), max(float(e[1]) for e, _ in self.eyes(toy)))

    def test_by_an_ear_it_is_on_that_side_clear_of_the_eyes(self):
        for species, style in BUILDS + (("cat", "mini"), GHOST):
            for where, side in (("ear_L", 1.0), ("ear_R", -1.0)):
                with self.subTest(toy=f"{species} {style}", where=where):
                    toy, _ = self.bow(species, style, where)
                    mine = points(toy, "tie")
                    self.assertGreater(side * float(mine[:, 0].mean()), 5.0)
                    for e, size in self.eyes(toy):
                        self.assertGreater(float(np.linalg.norm(mine - e, axis=1).min()), 0.4 * size)

    def test_it_finds_the_piece_that_has_the_place(self):
        """(a neck asked for on the head is the body's, an ear asked for on the body is the head's)"""
        for on, where, there in (("head", "neck", "body"), ("body", "ear_L", "head"), ("head", "head", "head")):
            spec = dressed("cat", "chibi", {"id": "tie", "preset": "bow", "where": where}, on)
            sewn = next(e for e in Toy(spec).spec["assembly"] if e["part"] == "tie")
            self.assertEqual(sewn["on"], there, where)

    def test_it_says_which_places_there_are(self):
        with self.assertRaisesRegex(ValueError, "head, neck, ear_L, ear_R"):
            Toy(dressed("cat", "chibi", {"id": "tie", "preset": "bow", "where": "tail"}))

    def test_the_pattern_gives_it_back(self):
        for species, style, where in (("cat", "chibi", "neck"), ("cat", "mochi", "neck"), ("bear", "chibi", "ear_R")):
            with self.subTest(toy=f"{species} {style}", where=where):
                self.assert_rebuilds(self.bow(species, style, where)[1])


class TestSewnOnSoftPieces(AccessoryBase):
    def test_what_is_sewn_on_a_flap_goes_where_the_flap_is_laid(self):
        """A flap that would pass through the belly is laid over it: the bead at its tip stayed behind, inside the body."""
        toy = Toy({
            "name": "flap", "colours": {"main": "#d8a070", "red": "#c8423b"},
            "parts": [{"id": "body", "rounds": ["mr 6", "12", "18", "24", "30", "36", "42", "48", "even 10", "42", "36", "30",
                                                "24", "18", "12", "6"], "end": "closed", "stuff": "firm"},
                      {"id": "flap", "rounds": ["mr 6", "12", "even 9"], "end": "open", "stuff": "none", "flatten": 0.8},
                      {"id": "bead", "rounds": ["mr 6", "even 1"], "end": "closed", "stuff": "light", "colour": "red"}],
            "assembly": [{"part": "body"}, {"part": "flap", "on": "body", "at": {"round": 21, "az": 90}, "dir": [0, -1, 0]},
                         {"part": "bead", "on": "flap", "at": {"round": 2, "az": 0}}]})
        self.assertTrue(any(f.startswith("flap: soft piece laid on") for f in toy.flags), toy.flags)
        seat, _ = toy.inst["flap"].point(2, 0)
        self.assertLess(float(np.linalg.norm(points(toy, "bead") - seat, axis=1).min()), 1.5)
        self.assertGreater(float(outside(toy, "bead", "body").min()), 0.0)
        self.assertEqual([e["part"] for e in toy.entries], ["body", "flap", "bead"])
        self.assertEqual(list(toy.inst), ["body", "flap", "bead"])


class TestBackpack(AccessoryBase):
    def test_it_is_a_pack_with_a_flap_and_a_button_on_the_back(self):
        for species, style in BUILDS + (GHOST,):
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
