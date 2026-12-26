"""Ready-made accessories (presets wings, head_top, backpack, headphones, collar and its charm, bandana, scarf, bow) on toys of
different builds: with a neck, with a big head, in one piece, lying down. Each sits where a crocheter puts it and is seen
from the front, and the written pattern gives the same toy back.

    python -m unittest amikit.test_accessories
"""
from __future__ import annotations

import copy
import functools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import custom, presets, starter
from .pattern_text import write_patterns
from .piece import brim_round, padded_crown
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
    if name not in toy.inst:                                    # (a strip worked in rows)
        return np.vstack([m["V"] for m in toy.flat_meshes if m["name"] == name])
    return toy.inst[name].samples(per_round=2, per_stitch=1.0)[0]


def eyes(toy):
    """Where the eyes are, with their size: [(point, mm)]."""
    out = []
    for f in (f for f in toy.spec["face"] if str(f.get("id", f["type"])).startswith(("eye", "safety_eye"))):
        r, a = np.mean(f["points"], axis=0) if f.get("points") else (f["at"]["round"], f["at"].get("az", 0.0))
        on = f.get("on", "head")
        for side, one in ((1.0, "_L"), (-1.0, "_R")) if f.get("mirror") else ((1.0, "_L"),):
            piece = toy.inst[on if on in toy.inst else on + one]                        # (a frog's are on a pair of bumps)
            out.append((piece.point(r, side * a)[0], f.get("size_mm", 0.0)))
    return out


def mouth(toy):
    """Points along the line of the mouth."""
    return np.array([toy.inst[f["on"]].point(r, side * az)[0] for f in toy.spec["face"] for r, az in f.get("points", [])
                     for side in (1.0, -1.0) if str(f.get("id")).startswith(("mouth", "smile"))])


def rim(toy, name):
    """The edge of a flat piece, all round it."""
    piece = toy.inst[name]
    return piece.base(np.full(1440, float(piece.p.N)), np.linspace(0.0, 2.0 * np.pi, 1440))


def outside(toy, name, *others):
    """How far the points of a piece are outside the others (mm; negative: inside)."""
    P = points(toy, name)
    return np.min([toy.inst[o].signed_distance(P)[0] for o in others], axis=0)


def covered(toy, over, X, tip=8.0):
    """Which of the points X piece `over` hides from a viewer in front, `tip` degrees above the table."""
    c, w = np.cos(np.radians(tip)), np.sin(np.radians(tip))
    view = np.array([[1.0, 0.0, 0.0], [0.0, c, -w], [0.0, w, c]])                       # (across, up, towards the viewer)
    X = np.asarray(X) @ view.T
    T = np.vstack([((m["V"] - [0, toy.ground_shift, 0]) @ view.T)[m["F"]]
                   for m in toy.build(ku=2, kv=2) if m["name"].startswith(over)])
    A, U, W = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = U[:, 0] * W[:, 1] - U[:, 1] * W[:, 0]
    A, U, W, area = (q[np.abs(area) > 1e-9] for q in (A, U, W, area))
    D = X[:, None, :2] - A[None, :, :2]
    u = (D[..., 0] * W[:, 1] - D[..., 1] * W[:, 0]) / area
    v = (U[:, 0] * D[..., 1] - U[:, 1] * D[..., 0]) / area
    return ((u >= 0) & (v >= 0) & (u + v <= 1) & (A[:, 2] + u * U[:, 2] + v * W[:, 2] > X[:, None, 2])).any(1)


def open_eyes(toy, over, tip=8.0):
    """How much of each eye piece `over` leaves free for that viewer (1: all of it)."""
    c, w, turn = np.cos(np.radians(tip)), np.sin(np.radians(tip)), np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    across, up, near = np.array([1.0, 0.0, 0.0]), np.array([0.0, c, -w]), np.array([0.0, w, c])
    disc = [(0.0, 0.0)] + [(r * np.cos(q), r * np.sin(q)) for r in (0.5, 1.0) for q in turn]
    return [1.0 - float(covered(toy, over, [at + (size or 6.0) * (0.45 * (x * across + y * up) + 0.3 * near) for x, y in disc],
                                tip).mean()) for at, size in eyes(toy)]


HATS = {"beanie": {"preset": "beanie", "pompom": True}}


@functools.lru_cache(maxsize=None)
def in_hat(species, style, kind, on=None):
    """A starter toy in one of the ready-made hats (a beanie with a pompom among them), as the button of the site puts it on."""
    return Toy(dressed(species, style, {"id": "hat", **HATS.get(kind, {"preset": "hat", "kind": kind})}, on))


def sewn_on(toy, *words):
    """The pieces that are called by one of these words: {name of the entry: what it is sewn on}."""
    parts = {p["id"]: p for p in toy.spec["parts"]}
    return {e.get("name") or e["part"]: e.get("on") for e in toy.spec["assembly"]
            if presets._called(e, parts[e["part"]], set(words))}


def in_it(toy, name, hat="hat"):
    """The share of a piece that is inside a hat."""
    return float(np.isfinite(toy.inst[hat].penetration(points(toy, name))).mean())


class AccessoryBase(unittest.TestCase):
    def flags(self, toy, species, style):
        base = Toy(dressed(species, style))
        if any(f.startswith("ground:") for f in toy.flags):     # (what it stands on is only known once it is built)
            base.build(ku=2, kv=2)
        return [f for f in toy.flags if f not in base.flags and "soft piece laid" not in f]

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

    def test_the_middle_of_a_flower_leaves_its_petals_to_be_seen(self):
        """(in thick yarn two rounds of it covered them)"""
        def reach(P):
            return float(np.linalg.norm(P - P.mean(0), axis=1).max())
        for species, style in (("cat", "chibi"), ("cat", "weighted"), ("bear", "jumbo")):
            with self.subTest(toy=f"{species} {style}"):
                toy, _, _ = self.top(species, style, "flower")
                self.assertLess(reach(points(toy, "top_centre")), 0.6 * reach(points(toy, "top")))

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

    def test_on_a_slice_of_toast_a_crown_stands(self):
        """(laid round its thin top edge it was pressed flat)"""
        toy, _, body = self.top("dog", "food", "crown")
        band, top = points(toy, "top"), points(toy, "body")[:, 1].max()
        self.assertGreater(float(band[:, 1].min()), top - 6.0)
        across, deep = np.ptp(band[:, 0]), np.ptp(band[:, 2])
        self.assertLess(max(across, deep) / min(across, deep), 1.5)                             # (round, not a strip)
        peaks = np.array([points(toy, n)[:, 1].max() for n in toy.inst if n.startswith("top_point")])
        self.assertLess(float(np.ptp(peaks)), 4.0)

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

    def test_a_crown_fits_between_little_ears(self):
        """Its band stands clear of them, and every point stands on the band."""
        for style in ("lovey", "fluffy", "mochi"):
            with self.subTest(style=style):
                toy, _, _ = self.top("capybara", style, "crown")
                band = points(toy, "top")
                peaks = [points(toy, n) for n in toy.inst if n.startswith("top_point")]
                for P in peaks:
                    self.assertLess(float(np.linalg.norm(P[:, None] - band[None], axis=2).min()), 3.0)
                tall = [float(np.ptp(P[:, 1])) for P in peaks]
                self.assertLess(max(tall), 1.6 * min(tall))
                for ear in ("ear_L", "ear_R"):
                    self.assertGreater(float(toy.inst[ear].signed_distance(band)[0].min()), -2.0, ear)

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
                    if style == "loaf":                         # (it lies on its band, the bell between its paws)
                        self.assertLess(own, low["collar"] + 2.5)
                        self.assertEqual(low["collar"], min(low.values()))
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
                    front = band[(band[:, 2] > 0.0) & (np.abs(band[:, 0]) < np.abs(face[:, 0]).max() + 4.0)]
                    near = 1.1 * toy.spec["yarn"]["stitch_mm"]
                    under = [q[1] - front[np.abs(front[:, 0] - q[0]) < near, 1].max() for q in face]
                    self.assertGreater(float(min(under)), -1.0)                                 # below the eyes and mouth ...
                    middle = front[np.abs(front[:, 0]) < near, 1].max()
                    self.assertGreater(float(band[band[:, 2] < 0.0][:, 1].max()), float(middle) + 2.0)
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

    def test_flat_wings_are_sewn_on_over_the_band(self):
        """(a penguin's came out through it)"""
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
                    self.assertGreater(float(r), float(far[near].max()) - 0.6, name)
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


class TestNeckwear(AccessoryBase):
    """What hangs from a neck ends over the table, clear of the arms and the face; a sleeper has it under its chin."""

    def worn(self, species, style, kind, **keys):
        toy = Toy(dressed(species, style, {"id": "wear", "preset": kind, **keys}, "body"))
        toy.settled(ku=2, kv=2)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy

    def test_a_sleeper_has_it_under_its_face(self):
        for species in ("cat", "dog", "bunny"):
            for kind in ("bandana", "scarf", "collar"):
                with self.subTest(species=species, kind=kind):
                    toy = self.worn(species, "sleepy", kind)
                    self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "wear")["on"], "head")
                    band, middle = points(toy, "wear"), points(toy, "head").mean(0)
                    seen = [toy.inst["head"].point(r, side * az)[0] for f in toy.spec["face"] if "sleep_eye" in str(f.get("id"))
                            for r, az in f["points"] for side in (1.0, -1.0)]
                    front = band[(band[:, 2] > middle[2]) & (np.abs(band[:, 0]) < max(abs(e[0]) for e in seen) + 2.0)]
                    self.assertLess(float(front[:, 1].max()), min(float(e[1]) for e in seen))
                    self.assertGreater(float(band[:, 1].max()), float(front[:, 1].max()))        # (higher at the nape)

    def test_its_ends_stay_over_the_table(self):
        for species, style in (("cat", "classic"), ("dog", "micro"), ("bunny", "longleg"), ("bear", "pocket")):
            for kind in ("bandana", "scarf"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy = self.worn(species, style, kind)
                    low = {q: float(points(toy, q)[:, 1].min()) for q in toy.inst}
                    self.assertGreater(min(v for q, v in low.items() if q.startswith("wear")),
                                       min(v for q, v in low.items() if not q.startswith("wear")) - 1.0)

    def test_a_knot_at_the_side_is_clear_of_the_arm(self):
        for species, style in (("cat", "jumbo"), ("bear", "classic"), ("cat", "chibi")):
            with self.subTest(toy=f"{species} {style}"):
                toy = self.worn(species, style, "bandana", tie_pos="side")
                knot = points(toy, "wear_knot")
                self.assertGreater(float(knot[:, 0].mean()), 3.0)
                for name in ("wear_knot", "wear_tie", "wear_tie2"):
                    self.assertGreater(float(outside(toy, name, "arm_L").min()), -1.0)

    def test_a_collar_is_at_the_neck_of_an_open_head(self):
        """(an open body's rim reads as "inside" beyond its end: the band ran over the back of the head)"""
        toy = self.worn("bunny", "jellycat", "collar")
        band, head = points(toy, "wear"), points(toy, "head")
        self.assertLess(float(band[:, 1].max()), float(head[:, 1].min()) + 0.4 * float(np.ptp(head[:, 1])))

    def test_it_lies_under_a_big_head_that_comes_down_low(self):
        """(a scarf climbed up the cheeks of a fox, to a third of its head)"""
        spec = dressed("fox", "chibi")
        next(p for p in spec["parts"] if p["id"] == "head")["rounds"] = [
            "mr 6", "inc 6 to 54", "even 1", "60", "even 4", "66", "even 1", "dec 6 to 6"]
        for kind in ("scarf", "bandana", "collar"):
            with self.subTest(kind=kind):
                worn = copy.deepcopy(spec)
                worn["parts"].append({"id": "wear", "preset": kind})
                worn["assembly"].append({"part": "wear", "on": "body"})
                toy = Toy(worn)
                band, head = points(toy, "wear"), points(toy, "head")
                front = band[(band[:, 2] > np.median(band[:, 2])) & (np.abs(band[:, 0]) < 12.0)]
                self.assertLess(float(front[:, 1].max()), float(head[:, 1].min()) + 0.25 * float(np.ptp(head[:, 1])))

    def test_it_leaves_a_fringe_and_a_smile_as_they_are(self):
        """(a collar pushed a calf's fringe down over its eyes; a scarf lay on a koala's mouth)"""
        def hair(kind, style):
            part = {"id": "wear", "preset": kind} if kind else None
            toy = Toy(dressed("highland", style, part, "body"))
            return np.vstack([m["V"] for m in toy.settled(ku=2, kv=2) if m["name"].startswith("fringe")])
        for style in ("mini", "mochi"):
            bare = hair(None, style)
            for kind in ("collar", "bandana"):
                with self.subTest(style=style, kind=kind):
                    worn = hair(kind, style)
                    self.assertLess(float(np.linalg.norm(worn - bare, axis=1).max()), 3.5)
                    self.assertGreater(float(worn[:, 1].min()), float(bare[:, 1].min()) - 1.0)
        for species, style, kind in (("koala", "mini", "scarf"), ("sloth", "mini", "scarf")):
            with self.subTest(toy=f"{species} {style}"):
                toy = self.worn(species, style, kind)
                band, smile = points(toy, "wear"), mouth(toy)
                front = band[(band[:, 2] > 0.0) & (np.abs(band[:, 0]) < np.abs(smile[:, 0]).max())]
                self.assertLess(float(front[:, 1].max()), float(smile[:, 1].min()) + 0.5)
        for species in ("cow", "highland"):                                             # (the bell hung over a calf's smile)
            toy = self.worn(species, "mochi", "collar", charm="bell")
            self.assertFalse(covered(toy, "wear", mouth(toy)).any(), species)

    def test_a_collar_stays_one_part_that_has_a_size(self):
        """What a toy keeps is one ready-made part: its band and its charm are fitted when the toy is built."""
        tall = {}
        for size in (0.7, 1.0, 1.4):
            spec = dressed("cat", "classic", {"id": "wear", "preset": "collar", "charm": "bell", "size": size}, "body")
            kept = presets.expand(copy.deepcopy(spec), keep=presets.KEEP_PRESETS)
            self.assertEqual([p["id"] for p in kept["parts"] if p["id"].startswith("wear")], ["wear"])
            toy = Toy(spec)
            self.assertIn("wear_charm", toy.inst)
            tall[size] = float(np.ptp(points(toy, "wear")[:, 1])), float(np.ptp(points(toy, "wear_charm")[:, 0]))
        self.assertLess(tall[0.7][0], tall[1.4][0])
        self.assertLess(tall[0.7][1], tall[1.4][1])

    def test_a_charm_a_muzzle_would_hide_hangs_beside_it(self):
        toy = self.worn("dog", "mochi", "collar", charm="tag")
        charm, muzzle = points(toy, "wear_charm"), points(toy, "muzzle")
        self.assertGreater(float(charm[:, 0].mean()), float(muzzle[:, 0].max()) - 2.0)
        self.assertGreater(float(charm[:, 2].mean()), float(points(toy, "body")[:, 2].mean()))


class TestBow(AccessoryBase):
    """A ready-made bow whose entry only says `on`: the preset finds its place."""

    def bow(self, species, style, where, **keys):
        spec = dressed(species, style, {"id": "tie", "preset": "bow", "where": where, **keys})
        toy = Toy(spec)
        toy.settled(ku=2, kv=2)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy, spec

    def test_it_is_a_strip_wrapped_in_its_middle(self):
        toy, _ = self.bow("cat", "chibi", "neck")
        part = next(p for p in toy.spec["parts"] if p["id"] == "tie")
        self.assertNotIn("rounds", part)
        self.assertEqual(part["pinch"], presets.BOW_PINCH)
        mine, wrap = points(toy, "tie"), points(toy, "wrap@tie")
        x = mine[:, 0] - wrap[:, 0].mean()
        loop, knot = mine[np.abs(np.abs(x) - 0.7 * x.max()) < 1.0], mine[np.abs(x) < 1.0]
        self.assertGreater(np.ptp(loop[:, 1]), 2.0 * np.ptp(knot[:, 1]))
        self.assertGreater(float(wrap[:, 2].max()), float(knot[:, 2].max()))
        plump = Toy(dressed("cat", "chibi", {"id": "tie", "preset": "bow", "max": 18}))         # (stuffed, when asked for)
        self.assertIn("tie", plump.inst)

    def test_at_the_neck_it_is_in_front_under_the_eyes_and_off_the_table(self):
        for species, style in BUILDS[:3] + (GHOST, ("cat", "food"), ("cat", "sleepy"), ("cat", "flatface"), ("cat", "sprawl"),
                                            ("dog", "micro"), ("bunny", "jellycat"), ("fox", "jointed")):
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.bow(species, style, "neck")
                mine = points(toy, "tie")
                rest = np.vstack([points(toy, n) for n in toy.inst])
                self.assertGreater(float(mine[:, 2].mean()), float(points(toy, "body")[:, 2].mean()))
                self.assertLess(abs(float(mine[:, 0].mean())), 3.0)
                self.assertGreater(float(mine[:, 1].min()), float(rest[:, 1].min()) - 1.0)
                for e, _ in eyes(toy):
                    self.assertLess(float(mine[:, 1].max()), float(e[1]))
                self.assertGreater(np.ptp(mine[:, 0]), 1.1 * np.ptp(mine[:, 1]))        # (it lies across, not down the chest)

    def test_without_room_at_the_neck_it_goes_by_the_ear(self):
        """(a face that ends at the table, paws under the chin, a heart held there, a cup up to it)"""
        for species, style in (("cat", "mini"), ("cat", "loaf"), ("bunny", "weighted"), ("cat", "pocket"), ("bear", "inobject")):
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.bow(species, style, "neck")
                self.assertGreater(float(points(toy, "tie")[:, 1].mean()), max(float(e[1]) for e, _ in eyes(toy)))

    def test_on_the_brow_it_lies_across_over_the_eyes(self):
        for species, style in (("dog", "chibi"), ("bear", "classic"), ("cat", "mochi"), ("cat", "loaf"), GHOST):
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.bow(species, style, "head")
                mine = points(toy, "tie")
                self.assertGreater(float(mine[:, 1].min()), max(float(e[1]) + 0.3 * size for e, size in eyes(toy)))
                head = toy.inst["head" if "head" in toy.inst else "body"]                       # (it leans a little: its own middle)
                self.assertLess(abs(float((mine.mean(0) - head.origin) @ head.R[:, 1])), 3.0)
                self.assertGreater(np.ptp(mine[:, 0]), 1.1 * np.ptp(mine[:, 1]))

    def test_an_ear_that_hangs_down_is_not_lifted_by_it(self):
        for species, style in (("dog", "classic"), ("bunny", "jellycat")):
            with self.subTest(toy=f"{species} {style}"):
                bare = points(Toy(dressed(species, style)), "ear_L")
                toy, _ = self.bow(species, style, "ear_L")
                self.assertLess(float(np.linalg.norm(points(toy, "ear_L") - bare, axis=1).max()), 0.5)

    def test_by_an_ear_it_is_on_that_side_clear_of_the_eyes(self):
        for species, style in BUILDS + (("cat", "mini"), GHOST):
            for where, side in (("ear_L", 1.0), ("ear_R", -1.0)):
                with self.subTest(toy=f"{species} {style}", where=where):
                    toy, _ = self.bow(species, style, where)
                    mine = points(toy, "tie")
                    self.assertGreater(side * float(mine[:, 0].mean()), 5.0)
                    for e, size in eyes(toy):
                        self.assertGreater(float(np.linalg.norm(mine - e, axis=1).min()), 0.4 * size)

    def test_on_a_ball_it_does_not_hang_over_the_eye(self):
        for species in ("ball", "chick", "whale"):
            with self.subTest(species=species):
                self.assertGreater(min(open_eyes(self.bow(species, "weighted", "ear_L")[0], "tie")), 0.95)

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

    def test_a_sleeper_has_a_smaller_one_behind_its_head(self):
        for species in ("cat", "bunny", "dog"):
            with self.subTest(species=species):
                packs = {style: Toy(dressed(species, style, {"id": "pack", "preset": "backpack"}, "body"))
                         for style in ("sleepy", "loaf")}
                toy = packs["sleepy"]
                self.assertEqual(self.flags(toy, species, "sleepy"), [])
                self.assertGreater(float(outside(toy, "pack", "head").min()), -1.5)
                self.assertGreater(float(outside(toy, "pack", "body").min()), -6.0)
                size = {style: float(np.ptp(points(t, "pack")[:, 0])) for style, t in packs.items()}
                self.assertLess(size["sleepy"], size["loaf"] - 3.0)

    def test_the_pattern_says_how_to_hold_it_and_gives_it_back(self):
        spec = dressed("cat", "chibi", {"id": "pack", "preset": "backpack"}, "body")
        self.assertIn("Stand the piece upright against this point by the middle of its side, its magic ring down",
                      self.pattern(spec))
        self.assertIn("серединой боковой стороны, кольцом амигуруми вниз", self.pattern(spec, "ru"))
        self.assert_rebuilds(spec)
        self.assertIn("by the middle of its underside", self.pattern(dressed(
            "cat", "loaf", {"id": "pack", "preset": "backpack"}, "body")))
        self.assert_rebuilds(dressed("cat", "sleepy", {"id": "pack", "preset": "backpack"}, "body"))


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

    def test_on_ears_that_hang_down_the_cups_lie_over_them(self):
        for species, style in (("dog", "classic"), ("dog", "chibi"), ("dog", "mochi"), ("bunny", "jellycat")):
            with self.subTest(toy=f"{species} {style}"):
                bare = points(Toy(dressed(species, style)), "ear_L")
                toy = Toy(dressed(species, style, {"id": "phones", "preset": "headphones"}))
                self.assertEqual(self.flags(toy, species, style), [])
                ear, cup = points(toy, "ear_L"), points(toy, "phones_L")
                self.assertLess(float(np.linalg.norm(ear - bare, axis=1).max()), 2.0)            # (the ear hangs as it did)
                seam = next(e for e in toy.spec["assembly"] if e["part"] == "phones")
                self.assertEqual(seam["on"], "ear")
                near = ear[np.abs(ear[:, 1] - cup[:, 1].mean()) < 4.0]
                self.assertGreater(float(cup[:, 0].max()), float(near[:, 0].max()) + 1.0)        # (its lid stands out from the ear)
                far = cup @ (np.array(seam["dir"]) / np.linalg.norm(seam["dir"]))
                lid = cup[far > far.max() - 2.0]
                self.assertGreater(float(outside(toy, "phones_L", "ear_L")[far > far.max() - 2.0].min()), 0.0)
                self.assertGreater(float(np.ptp(lid[:, 1])), 0.2 * float(np.ptp(points(toy, "head" if "head" in toy.inst
                                                                                     else "body")[:, 1])))
                self.assertTrue(any(f.get("id") == "phones_side" and f["on"] == "ear" for f in toy.spec["face"]))

    def test_without_ears_on_the_sides_the_cups_are_by_the_eyes(self):
        """(over an axolotl's gills and a monster's horns they were on the crown)"""
        for species, style in (("axolotl", "chibi"), ("monster", "ugly")):
            with self.subTest(toy=f"{species} {style}"):
                toy = Toy(dressed(species, style, {"id": "phones", "preset": "headphones"}))
                head = points(toy, "head" if "head" in toy.inst else "body")
                cup = points(toy, "phones_L").mean(0)
                self.assertLess(abs(float(cup[1] - np.mean([e[1] for e, _ in eyes(toy)]))), 0.22 * float(np.ptp(head[:, 1])))
                self.assertGreater(float(cup[0]), 0.7 * float(head[:, 0].max()))

    def test_little_folded_ears_stay_free_above_the_cups(self):
        """(sewn on a pug's ear, small and folded, the cups grew into trumpets)"""
        for species, style, ears in (("pug", "chibi", "button"), ("pig", "chibi", None), ("pig", "classic", None)):
            with self.subTest(toy=f"{species} {style}"):
                spec = dressed(species, style)
                if ears:
                    custom.apply_op(spec, {"op": "ears", "kind": ears})
                spec["parts"].append({"id": "phones", "preset": "headphones"})
                spec["assembly"].append({"part": "phones", "on": "head"})
                toy = Toy(spec)
                self.assertEqual(self.flags(toy, species, style), [])
                self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "phones")["on"], "head")
                cup = points(toy, "phones_L")
                self.assertLess(float(np.ptp(cup[:, 0])), 0.8 * float(np.ptp(cup[:, 1])))        # (a cup, not a tube)
                self.assertGreater(float(points(toy, "ear_L")[:, 1].max()), float(cup[:, 1].mean()))

    def test_the_pattern_gives_them_back(self):
        for species, style in (("cat", "classic"), ("dog", "classic")):
            with self.subTest(toy=f"{species} {style}"):
                self.assert_rebuilds(dressed(species, style, {"id": "phones", "preset": "headphones"}))


class TestHats(AccessoryBase):
    """The ready-made hats on the starter toys: on a big head, on one that is all face, on a back."""

    def hat(self, species, style, kind, **keys):
        part = {"id": "hat", "preset": "beanie", **keys} if kind == "beanie" else {"id": "hat", "preset": "hat", "kind": kind, **keys}
        toy = Toy(dressed(species, style, part))
        toy.build(ku=2, kv=2)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy

    def test_a_brim_leaves_low_eyes_free(self):
        for species, style, kind in (("cow", "mini", "cowboy"), ("capybara", "mini", "straw"), ("capybara", "mochi", "cowboy"),
                                     ("cat", "micro", "straw"), ("bear", "weighted", "straw")):
            with self.subTest(toy=f"{species} {style}", kind=kind):
                self.assertGreater(min(open_eyes(self.hat(species, style, kind), "hat")), 0.85)
        for style in ("mini", "chibi", "classic"):                                      # (tipped back over the brows, no further)
            toy = self.hat("cat", style, "cowboy")
            worn = next(e for e in toy.spec["assembly"] if e["part"] == "hat")
            self.assertLessEqual(worn["dir"][2], presets.CAP_BACK)
            self.assertGreater(min(open_eyes(toy, "hat")), 0.99)

    def test_it_goes_over_a_monsters_eyeballs(self):
        for species in ("frog", "monster", "bird"):
            with self.subTest(species=species):
                self.assertGreater(min(open_eyes(self.hat(species, "ugly", "beanie"), "hat")), 0.85)

    def test_a_frog_needs_no_second_pair_of_eyes(self):
        names = {species: {p["id"] for p in self.hat(species, "chibi", "frog").spec["parts"]} for species in ("frog", "cat")}
        self.assertTrue([q for q in names["cat"] if q.startswith("hat_eye")])
        self.assertFalse([q for q in names["frog"] if q.startswith("hat_eye")])

    def test_a_flat_frogs_eyes_are_sewn_on_it(self):
        """(they stand over the edge of the cushion: the hat went over them)"""
        for kind in ("beanie", "cap", "straw"):
            with self.subTest(kind=kind):
                self.assertGreater(min(open_eyes(self.hat("frog", "flatface", kind), "hat")), 0.9)
        worn = next(e for e in self.hat("frog", "flatface", "cap").spec["assembly"] if e["part"] == "hat")
        self.assertLess(worn["loft"], 0.0)                                              # (its middle is lower than the bumps)
        self.assert_rebuilds(dressed("frog", "flatface", {"id": "hat", "preset": "hat", "kind": "cap"}))

    def test_a_lying_toy_wears_it_on_its_back_over_the_eyes(self):
        """(it was put on the nose of a loaf, which is worked from its rear to its face)"""
        for species, style, kind in (("cat", "loaf", "beanie"), ("bunny", "loaf", "straw"), ("dog", "sprawl", "cowboy"),
                                     ("bear", "flatface", "straw"), ("pig", "flatface", "beanie")):
            with self.subTest(toy=f"{species} {style}", kind=kind):
                toy = self.hat(species, style, kind)
                hat, body = points(toy, "hat"), points(toy, "body")
                self.assertGreater(float(hat[:, 1].mean()), float(np.percentile(body[:, 1], 75)))
                self.assertLess(abs(float(hat[:, 0].mean())), 2.0)
                self.assertGreater(min(open_eyes(toy, "hat")), 0.9)
        for style in ("loaf", "flatface"):                                              # (the ears beside it, or on it)
            toy = self.hat("cat", style, "beanie")
            for ear in ("ear_L", "ear_R"):
                self.assertGreater(float((outside(toy, ear, "hat") > 0.0).mean()), 0.3, style)
        with self.assertRaisesRegex(ValueError, "a bonnet goes round a head"):
            Toy(dressed("cat", "loaf", {"id": "hat", "preset": "hat", "kind": "bonnet"}))

    def test_a_brimmed_hat_on_a_slice_does_not_hover(self):
        """(it stands on its brim there, as high as it is deep; one that is really in the air is still told)"""
        for species, style in (("bear", "food"), ("cat", "flatface")):
            with self.subTest(toy=f"{species} {style}"):
                self.assertFalse([f for f in self.hat(species, style, "straw").flags if "hovers" in f])

    def test_hair_comes_out_from_under_its_edge(self):
        """(it lay over the hat and through it)"""
        for style, kind in (("chibi", "beanie"), ("chibi", "straw"), ("mini", "beanie")):
            with self.subTest(style=style, kind=kind):
                toy = self.hat("highland", style, kind)
                hair = np.vstack([m["V"] for m in toy.build(ku=2, kv=2) if m["name"].startswith("fringe@")])
                hair, hat = hair - [0, toy.ground_shift, 0], points(toy, "hat")
                over = (hair[:, 1] > np.percentile(hat[:, 1], 3) + 6.0) & (toy.inst["hat"].signed_distance(hair)[0] > 1.0)
                self.assertLess(float(over.mean()), 0.05)
                self.assertLess(float(hair[:, 1].min()), float(hat[:, 1].min()))                # (but it is seen under it)

    def test_an_ear_that_lies_over_its_brim_is_no_helicopter(self):
        for species, style, kind in (("dog", "chibi", "cap"), ("dog", "classic", "cowboy")):
            with self.subTest(toy=f"{species} {style}", kind=kind):
                self.assertFalse([f for f in self.hat(species, style, kind).flags if "helicopter" in f])


class TestWholeOnAHat(AccessoryBase):
    """What stands on a head under a hat is whole on the hat, comes out of it, or is not there: no tips come up through the
    fabric and no ears are cut by it."""

    def test_spikes_plates_and_leaves_are_left_off_under_it(self):
        for species, kind, name in (("dino", "beanie", "spike"), ("stegosaurus", "bucket", "plate"),
                                    ("strawberry cow", "straw", "leaf")):
            with self.subTest(species=species, kind=kind):
                self.assertIn("head", sewn_on(Toy(dressed(species, "chibi")), name).values())
                self.assertNotIn("head", sewn_on(in_hat(species, "chibi", kind), name).values())
        toy = in_hat("stegosaurus", "chibi", "bucket")                                  # (those on its back are still there)
        self.assertTrue(sewn_on(toy, "plate"))
        for name in sewn_on(toy, "plate"):
            self.assertLess(in_it(toy, name), 0.1, name)                                # (the tip of one may end under its brim)

    def test_horns_and_a_comb_are_sewn_on_it_whole(self):
        for species, kind, word in (("giraffe", "beanie", "ossicone"), ("cow", "cowboy", "horn"), ("goat", "cowboy", "horn"),
                                    ("rooster", "bucket", "comb")):
            with self.subTest(species=species, kind=kind):
                toy = in_hat(species, "chibi", kind)
                self.assertEqual(set(sewn_on(toy, word).values()), {"hat"})
                for name in (n for n in toy.inst if n.startswith(word)):
                    self.assertLess(in_it(toy, name), 0.2, name)
                    # (in the crease of a cowboy hat, or behind the front of it, only two tips were seen)
                    self.assertLess(float(covered(toy, "hat", points(toy, name)[::4]).mean()), 0.25, name)

    def test_horns_stand_beside_a_pompom_not_in_it(self):
        toy = in_hat("giraffe", "chibi", "beanie")
        ball = next(m["V"] for m in toy.build(ku=2, kv=2) if m["name"].startswith("pompom@")) - [0, toy.ground_shift, 0]
        far = np.linalg.norm(points(toy, "ossicone_L") - ball.mean(0), axis=1)
        self.assertGreater(float(far.min()), 0.4 * float(np.ptp(ball[:, 0])))

    def test_a_comb_there_is_no_room_for_goes_with_its_lobes(self):
        """(on a point and under a pompom the middle of it was left off and its sides stayed there as two red dots)"""
        self.assertEqual(len(sewn_on(Toy(dressed("rooster", "chibi")), "comb")), 2)
        for kind in ("witch", "santa", "beanie", "grad"):
            self.assertEqual(sewn_on(in_hat("rooster", "chibi", kind), "comb"), {}, kind)
        self.assertEqual(sewn_on(in_hat("whale", "chibi", "witch"), "spout"), {})

    def test_upright_ears_are_seen_on_a_cowboy_hat(self):
        """(an oval hat is wider at the sides than its rounds are on the average: a raccoon's ears were in it)"""
        toy = in_hat("raccoon", "chibi", "cowboy")
        for ear in ("ear_L", "ear_R"):
            self.assertLess(in_it(toy, ear), 0.4)
            self.assertLess(float(covered(toy, "hat", points(toy, ear)[::4]).mean()), 0.45)

    def test_tiny_ears_are_left_off_under_a_beanie(self):
        self.assertEqual(sewn_on(in_hat("hedgehog", "chibi", "beanie"), "ear"), {})
        self.assertTrue(sewn_on(in_hat("cat", "chibi", "beanie"), "ear"))

    def test_no_mane_grows_through_it(self):
        toy = in_hat("lion", "chibi", "witch")
        mane = np.vstack([m["V"] for m in toy.build(ku=2, kv=2) if m["name"].startswith("fringe@head")]) - [0, toy.ground_shift, 0]
        hat = toy.inst["hat"]
        brim = float(brim_round(hat.p.counts, [r.loop for r in hat.p.rounds]))
        edge = float(hat.base(np.full(24, brim), np.arange(24) * np.pi / 12)[:, 1].max())
        self.assertLess(float((mane[:, 1] > edge + 2.0).mean()), 0.01)

    def test_a_graduation_cap_has_them_on_its_board_beside_it_or_below(self):
        for species, word, on in (("cat", "ear", "hat_board"), ("frog", "bump", "hat_board"), ("cow", "horn", "hat_board"),
                                  ("cow", "ear", "head"), ("bear", "ear", "hat_board"), ("dog", "ear", "head")):
            with self.subTest(species=species, piece=word):
                self.assertEqual(sewn_on(in_hat(species, "chibi", "grad"), word)[word], on)
        self.assertGreater(min(open_eyes(in_hat("frog", "chibi", "grad"), "hat")), 0.99)
        for species, ear, hidden in (("cat", "ear_L", 0.1), ("cow", "ear_L", 0.1), ("bear", "ear_L", 0.1), ("dog", "ear_L", 0.45)):
            with self.subTest(species=species):
                toy = in_hat(species, "chibi", "grad")
                self.assertLess(float(covered(toy, "hat", points(toy, ear)[::4]).mean()), hidden)
        cap = dressed("cat", "chibi", {"id": "hat", "preset": "hat", "kind": "grad"})
        en, ru = self.pattern(cap), self.pattern(cap, "ru")
        self.assertRegex(en, r"[\d.]+ mm from the middle of the Mortarboard top toward its front left edge")
        self.assertRegex(ru, r"в [\d,]+ мм от середины верха академической шапочки, по направлению к переднему левому краю")
        self.assert_rebuilds(cap)

    def test_worn_on_the_first_round_or_the_last_it_sits_on_top(self):
        """(a hat worn at a lean goes on with its axis through the middle of the head: on "round 1" it stood in the air. Which
        end of a piece is up is for the engine to know: a witch hat hung on the back of a mochi, a bonnet stood on its frill)"""
        for style, kind, places in (("chibi", "straw", (1, "end")), ("chibi", "bonnet", (1, "start")), ("mochi", "witch", (1, "start")),
                                    ("mochi", "bonnet", (0,)), ("chibi", "beanie", ("end",)), ("mochi", "beanie", (0, 1))):
            for place in places:
                with self.subTest(style=style, kind=kind, place=place):
                    hat = {"id": "hat", "preset": "beanie", "pompom": True} if kind == "beanie" else \
                        {"id": "hat", "preset": "hat", "kind": kind}
                    spec = dressed("cat", style, hat)
                    spec["assembly"][-1]["at"] = {"round": place, "az": 0}
                    np.testing.assert_allclose(points(Toy(spec), "hat"), points(in_hat("cat", style, kind), "hat"), atol=1e-6)

    def test_it_sits_on_the_back_of_a_small_head(self):
        """(the eyes of a finger puppet are near the top of its head: a brim was before them)"""
        for species, kind, seen in (("cow", "straw", 0.55), ("cow", "bucket", 0.45), ("cat", "bonnet", 0.9), ("cat", "witch", 0.95)):
            with self.subTest(species=species, kind=kind):
                self.assertGreater(min(open_eyes(in_hat(species, "puppet", kind, "tube"), "hat")), seen)
        back = {style: next(e["dir"][2] for e in in_hat("cat", style, "straw", on).spec["assembly"] if e["part"] == "hat")
                for style, on in (("puppet", "tube"), ("chibi", None))}
        self.assertGreater(back["puppet"], presets.CAP_BACK)
        self.assertLessEqual(back["chibi"], presets.CAP_BACK)                           # (over brows it goes no farther back)


class TestBonnet(AccessoryBase):
    """A round cap worn on the back of the head, a frill round the face; a mob cap on a toy that is all in one piece."""

    def test_it_is_made_for_the_head_and_frames_the_face(self):
        for species, style in (("cat", "chibi"), ("bear", "classic"), ("cow", "chibi"), ("cat", "micro")):
            with self.subTest(toy=f"{species} {style}"):
                toy = in_hat(species, style, "bonnet")
                self.assertEqual(self.flags(toy, species, style), [])
                self.assertEqual(min(open_eyes(toy, "hat")), 1.0)
                self.assertFalse(covered(toy, "hat", mouth(toy)).any())
                hat, head = toy.inst["hat"], toy.inst["head"]
                loops = [r.loop for r in hat.p.rounds]
                frill = brim_round(hat.p.counts, loops)
                self.assertEqual(loops[frill - 1], "rib")
                self.assertEqual(padded_crown(hat.p.counts, loops, 4.0, 3.6), 0)
                turn = np.arange(48) * np.pi / 24
                crown = np.vstack([hat.base(np.full(48, t), turn) for t in np.linspace(1.0, frill, 8)])
                off = head.signed_distance(crown)[0]
                self.assertGreater(float(off.min()), 0.0)
                self.assertLess(float(np.median(off)), 8.0, "it lies on the head, no second ball behind it")
                edge, rim = (hat.base(np.full(48, float(t)), turn) for t in (frill, hat.p.N))
                middle = head.samples()[0].mean(0)
                self.assertGreater(float(edge[:, 2].max()), float(middle[2]), "it comes round to the front")
                self.assertLess(float(edge[:, 2].max()), min(float(at[2]) for at, _ in eyes(toy)), "the face is before it")
                self.assertGreater(float(np.ptp(rim[:, 0])), float(np.ptp(edge[:, 0])) + 6.0, "its frill stands out")

    def test_a_frogs_eyes_are_before_it(self):
        toy = in_hat("frog", "chibi", "bonnet")
        self.assertEqual(min(open_eyes(toy, "hat")), 1.0)
        self.assertEqual(sewn_on(toy, "bump"), {"bump": "head"})

    def test_ears_and_horns_are_whole_on_it(self):
        toy = in_hat("cow", "chibi", "bonnet")
        self.assertEqual(sewn_on(toy, "horn"), {"horn": "hat"})
        for name in ("horn_L", "horn_R"):
            self.assertLess(in_it(toy, name), 0.2)
        self.assertEqual(sewn_on(in_hat("dino", "chibi", "bonnet"), "spike").get("spike0"), None)

    def test_a_bow_only_where_there_is_none(self):
        bonnet = {"id": "hat", "preset": "hat", "kind": "bonnet"}
        self.assertIn("hat_knot", in_hat("cat", "chibi", "bonnet").inst)
        spec = copy.deepcopy(starter.make("cat", "chibi")["spec"])                      # (it comes with its own bow)
        spec["parts"].append(dict(bonnet))
        spec["assembly"].append({"part": "hat", "on": "head"})
        self.assertNotIn("hat_knot", Toy(spec).inst)
        self.assertNotIn("hat_knot", in_hat("cat", "inobject", "bonnet").inst, "it came out through the wall of the cup")
        self.assertIn("hat_knot", Toy(dressed("cat", "inobject", dict(bonnet, bow=True))).inst)

    def test_a_toy_in_one_piece_wears_a_mob_cap(self):
        for species, style in (("cat", "mochi"), ("frog", "blind"), ("bear", "weighted")):
            with self.subTest(toy=f"{species} {style}"):
                toy = in_hat(species, style, "bonnet")
                self.assertEqual(self.flags(toy, species, style), [])
                worn = next(e for e in toy.spec["assembly"] if e["part"] == "hat")
                self.assertEqual(worn["dir"][1], -1.0)
                self.assertGreater(min(open_eyes(toy, "hat")), 0.9)
                self.assertNotIn("hat_knot", toy.inst)
                self.assertGreater(toy.inst["hat"].p.crown, 0, "a full crown, on its stuffing")

    def test_the_pattern_says_how_and_gives_it_back(self):
        spec = dressed("cat", "chibi", {"id": "hat", "preset": "hat", "kind": "bonnet"})
        for text, words in ((self.pattern(spec), ("its ribbed edge round the face and its frill in front of that",
                                                  "Put no stuffing under it: it lies right on the head")),
                            (self.pattern(spec, "ru"), ("край с резинкой — вокруг личика, рюша — перед ним",
                                                        "Набивку не подкладывайте: деталь лежит прямо на основе"))):
            for word in words:
                self.assertIn(word, text)
        for species, style in (("cat", "chibi"), ("cow", "micro"), ("cat", "mochi")):
            with self.subTest(toy=f"{species} {style}"):
                self.assert_rebuilds(dressed(species, style, {"id": "hat", "preset": "hat", "kind": "bonnet"}))


class TestGlasses(AccessoryBase):
    """A round rim before each eye, a bridge over the nose and two arms to the ears."""
    TOYS = (("cat", "chibi"), ("bear", "loaf"), ("bunny", "flatface"), ("bear", "food"), ("pig", "micro"), GHOST,
            ("bear", "weighted"), ("cat", "sleepy"))                                # (embroidered eyes, closed ones)

    def glasses(self, species, style, **keys):
        spec = dressed(species, style, {"id": "glasses", "preset": "glasses", **keys})
        toy = Toy(spec)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy, spec

    def test_each_rim_goes_round_an_eye_clear_of_the_mouth(self):
        """(the hoops stood across the eyes, seen from the front as two bars)"""
        for species, style in self.TOYS:
            with self.subTest(toy=f"{species} {style}"):
                toy, _ = self.glasses(species, style)
                rims = {m["name"][-1]: m["V"] - [0, toy.ground_shift, 0] for m in toy.build(ku=2, kv=2)
                        if m["name"].startswith("glasses_")}
                self.assertEqual(sorted(rims), ["L", "R"])
                smile = mouth(toy)
                for eye, size in eyes(toy):
                    rim = rims["L" if eye[0] > 0 else "R"]
                    middle = rim.mean(0)
                    _, _, way = np.linalg.svd(rim - middle, full_matrices=False)
                    self.assertGreater(abs(float(way[2, 2])), 0.7)                      # it faces the front ...
                    away = np.linalg.norm((rim - eye) @ way[:2].T, axis=1)
                    self.assertGreater(float(away.min()), 0.42 * (size or 6.0))         # ... and the eye looks through it
                    for at in smile:
                        self.assertGreater(float(np.linalg.norm(rim - at, axis=1).min()), 0.8)

    def test_the_bridge_goes_over_the_muzzle(self):
        """(on a level with the eyes it ran into the muzzle and came out of it in dashes)"""
        for species in ("bear", "dog", "capybara"):
            with self.subTest(species=species):
                toy, _ = self.glasses(species, "chibi")
                bridge = next(f for f in toy.spec["face"] if f.get("id") == "glasses_bridge")
                middle = toy.inst["head"].point(*bridge["points"][len(bridge["points"]) // 2])[0]
                nose = points(toy, "muzzle")
                self.assertGreater(float(middle[1]), float(nose[np.abs(nose[:, 0]) < 4.0][:, 1].max()))

    def test_the_rim_shows_on_any_coat(self):
        for species, colour in (("cat", "black"), ("blackcat", "gold"), ("panda", "gold")):
            toy, _ = self.glasses(species, "chibi")
            self.assertEqual({f["colour"] for f in toy.spec["face"] if str(f.get("id")).startswith("glasses")}, {colour}, species)
        toy, _ = self.glasses("blackcat", "chibi", colour="red")                         # (one that is asked for is kept)
        self.assertEqual(next(p for p in toy.spec["parts"] if p["id"] == "glasses")["colour"], "red")

    def test_a_small_toy_has_a_thin_rim(self):
        thick = {style: next(p for p in self.glasses("cat", style)[0].spec["parts"] if p["id"] == "glasses")["cord"]["thickness_mm"]
                 for style in ("micro", "chibi")}
        self.assertLess(thick["micro"], thick["chibi"])

    def test_dark_lenses_lie_in_the_rims(self):
        for lens in ("satin", "felt"):
            toy, _ = self.glasses("cat", "food", kind="sunglasses", lens=lens)
            glass = next(f for f in toy.spec["face"] if f.get("id") == "glasses_lens")
            self.assertEqual((glass["type"], glass["mirror"]), (lens, True))
            at = toy.inst["body"].point(glass["at"]["round"], glass["at"]["az"])[0]
            rim = next(m["V"] for m in toy.build(ku=2, kv=2) if m["name"] == "glasses_L") - [0, toy.ground_shift, 0]
            self.assertLess(float(np.linalg.norm((rim.mean(0) - at)[:2])), 2.0)

    def test_the_pattern_names_the_pieces_and_gives_them_back(self):
        for species, style in (("cat", "chibi"), ("bear", "loaf"), ("bunny", "flatface")):
            with self.subTest(toy=f"{species} {style}"):
                self.assert_rebuilds(self.glasses(species, style)[1])
        spec = self.glasses("cat", "chibi")[1]
        en, ru = self.pattern(spec), self.pattern(spec, "ru")
        for text, words in ((en, ("**Strap, bridge of the glasses**", "**Strap, side arm of the glasses**")),
                            (ru, ("**Перемычка очков**", "**Дужка очков**"))):
            for word in words:
                self.assertIn(word, text)


class TestTogether(AccessoryBase):
    """Two things worn at once: each finds its place beside the other, or on it."""

    def both(self, species, style, *parts):
        spec = dressed(species, style)
        head = "head" if any(p["id"] == "head" for p in spec["parts"]) else "body"
        for part, on in parts:
            spec["parts"].append(dict(part))
            spec["assembly"].append({"part": part["id"], "on": head if on == "head" else on})
        toy = Toy(spec)
        toy.settled(ku=2, kv=2)
        self.assertEqual(self.flags(toy, species, style), [])
        return toy

    def test_a_flower_and_a_bow_are_sewn_on_the_hat(self):
        """(under the cuff they were hidden, or bent over its edge)"""
        flower = {"id": "flower", "preset": "head_top", "kind": "flower"}
        bow = {"id": "tie", "preset": "bow", "where": "ear_L"}
        for species, style, hat in (("cat", "chibi", "beanie"), ("dog", "mini", "beanie"), ("bunny", "loaf", "beanie"),
                                    ("dog", "chibi", "straw")):
            hat = {"id": "hat", "preset": "beanie"} if hat == "beanie" else {"id": "hat", "preset": "hat", "kind": hat}
            with self.subTest(toy=f"{species} {style}", hat=hat):
                toy = self.both(species, style, (hat, "head"), (flower, "head"))
                self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "flower")["on"], "hat")
                self.assertGreater(float(outside(toy, "flower", "hat").mean()), 0.0)
                sewn = toy.spec["assembly"]                                                   # (it is put on before them)
                self.assertLess([e["part"] for e in sewn].index("hat"), min(i for i, e in enumerate(sewn) if e.get("on") == "hat"))
                toy = self.both(species, style, (hat, "head"), (bow, "head"))
                self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "tie")["on"], "hat")

    def test_headphones_and_a_crown_are_no_head(self):
        """(their names begin with one: a bow found no ear there, a scarf went round the crown)"""
        for name in ("head", "head_L", "bear_head"):
            self.assertTrue(presets.is_head(name), name)
        for name in ("headphones", "head_top", "headband", "headscarf"):
            self.assertFalse(presets.is_head(name), name)
        phones, crown = {"id": "headphones", "preset": "headphones"}, {"id": "head_top", "preset": "head_top", "kind": "crown"}
        for worn in (phones, crown):
            with self.subTest(worn=worn["id"]):
                toy = self.both("cat", "chibi", (worn, "head"), ({"id": "tie", "preset": "bow", "where": "ear_L"}, "head"))
                self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "tie")["on"], "head")
                scarf = ({"id": "scarf", "preset": "scarf"}, "body")
                alone, beside = (points(self.both("cat", "mochi", *q), "scarf") for q in ((scarf,), ((worn, "body"), scarf)))
                self.assertLess(float(np.abs(alone.mean(0) - beside.mean(0)).max()), 1.5)        # (it makes room for a cup)

    def test_a_kerchief_is_tied_beside_a_backpack(self):
        pack, kerchief = ({"id": "pack", "preset": "backpack"}, "body"), ({"id": "wear", "preset": "bandana"}, "body")
        for species, style in (("cat", "chibi"), ("dog", "classic")):
            for parts in ((pack, kerchief), (kerchief, pack)):
                with self.subTest(toy=f"{species} {style}", first=parts[0][0]["id"]):
                    toy = self.both(species, style, *parts)
                    self.assertGreater(float(outside(toy, "wear_knot", "pack").min()), -1.0)
                    self.assertGreater(abs(float(points(toy, "wear_knot")[:, 0].mean())), 5.0)
        self.assertLess(abs(float(points(self.both("cat", "chibi", kerchief), "wear_knot")[:, 0].mean())), 2.0)

    def test_a_bag_lies_on_the_kerchief_of_a_lying_toy(self):
        for species in ("cat", "bunny"):
            with self.subTest(species=species):
                toy = self.both(species, "loaf", ({"id": "wear", "preset": "bandana"}, "body"),
                                ({"id": "pack", "preset": "backpack"}, "body"))
                bib = toy.inst["pack"].signed_distance(points(toy, "wear_bib"))[0]
                self.assertGreater(float((bib > 0.0).mean()), 0.1)                           # (its corners are seen)

    def test_a_cushion_and_a_mug_have_no_back_for_a_bag(self):
        for style in ("flatface", "inobject"):
            with self.subTest(style=style), self.assertRaisesRegex(ValueError, "a backpack needs a back"):
                Toy(dressed("cat", style, {"id": "pack", "preset": "backpack"}, "body"))


if __name__ == "__main__":
    unittest.main()
