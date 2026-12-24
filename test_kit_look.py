"""The look the kit's animals share, after the concept pictures: a head that is a ball with the eyes at its middle, soft ears
with a rim round their light inside, faces and marks that keep it when a breed changes the shape.

    python -m unittest amikit.test_kit_look
"""
import copy
import functools
import unittest

import numpy as np

from amikit import coats, custom, library, starter
from amikit.rounds import counts
from amikit.toy import Toy

SITTING = ("chibi", "classic", "family", "jumbo", "jellycat", "clothes", "costume", "inobject", "pocket", "lovey", "jointed",
           "fluffy", "sleepy", "longleg", "realistic")


@functools.lru_cache(maxsize=None)
def _made(species, style, breed=None):
    return starter.make(species, style, breed=breed)["spec"]


def made(species, style, breed=None, *ops):
    spec = copy.deepcopy(_made(species, style, breed))
    for op in ops:
        custom.apply_op(spec, op)
    return spec


@functools.lru_cache(maxsize=None)
def _toy(species, style, breed=None):
    return Toy(made(species, style, breed))


def part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def one(toy, role):
    return next((i for i in toy.inst.values() if custom.role_of(i.p.id) == role), None)


def high_and_wide(inst):
    skin = np.ptp(inst.samples()[0], axis=0)
    return float(skin[1]), float(skin[0])


class Heads(unittest.TestCase):
    def test_a_head_is_a_ball_with_its_eyes_at_the_middle(self):
        """(fewer straight rounds made it a bun)"""
        for style in SITTING:
            for species in ("cat", "bear"):
                with self.subTest(toy=f"{species} {style}"):
                    toy = _toy(species, style)
                    head = toy.inst["head"]
                    high, wide = high_and_wide(head)
                    self.assertTrue(0.84 < high / wide < 1.0, high / wide)
                    _, r, az, *_ = coats.face_frame(toy.spec)
                    eye = (head.point(r, az)[0][1] - head.samples()[0][:, 1].min()) / high
                    self.assertTrue(0.36 < eye < 0.65, eye)

    def test_a_ball_of_any_size(self):
        yarn = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
        for M in (36, 48, 60, 72):
            with self.subTest(stitches=M):
                self.assertEqual(library.as_ball(library.ball_steps(M)), (M, round(M / 5) - 3))
                toy = Toy({"name": "ball", "yarn": yarn, "colours": {"main": "#d9b489"},
                           "parts": [{"id": "head", "rounds": library.ball_steps(M), "colour": "main", "stuff": "firm"}],
                           "assembly": [{"part": "head", "axis": [0, 1, 0]}]})
                high, wide = high_and_wide(toy.inst["head"])
                self.assertTrue(0.86 < high / wide < 0.96, high / wide)

    def test_a_breeds_head_stays_a_ball(self):
        """`size`, `width` and `length` change a ball into another one: scaled round by round it had a flat crown, and a
        narrower head came out taller."""
        for style in ("classic", "chibi"):
            before = high_and_wide(_toy("dog", style).inst["head"])
            for key, f in (("size", 1.15), ("width", 1.2), ("width", 0.85), ("length", 1.25)):
                with self.subTest(style=style, change=f"{key} {f}"):
                    spec = made("dog", style, None, {"op": "shape", "target": "head", key: f})
                    self.assertIsNotNone(library.as_ball(part(spec, "head")["rounds"]))
                    high, wide = high_and_wide(Toy(spec).inst["head"])
                    want = {"size": (f, f), "width": (1.0, f), "length": (f, 1.0)}[key]
                    self.assertAlmostEqual(high / before[0], want[0], delta=0.06)
                    self.assertAlmostEqual(wide / before[1], want[1], delta=0.06)

    def test_its_face_moves_with_it(self):
        """A muzzle stands as far out of a bigger head as of the first one, and the eyes stay over it."""
        def out(spec):
            toy = Toy(spec)
            tip = toy.inst["muzzle"].samples()[0][:, 2].max()
            return float(tip - toy.inst["head"].samples()[0][:, 2].max()), toy.flags
        for style in ("classic", "chibi"):
            with self.subTest(style=style):
                first, flags = out(made("dog", style))
                grown, more = out(made("dog", style, None, {"op": "shape", "target": "head", "size": 1.15}))
                self.assertGreater(grown, 0.6 * first)
                self.assertEqual(len(more), len(flags))


class Ears(unittest.TestCase):
    def test_a_round_ear_wears_a_light_disc_with_a_rim_round_it(self):
        for style in ("chibi", "classic", "mini", "loaf", "realistic", "clothes", "pocket", "jellycat"):
            with self.subTest(style=style):
                toy = _toy("bear", style)
                ear, disc = one(toy, "ear"), one(toy, "inner_ear")
                seam = next(e for e in toy.spec["assembly"] if e["part"] == disc.p.id)
                self.assertTrue(seam.get("applique"))
                self.assertTrue(0.4 < disc.p.max_radius() / ear.p.max_radius() < 0.7)
                self.assertGreater(coats.lightness(toy.spec, disc.p.d["colour"]), coats.lightness(toy.spec, ear.p.d["colour"]) + 5)

    def test_a_long_ear_has_a_leaf_sewn_in(self):
        for style in ("chibi", "classic", "loaf", "flatface"):
            with self.subTest(style=style):
                toy = _toy("bunny", style)
                ear, leaf = one(toy, "ear"), one(toy, "inner_ear")
                skin, light = (np.ptp(i.samples()[0], axis=0) for i in (ear, leaf))
                self.assertLess(float(light.max()), 0.92 * float(skin.max()))
                self.assertGreater(float(light.max()), 0.45 * float(skin.max()))

    def test_a_lining_goes_with_its_ear(self):
        """It grows with the ear, takes the colour asked for the inside, and comes off when the ear becomes one that shows
        none."""
        plain = made("bear", "classic")
        disc = max(counts(part(plain, "inner_ear")["rounds"]))
        big = made("bear", "classic", None, {"op": "ears", "kind": "round", "size": 1.5})
        lined = part(big, "inner_ear")
        self.assertTrue(lined is None or max(counts(lined["rounds"])) > disc)
        pink = made("bear", "classic", None, {"op": "marking", "kind": "inner_ears", "colour": "#f28a9b"})
        self.assertEqual(pink["colours"][part(pink, "inner_ear")["colour"]], "#f28a9b")
        for kind in ("pointed", "floppy", "none"):
            with self.subTest(kind=kind):
                spec = made("bear", "classic", None, {"op": "ears", "kind": kind})
                self.assertFalse([p["id"] for p in spec["parts"] if custom.role_of(p["id"]) == "inner_ear"])
                self.assertFalse([e for e in spec["assembly"] if custom.role_of(e["part"]) == "inner_ear"])
                Toy(spec)

    def test_a_dogs_folded_ear_is_a_button_and_a_floppy_one_a_flap(self):
        for style in ("chibi", "classic", "mini"):
            with self.subTest(style=style):
                folded = Toy(made("dog", style, None, {"op": "ears", "kind": "folded"}))
                floppy = Toy(made("dog", style, None, {"op": "ears", "kind": "floppy"}))
                low = []
                for ear in (one(folded, "ear"), one(floppy, "ear")):
                    seam = ear.base(np.full(24, float(ear.p.N)), np.linspace(0, 2 * np.pi, 24, endpoint=False))[:, 1].mean()
                    low.append(float(seam - ear.samples()[0][:, 1].min()))
                self.assertLess(low[0], 0.45 * low[1])                      # (a button stands up from its seam and tips over)
                self.assertEqual(custom.ear_kind(floppy.spec, one(floppy, "ear").p.id), "floppy")


def low(inst):
    return float(inst.samples()[0][:, 1].min())


class OnTheTable(unittest.TestCase):
    """What sticks out of a toy or hangs from it lies on the table; it does not hold the toy up."""

    def _ball(self, **entry):
        """A ball with a long thin tail."""
        return Toy({"name": "t", "colours": {"main": "#a08060"}, "face": [],
                    "parts": [{"id": "body", "rounds": library.ball_steps(48), "colour": "main"},
                              {"id": "tail", "rounds": ["mr 6", "10", "even 12"], "colour": "main", "end": "open", "stuff": "light"}],
                    "assembly": [{"part": "body"}, {"part": "tail", "on": "body", **entry}]})

    def test_a_tail_that_points_through_the_table_is_turned_up(self):
        toy = self._ball(at={"round": 5, "az": 180}, dir=[0.2, -1, -1])
        entry = next(e for e in toy.entries if e["name"] == "tail")
        self.assertGreater(low(toy.inst["tail"]), low(toy.inst["body"]) - 1.0)
        self.assertLess(low(toy.inst["tail"]), low(toy.inst["body"]) + 3.0)         # (no further than that)
        self.assertAlmostEqual(entry["dir"][0] / entry["dir"][2], -0.2, delta=0.01)
        free = self._ball(at={"round": 14, "az": 180}, dir=[0.2, 0.3, -1])
        self.assertEqual(next(e for e in free.entries if e["name"] == "tail")["dir"], [0.2, 0.3, -1])

    def test_a_toy_stands_on_the_tail_it_ends_in(self):
        """(a mermaid)"""
        toy = self._ball(at={"round": "start"}, dir=[0, -1, 0])
        self.assertLess(low(toy.inst["tail"]), low(toy.inst["body"]) - 30.0)

    def test_the_two_wings_of_a_pair_go_the_same_way(self):
        spec = {"name": "t", "colours": {"main": "#a08060"}, "face": [],
                "parts": [{"id": "body", "rounds": library.ball_steps(48), "colour": "main"},
                          {"id": "wing", "rounds": ["mr 6", "12", "even 9"], "colour": "main", "end": "open", "stuff": "light",
                           "flatten": 0.5}],
                "assembly": [{"part": "body"}, {"part": "wing", "on": "body", "at": {"round": 5, "az": 90}, "dir": [1, -1, -0.4],
                                                "mirror": True}]}
        toy = Toy(spec)
        left, right = (next(e for e in toy.entries if e["name"] == n)["dir"] for n in ("wing_L", "wing_R"))
        self.assertGreater(left[1], -0.65)
        np.testing.assert_allclose(right, np.array(left) * [-1, 1, 1], atol=1e-6)

    def test_breeds_with_long_ears_and_tails(self):
        for species, style, breed in (("dog", "loaf", "poodle"), ("bunny", "micro", "holland_lop"), ("bunny", "lovey", "holland_lop"),
                                      ("bird", "sleepy", "budgie"), ("bird", "micro", "budgie"), ("squirrel", "sleepy", "red_squirrel"),
                                      ("chick", "weighted", "rooster")):
            with self.subTest(toy=f"{breed} {style}"):
                toy = Toy(made(species, style, breed))
                toy.build(2, 2)
                self.assertFalse([f for f in toy.flags if f.startswith("ground: the toy rests")])

    def test_a_tiny_lops_ears_are_shorter_than_the_bunny(self):
        toy = _toy("bunny", "micro", "holland_lop")
        high = np.ptp(np.concatenate([i.samples()[0][:, 1] for i in toy.inst.values() if i.p.id != "ear"]))
        self.assertLess(np.ptp(toy.inst["ear_L"].samples()[0][:, 1]), 0.7 * high)

    def test_a_sprawled_toys_legs_lie_on_the_table(self):
        """(they stuck out of its flanks, more than a leg's width above it)"""
        for species, breed in (("dog", None), ("cat", None), ("dog", "corgi"), ("dog", "saint_bernard")):
            toy = _toy(species, "sprawl", breed)
            for leg in ("front_leg_L", "hind_leg_L"):
                self.assertLess(low(toy.inst[leg]) - low(toy.inst["body"]), 8.0, (breed or species, leg))


class InACup(unittest.TestCase):
    """The body of an animal in a cup is inside it: what belongs outside hangs over the rim. A tail sewn on the body went through
    the wall of the cup, and through the saucer."""

    def _out(self, toy, name):
        """How far the piece is outside the cup's wall, below its rim (mm; the seam's own rounds left out)."""
        cup, inst = toy.inst["cup"], toy.inst[name]
        X, _, T = inst.kd()[1:]
        X = X[(T < inst.p.M - 2.0) & (X[:, 1] < cup.samples()[0][:, 1].max() - 2.0)]
        return cup.signed_distance(X)[0].min() if len(X) else 99.0

    def test_a_tail_stands_up_behind_the_rim(self):
        for breed in ("red_squirrel", "red_fox", "snow_leopard"):
            with self.subTest(breed=breed):
                toy = _toy(starter.breeds()[breed]["species"], "inobject", breed)
                entry = next(e for e in toy.entries if e["part"] == "tail")
                self.assertEqual(entry["on"], "cup")
                self.assertGreater(self._out(toy, "tail"), -1.0)
                tail, head = (toy.inst[n].samples()[0] for n in ("tail", "head"))
                self.assertLess(tail[:, 0].min(), head[:, 0].min())                    # (in sight beside the head ...)
                self.assertGreater(toy.inst["handle"].samples()[0][:, 0].mean(), 0)      # (... and not over the handle)

    def test_a_birds_wings_hang_over_the_rim(self):
        toy = _toy("chick", "inobject", "rooster")
        for name in ("wing_L", "wing_R"):
            self.assertEqual(next(e for e in toy.entries if e["name"] == name)["on"], "cup")
            self.assertGreater(self._out(toy, name), -2.2)                            # (its fabric lies on the wall)
        self.assertEqual(next(e for e in toy.entries if e["part"] == "tail")["on"], "cup")
        self.assertIsNone(part(made("bird", "inobject", "eagle_owl"), "tail"))         # (one that does not stand up is not seen)


class Animals(unittest.TestCase):
    def test_round_ears_of_a_lying_toy_sit_beside_its_face(self):
        """(an elephant's, a monkey's and a hedgehog's were on its nose)"""
        for species in ("elephant", "monkey", "hedgehog", "koala"):
            with self.subTest(species=species):
                spec = made(starter.breeds()[species]["species"], "loaf", species)
                toy = Toy(spec)
                ear, body = toy.inst["ear_L"].samples()[0].mean(0), toy.inst["body"]
                eye = body.point(*(coats.eye_items(spec)[0]["at"][k] for k in ("round", "az")))[0]
                self.assertGreater(abs(ear[0]), abs(eye[0]))
                self.assertLess(ear[2], eye[2] - 5.0)
                self.assertFalse([f for f in toy.flags if "but body has rounds" in f])

    def test_a_squirrels_tail_is_seen_beside_a_toy_in_one_piece(self):
        for style in ("mochi", "mini", "weighted"):
            with self.subTest(style=style):
                toy = _toy("squirrel", style, "red_squirrel")
                tail, body = (toy.inst[n].samples()[0] for n in ("tail", "body"))
                self.assertGreater(np.abs(tail[:, 0]).max(), body[:, 0].max())
                self.assertGreater(low(toy.inst["tail"]), low(toy.inst["body"]) + 5.0)
                tip = toy.inst["tail"].base(np.array([0.0]), np.array([0.0]))[0]
                top = tail[np.argmax(tail[:, 1])]
                self.assertLess(tip[2], top[2] + 1.0)                                  # (it curls away from the back)

    def test_a_white_dog_that_sleeps_has_its_coloured_head(self):
        for style in ("sleepy", "lovey"):
            made_ = starter.make("dog", style, breed="saint_bernard")
            zones = [z.get("id") for z in part(made_["spec"], "head")["colours"]]
            self.assertIn("mask", zones, style)
            self.assertFalse([s for s in made_["skipped"] if s.get("kind") == "mask"], style)

    def test_a_comb_stands_on_a_bare_crown(self):
        self.assertTrue([f for f in made("chick", "weighted")["face"] if f.get("id") == "tuft"])
        self.assertFalse([f for f in made("chick", "weighted", "rooster")["face"] if f.get("id") == "tuft"])

    def test_a_koalas_nose_goes_by_its_face(self):
        """(a toy that is all face and a small head have less of it)"""
        for style, least, most in (("chibi", 0.17, 0.22), ("longleg", 0.13, 0.18), ("mini", 0.12, 0.17), ("mochi", 0.12, 0.17)):
            with self.subTest(style=style):
                toy = _toy("koala", style)
                nose = next(f for f in toy.spec["face"] if f.get("id") == "nose")
                share = nose["width_mm"] / high_and_wide(toy.inst[nose["on"]])[1]
                self.assertTrue(least < share < most, share)


class Breeds(unittest.TestCase):
    """The marks of a breed on a toy whose face is near its muzzle."""

    def test_the_marks_of_a_black_and_tan_dog(self):
        """A dot over each eye, one however many marks ask for them, in place of the stitched brows. The muzzle is tan, but one in
        a colour of its own keeps it, and the cheeks beside it are tan; so are the paws of a dog without white socks."""
        for breed, style in (("rottweiler", "chibi"), ("dobermann", "mochi"), ("bernese", "classic"), ("miniature_pinscher", "mini")):
            with self.subTest(toy=f"{breed} {style}"):
                spec = made("dog", style, breed)
                names = [f["id"] for f in spec["face"] if f.get("id")]
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual([n for n in names if "brow" in n], ["spot_brow_L", "spot_brow_R"])
                own = breed == "bernese"
                self.assertEqual(part(spec, "muzzle")["colour"], "white" if own else "rust")
                self.assertEqual(sum(n.startswith("spot") and "brow" not in n for n in names), 2 if own else 0)
                socks = {z["colour"] for p in spec["parts"] for z in p.get("colours", []) if z.get("id") == "socks"}
                self.assertLessEqual(socks, {"white"} if own else {"rust"})
        self.assertFalse([p["id"] for p in made("dog", "mochi", "dobermann")["parts"] if custom.role_of(p["id"]) in ("arm", "leg")])

    def test_white_socks_take_the_place_of_tan_paws(self):
        spec = made("dog", "chibi", "rottweiler", {"op": "marking", "kind": "socks", "colour": "white"})
        for pid in ("arm", "leg"):
            self.assertEqual([z["colour"] for z in part(spec, pid)["colours"] if z.get("id") == "socks"], ["white"])

    def test_a_blaze_goes_in_under_the_muzzle(self):
        """(it ended over it, with the coat between them, or ran on behind it and through its stitches)"""
        for breed, style in (("saint_bernard", "classic"), ("bernese", "chibi"), ("border_collie", "classic"), ("rough_collie", "jumbo"),
                             ("boxer", "chibi")):
            with self.subTest(toy=f"{breed} {style}"):
                toy = _toy("dog", style, breed)
                blaze, muzzle = (toy.inst[n].samples()[0][:, 1] for n in ("blaze", "muzzle"))
                self.assertLess(blaze.min(), muzzle.max() + 1.0)
                self.assertGreater(blaze.min(), 0.5 * (muzzle.min() + muzzle.max()))

    def test_a_saint_bernard_has_a_rust_head(self):
        """With a white blaze and muzzle (it was white with half a face of rust)."""
        for style in ("chibi", "classic"):
            spec = made("dog", style, "saint_bernard")
            self.assertEqual([(z["id"], z["colour"]) for z in part(spec, "head")["colours"]], [("mask", "rust")])
            self.assertEqual({part(spec, pid)["colour"] for pid in ("muzzle", "blaze", "body")}, {"white"})
            self.assertEqual(part(spec, "ear")["colour"], "chocolate")

    def test_wrinkles_can_be_read_on_any_coat(self):
        for colour, darker in (("#1c1a1a", False), ("#6b4a35", False), ("#e8dcc8", True)):
            with self.subTest(coat=colour):
                spec = made("dog", "chibi", "labrador", {"op": "colour", "target": "all", "colour": colour},
                            {"op": "marking", "kind": "wrinkles"})
                line = next(f for f in spec["face"] if str(f.get("id")).startswith("wrinkle"))
                over = coats.lightness(spec, line["colour"]) - coats.lightness(spec, part(spec, "head")["colour"])
                self.assertTrue(-45 < over < -12 if darker else 12 < over < 45, over)          # (seen, but no war paint)

    def test_tails_of_toys_in_one_piece(self):
        """Made for a smaller body: a whippet's does not hold its toy up; a pug's curl, a beagle's flag and a bulldog's stub are
        not inside the body."""
        for breed, style in (("whippet", "mochi"), ("pug", "loaf"), ("pug", "mochi"), ("husky", "mochi"), ("beagle", "mochi"),
                             ("bulldog", "mochi")):
            with self.subTest(toy=f"{breed} {style}"):
                toy = _toy("dog", style, breed)
                tail, body = toy.inst["tail"], toy.inst["body"]
                X, _, T = tail.kd()[1:]
                inside = body.signed_distance(X[T < tail.p.M - 1.5])[0] < -0.8
                self.assertLess(inside.mean(), 0.3)
                self.assertGreater(low(tail), low(body) - 1.0)
                self.assertLess(np.ptp(X, axis=0).max(), 0.65 * high_and_wide(body)[1])


class Pairs(unittest.TestCase):
    def test_the_left_one_of_a_pair_comes_first(self):
        """Also when the two are turned out of the way (a chibi rooster's wings traded places, and with them the ops for the left
        one)."""
        for species, breed in (("chick", "rooster"), ("bird", "eagle_owl")):
            names = [n for n in _toy(species, "chibi", breed).inst if n.startswith("wing")]
            self.assertEqual(names, sorted(names), breed)


if __name__ == "__main__":
    unittest.main()
