"""The look the kit's animals share, after the concept pictures: a head that is a ball with the eyes at its middle, soft ears
with a rim round their light inside, faces and marks that keep it when a breed changes the shape.

    python -m unittest amikit.test_kit_look
"""
import copy
import functools
import unittest

import numpy as np

from amikit import coats, custom, library, presets, rounds, starter
from amikit.rounds import counts
from amikit.toy import LEAN, Toy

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
        """A little wider than high, like the heads of the concept pictures (with still fewer straight rounds it was a bun)."""
        for style in SITTING:
            for species in ("cat", "bear"):
                with self.subTest(toy=f"{species} {style}"):
                    toy = _toy(species, style)
                    head = toy.inst["head"]
                    high, wide = high_and_wide(head)
                    self.assertTrue(0.8 < high / wide < 1.0, high / wide)
                    _, r, az, *_ = coats.face_frame(toy.spec)
                    eye = (head.point(r, az)[0][1] - head.samples()[0][:, 1].min()) / high
                    self.assertTrue(0.36 < eye < 0.65, eye)

    def test_a_ball_of_any_size(self):
        yarn = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
        for M in (36, 48, 60, 72):
            with self.subTest(stitches=M):
                self.assertEqual(library.as_ball(library.ball_steps(M)), (M, round(M / 5) - 3, 2))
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

    def test_a_toy_that_is_all_one_ball_has_a_domed_crown(self):
        """A keychain is as high as it is wide, a mochi as high as on its concept picture, a pig the highest of them. With a crown
        that grows by six in every round but two they were barrels with flat tops."""
        def crown(inst):
            V = inst.samples()[0]
            out, down = np.hypot(V[:, 0] - V[:, 0].mean(), V[:, 2] - V[:, 2].mean()), (V[:, 1].max() - V[:, 1]) / np.ptp(V[:, 1])
            return out[np.abs(down - 0.1) < 0.03].max() / out.max()

        high = {}
        for style, species in (("mini", "cat"), ("mochi", "pig"), ("mochi", "cat"), ("mochi", "bear"), ("mochi", "bunny")):
            with self.subTest(toy=f"{species} {style}"):
                body = _toy(species, style).inst["body"]
                tall, wide = high_and_wide(body)
                self.assertLess(crown(body), 0.70)                                   # (a globe: 0.6)
                self.assertTrue(0.85 < tall / wide < 1.1, tall / wide)
                high[f"{species} {style}"] = tall / wide
        self.assertGreater(high["cat mini"], 0.95)
        self.assertEqual(sorted(high, key=high.get)[::-1][0], "pig mochi")
        self.assertTrue(high["cat mochi"] > high["bear mochi"] > high["bunny mochi"])

    def test_a_domed_ball_stays_one_in_another_size(self):
        def shape(steps):
            toy = Toy({"name": "ball", "yarn": {"stitch_mm": 4.0, "round_mm": 3.6}, "colours": {"main": "#d9b489"},
                       "parts": [{"id": "head", "rounds": steps, "colour": "main", "stuff": "firm"}],
                       "assembly": [{"part": "head", "axis": [0, 1, 0]}]})
            return high_and_wide(toy.inst["head"])

        steps = library.ball_steps(48, 3, 4)
        self.assertEqual(library.as_ball(steps), (48, 3, 4))
        high, wide = shape(steps)
        for f in (0.75, 1.25, 1.5):
            with self.subTest(size=f):
                bigger = library.resize_ball(steps, f, f)
                M, _, slow = library.as_ball(bigger)
                self.assertGreater(slow, 2)
                tall, broad = shape(bigger)
                self.assertAlmostEqual(broad / wide, f, delta=0.12)
                self.assertAlmostEqual((tall / broad) / (high / wide), 1.0, delta=0.11)

    def test_its_face_moves_with_it(self):
        """A muzzle stands out in front of the brow on a bigger and on a wider head too, and the eyes stay over it."""
        def out(spec):
            toy = Toy(spec)
            tip = toy.inst["muzzle"].samples()[0][:, 2].max()
            return float(tip - toy.inst["head"].samples()[0][:, 2].max()), toy.flags
        for style in ("classic", "chibi"):
            first, flags = out(made("dog", style))
            self.assertGreater(first, 1.0)                                                                       # (mm)
            for key, f in (("size", 1.15), ("width", 1.35)):
                with self.subTest(style=style, change=f"{key} {f}"):
                    grown, more = out(made("dog", style, None, {"op": "shape", "target": "head", key: f}))
                    self.assertGreater(grown, 1.0)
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

    def test_a_long_ear_is_light_inside(self):
        """The light is worked in, with a rim of the ear round it (a leaf sewn on it was one more piece to make)."""
        for style in ("chibi", "classic", "loaf", "flatface"):
            with self.subTest(style=style):
                toy = _toy("bunny", style)
                self.assertIsNone(one(toy, "inner_ear"))
                ear = one(toy, "ear")
                rows = toy.chart(ear)
                light = [sum(c != ear.p.colour for c in row) / len(row) for row in rows]
                self.assertEqual(light[:2], [0.0, 0.0])                                  # (the tip is as the ear)
                band = [share for share in light if share]
                self.assertTrue(all(0.07 < share < 0.45 for share in band), light)
                self.assertTrue(all(light[2:2 + len(band)]), light)
                self.assertGreater(len(band), {"chibi": 0.85, "loaf": 0.7}.get(style, 0.6) * len(light))      # (short of the head)

    def test_the_lining_of_a_long_ear_runs_straight_up(self):
        """The middle stitches of every round made a band with steps to one side and back, now one and now two stitches wide."""
        for style in ("mini", "mochi", "chibi", "longleg", "classic", "inobject", "realistic", "clothes", "pocket", "loaf"):
            with self.subTest(style=style):
                toy = _toy("bunny", style)
                ear, edges = toy.inst["ear_L"], []
                for i, row in enumerate(toy.chart(ear), 1):
                    n, light = len(row), np.array([c == "inner" for c in row])
                    off = (ear.az_of_theta(2 * np.pi * (np.arange(n) + 0.5 - LEAN * (i - 0.5)) / n) + 180) % 360 - 180
                    if light.any():
                        edges.append((n * off[light].min() / 360, n * off[light].max() / 360))
                edges = np.array(edges)
                self.assertLess(np.abs(edges.mean(axis=1)).max(), 1.0)                       # (stitches off the middle)
                steps = np.abs(np.diff(edges[1:-1], axis=0)) > 0.5                           # (its ends are round)
                self.assertLessEqual(steps.sum(), 2, edges)
                self.assertFalse(steps.all(axis=1).any())                                    # (it never goes a step to the side)
                self.assertTrue((np.diff(np.ptp(edges[3:-1], axis=1)) < 0.5).all())          # (nor gets wider again)

    def test_a_little_floppy_ear_hangs_as_well(self):
        """(made half as big it was bent half as far, and stood out from the head)"""
        for size in (0.5, 1.4):
            ear = part(made("dog", "chibi", None, {"op": "ears", "kind": "floppy", "size": size}), "ear")
            self.assertTrue(presets.hangs_down(ear), size)

    def test_a_puppet_puppys_ears_hang_beside_its_face(self):
        """(sewn on its small crown they stood out to the sides)"""
        toy = _toy("dog", "puppet")
        ear, eye = toy.inst["ear_L"], next(f for f in toy.spec["face"] if f["type"] == "safety_eye")
        tip, seam = (np.mean([ear.point(r, a)[0] for a in (0, 90, 180, 270)], axis=0) for r in (1, ear.p.N))
        self.assertLess(tip[1], toy.inst[eye["on"]].point(eye["at"]["round"], eye["at"]["az"])[0][1] - 5.0)
        self.assertGreater(seam[1] - tip[1], abs(tip[0] - seam[0]))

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
                self.assertLess(low[0], 0.65 * low[1])                      # (a button stands up from its seam and tips over)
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

    def test_the_legs_of_a_toy_that_sits_lie_on_the_table(self):
        """(they were stretched out 3 to 9 mm above it, and the toy balanced on its body)"""
        for style in ("chibi", "classic", "clothes", "costume", "family", "food", "jellycat", "jointed", "jumbo", "longleg",
                      "micro", "mini", "pocket", "realistic", "blind"):
            with self.subTest(style=style):
                toy = Toy(starter._build_class(style, "bear", {}))
                floor = min(low(i) for i in toy.inst.values())
                legs = [low(i) for i in toy.inst.values() if custom.role_of(i.p.id) == "hind_leg"]
                self.assertTrue(legs)
                self.assertLess(max(legs) - floor, 2.2)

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


class Outlines(unittest.TestCase):
    """The outlines of the toys, after those of the concept pictures."""

    def test_a_loaf_is_longer_than_wide(self):
        """(a body as long as wide was a ball with paws)"""
        for species in ("cat", "dog", "bunny", "bear", "fox"):
            with self.subTest(species=species):
                wide, high, long = np.ptp(_toy(species, "loaf").inst["body"].samples()[0], axis=0)
                self.assertGreater(long, 1.2 * wide)
                self.assertLess(high, 0.85 * wide)

    def test_a_sitting_body_is_plump(self):
        for species, style, least in (("bear", "classic", 0.82), ("cat", "family", 0.82), ("dog", "pocket", 0.88)):
            with self.subTest(toy=f"{species} {style}"):
                toy = _toy(species, style)
                self.assertGreater(high_and_wide(toy.inst["body"])[1], least * high_and_wide(toy.inst["head"])[1])

    def test_the_legs_of_a_sitting_toy_lie_on_the_table(self):
        """(a plumper body is deeper below its legs: they stood over the table)"""
        for species, style in (("cat", "classic"), ("bear", "family"), ("fox", "chibi"), ("dog", "jumbo"), ("bunny", "jellycat")):
            toy = _toy(species, style)
            table = min(i.samples()[0][..., 1].min() for i in toy.inst.values())
            for leg in ("leg_L", "leg_R"):
                with self.subTest(toy=f"{species} {style}", leg=leg):
                    self.assertLess(toy.inst[leg].samples()[0][..., 1].min() - table, 0.9)

    def test_a_heart_is_held_from_both_sides(self):
        """The round end of a paw is seen on each side of it, above the feet."""
        for species in ("bear", "cat", "bunny", "dog"):
            toy = _toy(species, "pocket")
            heart = toy.inst["heart"].samples()[0].reshape(-1, 3)
            for side, way in (("L", 1), ("R", -1)):
                with self.subTest(species=species, side=side):
                    paw, foot = (toy.inst[f"{limb}_{side}"].samples()[0].reshape(-1, 3) for limb in ("arm", "leg"))
                    end = paw[paw[:, 2] > paw[:, 2].max() - 6.0]
                    edge = (heart[np.abs(heart[:, 1] - end[:, 1].mean()) < 4.0, 0] * way).max()
                    self.assertTrue(0.0 < (end[:, 0] * way).mean() - edge < 14.0, (end[:, 0] * way).mean() - edge)
                    self.assertTrue(foot[:, 1].mean() + 6.0 < end[:, 1].mean() < heart[:, 1].max())

    def test_a_cub_sits_between_its_mothers_feet(self):
        toy = _toy("bear", "family")
        cub, left, right = (toy.inst[name].samples()[0].reshape(-1, 3) for name in ("baby_body", "leg_L", "leg_R"))
        self.assertTrue(right[:, 0].mean() < cub[:, 0].mean() < left[:, 0].mean())
        self.assertGreater(cub[:, 2].mean(), left[:, 2].mean())
        baby = [i for name, i in toy.inst.items() if name.startswith("baby_")]
        for name in ("leg_L", "leg_R", "body"):                                       # (they touch at most)
            for piece in baby:
                self.assertGreater(toy.inst[name].signed_distance(piece.samples()[0].reshape(-1, 3))[0].min(), 0.0, name)

    def test_a_calfs_smile_is_above_its_feet(self):
        """(on a toy that is one ball, below its big snout, their tops ran through it)"""
        toy = _toy("cow", "mini")
        limbs = np.vstack([i.samples()[0].reshape(-1, 3) for i in toy.inst.values() if i.p.id in ("arm", "foot")])
        smile = next(f for f in toy.spec["face"] if f.get("id") == "mouth")
        for at in smile["points"]:
            x, y, z = toy.inst["body"].point(*at)[0]
            before = limbs[(np.abs(limbs[:, 0] - x) < 2.5) & (limbs[:, 2] > z - 1.0)]
            self.assertTrue(not len(before) or before[:, 1].max() < y - 1.0, at)

    def test_ears_are_where_they_are_on_the_pictures(self):
        """How far down the head or the ball they are sewn on, a share of its rounds."""
        for species, style, least, most in (("dog", "classic", 0.22, 0.28), ("dog", "jumbo", 0.22, 0.28),
                                            ("bear", "classic", 0.2, 0.27), ("bear", "mini", 0.13, 0.22),
                                            ("cow", "mini", 0.13, 0.24), ("elephant", "jellycat", 0.36, 0.48)):
            with self.subTest(toy=f"{species} {style}"):
                toy = _toy(species, style)
                seam = next(e for e in toy.entries if e["part"] == "ear")
                n = len(toy.inst[seam["on"]].p.counts)
                down = seam["at"]["round"] if seam["on"] == "head" else n - seam["at"]["round"]
                self.assertTrue(least < down / n < most, down / n)


class InACup(unittest.TestCase):
    """The body of an animal in a cup is inside it: what belongs outside hangs over the rim. A tail sewn on the body went through
    the wall of the cup, and through the saucer."""

    def test_the_cup_stands_on_a_whole_saucer(self):
        """(it was a ring round the cup's foot, with a dark gap between them)"""
        toy = _toy("bear", "inobject")
        cup, saucer = (toy.inst[name].samples()[0] for name in ("cup", "saucer"))
        self.assertEqual(part(toy.spec, "saucer")["rounds"][0], "mr 6")
        cup, saucer = (X - 0.5 * (saucer.min(0) + saucer.max(0)) for X in (cup, saucer))
        self.assertLess(np.abs(cup.min(0) + cup.max(0))[[0, 2]].max(), 5.0)
        foot = cup[cup[:, 1] < cup[:, 1].min() + 1.0]
        under = saucer[np.hypot(saucer[:, 0], saucer[:, 2]) < np.hypot(foot[:, 0], foot[:, 2]).max()]
        self.assertTrue(-1.0 < foot[:, 1].min() - under[:, 1].max() < 2.0)                  # (a yarn's thickness)
        self.assertGreater(np.ptp(saucer[:, 0]), 1.15 * np.ptp(cup[:, 0]))
        self.assertLess(np.ptp(saucer[:, 1]), 0.2 * np.ptp(saucer[:, 0]))                   # (it lies flat)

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

    def test_the_eyes_of_a_frogs_hood_stand_apart(self):
        """(in the middle of the hood they ran into each other)"""
        toy = _toy("bear", "costume")
        left, right = (toy.inst[f"bump_{side}"].samples()[0].reshape(-1, 3) for side in "LR")
        self.assertGreater(left[:, 0].min() - right[:, 0].max(), 1.0)

    def test_an_elephants_ears_are_behind_its_face(self):
        """Their broad pink side to the front, but sewn on behind the middle of the head: beside the cheeks they were blinkers."""
        toy = _toy("elephant", "jellycat")
        ear, head = (toy.inst[name].samples()[0].reshape(-1, 3) for name in ("ear_L", "head"))
        self.assertLess(ear[:, 2].mean() - head[:, 2].mean(), -0.1 * np.ptp(head[:, 2]))
        self.assertGreater(ear[:, 0].max() - head[:, 0].max(), 0.5 * np.ptp(head[:, 0]))

    def test_a_dinos_crest_is_a_crown(self):
        """From the front and from both corners its first three spikes stand beside each other; one behind the other, on the
        line of sight, they were a horn."""
        def spikes(species, style, **kw):
            toy = Toy(starter.make(species, style, **kw)["spec"])
            return {n: i.samples()[0].reshape(-1, 3).mean(0) for n, i in toy.inst.items() if i.p.id == "spike"}

        for species, style in (("dino", "chibi"), ("dino", "longleg"), ("dino", "mochi"), ("dino", "mini"), ("bunny", "costume")):
            at = spikes(species, style)
            first = np.array([at[f"spike{i}"] for i in range(3)])
            for turned in (-35, 0, 35):
                with self.subTest(toy=f"{species} {style}", turned=turned):
                    angle = np.radians(turned)
                    self.assertGreater(np.ptp(first[:, 0] * np.cos(angle) - first[:, 2] * np.sin(angle)), 10.0)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                self.assertTrue(10.0 < np.linalg.norm(first[a] - first[b]) < 30.0)      # close together, but not in each other
        self.assertEqual(list(spikes("dino", "food")), ["spike1"])                       # one on the upper edge of a slice ...
        on_fish = np.array(list(spikes("dino", "food", options={"food": "sushi"}).values()))   # ... and three across the fish
        self.assertEqual(len(on_fish), 3)
        self.assertLess(np.ptp(on_fish[:, 1]), 3.0)
        self.assertGreater(np.ptp(on_fish[:, 0]), 15.0)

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
        for style, least, most in (("chibi", 0.2, 0.25), ("longleg", 0.16, 0.2), ("mini", 0.1, 0.14), ("mochi", 0.1, 0.14)):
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


class OneOfAKind(unittest.TestCase):
    """A toy has one belly, one blaze, one set of socks: a new marking takes the place of the old one, also of the style's own."""

    def marks(self, spec, kind):
        zones = [z["colour"] for p in spec["parts"] for z in p.get("colours", []) if z.get("id") == kind]
        return zones + [p["colour"] for p in spec["parts"] if p["id"] == kind]

    def test_a_new_marking_takes_the_place_of_the_old_one(self):
        for species, style, kind in (("fox", "chibi", "belly"), ("fox", "chibi", "tail_tip"), ("fox", "chibi", "ear_tips"),
                                     ("cat", "chibi", "chest"), ("cat", "realistic", "chest"), ("dog", "realistic", "saddle"),
                                     ("dog", "chibi", "blaze"), ("bear", "classic", "belly"), ("cat", "loaf", "belly")):
            with self.subTest(toy=f"{species} {style}", kind=kind):
                ops = [{"op": "marking", "kind": kind, "colour": c, "amount": a} for c, a in (("white", 0.4), ("chocolate", 0.6))]
                spec = made(species, style, None, *ops)
                self.assertEqual(self.marks(spec, kind), ["chocolate"])
                self.assertEqual(self.marks(made(species, style, None, *ops, {"op": "marking", "kind": kind, "amount": 0}), kind), [])
                self.assertFalse([f for f in Toy(spec).flags if "colour" in f and "unknown" in f])

    def test_a_belly_is_seen_between_the_legs_and_the_chin(self):
        """(a small one was hidden behind the legs of a sitting toy)"""
        for species, style in (("cat", "chibi"), ("dog", "classic"), ("bunny", "jumbo")):
            with self.subTest(toy=f"{species} {style}"):
                size = []
                for amount in (0.2, 0.9):
                    spec = made(species, style, None, {"op": "marking", "kind": "belly", "colour": "white", "amount": amount})
                    oval = next(z["ellipse"] for z in part(spec, "body")["colours"] if z.get("id") == "belly")
                    size.append(oval["radii"])
                    self.assertEqual(oval["center"][1], 0)
                self.assertTrue(np.all(np.greater(size[1], np.multiply(size[0], 1.3))), size)
                self.assertGreater(size[0][0], 0.2 * len(counts(part(spec, "body")["rounds"])))

    def test_socks_cover_the_paw_pads(self):
        """(a pale pad wider than the sock was a ring round it)"""
        for style in ("classic", "jumbo", "family"):
            with self.subTest(style=style):
                own = max(z["rounds"][1] for z in part(made("dog", style), "leg")["colours"] if custom._is_pad(z))
                spec = made("dog", style, None, {"op": "marking", "kind": "socks", "colour": "black", "amount": 0.1})
                for pid in ("arm", "leg"):
                    self.assertEqual([z["id"] for z in part(spec, pid)["colours"]], ["socks"])
                self.assertGreaterEqual(part(spec, "leg")["colours"][0]["rounds"][1], own)

    def test_a_clean_coat_has_no_tabbys_stitches(self):
        spec = made("cat", "realistic", None, {"op": "colour", "target": "all", "colour": "#8a8f98"})
        self.assertFalse([f["id"] for f in spec["face"] if str(f.get("id")).startswith("tabby")])


class NewEars(unittest.TestCase):
    """Ears an owner asks for: on their place, with the lining and the tips they had, on both sides."""

    def test_upright_ears_stand_on_the_head(self):
        for species, style in (("dog", "chibi"), ("dog", "classic"), ("dog", "mini"), ("cat", "realistic"), ("bunny", "jumbo")):
            with self.subTest(toy=f"{species} {style}"):
                toy = Toy(made(species, style, None, {"op": "ears", "kind": "upright", "size": 1.2}))
                left, right = (i for i in toy.inst.values() if custom.role_of(i.p.id) == "ear")
                host = toy.inst.get("head") or toy.inst["body"]
                for ear in (left, right):
                    skin = ear.samples()[0]
                    self.assertGreater(skin[:, 1].max(), host.samples()[0][:, 1].max() + 0.3 * np.ptp(skin[:, 1]))
                    self.assertLess((host.signed_distance(skin)[0] < -3.0).mean(), 0.15)               # (it stands on it, not in it)

    def test_dark_tips_stay(self):
        for style in ("chibi", "mini", "loaf"):
            for kind in ("upright", "floppy", "pendant", "folded", "long"):
                with self.subTest(style=style, kind=kind):
                    spec = Toy(made("fox", style, None, {"op": "ears", "kind": kind})).spec
                    ear = part(spec, "ear")
                    tip = [z for z in ear["colours"] if z.get("id") == "ear_tips"]
                    self.assertEqual([z["rounds"][0] for z in tip], [1])
                    self.assertTrue(0.1 < tip[0]["rounds"][1] / len(counts(ear["rounds"])) < 0.5, tip)
        self.assertFalse(part(made("fox", "chibi", None, {"op": "ears", "kind": "round"}), "ear").get("colours", [])[1:])

    def test_ears_of_the_kind_already_stay_unless_new_ones_are_asked_for(self):
        plain = made("dog", "chibi")
        shaped = copy.deepcopy(plain)
        ear = part(shaped, "ear")
        ear.update(rounds=["mr 6", "12", "even 14"], bend=None)
        ear.pop("preset", None)
        ear.pop("kind", None)
        ear["bend"] = {"deg": 60, "at": 12, "over": 4, "toward": [0, -1, 0]}
        self.assertEqual(custom.ear_kind(shaped, "ear"), "floppy")
        kept, drawn = copy.deepcopy(shaped), copy.deepcopy(shaped)
        custom.apply_op(kept, {"op": "ears", "kind": "floppy"})
        self.assertEqual(part(kept, "ear"), ear)
        custom.apply_op(drawn, {"op": "ears", "kind": "floppy", "fresh": True})
        self.assertNotEqual(part(drawn, "ear"), ear)
        self.assertEqual(custom.ear_kind(drawn, "ear"), "floppy")
        Toy(drawn)

    def test_a_right_ear_of_its_own_is_the_left_one_turned_over(self):
        """(both were sewn on the left side, and one that hangs down was turned out like a tail that curls into the body)"""
        for species, style in (("dog", "chibi"), ("fox", "chibi"), ("cat", "mochi")):
            pair = made(species, style)
            two = copy.deepcopy(pair)
            seam, ear = next(e for e in two["assembly"] if e["part"] == "ear"), part(two, "ear")
            del seam["mirror"]
            two["parts"].append(dict(copy.deepcopy(ear), id="ear_r"))
            two["assembly"].append(dict(copy.deepcopy(seam), part="ear_r"))
            custom._turn_over(two["parts"][-1], two["assembly"][-1])
            for op in ({"kind": "upright"}, {"kind": "floppy"}, {"kind": "folded"}, {"size": 1.3}):
                with self.subTest(toy=f"{species} {style}", **op):
                    seen = []
                    for spec in (pair, two):
                        toy = Toy(custom.apply_op(copy.deepcopy(spec), dict(op, op="ears")) or spec)
                        boxes = [np.r_[X.min(0), X.max(0)] for X in (i.samples()[0] for i in toy.inst.values()
                                                                     if custom.role_of(i.p.id) == "ear")]
                        seen.append(sorted(boxes, key=lambda b: b[0]))
                    np.testing.assert_allclose(seen[0], seen[1], atol=0.05)


class Faces(unittest.TestCase):
    """What is stitched on a face can be seen, and is there once."""

    def test_every_line_shows_on_the_coat_under_it(self):
        """(a white cow's brows and smile were white too, a black cat's mouth on its toast was black)"""
        for style in ("mini", "mochi", "chibi", "food", "longleg", "lovey"):
            for species in ("cow", "strawberrycow", "blackcat", "greycat", "capybara", "highland"):
                if species not in starter.matrix()[style]:
                    continue
                spec = made(species, style)
                for f in spec["face"]:
                    if f.get("type") == "stitch" and f.get("points"):
                        rnd, az = f["points"][len(f["points"]) // 2]
                        coat = coats._zone_colour_at(spec, coats._host_id(spec, f["on"]), rnd, az)
                        with self.subTest(toy=f"{species} {style}", line=f.get("id"), coat=coat):
                            self.assertGreater(coats._apart(spec, coat, f["colour"]), 14)

    def test_a_cow_has_one_mouth(self):
        for style in ("mini", "mochi", "chibi", "classic", "longleg", "food"):
            for species in ("cow", "strawberrycow"):
                if species in starter.matrix()[style]:
                    mouths = [f["id"] for f in made(species, style)["face"] if f.get("id") in custom.MOUTH_IDS]
                    self.assertEqual(len(mouths), 1, f"{species} {style}")

    def test_a_cow_looks_out_of_a_white_face(self):
        """Its patch is on one side of the head, behind the eye and the cheek (round an eye it made it stare)."""
        for style in ("mini", "mochi", "chibi", "longleg"):
            spec = made("cow", style)
            host, rnd, az, *_ = coats.face_frame(spec)
            with self.subTest(style=style):
                self.assertEqual({coats._zone_colour_at(spec, host, rnd, side * az) for side in (1, -1)}, {"main"})
                self.assertEqual([coats._zone_colour_at(spec, host, rnd, side * (az + 55)) for side in (1, -1)], ["dark", "main"])
        for food in ("toast", "sushi"):                                                  # (bread and rice have no coat)
            body = part(starter.make("cow", "food", options={"food": food})["spec"], "body")
            self.assertNotIn("dark", {zone["colour"] for zone in body.get("colours", [])}, food)

    def test_a_pig_has_two_nostrils(self):
        """Tall and close together in the middle of its snout (further out they were lost in the snout's rounds), of upright strands
        (lying ones looked like the rungs of a ladder)."""
        for style in ("mini", "mochi", "chibi", "classic", "longleg"):
            toy = _toy("pig", style)
            snout, hole = one(toy, "muzzle"), next(f for f in toy.spec["face"] if f.get("id") == "nostril")
            left, right = (snout.point(hole["at"]["round"], side * hole["at"]["az"])[0] for side in (1, -1))
            apart = float(np.linalg.norm(left - right))
            with self.subTest(style=style):
                self.assertEqual(hole["rotate"], 90)
                self.assertGreater(hole["width_mm"], 1.5 * hole["height_mm"])              # (turned: this is how tall it is)
                self.assertGreater(apart, 1.2 * hole["height_mm"])
                self.assertLess(0.5 * (apart + hole["height_mm"]), 0.72 * snout.p.max_radius())

    def test_a_chin_is_not_in_the_neck_under_it(self):
        """The last round of a neck is pressed flat against the head. Read by that turned-in fabric the chin of a chibi was
        20 mm deep in its body, and a spot under its eye took no stitch."""
        for animal in ("dog", "cat"):
            toy = _toy(animal, "chibi")
            skin, body = toy.inst["head"].kd()[1], toy.inst["body"]
            self.assertFalse((body.penetration(skin[body.past_end(skin)]) < -6.0).any(), animal)

    def test_only_a_nose_gets_a_mouth_under_it(self):
        """(a tabby's forehead stripe had one on the crown)"""
        for style in ("realistic", "sleepy"):
            self.assertFalse([f for f in made("cat", style)["face"] if f.get("id") == "mouth"])

    def test_a_sleeping_black_cat_has_closed_eyes(self):
        """(on two white discs, which were all that could be seen of them)"""
        self.assertFalse([f for f in made("blackcat", "lovey")["face"] if f.get("type") == "felt"])

    def test_the_white_of_a_black_cats_eye_belongs_to_the_eye(self):
        """(a felt circle of its own stayed behind when the eye was moved, made larger or closed)"""
        for style in ("chibi", "mini", "mochi", "longleg", "jointed", "fluffy"):
            face = made("blackcat", style)["face"]
            eyes = [f for f in face if f.get("type") == "safety_eye"]
            with self.subTest(style=style):
                self.assertTrue(eyes)
                self.assertFalse([f for f in face if f.get("type") == "felt"])
                self.assertTrue(all(f.get("white_mm", 0) > f["size_mm"] + 1.5 for f in eyes))

    def test_strawberry_seeds_stay_off_the_eyes(self):
        for style in ("chibi", "mini", "mochi"):
            toy = _toy("strawberrycow", style)
            host = toy.inst.get("head") or toy.inst["body"]
            eye = next(f for f in toy.spec["face"] if f.get("id") == "eye")
            middle = host.point(eye["at"]["round"], eye["at"]["az"])[0]
            seeds = [f for f in toy.spec["face"] if str(f.get("id")).startswith("seed")]
            self.assertTrue(seeds)
            for f in seeds:
                for az in (f["points"][0][1], -f["points"][0][1]):
                    gap = np.linalg.norm(host.point(f["points"][0][0], az)[0] - middle)
                    self.assertGreater(gap, 0.9 * eye["size_mm"], style)


class CoatOfABreed(unittest.TestCase):
    def test_paw_pads_follow_the_coat(self):
        """(every breed wore the cream soles of the kit's white and brown puppy, like socks)"""
        for breed in ("golden_retriever", "chocolate_labrador", "vizsla", "pug"):
            for style in ("classic", "jumbo"):
                with self.subTest(toy=f"{breed} {style}"):
                    spec = made("dog", style, breed)
                    for pid in ("arm", "leg"):
                        for z in (z for z in part(spec, pid).get("colours", []) if custom._is_pad(z)):
                            self.assertLess(coats._apart(spec, z["colour"], part(spec, pid)["colour"]), 25)

    def test_the_dots_over_the_eyes_are_on_the_head(self):
        """(one of them was on the ear beside it)"""
        for breed in ("doberman", "rottweiler", "bernese_mountain_dog"):
            spec = made("dog", "realistic", breed)
            dots = [f for f in spec["face"] if str(f.get("id")).startswith("spot_brow")]
            self.assertEqual([f["on"] for f in dots], ["head", "head"])
            left, right = (f["at"] for f in dots)
            self.assertEqual((left["round"], left["az"]), (right["round"], -right["az"]))

    def test_ears_are_lined_for_the_coat(self):
        """A husky's white lining is a husky's."""
        spec = made("dog", "realistic", "doberman")
        lining = next(z["colour"] for z in part(spec, "ear")["colours"] if z.get("inner"))
        self.assertLess(coats.lightness(spec, lining), 60)
        self.assertGreater(coats.lightness(spec, lining), coats.lightness(spec, part(spec, "ear")["colour"]) + 5)
        husky = made("dog", "realistic")
        self.assertGreater(coats.lightness(husky, next(z["colour"] for z in part(husky, "ear")["colours"] if z.get("inner"))), 85)
        ear = Toy(husky).inst["ear_L"]
        white = [any(colour != ear.p.colour for colour in row) for row in Toy(husky).chart(ear)]
        self.assertTrue(any(white))
        self.assertFalse(any(white[-2:]))                                       # (it ends above the white of the mask)


class LegsAndBodies(unittest.TestCase):
    """The build of a breed on a toy that sits."""

    def test_front_paws_stand_on_the_table(self):
        """(a corgi's hung in front of its belly, a greyhound's held it up in the air)"""
        for species, breed in (("dog", "corgi"), ("dog", "basset_hound"), ("dog", "greyhound"), ("dog", "doberman"), ("cat", "munchkin")):
            with self.subTest(breed=breed):
                toy = _toy(species, "realistic", breed)
                lows = [low(i) for i in toy.inst.values() if i.p.id == "front_leg"]
                table = min(low(i) for i in toy.inst.values())
                self.assertEqual(len(lows), 2)
                self.assertTrue(all(0 <= v - table < 6 for v in lows), (lows, table))
                neck = toy.inst["body"].p.N
                self.assertLess(next(e for e in toy.spec["assembly"] if e["part"] == "front_leg")["at"]["round"], neck - 1)

    def test_a_corgi_that_sits_is_no_column(self):
        """Its long body is for the toys that lie."""
        for style, longer in (("chibi", False), ("classic", False), ("realistic", False), ("loaf", True)):
            high = [len(counts(part(made("dog", style, breed), "body")["rounds"])) for breed in (None, "corgi")]
            self.assertEqual(high[1] > high[0], longer, style)

    def test_a_muzzle_sewn_on_has_the_colour_of_the_face(self):
        """(a red dachshund got a white one)"""
        for style in ("loaf", "mochi", "chibi"):
            self.assertEqual(part(made("dog", style, "dachshund"), "muzzle")["colour"], "rust")
        self.assertEqual(part(made("fox", "chibi", None, {"op": "muzzle", "length": "long"}), "muzzle")["colour"], "light")

    def test_the_title_names_the_breed(self):
        """("Realistic husky dog" was a poodle and a fox too)"""
        for species, style, breed, title in (
                ("dog", "realistic", "golden_retriever", "Realistic Golden Retriever"), ("cat", "sleepy", "siamese", "Siamese asleep"),
                ("bird", "loaf", "barn_owl", "Barn Owl loaf"), ("fox", "realistic", None, "Realistic Red Fox"),
                ("horse", "chibi", None, "Chibi Horse"), ("fox", "chibi", "red_fox", "Chibi Fox"), ("dog", "chibi", None, "Chibi Puppy")):
            self.assertEqual(made(species, style, breed)["title"], title)
        self.assertEqual(made("cat", "sleepy", "siamese")["title_ru"], "Сиамская кошка")


class BodiesOfABreed(unittest.TestCase):
    """Slim and stout dogs: nearly every body here begins as a flat circle, and none of them could be made wider."""

    def test_a_greyhound_is_slim_and_a_bulldog_stout(self):
        for style in ("chibi", "classic", "jumbo", "realistic", "clothes"):
            slim, plain, stout = (max(counts(part(made("dog", style, breed), "body")["rounds"]))
                                  for breed in ("greyhound", None, "bulldog"))
            self.assertTrue(slim < plain < stout, (style, slim, plain, stout))

    def test_a_wider_body_is_worked_the_same_way(self):
        """A flat circle to a wider edge, the round in back loops at that edge, the same wall, a top that closes to the same
        ring."""
        for style, species in (("chibi", "dog"), ("classic", "bear"), ("pocket", "cat"), ("blind", "bear"), ("weighted", "cat")):
            for factor in (0.85, 1.2):
                with self.subTest(style=style, factor=factor):
                    spec = made(species, style)
                    old = rounds.expand(part(spec, "body")["rounds"])
                    custom.change_width(spec, "body", factor)
                    new = rounds.expand(part(spec, "body")["rounds"])
                    was, now = [r.n for r in old], [r.n for r in new]
                    self.assertEqual(max(now) > max(was), factor > 1.0)
                    flat = next(i for i, n in enumerate(now) if n != now[0] * (i + 1))
                    self.assertEqual([i for i, r in enumerate(new) if r.loop == "blo"], [flat] * any(r.loop == "blo" for r in old))
                    if was[-1] == was[0]:
                        self.assertEqual(now[-1], was[-1], "the top is closed")
                    self.assertLessEqual(max(abs(b - a) for a, b in zip(now, now[1:])), max(abs(b - a) for a, b in zip(was, was[1:])))

    def test_what_is_sewn_on_goes_along(self):
        """The legs of a wide bulldog stay at the edge of its base."""
        for breed in (None, "bulldog"):
            spec = made("dog", "classic", breed)
            body = counts(part(spec, "body")["rounds"])
            leg = next(e for e in spec["assembly"] if e["part"] == "leg")
            flat = next(i for i, n in enumerate(body) if n != body[0] * (i + 1))
            self.assertLess(abs(leg["at"]["round"] - flat), 4.0, breed)


class EarsOfABreed(unittest.TestCase):
    def test_a_rose_ear_folds_back_and_out(self):
        """(a bulldog and a greyhound had the round ears of a bear)"""
        for style in ("chibi", "classic", "realistic"):
            for breed in ("bulldog", "whippet"):
                with self.subTest(breed=breed, style=style):
                    ear = one(_toy("dog", style, breed), "ear")
                    skin = ear.samples()[0]
                    tip, seam = (np.mean([ear.point(r, a)[0] for a in (0, 90, 180, 270)], axis=0) for r in (1, ear.p.N))
                    self.assertLess(tip[1], skin[:, 1].max() - 2.0, "the tip falls over")
                    self.assertGreater(abs(tip[0]), abs(seam[0]), "outward")

    def test_a_rabbits_own_ears_grow_long(self):
        """Its breed's `long` ears are the style's own, longer, and light inside as those are: not a new pair in one colour."""
        for style in ("puppet", "micro"):
            with self.subTest(style=style):
                plain, long_ = (part(made("bunny", style, breed), "ear") for breed in (None, "californian"))
                self.assertGreater(len(counts(long_["rounds"])), len(counts(plain["rounds"])))
                self.assertEqual(max(counts(long_["rounds"])), max(counts(plain["rounds"])))
                self.assertTrue(any(z.get("inner") for z in plain["colours"]))
                self.assertEqual(long_["colours"], plain["colours"])

    def test_a_jellycat_rabbits_ears_hang_whatever_its_breed(self):
        plain, breed = (made("bunny", "jellycat", b) for b in (None, "californian"))
        self.assertEqual(part(breed, "ear")["rounds"], part(plain, "ear")["rounds"])

    def test_a_dark_nose_is_the_nose(self):
        """The smut of a Himalayan rabbit is a bigger black nose, not a blot between the eyes."""
        for style in ("chibi", "mochi", "classic"):
            plain, dark = (made("bunny", style, breed) for breed in (None, "californian"))
            was, now = (next(f for f in spec["face"] if f.get("id") == "nose" or f.get("role") == "nose") for spec in (plain, dark))
            self.assertAlmostEqual(now["width_mm"] / was["width_mm"], 1.35, delta=0.05)
            self.assertLess(coats.lightness(dark, now["colour"]), 30)
            self.assertFalse([f for f in dark["face"] if str(f.get("id", "")).startswith("spot")], style)


class UglyCute(unittest.TestCase):
    """The animals of the ugly-cute style have their pupils on eyeballs: a face is where the eyeballs are sewn on."""

    def test_the_face_is_not_on_an_eyeball(self):
        """(a dog's muzzle and a pig's snout were)"""
        for species, breed in (("dog", None), ("bear", None), ("pig", None), ("dog", "rottweiler")):
            spec = made(species, "ugly", breed)
            self.assertEqual({e["on"] for e in spec["assembly"] if e["part"] == "muzzle"}, {"body"}, species)
            self.assertEqual({f["on"] for f in spec["face"] if "ball" in f["on"]}, {"eyeLball", "eyeRball"})
            self.assertEqual({f["type"] for f in spec["face"] if "ball" in f["on"]}, {"safety_eye"})
            self.assertLessEqual(sum(f.get("id") == "nose" for f in spec["face"]), 1)

    def test_a_lid_is_skin(self):
        spec = made("bear", "ugly")
        self.assertEqual(part(spec, "eyeLlid")["colour"], part(spec, "body")["colour"])

    def test_the_dots_over_the_eyes_are_over_the_eyeballs(self):
        toy = _toy("dog", "ugly", "rottweiler")
        dots = [f for f in toy.spec["face"] if str(f.get("id", "")).startswith(custom.BROW_DOT)]
        self.assertEqual([f["on"] for f in dots], ["body", "body"])
        for f in dots:
            at = toy.inst["body"].point(f["at"]["round"], f["at"]["az"])[0]
            ball = toy.inst["eyeLball" if at[0] > 0 else "eyeRball"].samples()[0]
            self.assertGreater(at[1], ball[:, 1].max() - 3.0)
            self.assertLess(abs(at[0] - ball[:, 0].mean()), 0.5 * np.ptp(ball[:, 0]))

    def test_a_farm_animals_ears_are_a_pair(self):
        """(both ears of a horse were on its left, a cow had four)"""
        for species in ("horse", "cow", "pig", "sheep"):
            toy = _toy(species, "ugly")
            ears = [i for i in toy.inst.values() if custom.role_of(i.p.id) == "ear"]
            x = sorted(float(i.samples()[0][:, 0].mean()) for i in ears)
            self.assertEqual(len(x), 2, species)
            self.assertAlmostEqual(x[0], -x[1], delta=1.0)
            self.assertGreater(x[1], 8.0)

    def test_the_tooth_goes_along_with_the_mouth(self):
        """Onto a dark muzzle; on a white one it cut the smile in two and could not be seen."""
        for species, breed, where in (("cat", None, ["body"]), ("dog", "rottweiler", ["muzzle"]), ("dog", None, []), ("pig", None, [])):
            face = made(species, "ugly", breed)["face"]
            self.assertEqual([f["on"] for f in face if str(f.get("id", "")).startswith("tooth")], where, breed or species)


class Dots(unittest.TestCase):
    def test_a_dalmatians_dots_are_seen_from_the_front(self):
        """At least half of them, none on a stitched brow."""
        for style in ("chibi", "classic", "realistic"):
            with self.subTest(style=style):
                toy = _toy("dog", style, "dalmatian")
                items = [f for f in toy.spec["face"] if str(f.get("id", "")).startswith("spot")]
                at = [(i.point(f["at"]["round"], f["at"]["az"]), f) for f in items for i in toy.inst.values() if i.p.id == f["on"]]
                self.assertGreater(len(at), 20)
                self.assertGreater(np.mean([normal[2] > 0 for (_, normal), _ in at]), 0.5)
                head = toy.inst["head"]
                brows = [head.point(r, s * a)[0] for f in toy.spec["face"] if str(f.get("id", "")).startswith("brow")
                         for r, a in f["points"] for s in (1, -1)]
                for (p, _), f in at:
                    if f["on"] == "head" and brows:
                        self.assertGreater(min(np.linalg.norm(p - q) for q in brows), 0.5 * f["width_mm"])

    def test_a_toy_of_a_few_thick_rounds_has_them_on_its_body(self):
        """(all sixteen were on the crown of a tiny one)"""
        spec = made("dog", "micro", "dalmatian")
        self.assertEqual({f["on"] for f in spec["face"] if str(f.get("id", "")).startswith("spot")}, {"head", "body"})


class Pairs(unittest.TestCase):
    def test_the_left_one_of_a_pair_comes_first(self):
        """Also when the two are turned out of the way (a chibi rooster's wings traded places, and with them the ops for the left
        one)."""
        for species, breed in (("chick", "rooster"), ("bird", "eagle_owl")):
            names = [n for n in _toy(species, "chibi", breed).inst if n.startswith("wing")]
            self.assertEqual(names, sorted(names), breed)


if __name__ == "__main__":
    unittest.main()
