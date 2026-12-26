"""What a toy holds in its paws (held.py): ten things, the op `hold` that gives one of them to a toy, the arms that reach it.

    python -m unittest amikit.test_held
"""
import copy
import functools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from amikit import custom, edit, held, library, presets, reverse, roundtrip, starter
from amikit.pattern_text import write_patterns
from amikit.piece import PieceDef
from amikit.rounds import counts
from amikit.toy import Toy

# each of the things with a toy that has room for it
TOYS = {"heart": ("bear", "classic"), "ball": ("bear", "jumbo"), "strawberry": ("bunny", "jellycat"), "carrot": ("bunny", "chibi"),
        "mushroom": ("fox", "chibi"), "acorn": ("squirrel", "chibi"), "fish": ("penguin", "chibi"), "coffee": ("raccoon", "chibi"),
        "sign": ("panda", "chibi"), "knife": ("duck", "chibi")}


@functools.lru_cache(maxsize=None)
def _made(species, style, breed=None):
    return starter.make(species, style, breed=breed)["spec"]


def made(species, style, *ops, breed=None):
    spec = copy.deepcopy(_made(species, style, breed))
    for op in ops:
        custom.apply_op(spec, op)
    return spec


@functools.lru_cache(maxsize=None)
def _holding(kind):
    spec = made(*TOYS[kind], {"op": "hold", "kind": kind})
    return spec, Toy(spec)


@functools.lru_cache(maxsize=None)
def _beside(kind, species="bear", style="mini"):
    """A toy whose face is low on its only ball, holding the thing."""
    spec = made(species, style, {"op": "hold", "kind": kind})
    return spec, Toy(spec)


def part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def arms(toy):
    """The placed arms that hold something, each with what it holds."""
    return [(toy.inst[e["name"]], next(i for i in toy.inst.values() if i.p.id == e["holds"])) for e in toy.entries if e.get("holds")]


def all_of(toy, inst):
    """Points of a piece and of the pieces sewn on it."""
    pieces = [inst, *(toy.inst[e["name"]] for _, e in toy._sewn_on(inst.name) if e["name"] in toy.inst)]
    return np.concatenate([i.samples(per_round=3, per_stitch=1)[0] for i in pieces])


def before(X, q, r, deg=0.0):
    """Is one of the points X in front of the spot q (r mm round it), seen from `deg` degrees to the side?"""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    X, q = X @ turn, q @ turn
    return bool(((np.linalg.norm(X[:, :2] - q[:2], axis=1) < r) & (X[:, 2] > q[2] + 0.5)).any())


class Things(unittest.TestCase):
    def _on_a_body(self, stitches, **keys):
        spec = {"name": "t", "colours": {"main": "#a08060"}, "face": [],
                "parts": [{"id": "body", "rounds": library.ball_steps(stitches), "colour": "main"},
                          {"id": "thing", "preset": "held_prop", **keys}],
                "assembly": [{"part": "body"}, {"part": "thing", "on": "body"}]}
        return presets.expand(spec, keep=())

    def test_a_thing_of_any_size_can_be_worked(self):
        for kind in held.KINDS:
            wide = []
            for stitches, size in ((18, 0.4), (18, 1.0), (24, 1.0), (36, 1.0), (48, 1.0), (60, 1.0), (60, 1.8)):
                with self.subTest(kind=kind, body=stitches, size=size):
                    p = part(self._on_a_body(stitches, kind=kind, size=size), "thing")
                    c = counts(p["rounds"])
                    self.assertTrue(all(b <= 2 * a and a <= 2 * b for a, b in zip(c, c[1:])), c)
                    self.assertLessEqual(c[0], 6 if kind != "sign" else max(c))
                    piece = PieceDef("thing", p, {"stitch_mm": 4.0, "round_mm": 3.6})
                    self.assertGreater(piece.max_radius(), 3.0)
                    wide.append(max(c))
            self.assertEqual(wide, sorted(wide))
            self.assertLess(wide[0], wide[-1])

    def test_each_part_of_it_has_a_colour_of_its_own(self):
        for kind, key, where in (("strawberry", "leaf_colour", "thing_calyx"), ("strawberry", "seed_colour", "face"),
                                 ("carrot", "leaf_colour", "thing_leaf"), ("carrot", "line_colour", "face"),
                                 ("mushroom", "dot_colour", "face"), ("acorn", "cap_colour", "zone"),
                                 ("ball", "stripe_colour", "zone"), ("fish", "fin_colour", "thing_tail"),
                                 ("coffee", "sleeve_colour", "zone"), ("coffee", "lid_colour", "zone"),
                                 ("knife", "handle_colour", "zone"), ("sign", "accent_colour", "thing_heart"),
                                 ("heart", "colour", "thing")):
            with self.subTest(kind=kind, key=key):
                spec = self._on_a_body(36, kind=kind, **{key: "mint"})
                has = {"face": [f["colour"] for f in spec["face"]],
                       "zone": [z["colour"] for z in part(spec, "thing").get("colours", [])]}.get(where)
                self.assertIn("mint", has if has is not None else [part(spec, where)["colour"]])
                self.assertIn("mint", spec["colours"])

    def test_a_ball_is_round(self):
        """(the small ones were eggs, half as high again as they are wide)"""
        for n, (steps, _) in held.BALLS.items():
            with self.subTest(stitches=n):
                ball = PieceDef("ball", {"id": "ball", "rounds": steps, "end": "closed", "stuff": "firm"},
                                {"stitch_mm": 4.0, "round_mm": 3.6})
                self.assertEqual(max(ball.counts), n)
                t, th = np.meshgrid(np.linspace(0, ball.M, 60), np.linspace(0, 2 * np.pi, 24, endpoint=False))
                X = ball.local_points(t.ravel(), th.ravel())
                self.assertAlmostEqual(np.ptp(X[:, 2]) / np.ptp(X[:, 0]), 1.0, delta=0.1)

    def test_a_stitched_heart_has_two_lobes(self):
        """(it was worked across from the top down, and the dip in the middle was lost)"""
        spec = self._on_a_body(48, kind="coffee")
        V = np.concatenate([m["V"] for m in Toy(spec).build(3, 2) if m["name"] == "satin@thing"])      # (the cup's logo)
        x, y = V[:, 0] - 0.5 * (V[:, 0].min() + V[:, 0].max()), V[:, 1]
        across = np.abs(x) / (0.5 * np.ptp(x))
        middle, lobe, side = (y[(across >= a) & (across <= b)] for a, b in ((0.0, 0.1), (0.35, 0.65), (0.7, 0.9)))
        self.assertGreater(lobe.max(), middle.max() + 0.06 * np.ptp(y))
        self.assertLess(middle.min(), side.min() - 0.3 * np.ptp(y))


class InThePaws(unittest.TestCase):
    def test_both_paws_lie_on_it(self):
        for kind in held.KINDS:
            with self.subTest(kind=kind):
                spec, toy = _holding(kind)
                self.assertEqual({e["holds"] for e in spec["assembly"] if "holds" in e}, {kind})
                self.assertEqual(len(arms(toy)), 2)
                for arm, thing in arms(toy):
                    self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))
                self.assertFalse([f for f in toy.flags if "it holds" in f or "arm" in f.split(":")[0]])

    def test_the_finished_paws_touch_it(self):
        """(the meshes of the picture, after the pieces are pressed and pinched)"""
        for kind in ("heart", "sign", "coffee"):
            with self.subTest(kind=kind):
                _, toy = _holding(kind)
                meshes = toy.build(3, 3)
                tree = cKDTree(np.concatenate([m["V"] for m in meshes if m["name"].startswith(kind)]))
                for arm, _ in arms(toy):
                    V = next(m for m in meshes if m["name"] == arm.name)["V"]
                    self.assertLess(tree.query(V)[0].min(), 1.2)

    def test_a_paw_round_a_thin_end_is_pressed_into_it(self):
        """The tip of a blade all inside a paw is met by none of its loops: such a paw was said to stop short of the knife."""
        toy = Toy(_holding("knife")[0])                       # (its own: the knife is moved)
        arm, knife = arms(toy)[0]
        was = held.touching(arm, knife)
        middle, tip = arm.point(2.5, 0)[0] * 0.5 + arm.point(2.5, 180)[0] * 0.5, knife.point(knife.p.N, 0)[0]
        knife.origin = knife.origin + middle - tip
        knife.invalidate()
        self.assertGreater(was, held.DEEP)
        self.assertLess(held.touching(arm, knife), -4.0)

    def test_both_paws_lie_on_a_small_thing(self):
        """(only the left one was aimed at it: the right one lay two or three millimetres beside a small ball)"""
        for kind in ("ball", "carrot"):
            with self.subTest(kind=kind):
                spec = copy.deepcopy(_holding(kind)[0])
                thing = part(spec, kind)
                thing["size"] = 0.7 * float(thing.get("size") or 1.0)
                gaps = [held.touching(arm, it) for arm, it in arms(Toy(spec))]
                self.assertEqual(len(gaps), 2)
                self.assertLess(max(gaps), 1.2)

    def test_the_face_and_the_thing_stay_in_sight(self):
        for kind in held.KINDS:
            with self.subTest(kind=kind):
                _, toy = _holding(kind)
                (arm, thing), (other, _) = arms(toy)
                for X in (all_of(toy, thing), all_of(toy, arm), all_of(toy, other)):
                    for q, r, what in held._face(toy):
                        self.assertFalse(before(X, q, r), what)
                X, N, _ = thing.samples(per_round=1, per_stitch=1)
                X = X[N[:, 2] > 0.25]
                paws = np.concatenate([arm.samples(per_round=3, per_stitch=1)[0], other.samples(per_round=3, per_stitch=1)[0]])
                self.assertLess(np.mean([before(paws, q, 1.5) for q in X]), 0.35)

    def test_the_toy_sits_on_the_table_not_on_the_thing(self):
        for kind in held.KINDS:
            with self.subTest(kind=kind):
                _, toy = _holding(kind)
                thing = arms(toy)[0][1]
                own = {thing.name, *(e["name"] for _, e in toy._sewn_on(thing.name))}
                self.assertGreater(all_of(toy, thing)[:, 1].min(), toy._table(own) - 1.0)
                toy.build(2, 2)
                self.assertFalse([f for f in toy.flags if f.startswith("ground: the toy rests")])

    def test_the_paws_follow_a_thing_of_another_size(self):
        for kind, size in (("heart", 0.65), ("heart", 1.35), ("ball", 0.7), ("carrot", 0.7), ("coffee", 1.3)):
            with self.subTest(kind=kind, size=size):
                spec = copy.deepcopy(_holding(kind)[0])
                part(spec, kind)["size"] = size * part(spec, kind).get("size", 1.0)
                toy = Toy(spec)
                for arm, thing in arms(toy):
                    self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))

    def test_an_arm_that_cannot_reach_it_is_flagged(self):
        spec = copy.deepcopy(_holding("heart")[0])
        next(e for e in spec["assembly"] if e["part"] == "heart").update(on="head", at={"round": 2, "az": 0})
        self.assertTrue([f for f in Toy(spec).flags if "short of the heart it holds" in f])
        next(e for e in spec["assembly"] if "holds" in e)["holds"] = "moon"
        self.assertTrue([f for f in Toy(spec).flags if "holds 'moon', a piece this toy does not have" in f])


class AtTheSide(unittest.TestCase):
    """A keychain's face is low on its only ball: what it holds is beside it, in one paw, not before its smile."""

    def test_the_left_paw_lies_on_it_and_the_other_arm_hangs(self):
        bare = Toy(made("bear", "mini"))
        for kind in held.KINDS:
            with self.subTest(kind=kind):
                spec, toy = _beside(kind)
                self.assertEqual({e["name"]: e.get("holds") for e in spec["assembly"] if e["part"] == "arm"},
                                 {"arm_L": kind, "arm_R": None})
                (arm, thing), = arms(toy)
                self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))
                self.assertGreater(all_of(toy, thing)[:, 0].mean(), 0.4 * toy.inst["body"].p.max_radius())
                hangs, was = (t.inst["arm_R"].samples()[0].mean(axis=0) for t in (toy, bare))
                self.assertLess(np.linalg.norm(hangs - was), 4.0)
                self.assertFalse([f for f in toy.flags if "it holds" in f or "arm" in f.split(":")[0]])

    def test_the_face_stays_in_sight_from_the_front_and_in_the_picture(self):
        for kind in held.KINDS:
            _, toy = _beside(kind)
            (arm, thing), = arms(toy)
            face = held._face(toy)
            self.assertEqual({what for _, _, what in face}, {"eye", "mouth"})
            for deg in held.SEEN_FROM:
                with self.subTest(kind=kind, seen_from=deg):
                    for X in (all_of(toy, thing), all_of(toy, arm)):
                        self.assertFalse([what for q, r, what in face if before(X, q, r, deg)])

    def test_it_stands_beside_the_toy_and_not_under_the_table(self):
        for kind in held.KINDS:
            with self.subTest(kind=kind):
                _, toy = _beside(kind)
                thing = arms(toy)[0][1]
                own = {thing.name, *(e["name"] for _, e in toy._sewn_on(thing.name))}
                self.assertGreater(all_of(toy, thing)[:, 1].min(), toy._table(own) - 1.0)
                deep = -held.gap(toy.inst["body"], thing.samples(per_round=2, per_stitch=1)[0])[0].min()
                self.assertTrue(0.0 < deep < 5.0, deep)                # (it is sewn to the body: no gap, and not half in it)
                toy.build(2, 2)
                self.assertFalse([f for f in toy.flags if f.startswith("ground: the toy rests")])

    def test_what_has_room_under_the_face_is_hugged(self):
        """(a frog's mouth is high up, a cat with a head of its own has all its belly free)"""
        for species, style in (("frog", "mini"), ("cat", "jumbo")):
            with self.subTest(toy=f"{species} {style}"):
                _, toy = _beside("heart", species, style)
                self.assertEqual(len(arms(toy)), 2)
                self.assertLess(abs(arms(toy)[0][1].samples()[0][:, 0].mean()), 3.0)

    def test_the_other_arm_lets_go(self):
        """A frog that hugged a heart and gets a cup in one paw, and the other way round."""
        for first, then, paws in (("heart", "coffee", 1), ("coffee", "heart", 2)):
            with self.subTest(first=first, then=then):
                spec = made("frog", "mini", {"op": "hold", "kind": first}, {"op": "hold", "kind": then})
                toy = Toy(spec)
                self.assertEqual([thing.p.id for _, thing in arms(toy)], [then] * paws)
                for arm, thing in arms(toy):
                    self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))
                self.assertFalse([f for f in toy.flags if "arm" in f.split(":")[0]])
        hangs, was = (t.inst["arm_R"].samples()[0].mean(axis=0) for t in (
            Toy(made("frog", "mini", {"op": "hold", "kind": "heart"}, {"op": "hold", "kind": "coffee"})), Toy(made("frog", "mini"))))
        self.assertLess(np.linalg.norm(hangs - was), 4.0)

    def test_one_arm_can_have_a_colour_of_its_own(self):
        """(the arms are two pieces with a name of their own now, not a piece and its mirror image)"""
        sock = {"rounds": [1, 2], "colour": "white", "side": "R"}
        after, before_it = copy.deepcopy(_beside("strawberry")[0]), made("bear", "mini")
        part(after, "arm")["colours"], part(before_it, "arm")["colours"] = [sock], [sock]
        custom.apply_op(before_it, {"op": "hold", "kind": "strawberry"})
        for when, spec in (("after the hold", after), ("before it", before_it)):
            toy = Toy(spec)
            for name, want in (("arm_L", False), ("arm_R", True)):
                with self.subTest(coloured=when, arm=name):
                    self.assertEqual("white" in {c for row in toy.chart(toy.inst[name]) for c in row}, want)


class Giving(unittest.TestCase):
    def test_a_toy_without_arms_or_room_stays_as_it_was(self):
        for species, style, breed, wish, why in (("cat", "loaf", None, {"kind": "heart"}, "no arms"),
                                                 ("bird", "chibi", "budgie", {"kind": "heart"}, "no arms"),
                                                 ("bear", "mini", None, {"kind": "fish", "size": 3.0}, "no room"),
                                                 ("cat", "chibi", None, {"kind": "sword"}, "can hold")):
            with self.subTest(toy=f"{species} {style}"):
                spec = made(species, style, breed=breed)
                was = copy.deepcopy(spec)
                with self.assertRaisesRegex(ValueError, why):
                    custom.apply_op(spec, dict(wish, op="hold"))
                self.assertEqual(spec, was)

    def test_long_arms_hold_it_before_the_belly_or_in_the_lap(self):
        """(on so long a body the cheapest places are all at the throat, where these arms do not take hold of it)"""
        for kind in ("heart", "sign"):
            with self.subTest(kind=kind):
                toy = Toy(made("bear", "longleg", {"op": "hold", "kind": kind}))
                self.assertEqual(len(arms(toy)), 2)
                for arm, thing in arms(toy):
                    self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))

    def test_it_holds_one_thing(self):
        spec = made("cat", "chibi", {"op": "hold", "kind": "heart"}, {"op": "hold", "kind": "ball", "colour": "yellow"})
        self.assertIsNone(part(spec, "heart"))
        self.assertNotEqual(part(spec, "ball")["colour"], "red")
        self.assertEqual({e["holds"] for e in spec["assembly"] if "holds" in e}, {"ball"})
        self.assertIsNone(part(spec, "bow"))                       # (it was on the chest, where the ball is now)

    def test_what_it_holds_already_gets_another_colour(self):
        spec = copy.deepcopy(_holding("heart")[0])
        custom.apply_op(spec, {"op": "hold", "kind": "heart"})
        self.assertEqual(spec, _holding("heart")[0])
        custom.apply_op(spec, {"op": "hold", "kind": "heart", "colour": "yellow"})
        heart = part(spec, "heart")
        self.assertNotEqual(heart["colour"], part(_holding("heart")[0], "heart").get("colour"))
        heart.pop("colour")
        self.assertEqual(spec["assembly"], _holding("heart")[0]["assembly"])

    def test_a_pocket_hug_holds_its_heart_or_another_thing(self):
        self.assertEqual(held.in_the_paws(made("bear", "pocket")), ["heart"])
        for kind in ("fish", "heart"):
            spec = made("bear", "pocket", {"op": "hold", "kind": kind})
            self.assertEqual(held.in_the_paws(spec), [kind])
            self.assertEqual(part(spec, kind)["preset"], "held_prop")

    def test_a_baby_holds_its_own_thing(self):
        """(its paws were turned to its parent's)"""
        spec = starter.make("bear", "family", ops=[{"op": "hold", "kind": "sign"}])["spec"]
        self.assertEqual({e["part"]: e["holds"] for e in spec["assembly"] if "holds" in e}, {"arm": "sign", "baby_arm": "baby_sign"})

    def test_a_snowman_keeps_its_nose(self):
        """(a carrot too, but on its head)"""
        spec = made("snowman", "ornaments")
        self.assertIsNotNone(part(spec, "carrot"))
        self.assertEqual(held.in_the_paws(spec), [])
        self.assertEqual(held.in_the_paws(_holding("carrot")[0]), ["carrot"])

    def test_the_same_op_makes_the_same_toy(self):
        for kind in ("heart", "knife"):
            again = made(*TOYS[kind])
            held._best_way.cache_clear()
            custom.apply_op(again, {"op": "hold", "kind": kind})
            self.assertEqual(again, _holding(kind)[0])

    def test_a_thing_can_be_taken_away(self):
        spec, _ = edit.apply(_holding("carrot")[0], [{"op": "remove", "path": "parts.carrot"}])
        self.assertFalse([e for e in spec["assembly"] if "holds" in e])
        self.assertFalse([f for f in Toy(spec).flags if "holds" in f])

    def test_a_suit_a_garment_and_the_farm(self):
        """A toy in a suit holds it in the same paws, one in trousers before them; the farm's `accessory` is held too."""
        suit = Toy(made("dog", "costume", {"op": "hold", "kind": "ball"}))
        self.assertEqual(len(arms(suit)), 2)
        dressed = Toy(made("cat", "clothes", {"op": "hold", "kind": "ball"}))
        thing = arms(dressed)[0][1]
        X, N, _ = thing.samples(per_round=1, per_stitch=1)
        X = X[N[:, 2] > 0.25]
        for name in ("scarf", "pants"):
            cloth = dressed.inst[name].samples(per_round=3, per_stitch=1)[0]
            self.assertLess(np.mean([before(cloth, q, 1.5) for q in X]), 0.1, name)
        farm = made("pig", "chibi", {"op": "accessory", "kind": "strawberry"})
        self.assertEqual({e["holds"] for e in farm["assembly"] if "holds" in e}, {"strawberry"})


class InWords(unittest.TestCase):
    def test_the_pattern_says_where_the_paws_go_and_is_read_back(self):
        for kind, en, ru in (("heart", "heart", "сердечку"), ("carrot", "carrot", "морковке"), ("sign", "sign", "табличке")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as out:
                spec, toy = _holding(kind)
                write_patterns(toy, out)
                text = (Path(out) / "PATTERN_EN.md").read_text(encoding="utf-8")
                self.assertIn(f"Lay its free end on the side of the {en} and catch it there with 2–3 stitches.", text)
                self.assertIn(f"Свободный конец приложите сбоку к {ru} и прихватите 2–3 стежками.",
                              (Path(out) / "PATTERN_RU.md").read_text(encoding="utf-8"))
                back = Toy(reverse.to_spec(text, name="t")[0])
                self.assertEqual(len(arms(back)), 2)
                self.assertEqual(arms(back)[0][1].p.counts, arms(toy)[0][1].p.counts)
                for (arm, thing), (was, _) in zip(arms(back), arms(toy)):
                    self.assertTrue(held.lies_on(arm, thing), held.touching(arm, thing))
                    self.assertLess(np.linalg.norm(arm.samples()[0].mean(axis=0) - was.samples()[0].mean(axis=0)), 4.0)

    def test_the_pattern_tells_the_arm_that_holds_from_the_one_that_hangs(self):
        with tempfile.TemporaryDirectory() as out:
            spec, toy = _beside("strawberry")
            write_patterns(toy, out)
            text = (Path(out) / "PATTERN_EN.md").read_text(encoding="utf-8")
            self.assertEqual(text.count("Lay its free end on the side of the strawberry and catch it there with 2–3 stitches."), 1)
            for lang, names in (("EN", ("Arm (left)", "Arm (right)")), ("RU", ("Ручка (левая)", "Ручка (правая)"))):
                there = (Path(out) / f"PATTERN_{lang}.md").read_text(encoding="utf-8")
                for name in names:
                    self.assertIn(name, there)
            back = Toy(reverse.to_spec(text, name="t")[0])
        self.assertEqual(len(arms(back)), 1)
        res, _, _ = roundtrip.compare(spec, back.spec)
        self.assertTrue(res["counts_ok"])
        self.assertLess(res["max_mm"], 1.0)

    def test_a_mother_and_her_baby_each_have_pieces_of_their_own_name(self):
        spec = starter.make("bear", "family", ops=[{"op": "hold", "kind": "sign"}])["spec"]
        # (the baby's paws were turned to its mother's sign)
        self.assertEqual({(e["part"], e["holds"]) for e in spec["assembly"] if "holds" in e}, {("arm", "sign"), ("baby_arm", "baby_sign")})
        with tempfile.TemporaryDirectory() as out:
            write_patterns(Toy(spec), out)
            for lang, want in (("EN", {"Sign", "Baby sign", "Baby heart for the sign", "Baby body"}),
                               ("RU", {"Табличка", "Табличка малыша", "Сердечко на табличку малыша", "Тело малыша"})):
                text = (Path(out) / f"PATTERN_{lang}.md").read_text(encoding="utf-8")
                names = [line[4:].split(" — ")[0] for line in text.splitlines() if line.startswith("### ")]
                with self.subTest(lang=lang):
                    self.assertEqual(len(names), len(set(names)))
                    self.assertLessEqual(want, set(names))
            back = Toy(reverse.to_spec((Path(out) / "PATTERN_EN.md").read_text(encoding="utf-8"), name="t")[0])
        res, _, _ = roundtrip.compare(spec, back.spec)
        self.assertTrue(res["counts_ok"])
        self.assertLess(res["max_mm"], 1.0)


if __name__ == "__main__":
    unittest.main()
