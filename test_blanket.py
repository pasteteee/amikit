"""A blanket: a square worked in rounds or rows, held by its middle and let fall on the table, and the places on it that
are named in words (its middle, its corners, its edges).

    python -m unittest amikit.test_blanket
"""
from __future__ import annotations
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from .motif import MotifDef
from .pattern_text import pattern_model, render_markdown
from .reverse import to_spec
from .toy import Toy

YARN = {"weight": "DK", "hook_mm": 3.0, "stitch_mm": 4.4, "round_mm": 4.0, "thickness_mm": 1.9}
SQUARE = {"kind": "square", "rounds": 14}


def comforter(motif=None, foot_at=None, **base):
    """A head on a blanket, a foot at each front corner; base = more keys of the blanket's own entry."""
    return copy.deepcopy({
        "name": "comforter", "yarn": YARN, "colours": {"main": "#c99a6b", "blanket": "#f3e7da"},
        "parts": [
            {"id": "blanket", "colour": "blanket", "motif": motif or SQUARE},
            {"id": "head", "colour": "main", "rounds": ["mr 6", "inc 6 to 30", "even 5", "dec 6 to 18"], "end": "open"},
            {"id": "foot", "colour": "main", "rounds": ["mr 6", "inc 3 to 9", "even 2"], "end": "open", "stuff": "light"}],
        "assembly": [
            {"part": "blanket", "drape": True, "drop_mm": 30, **base},
            {"part": "head", "on": "blanket", "at": {"middle": True}, "dir": [0, 1, 0], "sink": 3, "sink_dir": "axis"},
            {"part": "foot", "on": "blanket", "at": foot_at or {"corner": "front_left", "in_mm": 6}, "mirror": True,
             "dir": [0.2, 0.3, 1]}],
        "face": []})


def patched(**base):
    spec = comforter(**base)
    spec["parts"].append({"id": "heart", "colour": "main", "motif": {"kind": "heart"}})
    spec["assembly"].append({"part": "heart", "on": "blanket", "at": {"corner": "front_right", "in_mm": 34}, "applique": True})
    return spec


def middle(blanket):
    rim = blanket.p.outline_local()
    return (rim.min(0) + rim.max(0)) / 2


def sheet(toy, n=60):
    """Points all over the blanket: (flat x and y from its middle, where they are in the toy)."""
    i = toy.inst["blanket"]
    t, th = np.meshgrid(np.linspace(0.02, i.p.N - 0.02, n), np.linspace(0, 2 * np.pi, 4 * n, endpoint=False), indexing="ij")
    flat = i.p.local_points(t, th)
    return (flat - middle(i))[..., :2], i.to_world(flat)


def cloth_before(spec):
    """The blanket's points before anything is sewn on it."""
    spec = copy.deepcopy(spec)
    spec["assembly"] = spec["assembly"][:2]
    return sheet(Toy(spec))[1].reshape(-1, 3)


def there_and_back(spec):
    model = pattern_model(Toy(spec))
    log = []
    back, _ = to_spec(render_markdown(model, "en"), log)
    return back, log, render_markdown(model, "en"), render_markdown(model, "ru")


class SquareTests(unittest.TestCase):
    def test_rounds_make_a_square_with_its_corners_in_the_three_sc(self):
        p = MotifDef("x", {"motif": SQUARE}, YARN)
        self.assertEqual(p.counts, [8 * r for r in range(1, 15)])
        a, b = p.size_mm()
        self.assertAlmostEqual(a, b, delta=0.2)
        self.assertAlmostEqual(a, 14 * (p.w + p.h), delta=0.2)
        for r in (4, 9, 14):
            ops, seen, corners = p.rows[r - 1]["ops"], 0, []
            for op in ops:
                if op == "inc:sc:3":
                    corners.append(seen + 1.5)                   # the middle one of the three
                seen += 3 if op == "inc:sc:3" else 1
            th = 2 * np.pi * np.array(corners) / seen
            x, y = p.flat_points(np.full(4, float(r)), th)
            half = r * (p.w + p.h) / 2
            np.testing.assert_allclose(np.abs(x), half, rtol=0.005)
            np.testing.assert_allclose(np.abs(y), half, rtol=0.005)
            self.assertEqual({(np.sign(i), np.sign(j)) for i, j in zip(x, y)}, {(1, 1), (1, -1), (-1, 1), (-1, -1)})

    def test_rows_make_a_square_too(self):
        for st in ("sc", "hdc", "dc"):
            a, b = MotifDef("x", {"motif": {"kind": "square", "width": 30, "stitch": st}}, YARN).size_mm()
            self.assertAlmostEqual(a / b, 1.0, delta=0.04, msg=st)
        a, b = MotifDef("x", {"motif": {"kind": "square", "width": 20, "rows": 40}}, YARN).size_mm()
        self.assertGreater(max(a, b), 1.7 * min(a, b))


class FallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = Toy(comforter())
        cls.flat, cls.at = sheet(cls.toy)

    def test_the_middle_is_held_up_and_the_corners_lie_on_the_table(self):
        self.assertEqual(self.toy.flags, [])
        r = np.hypot(*np.moveaxis(self.flat, -1, 0))
        high = self.at[..., 1]
        np.testing.assert_allclose(high[r < 8], 30.0, atol=0.6)
        half = 7 * (YARN["stitch_mm"] + YARN["round_mm"])
        corner = np.abs(self.flat).min(-1) > half - 6
        self.assertLess(high[corner].max(), 6.0)
        self.assertGreater(high.min(), -0.3)                     # nothing goes through the table

    def test_the_cloth_keeps_its_size(self):
        """A flat blanket and a fallen one are the same stitches: along the rounds and across them hardly a mm is won
        or lost, and the way down is made up by the edge drawing in."""
        for axis in (0, 1):
            way = np.linalg.norm(np.diff(self.at, axis=axis), axis=-1).sum(axis)
            flat = np.linalg.norm(np.diff(self.flat, axis=axis), axis=-1).sum(axis)
            long = flat > 30
            self.assertLess(np.abs(way[long] / flat[long] - 1).max(), 0.05)
        across = np.ptp(self.at[-1][:, [0, 2]], axis=0)
        self.assertLess(across.max(), np.ptp(self.flat[-1], axis=0).max() - 1.0)

    def test_it_falls_the_same_way_every_time(self):
        for spec in (comforter(), comforter(axis=[0, 1, 0]), comforter(axis=[0, -1, 0])):
            np.testing.assert_array_equal(sheet(Toy(spec))[1], self.at)

    def test_its_right_side_is_up(self):
        _, N, _ = self.toy.inst["blanket"].samples()
        self.assertGreater(np.mean(N[:, 1] > 0), 0.97)           # (only the edge of a fold tucks under)

    def test_a_patch_falls_with_it(self):
        """A heart sewn on the flat blanket lies on top of it in the same folds, its edge turned down to the fabric, as big
        as it was made, its top away from who looks at the toy."""
        spec = patched()
        toy = Toy(spec)
        blanket, heart = toy.inst["blanket"], toy.inst["heart"]
        t, th = np.meshgrid(np.linspace(0.1, heart.p.N, 9), np.linspace(0, 2 * np.pi, 48, endpoint=False), indexing="ij")
        at = heart.base(t, th)
        height = blanket.signed_distance(at.reshape(-1, 3))[0].reshape(t.shape)
        inside = heart.from_edge(t, th) > 1.0
        self.assertGreater(height[inside].min(), 0.4)
        self.assertLess(height.max(), 1.4)
        self.assertLess(np.abs(height[-1]).max(), 0.6)
        flat, laid = (np.linalg.norm(P - np.roll(P, 1, axis=0), axis=-1) for P in (
            np.stack(heart.p.flat_points_m(t[-1], th[-1]), -1), at[-1]))
        self.assertAlmostEqual(laid.sum() / flat.sum(), 1.0, delta=0.08)     # (askew the fabric gives a little)
        self.assertLess(np.abs(laid / flat - 1).max(), 0.35)
        self.assertGreater(at[-1, 24, 2], at[-1, 0, 2] + 4)      # (its point, half a round from its notch, is in front)
        spec["assembly"][-1]["front"] = [0, 0, 1]
        at = Toy(spec).inst["heart"].base(t, th)
        self.assertGreater(at[-1, 0, 2], at[-1, 24, 2] + 4)

    def test_arms_lie_on_it(self):
        """A fold that stands where an arm lies is pressed down under it: it used to come out over the arm, and the arm's
        end came out behind it. Pressed or not, the blanket is as big as it was crocheted."""
        spec = comforter(foot_at={"corner": "front_left", "out_mm": 20})
        spec["parts"][2].update(id="arm", rounds=["mr 6", "12", "even 4", "dec 2 to 10", "even 5"])
        spec["assembly"][2].update(part="arm", dir=[0.5, -0.45, 0.85])
        toy = Toy(spec)
        self.assertEqual(toy.flags, [])
        flat, at = sheet(toy)
        cloth, free = at.reshape(-1, 3), cloth_before(spec)
        came_out = 0
        for name in ("arm_L", "arm_R"):
            arm = toy.inst[name]
            P, _, T = arm.samples()
            lying = P[T < arm.p.M - 4]
            self.assertAlmostEqual(lying[:, 1].min(), 2.0, delta=1.0)        # (it pointed through the table)
            for X, pressed in ((cloth, True), (free, False)):
                d, i = cKDTree(lying[:, [0, 2]]).query(X[:, [0, 2]], k=12, distance_upper_bound=2.0)
                under = np.append(lying[:, 1], np.inf)[i].min(axis=1)
                over = np.where(np.isfinite(under), X[:, 1] - under, -9.0)
                if pressed:
                    self.assertLess(over.max(), 0.6, name)
                else:
                    came_out = max(came_out, float(over.max()))
        self.assertGreater(came_out, 3.0)                        # (there was a fold in the way)
        for axis in (0, 1):
            way = np.linalg.norm(np.diff(at, axis=axis), axis=-1).sum(axis)
            made = np.linalg.norm(np.diff(flat, axis=axis), axis=-1).sum(axis)
            self.assertLess(np.abs(way[made > 30] / made[made > 30] - 1).max(), 0.08)
        again = np.linalg.norm(sheet(Toy(there_and_back(spec)[0]))[1] - at, axis=-1)
        self.assertLess(again.mean(), 0.3)                       # (read back from the text it lies in the same folds)
        self.assertLess(again.max(), 3.0)

    def test_front_turns_it(self):
        toy = Toy(comforter(front=[1, 0, 1], foot_at={"corner": "front", "in_mm": 6}))
        _, at = sheet(toy)
        ahead = at.reshape(-1, 3)[np.argmax(at[..., 2])]
        self.assertLess(abs(ahead[0]), 12.0)                     # a corner points to the front
        self.assertGreater(ahead[2], 1.25 * self.at[..., 2].max())

    def test_only_a_flat_motif_on_the_table_falls(self):
        spec = comforter()
        spec["parts"][0] = {"id": "blanket", "colour": "blanket", "rounds": ["mr 6", "inc 6 to 60"], "end": "open", "stuff": "none"}
        for e in spec["assembly"][1:]:
            e["at"] = {"round": 3, "az": 0}
        self.assertIn("only a flat motif", " ".join(Toy(spec).flags))
        self.assertIn("only a flat motif", " ".join(Toy(comforter(axis=[0, 0, 1], foot_at={"middle": True})).flags))
        small = Toy(comforter(motif={"kind": "square", "rounds": 2}))
        self.assertIn("too small to fall", " ".join(small.flags))
        self.assertIsNone(small.inst["blanket"].along)


class PlaceTests(unittest.TestCase):
    def seams(self, toy):
        return {n: i.to_world(i.p.anchor(i.p.N)[None])[0] for n, i in toy.inst.items() if n != "blanket"}

    def test_places_in_words(self):
        toy = Toy(comforter())
        at = self.seams(toy)
        self.assertLess(np.hypot(at["head"][0], at["head"][2]), 3.0)
        self.assertGreater(min(at["foot_L"][0], at["foot_L"][2]), 30.0)
        self.assertLess(at["foot_R"][0], -30.0)
        self.assertGreater(at["foot_R"][2], 30.0)
        back = self.seams(Toy(comforter(foot_at={"corner": "back_right", "in_mm": 6})))      # a pair: left one first
        self.assertGreater(back["foot_L"][0], 30.0)
        self.assertLess(back["foot_L"][2], -30.0)
        side = self.seams(Toy(comforter(foot_at={"edge": "left", "in_mm": 4})))
        self.assertLess(abs(side["foot_L"][2]), 12.0)
        self.assertGreater(side["foot_L"][0], 30.0)
        near, far = (self.seams(Toy(comforter(foot_at={"corner": "front_left", "in_mm": n})))["foot_L"] for n in (4, 24))
        self.assertAlmostEqual(np.linalg.norm(near - far), 20.0, delta=5.0)
        paw = self.seams(Toy(comforter(foot_at={"corner": "front_left", "out_mm": 24})))
        self.assertAlmostEqual(np.linalg.norm(paw["foot_L"] - [0, 30, 0]), 24.0, delta=6.0)
        np.testing.assert_allclose(paw["foot_L"], paw["foot_R"] * [-1, 1, 1], atol=5.0)      # (no two folds are the same)

    def test_places_that_do_not_exist(self):
        with self.assertRaisesRegex(ValueError, "has a side there"):
            Toy(comforter(foot_at={"corner": "front"}))
        with self.assertRaisesRegex(ValueError, "no place on blanket"):
            Toy(comforter(foot_at={"corner": "top"}))
        spec = comforter()
        spec["assembly"][2].update(on="head", at={"corner": "front_left"})
        with self.assertRaisesRegex(ValueError, "not a flat motif"):
            Toy(spec)


class WordsTests(unittest.TestCase):
    CASES = ({}, {"motif": {"kind": "square", "width": 26}}, {"drop_mm": 12.5},
             {"front": [1, 0, 1], "foot_at": {"corner": "left", "in_mm": 6}},
             {"motif": {"kind": "square", "rounds": 12, "edging": {"kind": "shell", "k": 5, "every": 4}}},
             {"motif": {"kind": "circle", "rounds": 12}, "foot_at": {"edge": "front_left", "in_mm": 5}},
             {"foot_at": {"corner": "front_left", "out_mm": 22}})

    def test_written_and_read_back(self):
        for case in self.CASES:
            spec = patched(**case) if case.get("motif", SQUARE)["kind"] == "square" and "front" not in case else comforter(**case)
            back, log, en, ru = there_and_back(spec)
            self.assertEqual(log, [], case)
            self.assertIn("Lay it out on the table", en)
            self.assertIn("Разложите деталь на столе", ru)
            self.assertIn("in the middle of the blanket", en)
            self.assertIn("в середине одеяльца", ru)
            a, b = Toy(spec), Toy(back)
            self.assertEqual(b.flags, a.flags, case)
            np.testing.assert_allclose(sheet(b, 12)[1], sheet(a, 12)[1], atol=0.05, err_msg=str(case))
            ends = [sorted((i.to_world(i.p.anchor(i.p.N)[None])[0] for i in t.inst.values()), key=tuple) for t in (a, b)]
            np.testing.assert_allclose(*ends, atol=0.1, err_msg=str(case))

    def test_words_for_corners_and_edges(self):
        _, _, en, ru = there_and_back(comforter())
        self.assertIn("at the front left corner of the blanket, 6 mm in from the edge", en)
        self.assertIn("у переднего левого уголка одеяльца, в 6 мм от края", ru)
        self.assertIn("with a side toward you", en)
        _, _, en, ru = there_and_back(comforter(**self.CASES[3]))
        self.assertIn("with a corner toward you", en)
        self.assertIn("углом к себе", ru)
        _, _, en, ru = there_and_back(comforter(**self.CASES[1]))
        self.assertRegex(en, r"the seam covers rows \d+–\d+ of the blanket")
        _, _, en, ru = there_and_back(comforter(**self.CASES[6]))
        self.assertIn("22 mm from the middle of the blanket toward its front left corner", en)
        self.assertIn("в 22 мм от середины одеяльца, по направлению к переднему левому уголку", ru)


if __name__ == "__main__":
    unittest.main()
