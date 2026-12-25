"""Muzzle length (custom.op_muzzle): a sewn muzzle regrown from its tip to a breed's length and width."""
import copy
import unittest

from amikit import custom, starter
from amikit.rounds import counts
from amikit.toy import Toy


def _muzzle(spec):
    return next(p for p in spec["parts"] if p["id"] == "muzzle")


def _seam(spec):
    return next(e for e in spec["assembly"] if e["part"] == "muzzle")


def _bad(toy):
    return [f for f in toy.flags if "inside" in f or "floating" in f or "muzzle" in f and "az " not in f]


class TestMuzzleCounts(unittest.TestCase):
    def test_medium_keeps_the_style_own_muzzle(self):
        for c in ([10, 16, 22, 24], [10, 16, 20, 22, 22], [10, 16, 22, 22, 22, 22, 22, 24], [6, 12, 14, 14]):
            ring = c[0] == 6
            self.assertEqual(custom.muzzle_counts(c, 1.0, 1.0, ring), c)

    def test_flat_is_wider_and_never_under_three_rounds(self):
        c = custom.muzzle_counts([10, 16, 22, 24], *[custom.MUZZLE_LENGTHS["flat"], custom.MUZZLE_WIDTHS["flat"]])
        self.assertEqual(c, [16, 22, 28, 30])          # ch 8: every round 6 wider, same profile
        real = custom.muzzle_counts([10, 16, 22, 22, 22, 22, 22, 24], 0.55, 1.3)
        self.assertLess(len(real), 8)
        self.assertEqual(real[-1] - real[-2], 2)       # the seam flare stays

    def test_long_tapers_then_goes_straight(self):
        c = custom.muzzle_counts([10, 16, 22, 24], 1.6, 1.0)
        self.assertEqual(len(c), 6)
        self.assertEqual(c[1:3], [16, 20])
        self.assertEqual(c[-1], c[-2])
        self.assertTrue(all(b - a <= 8 for a, b in zip(c[1:], c[2:])))

    def test_narrow_never_drops_the_chain_under_three(self):
        # a chibi's ch 3 muzzle asked narrower: the chain stays 3 (rounds.py's least) and the rounds lose 2 instead
        for w in (0.6, 0.7, 0.8):
            for L in (1.0, 1.6, 2.0):
                with self.subTest(width=w, length=L):
                    c = custom.muzzle_counts([6, 12, 18, 18], L, w)
                    self.assertEqual(c[0], 6)
                    self.assertLess(max(c), 18)
                    self.assertGreater(c[1], c[0])
        c = custom.muzzle_counts([8, 14, 20, 20], 1.0, 0.6)        # ch 4 -> ch 3, the rest off the rounds
        self.assertEqual(c[0], 6)
        self.assertEqual(max(c), 16)


class TestMuzzleOp(unittest.TestCase):
    def test_every_length_builds_clean_with_the_nose_at_the_tip(self):
        for style in ("chibi", "classic", "realistic", "mochi", "jellycat"):
            base = starter.make("dog", style)["spec"]
            nose0 = [f for f in base["face"] if f.get("on") == "muzzle" and f.get("id") == "nose"]
            for name in custom.MUZZLE_LENGTHS:
                with self.subTest(style=style, length=name):
                    s = copy.deepcopy(base)
                    custom.apply_op(s, {"op": "muzzle", "length": name})
                    counts(_muzzle(s)["rounds"])
                    nose = [f for f in s["face"] if f.get("on") == "muzzle" and f.get("id") == "nose"]
                    self.assertEqual([f["at"] for f in nose], [f["at"] for f in nose0])
                    toy = Toy(s)
                    toy.build(ku=3, kv=2)
                    self.assertFalse(_bad(toy), toy.flags)

    def test_long_points_down_and_starts_higher(self):
        base = starter.make("dog", "chibi")["spec"]
        s = copy.deepcopy(base)
        custom.apply_op(s, {"op": "muzzle", "length": "very_long"})
        self.assertLess(_seam(s)["dir"][1], _seam(base)["dir"][1])
        self.assertLess(_seam(s)["at"]["round"], _seam(base)["at"]["round"])
        self.assertGreater(len(counts(_muzzle(s)["rounds"])), len(counts(_muzzle(base)["rounds"])))

    def test_realistic_long_is_capped_by_the_head(self):
        s = starter.make("dog", "realistic")["spec"]
        head = next(p for p in s["parts"] if p["id"] == _seam(s)["on"])
        custom.apply_op(s, {"op": "muzzle", "length": "very_long"})
        n = len(counts(_muzzle(s)["rounds"])) - 1
        self.assertLessEqual(n, custom.MUZZLE_CAP["very_long"] * len(counts(head["rounds"])) + 1)

    def test_shape_length_below_one_really_shortens(self):
        # breed presets (pug, French bulldog, Persian) say shape muzzle length 0.7; it used to change nothing
        base = starter.make("dog", "chibi")["spec"]
        s = copy.deepcopy(base)
        custom.apply_op(s, {"op": "shape", "target": "muzzle", "length": 0.7})
        short, first = counts(_muzzle(s)["rounds"]), counts(_muzzle(base)["rounds"])
        self.assertLess(len(short), len(first))
        self.assertGreater(max(short), 0.9 * max(first))
        real = starter.make("dog", "realistic")["spec"]
        r = copy.deepcopy(real)
        custom.apply_op(r, {"op": "shape", "target": "muzzle", "length": 0.7})
        self.assertLess(len(counts(_muzzle(r)["rounds"])), len(counts(_muzzle(real)["rounds"])))

    def test_pig_snout_keeps_its_flat_face(self):
        base = starter.make("pig", "chibi")["spec"]
        s = copy.deepcopy(base)
        custom.apply_op(s, {"op": "muzzle", "length": "long"})
        steps = _muzzle(s)["rounds"]
        self.assertTrue(any(str(x).startswith("blo ") for x in steps))
        self.assertGreater(len(counts(steps)), len(counts(_muzzle(base)["rounds"])))
        # "long" is a short cylinder that sticks out: 3-4 rounds of wall after the back-loop face, not one more
        wall = len(counts(steps)) - 1 - max(i for i, x in enumerate(steps) if str(x).startswith("blo "))
        self.assertGreaterEqual(wall, 3)

    def test_narrow_long_muzzle_on_a_chibi_builds(self):
        # (was "a chain oval needs at least 3 chains" for any width under ~0.9 on a ch 3 muzzle)
        for sp in ("bear", "dog"):
            with self.subTest(sp=sp):
                r = starter.make(sp, "chibi", ops=[{"op": "muzzle", "length": "very_long", "width": 0.7}])
                self.assertFalse(r["skipped"], r["skipped"])
                wide = starter.make(sp, "chibi", ops=[{"op": "muzzle", "length": "very_long"}])["spec"]
                self.assertLess(max(counts(_muzzle(r["spec"])["rounds"])), max(counts(_muzzle(wide)["rounds"])))

    def test_a_flat_face_gets_a_muzzle(self):
        # fox / cat heads without a muzzle piece (was "no piece for 'muzzle'", the op skipped)
        for sp, style in (("fox", "chibi"), ("fox", "mochi"), ("cat", "jellycat")):
            for name in ("medium", "long"):
                with self.subTest(sp=sp, style=style, length=name):
                    s = starter.make(sp, style)["spec"]
                    s.pop("starter", None)
                    host = next(f for f in s["face"] if f.get("type") in ("safety_eye", "eye"))["on"]
                    custom.apply_op(s, {"op": "muzzle", "length": name})
                    m = _muzzle(s)
                    self.assertTrue(m["rounds"][0].startswith("ch "))
                    nose = [f for f in s["face"] if str(f.get("id", "")).startswith("nose")]
                    if nose:
                        self.assertEqual([f["on"] for f in nose], ["muzzle"] * len(nose))
                    self.assertFalse([f for f in s["face"] if f.get("on") == host
                                      and str(f.get("id", "")).startswith(custom.MOUTH_IDS)])
                    toy = Toy(s)
                    toy.build(ku=3, kv=2)
                    self.assertFalse(_bad(toy), toy.flags)
                    # sewn below the eyes, whichever way the host's rounds run
                    eye = next(f for f in s["face"] if f.get("type") in ("safety_eye", "eye"))
                    eye_y = custom._world(s, eye["on"], eye["at"])[1]
                    seam_y = custom._world(s, host, _seam(s)["at"])[1]
                    self.assertLess(seam_y, eye_y)
        # a flat or short face asked flat stays as it is
        s = starter.make("fox", "chibi")["spec"]
        with self.assertRaises(ValueError):
            custom.apply_op(s, {"op": "muzzle", "length": "short"})

    def test_a_muzzle_patch_becomes_the_new_muzzle(self):
        # `colour muzzle` on a flat face draws a patch (coats.muzzle_patch); a later `muzzle long` adds a piece:
        # the piece takes the patch's colour and the hidden patch goes
        s = starter.make("fox", "chibi")["spec"]
        s.pop("starter", None)
        host = next(f for f in s["face"] if f.get("type") in ("safety_eye", "eye"))["on"]
        custom.apply_op(s, {"op": "colour", "target": "muzzle", "colour": "#f4e9dc"})
        zone = next(z for z in custom._part(s, host).get("colours", []) if z.get("id") == "muzzle")
        custom.apply_op(s, {"op": "muzzle", "length": "long"})
        self.assertEqual(_muzzle(s)["colour"], zone["colour"])
        self.assertFalse([z for z in custom._part(s, host).get("colours", []) if z.get("id") == "muzzle"])
        # and the other way round: the piece is there, the colour goes on it
        s = starter.make("fox", "chibi")["spec"]
        custom.apply_op(s, {"op": "muzzle", "length": "long"})
        custom.apply_op(s, {"op": "colour", "target": "muzzle", "colour": "#f4e9dc"})
        self.assertEqual(_muzzle(s)["colour"], custom.colour_name(s, "#f4e9dc"))

    def test_errors(self):
        s = starter.make("dog", "chibi")["spec"]
        with self.assertRaises(ValueError):
            custom.apply_op(s, {"op": "muzzle", "length": "huge"})
        with self.assertRaises(ValueError):
            custom.apply_op(s, {"op": "muzzle", "length": "long", "width": 3})


if __name__ == "__main__":
    unittest.main()
