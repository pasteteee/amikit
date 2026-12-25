"""Breed ears (presets.BREED_EARS): a plain ear pressed and bent once where the breed's ear folds."""
import copy
import unittest

from amikit import custom, presets, starter
from amikit.rounds import counts
from amikit.toy import Toy


def _ear(spec, pid="ear"):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _seam(spec, pid="ear"):
    return next(e for e in spec["assembly"] if e["part"] == pid)


class TestBreedEars(unittest.TestCase):
    def test_every_kind_expands_to_a_pressed_bent_ear(self):
        base = starter.make("cat", "chibi")["spec"]
        for kind in presets.BREED_EARS:
            with self.subTest(kind=kind):
                s = copy.deepcopy(base)
                custom.op_ears(s, {"kind": kind})
                out = presets.expand(s)
                p, e = _ear(out), _seam(out)
                n = len(counts(p["rounds"]))
                self.assertGreaterEqual(n, 4)
                press, amount = presets.BREED_EARS[kind][1]
                self.assertIn(p[press], (amount, presets.INNER_SPOON.get(kind)))       # (deeper when its inside is another colour)
                self.assertGreater(p["bend"]["deg"], 20)
                self.assertTrue(0 < p["bend"]["at"] < n)
                self.assertEqual(e["dir"], presets.BREED_EARS[kind][5])
                toy = Toy(out)
                toy.build(ku=3, kv=2)
                self.assertFalse([f for f in toy.flags if "inside" in f or "floating" in f], toy.flags)

    def test_fold_is_flat_and_hides_its_inside(self):
        s = starter.make("cat", "chibi")["spec"]
        custom.op_ears(s, {"kind": "folded"})
        p = _ear(presets.expand(s))
        self.assertIn("flatten", p)
        self.assertNotIn("spoon", p)
        self.assertGreater(p["bend"]["deg"], 150)
        self.assertFalse(any(z.get("inner") for z in p.get("colours", [])))

    def test_dog_folded_ear_is_the_button_triangle(self):
        s = starter.make("dog", "chibi")["spec"]
        custom.op_ears(s, {"kind": "folded"})
        p = _ear(s)
        self.assertEqual(p.get("kind"), "flop_triangle")
        self.assertTrue(presets.expand(s) and _ear(presets.expand(s))["bend"].get("drape"))

    def test_fold_and_fold_deg_override_the_bend(self):
        s = starter.make("cat", "chibi")["spec"]
        custom.op_ears(s, {"kind": "curl"})
        _ear(s).update(fold=0.4, fold_deg=90)
        p = _ear(presets.expand(s))
        self.assertEqual(p["bend"]["deg"], 90)
        self.assertAlmostEqual(p["bend"]["at"], round(0.4 * len(counts(p["rounds"])), 1))
        self.assertNotIn("fold", p)


if __name__ == "__main__":
    unittest.main()
