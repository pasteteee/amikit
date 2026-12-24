"""Pendant ears (spaniel, basset, bloodhound, setter): a long flat leaf, broad at its round end, hanging along the cheek."""
import copy
import unittest

import numpy as np

from amikit import custom, presets, starter
from amikit.rounds import counts
from amikit.toy import Toy


def _ear(spec):
    return next(p for p in spec["parts"] if p["id"] == "ear")


def _head_rounds(spec):
    return len(counts(next(p for p in spec["parts"] if p["id"] == "head")["rounds"]))


class TestPendantEars(unittest.TestCase):
    def test_rounds_are_broad_at_the_end_and_narrow_at_the_seam(self):
        for M, L in ((18, 12), (24, 16), (30, 24), (12, 8)):
            with self.subTest(M=M, L=L):
                c = counts(presets.pendant_ear_rounds(M, L))
                self.assertEqual(len(c), L)
                self.assertEqual(max(c), M)
                self.assertLess(c.index(max(c)), len(c) // 3)          # widest low down, at the round end
                self.assertAlmostEqual(c[-1] / M, presets.PENDANT_SEAM, delta=0.12)
                self.assertTrue(all(b <= a for a, b in zip(c[c.index(M):], c[c.index(M) + 1:])))

    def test_hangs_below_the_eyes_on_every_head(self):
        for style in ("chibi", "classic", "realistic", "jellycat"):
            with self.subTest(style=style):
                s = starter.make("dog", style)["spec"]
                s.pop("starter", None)
                custom.op_ears(s, {"kind": "pendant"})
                out = presets.expand(s)
                p = _ear(out)
                n = len(counts(p["rounds"]))
                self.assertGreaterEqual(n, round(presets.PENDANT_REACH * _head_rounds(s)) - 1)
                self.assertIn("flatten", p)
                self.assertTrue(p["bend"].get("drape") and p["bend"].get("snug"))
                toy = Toy(out)
                meshes = toy.build(ku=3, kv=2)
                self.assertFalse([f for f in toy.flags if "inside" in f or "floating" in f], toy.flags)
                eye = next(f for f in out["face"] if f["type"] == "safety_eye")
                eye_y = custom._world(out, eye["on"], eye["at"])[1]
                ears = [m for m in meshes if m["name"].split("@")[0].startswith("ear")]
                self.assertTrue(ears)
                self.assertLess(min(float(m["V"][:, 1].min()) for m in ears), eye_y - eye["size_mm"])

    def test_length_makes_a_basset_ear(self):
        s = starter.make("dog", "classic")["spec"]
        short, long_ = copy.deepcopy(s), copy.deepcopy(s)
        custom.op_ears(short, {"kind": "pendant"})
        custom.op_ears(long_, {"kind": "pendant", "length": 1.5})
        a = len(counts(_ear(presets.expand(short))["rounds"]))
        b = len(counts(_ear(presets.expand(long_))["rounds"]))
        self.assertGreater(b, a * 1.3)

    def test_seam_is_low_on_the_side_of_the_head(self):
        s = starter.make("dog", "chibi")["spec"]
        custom.op_ears(s, {"kind": "pendant"})
        e = next(x for x in s["assembly"] if x["part"] == "ear")
        self.assertEqual(e["at"]["az"], custom.PENDANT_AT[1])
        self.assertAlmostEqual(e["at"]["round"], custom.PENDANT_AT[0] * _head_rounds(s), delta=0.6)

    def test_a_piece_is_as_far_off_as_its_box(self):
        """(a hanging ear asks only the pieces that can be near it: nothing of a piece lies outside its box, and the box
        follows the piece when that is moved)"""
        toy = Toy(starter.make("dog", "chibi")["spec"])
        body = toy.inst["body"]
        lo, hi = body.box()
        P = body.kd()[1]
        self.assertTrue(np.all((P >= lo) & (P <= hi)))
        body.origin = np.asarray(body.origin, float) + [0.0, 5.0, 0.0]
        body.invalidate()
        np.testing.assert_allclose(body.box()[0], lo + [0.0, 5.0, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
