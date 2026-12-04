"""Measured forms -> fitted rounds (amikit/formfit.py), the spec hook and the shapefit adapter."""
import math
import unittest

import numpy as np

from amikit.formfit import fit, steps_from_counts, expand_forms, frame_az_sign, round_of_s
from amikit.rounds import counts, expand

YARN = {"stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}


def sphere(R, n=25):
    s = np.linspace(0, 2 * R, n)
    r = np.sqrt(np.maximum(R * R - (s - R) ** 2, 0))
    return [[float(a), float(b), float(b)] for a, b in zip(s, r)]


class TestSteps(unittest.TestCase):
    def test_round_trip_counts(self):
        for c, start in (([6, 12, 18, 24, 24, 24, 18, 12], "mr"), ([6, 7, 9, 9, 13, 20, 20], "mr"),
                         ([30, 30, 36, 42], "ring")):
            self.assertEqual(counts(steps_from_counts(c, start)), c)

    def test_blo(self):
        st = steps_from_counts([6, 12, 18, 18, 18, 24], "mr", None, [4])
        self.assertIn("blo 18", st)
        self.assertEqual(counts(st), [6, 12, 18, 18, 18, 24])
        self.assertEqual(expand(st)[3].loop, "blo")


class TestFit(unittest.TestCase):
    def test_ball(self):
        part, rep = fit({"profile": sphere(30)}, YARN)
        self.assertTrue(part["rounds"][0].startswith("mr 6"))
        self.assertLess(rep["p95_mm"], 2.0)
        self.assertFalse(rep["flag"])
        # a 60 mm ball is about 2 pi 30 / 4 = 47 stitches round the middle
        self.assertTrue(40 <= max(counts(part["rounds"])) <= 52)

    def test_flat_piece_is_pressed(self):
        prof = [[0, 0, 0], [5, 5, 1.5], [15, 10, 2], [25, 11, 2], [32, 10, 2]]
        part, rep = fit({"profile": prof, "end": "open", "thickness_mm": 4, "stuff": "none"}, YARN)
        self.assertGreater(part.get("flatten", 0), 0.5)
        self.assertLess(rep["p95_mm"], 2.0)

    def test_bent_neck(self):
        prof = [[0, 0, 0], [4, 8, 8], [10, 11, 11], [60, 9, 9], [80, 9, 9], [90, 7, 7], [95, 0, 0]]
        part, rep = fit({"profile": prof, "bends": [[50, 50, 0]]}, YARN)
        self.assertIn("bend", part)
        self.assertAlmostEqual(part["bend"]["deg"], 50, delta=8)
        self.assertLess(rep["p95_mm"], 6.0)          # measured in the frame, no ICP (stricter than before)

    def test_oval_start(self):
        prof = [[s, 18 * math.sin(math.pi * s / 40) ** 0.7, 11 * math.sin(math.pi * s / 40) ** 0.7]
                for s in np.linspace(0, 40, 17)]
        part, rep = fit({"profile": prof}, YARN)
        self.assertTrue(part["rounds"][0].startswith("ch "))

    def test_bad_shape_is_flagged(self):
        # a cube cannot be made from stuffed rounds: the report must say so
        prof = [[0, 0, 0], [0.5, 20, 20], [40, 20, 20], [40.5, 0, 0]]
        _, rep = fit({"profile": prof, "radii": None}, YARN)
        self.assertGreater(rep["max_mm"], 3.0)


class TestSpecHook(unittest.TestCase):
    def test_auto_rounds_and_s_mm(self):
        spec = {"yarn": YARN, "colours": {"a": "#ffffff"},
                "parts": [{"id": "ball", "rounds": "auto", "colour": "a", "form": {"profile": sphere(20)},
                           "colours": [{"s_mm": [20, 40], "colour": "a"}]}],
                "assembly": [{"part": "ball", "axis": [0, 1, 0]}],
                "face": [{"type": "safety_eye", "on": "ball", "at": {"s_mm": 25, "az": 20}, "size_mm": 6}]}
        out, reps = expand_forms(spec)
        p = out["parts"][0]
        self.assertIsInstance(p["rounds"], list)
        self.assertNotIn("form", p)
        self.assertIn("ball", reps)
        self.assertIn("rounds", p["colours"][0])
        self.assertIn("round", out["face"][0]["at"])
        self.assertLess(abs(round_of_s(reps["ball"]["s_bounds"], 20) - len(counts(p["rounds"])) / 2 - 0.5), 2.5)

    def test_az_sign(self):
        self.assertEqual(frame_az_sign([0, 1, 0]), 1.0)          # a body worked bottom-up
        self.assertEqual(frame_az_sign([0, -1, 0]), -1.0)        # a head worked from the top


class TestToy(unittest.TestCase):
    def test_hard_shapes_build(self):
        from amikit.toy import Toy
        from amikit import hardshapes
        for name, fn in hardshapes.TOYS.items():
            with self.subTest(toy=name):
                toy = Toy(fn())
                self.assertTrue(toy.form_reports)
                parts = toy.build(ku=2, kv=2)
                self.assertTrue(len(parts) > 3)

    def test_worn_hood_nests(self):
        from amikit.toy import Toy
        from amikit import hardshapes
        toy = Toy(hardshapes.kitten_shark())
        hood, head = toy.inst["hood"], toy.inst["head"]
        # the hood's middle is near the head's middle (it is worn round the head, not stuck behind it)
        X = hood.base(np.full(64, hood.p.M / 2), np.linspace(0, 2 * np.pi, 64)).reshape(-1, 3)
        Hc = head.base(np.full(64, head.p.M / 2), np.linspace(0, 2 * np.pi, 64)).reshape(-1, 3).mean(0)
        self.assertLess(abs(X.mean(0)[2] - Hc[2]), 25.0)
        self.assertFalse(any("never rests" in f for f in toy.flags))


if __name__ == "__main__":
    unittest.main()
