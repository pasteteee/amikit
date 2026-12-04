import unittest

from .shapemath import reshape, role


Y = {'weight': 'DK', 'hook_mm': 2.5, 'stitch_mm': 4.0, 'round_mm': 3.6, 'thickness_mm': 1.9}


class ShapeMath(unittest.TestCase):
    def test_role(self):
        self.assertEqual(role("front_leg"), "arm_l")
        self.assertEqual(role("hind_foot"), "leg_l")
        self.assertEqual(role("snout"), "muzzle")

    def test_dome_keeps_length_and_widest(self):
        spec = {"yarn": Y, "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 60", "even 4", "dec 6 to 6"],
                                         "colour": "c"}], "assembly": [{"part": "head"}]}
        s = np.linspace(0, 90, 30)
        r = 50 * np.sqrt(np.clip(1 - ((s - 45) / 45) ** 2, 0.02, 1))
        sp = {"profile": [[float(a), float(b), float(b)] for a, b in zip(s, r)]}
        new, why = reshape(spec, "head", sp)
        self.assertIsNotNone(new)
        from .piece import PieceDef
        a = PieceDef("head", spec["parts"][0], Y).counts
        b = PieceDef("head", new["parts"][0], Y).counts
        self.assertEqual(len(a), len(b))
        self.assertEqual(max(a), max(b))


import numpy as np  # noqa: E402

if __name__ == "__main__":
    unittest.main()
