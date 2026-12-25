"""Rounds of tall stitches (hdc, dc, tr), seed stitch and loop stitch: their size, their text and its way back.

Run from the folder that contains amikit/:  python -m unittest amikit.test_stitches
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .pattern_text import write_patterns
from .reverse import to_spec
from .rounds import RoundError, check, counts, expand
from .toy import Toy

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}


def ball(rounds, **part):
    return {"name": "ball", "yarn": YARN, "colours": {"white": "#ffffff", "red": "#cc2222"},
            "parts": [{"id": "ball", "rounds": rounds, "colour": "white", "end": "closed", "stuff": "firm", **part}],
            "assembly": [{"part": "ball", "axis": [0, 1, 0]}]}


TALL_BALL = ["mr 12 dc", "dc 24", "hdc 30", "tr", "seed", "loops", "blo", "dc 24", "12"]


class StitchTests(unittest.TestCase):
    def test_steps(self):
        rs = expand(TALL_BALL)
        self.assertEqual(counts(TALL_BALL), [12, 24, 30, 30, 30, 30, 30, 24, 12])
        self.assertEqual([r.loop for r in rs], ["dc", "dc", "hdc", "tr", "seed", "loops", "blo", "dc", "both"])
        self.assertEqual(check(rs), [])
        for bad in (["mr 9", "seed"], ["mr 6", "seed 12"], ["dc 12"]):
            with self.assertRaises(RoundError):
                expand(bad)

    def test_a_tube_of_tall_rounds_is_as_much_taller(self):
        def tall(step):
            p = Toy(ball(["ring 36"] + [step] * 6, end="open", stuff="none")).inst["ball"].p
            return float(p.zb[-1] - p.zb[1])
        plain = tall("36")
        for step, k in (("hdc", 1.5), ("dc", 2.0), ("tr", 2.6), ("seed", 1.5), ("loops", 1.0)):
            self.assertAlmostEqual(tall(step) / plain, k, delta=0.06, msg=step)

    def test_text_and_back(self):
        spec = ball(TALL_BALL, loop_mm=20, colours=[{"rounds": [2, 2], "az": [-60, 60], "colour": "red"}])
        with tempfile.TemporaryDirectory() as d:
            model = write_patterns(Toy(spec), d)
            en = Path(d, "PATTERN_EN.md").read_text(encoding="utf8")
            ru = Path(d, "PATTERN_RU.md").read_text(encoding="utf8")
        self.assertEqual(model["parts"][0]["self_check"], [])
        for line in ("(dc): with white: 12 dc in MR (12)", "(hdc): ", "(tr): 30 tr (30)", "(seed): (sc, dc) ×15 (30)",
                     "(loops): 30 sc (30)", "Loop length: 20 mm."):
            self.assertIn(line, en)
        for line in ("12 ссн в КА (12)", "(пссн): ", "(сс2н): 30 сс2н (30)", "(сбн, ссн) ×15 (30)", "20 мм"):
            self.assertIn(line, ru)
        back, log = to_spec(en)[:2]
        part = back["parts"][0]
        self.assertEqual([(r.n, r.loop) for r in expand(part["rounds"])], [(r.n, r.loop) for r in expand(TALL_BALL)], log)
        self.assertEqual(part["loop_mm"], 20)

    def test_every_loop_stitch_has_its_loop(self):
        toy = Toy(ball(["mr 6", "inc 6 to 24", "loops", "24", "loops", "dec 6 to 12"], loop_mm=16))
        loops = [m for m in toy.build(ku=3, kv=2) if m["name"] == "fringe@ball"]
        self.assertEqual(len(loops), 48)
        reach = [np.linalg.norm(m["V"] - m["V"][0], axis=1).max() for m in loops]
        self.assertGreater(min(reach), 10)
        self.assertLess(max(reach), 24)


if __name__ == "__main__":
    unittest.main()
