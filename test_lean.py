"""A hanging ear that does not hang plumb: `bend.lean_deg` on a draped piece (v6 limbs and ears).

    python -m pytest amikit/test_lean.py -q
"""
import copy
import unittest

import numpy as np

from .toy import Toy

SPEC = {
    "name": "lean", "yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 3.8, "round_mm": 3.4, "thickness_mm": 1.8},
    "colours": {"main": "#f2e6d2"},
    "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 24", "even 16"], "colour": "main", "end": "open", "stuff": "firm"},
              {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 12"], "colour": "main",
               "end": "closed", "stuff": "firm"},
              {"id": "ear", "colour": "main", "stuff": "light", "spoon": 0.0, "end": "open",
               "rounds": ["mr 6", "10", "14", "17", "19", "20", "even 6", "18", "even 2", "16", "even 2", "14",
                          "even 2", "12", "even 4"],
               "bend": {"drape": True, "deg": 90, "over": 3, "relax_mm": 3.5, "toward": [0.12, -1.0, 0.04],
                        "at": 26, "snug": True}}],
    # (the head sits on a body, high enough for the ears to hang free: over the table they would lie down on it)
    "assembly": [{"part": "body", "axis": [0, 1, 0]},
                 {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 3},
                 {"part": "ear", "on": "head", "at": {"round": 5.6, "az": 82}, "mirror": True,
                  "dir": [0.9, 0.05, 0.1], "front": [0.6, -0.5, 0.6], "sink": 1.5}],
    "face": [],
}


def _spec(lean=None):
    s = copy.deepcopy(SPEC)
    if lean is not None:
        s["parts"][2]["bend"]["lean_deg"] = lean
    return s


def _ears(spec):
    return [p for p in Toy(copy.deepcopy(spec)).build(ku=2, kv=2) if p["name"].startswith("ear")]


class LeaningEars(unittest.TestCase):
    def test_a_leaning_ear_stands_out_from_the_toy_on_both_sides(self):
        plumb, lean = _ears(_spec()), _ears(_spec(18))
        self.assertEqual(len(plumb), 2)
        for a, b in zip(plumb, lean):
            side = np.sign(a["V"][:, 0].mean())
            self.assertGreater(side * b["V"][:, 0].mean(), side * a["V"][:, 0].mean() + 2.0,
                               "the ear's middle moves away from the middle line")
            out_a, out_b = np.abs(a["V"][:, 0]).max(), np.abs(b["V"][:, 0]).max()
            self.assertGreater(out_b, out_a + 3.0)
            self.assertLess(out_b, out_a + 30.0, "it leans, it does not fly out")

    def test_the_pair_is_mirrored(self):
        l, r = _ears(_spec(15))
        self.assertAlmostEqual(float(np.abs(l["V"][:, 0]).max()), float(np.abs(r["V"][:, 0]).max()), delta=0.6)

    def test_pattern_says_the_lean_and_reads_it_back(self):
        import tempfile
        from pathlib import Path
        from .pattern_text import write_patterns
        from .reverse import to_spec
        spec = _spec(15)
        toy = Toy(copy.deepcopy(spec))
        toy.build(ku=2, kv=2)
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        self.assertIn("15° out from straight down", en)
        self.assertIn("15° от вертикали", ru)
        back, _ = to_spec(en, name="lean")
        ear = next(p for p in back["parts"] if p["id"] == "ear")
        self.assertEqual(float(ear["bend"]["lean_deg"]), 15.0)
        # ... and a plumb ear's pattern says nothing of it
        toy = Toy(copy.deepcopy(_spec()))
        toy.build(ku=2, kv=2)
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
        self.assertNotIn("lean_deg", en)
        self.assertNotIn("hang plumb", en)
