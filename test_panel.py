"""Stuffed panels worked flat in turned rows (amikit/panel.py): rows, shape, text and its way back.

Run from the folder that contains amikit/:  python -m unittest amikit.test_panel
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .panel import expand_rows, parse_row, row_text, steps_of
from .pattern_text import write_patterns
from .reverse import to_spec
from .rounds import RoundError, check, counts, expand
from .toy import Toy

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
SIDE = ["panel 12", "B+1 x3", "R+8", "even 3", "L-1 R+1 x2", "L-9", "even 2", "E-2", "B-1 x2 every 2"]


def cushion(rounds, **part):
    return {"name": "cushion", "yarn": YARN, "colours": {"white": "#ffffff", "black": "#222222"},
            "parts": [{"id": "body", "rounds": rounds, "colour": "black", "end": "closed", "stuff": "firm", **part}],
            "assembly": [{"part": "body", "axis": [0, 1, 0]}]}


def written(spec):
    with tempfile.TemporaryDirectory() as tmp:
        model = write_patterns(Toy(spec), tmp)
        return model, (Path(tmp) / "PATTERN_EN.md").read_text(encoding="utf8")


class PanelTests(unittest.TestCase):
    def test_rows(self):
        self.assertEqual([r["n"] for r in expand_rows(SIDE)],
                         [12, 14, 16, 18, 26, 26, 26, 26, 26, 26, 17, 17, 17, 15, 13, 13, 11])
        self.assertEqual(counts(SIDE), [2 * r["n"] for r in expand_rows(SIDE)])
        self.assertEqual(check(expand(SIDE)), [])
        for bad in (["panel 4", "B-2"], ["panel 0"], ["panel 8", "inc 6 to 14"]):
            with self.assertRaises(RoundError):
                expand(bad)

    def test_a_row_reads_back(self):
        for r in expand_rows(SIDE)[1:]:
            self.assertEqual(parse_row(row_text(r["ops"], "en")), r["ops"])
        again = expand_rows(steps_of([r["ops"] for r in expand_rows(SIDE)]))
        self.assertEqual([(r["n"], r["left"], r["right"]) for r in again if r["n"] != 15],
                         [(r["n"], r["left"], r["right"]) for r in expand_rows(SIDE) if r["n"] != 15])

    def test_the_section_keeps_the_stitches_of_its_rows(self):
        p = Toy(cushion(["panel 16", "even 30"])).inst["body"].p
        th = np.linspace(0, 2 * np.pi, 361)
        q = p.local_points(np.full_like(th, 15.0), th)
        girth = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        self.assertAlmostEqual(girth / (32 * 4.0), 1.0, delta=0.03)
        deep, wide = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        self.assertGreater(deep, 0.8 * wide)                     # a long strip stuffs into a tube
        self.assertLess(deep, 1.1 * wide)

    def test_an_edge_moves_to_the_side_it_is_named_for(self):
        p = Toy(cushion(["panel 12", "even 5", "R+10", "even 8"])).inst["body"].p
        right = p.local_points(np.array([11.0]), np.array([np.pi / 2]))[0, 1]
        left = p.local_points(np.array([11.0]), np.array([-np.pi / 2]))[0, 1]
        low = p.local_points(np.array([3.0]), np.array([np.pi / 2]))[0, 1]
        self.assertGreater(right - low, 15.0)
        self.assertLess(left, low)

    def test_text_reads_back(self):
        model, text = written(cushion(SIDE))
        self.assertEqual(model["parts"][0]["self_check"], [])
        self.assertIn("make 2 equal halves", text)
        self.assertNotIn("magic ring", text.split("## Assembly")[1])
        spec, log = to_spec(text)
        self.assertEqual(counts(spec["parts"][0]["rounds"]), counts(SIDE))
        self.assertEqual((spec["parts"][0]["end"], spec["parts"][0]["stuff"]), ("closed", "firm"))

    def test_a_gusset_makes_it_thicker_and_reads_back(self):
        thick = [np.ptp(Toy(cushion(SIDE, seam_front=True, **k)).inst["body"].base(
            np.full(73, 6.5), np.linspace(0, 2 * np.pi, 73))[:, 0]) for k in ({}, {"gusset": 6})]
        self.assertAlmostEqual(thick[1] - thick[0], 6 * 4.0, delta=3.0)
        model, text = written(cushion(SIDE, seam_front=True, gusset=6))
        part = to_spec(text)[0]["parts"][0]
        self.assertEqual((part["gusset"], part["seam_front"]), (6, True))

    def test_two_colours(self):
        zones = [{"rounds": [1, 17], "az": [-90, 90], "colour": "white"}]
        _, text = written(cushion(SIDE, colours=zones))
        self.assertIn("Front half: rows 1-17 in white.", text)
        back = Toy(to_spec(text)[0])
        self.assertEqual(back.chart(back.inst["body"]), Toy(cushion(SIDE, colours=zones)).chart(back.inst["body"]))

    def test_popcorns_in_a_panel_row(self):
        rounds = ["panel 20", "even 1 pop 6", "even 1", "R+1 pop 6 from 3", "even 3", "L-1 pop 5", "even 1", "L-2 pop 5 from 3"]
        model, text = written(cushion(rounds, seam_front=True))
        self.assertIn("(5 sc, popcorn) ×3, 2 sc (20)", text)
        self.assertEqual([p.get("check") for p in model["parts"] if p.get("check")], [])
        back, _ = to_spec(text)[:2]
        self.assertEqual([r.ops for r in expand(back["parts"][0]["rounds"])], [r.ops for r in expand(rounds)])
        with self.assertRaises(RoundError):
            expand(["panel 20", "even 2 pop 6"])
        with self.assertRaises(RoundError):
            expand(["panel 20", "even 1", "even 1 pop 6"])


if __name__ == "__main__":
    unittest.main()
