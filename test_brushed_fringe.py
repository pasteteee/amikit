"""Brushed fringe (`brushed` on a fringe face item): strands combed into a fan of fine fibres."""
import copy
import tempfile
import unittest
from pathlib import Path

from amikit import starter
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.toy import Toy


def _with_ruff(brushed):
    spec = starter.make("cat", "chibi")["spec"]
    body = next(p for p in spec["parts"] if p["id"] == "body")
    from amikit.rounds import counts
    r = len(counts(body["rounds"])) - 2
    spec["face"].append({"id": "ruff", "type": "fringe", "on": "body", "points": [[r, -50], [r, 0], [r, 50]],
                         "count": 12, "length_mm": 16, "colour": "main", "droop": 0.35, "spread": 0.3,
                         **({"brushed": brushed} if brushed else {})})
    return spec


class TestBrushedFringe(unittest.TestCase):
    def test_brushed_strands_are_fans_of_fibres(self):
        plied = [m for m in Toy(_with_ruff(0)).build(ku=3, kv=2) if m["name"].startswith("fringe@")]
        toy = Toy(_with_ruff(1.0))
        brushed = [m for m in toy.build(ku=3, kv=2) if m["name"].startswith("fringe@")]
        self.assertEqual(len(plied), len(brushed))                 # one mesh per strand either way
        self.assertGreater(sum(len(m["V"]) for m in brushed), 5 * sum(len(m["V"]) for m in plied))
        self.assertFalse([k for k in toy.flags if "unknown key" in k and "brushed" in k], toy.flags)

    def test_pattern_says_brush_and_round_trips(self):
        toy = Toy(_with_ruff(0.8))
        with tempfile.TemporaryDirectory() as tmp:
            write_patterns(toy, tmp)
            en = (Path(tmp) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(tmp) / "PATTERN_RU.md").read_text(encoding="utf8")
            self.assertIn("slicker (pet) brush", en)
            self.assertIn("пуходёркой", ru)
            back, _ = to_spec(en)
        fr = [f for f in back["face"] if f.get("type") == "fringe"]
        self.assertEqual([f.get("brushed") for f in fr], [0.8])


if __name__ == "__main__":
    unittest.main()
