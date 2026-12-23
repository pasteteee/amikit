"""Brushed fringe (`brushed` on a fringe face item): strands combed into a fan of fine fibres."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit import starter
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.toy import Toy, tube_mesh, tubes_mesh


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

    def test_strands_do_not_shade_each_other(self):
        """The seam's shadow is for pieces sewn together: the strands of a mane lay in each other's and turned grey."""
        strands = [m for m in Toy(_with_ruff(1.0)).build(ku=3, kv=2) if m["name"].startswith("fringe@")]
        shade = [np.median(np.asarray(m["C"], float)[len(m["C"]) // 2:] / np.maximum(np.asarray(m.get("C0", m["C"]), float)
                                                                                [len(m["C"]) // 2:], 1e-6)) for m in strands]
        self.assertGreater(float(np.median(shade)), 0.9)

    def test_tubes_in_a_batch_are_the_tubes_one_by_one(self):
        rng = np.random.default_rng(3)
        paths = np.cumsum(rng.normal(size=(5, 9, 3)), axis=1)
        first = rng.normal(size=(5, 3))
        batch = tubes_mesh(paths, 0.4, sides=6, N0=first)
        for k in range(5):
            one = tube_mesh(paths[k], np.repeat(first[k][None], 9, 0), 0.4, sides=6)
            np.testing.assert_allclose(batch["V"][k], one["V"], atol=1e-9)
            np.testing.assert_allclose(batch["UV"][k], one["UV"], atol=1e-9)
            np.testing.assert_array_equal(batch["F"], one["F"])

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
