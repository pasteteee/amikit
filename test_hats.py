"""Tests of the 2026-12-23 hats: a beanie is a round, full dome made for the head it is worn on (not a flat lid on a
cylinder), short ears are sewn on it, and the crown of any worn hat has a little stuffing under it.

Run from amigurumi-lab/:  ../.venv/Scripts/python -m unittest amikit.test_hats
"""
from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .pattern_text import write_patterns
from .piece import PieceDef, padded_crown
from .profile import solve
from .reverse import to_spec
from .rounds import counts, expand
from .roundtrip import compare
from .toy import DEFAULT_YARN, Toy


def _spec(widest=48, tall=7, eye=11, hat=None, ears=None):
    """A head with bead eyes, a beanie on it and (`ears`: their rounds) a pair of ears."""
    parts = [{"id": "head", "colour": "fur",
              "rounds": ["mr 6", f"inc 6 to {widest}", f"even {tall}", "dec 6 to 12"], "end": "open"},
             dict({"id": "hat", "preset": "beanie", "colour": "hat"}, **(hat or {}))]
    assembly = [{"part": "head", "axis": [0, -1, 0]},
                {"part": "hat", "on": "head", "at": {"round": 1}}]
    if ears:
        parts.append({"id": "ear", "rounds": ears, "colour": "fur", "end": "open"})
        assembly.append({"part": "ear", "on": "head", "at": {"round": 5, "az": 55}, "dir": [0.45, 1, 0], "mirror": True})
    return {"name": "hat_test", "yarn": dict(DEFAULT_YARN), "parts": parts, "assembly": assembly,
            "colours": {"fur": "#e8d5b5", "hat": "#b03a2e"},
            "face": [{"id": "eye", "type": "safety_eye", "on": "head", "at": {"round": eye, "az": 28}, "size_mm": 8,
                      "mirror": True}]}


def _outline(toy):
    """A worn hat's (radius, height below its top), from its magic ring to its edge (the fold of its cuff)."""
    hat = toy.inst["hat"].p
    fold = next(int(q.get("fold", 0) or 0) for q in toy.spec["parts"] if q["id"] == "hat")
    t = np.linspace(0.0, hat.N - fold, 200)
    return np.asarray(hat.r_t(t), float), np.abs(np.asarray(hat.z_t(t), float) - float(hat.z_t(0.0)))


class TestBeanie(unittest.TestCase):
    HEADS = ((36, 6, 8), (48, 7, 11), (60, 9, 13))       # (widest round, straight rounds, the eyes' round)

    def test_round_and_full_on_any_head(self):
        for widest, tall, eye in self.HEADS:
            toy = Toy(_spec(widest, tall, eye))
            r, z = _outline(toy)
            R, H = float(r.max()), float(z[-1])
            # a ball's crown has come down 0.13 of its height at half its radius and 0.4 at 0.8 of it; a lid's 0, 0
            half, side = (float(np.interp(q * R, r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])) / H
                          for q in (0.5, 0.8))
            self.assertTrue(0.04 < half < 0.25, f"head {widest}: a flat or a pointed top ({half:.2f})")
            self.assertTrue(0.18 < side < 0.5, f"head {widest}: square or sloping shoulders ({side:.2f})")
            self.assertTrue(0.7 < H / R < 1.3, f"head {widest}: neither a saucer nor a sock ({H / R:.2f})")

    def test_stands_over_the_head_with_its_edge_above_the_eyes(self):
        for widest, tall, eye in self.HEADS:
            toy = Toy(_spec(widest, tall, eye))
            hat, head = toy.inst["hat"], toy.inst["head"]
            loft = next(e for e in toy.spec["assembly"] if e["part"] == "hat")["loft"]
            top = hat.base(np.array([0.0]), np.array([0.0])).reshape(-1, 3)
            self.assertAlmostEqual(float(head.signed_distance(top)[0][0]), loft, delta=0.6)
            mesh = {m["name"]: m["V"] for m in toy.build(ku=2, kv=2)}
            V = mesh["hat"]
            front = V[(V[:, 2] > 0) & (np.abs(V[:, 0]) < 0.5 * V[:, 0].max())]
            eyes = np.concatenate([v for k, v in mesh.items() if k.startswith("eye")])
            self.assertGreater(float(front[:, 1].min()), float(eyes[:, 1].max()) - 0.5, f"head {widest}: over the eyes")
            P, _, _ = hat.samples()
            self.assertGreater(float(head.signed_distance(P)[0].min()), 0.3, "nothing of it is inside the head")
            self.assertFalse([f for f in toy.flags if "hat" in f], toy.flags)

    def test_a_written_out_lid_is_made_round(self):
        lid = {"rounds": ["mr 6", "inc 6 to 48", "even 5", "rib 48 x4"], "fold": 2}
        toy = Toy(_spec(hat=lid))
        hat = next(q for q in toy.spec["parts"] if q["id"] == "hat")
        self.assertNotEqual(hat["rounds"], lid["rounds"])
        self.assertEqual(max(counts(hat["rounds"])), 48)
        r, z = _outline(toy)
        self.assertGreater(float(np.interp(0.8 * r.max(), r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])), 0.18 * z[-1])

    def test_short_ears_are_sewn_on_it_long_ones_come_through(self):
        short = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 2"]))
        ear = [e for e in short.spec["assembly"] if e["part"] == "ear"]
        self.assertEqual({e["on"] for e in ear}, {"hat"})
        order = [e["part"] for e in short.spec["assembly"]]
        self.assertLess(order.index("hat"), order.index("ear"), "it is put on before they are sewn on")
        hat = short.inst["hat"]
        tip = max(float(hat.signed_distance(i.samples()[0])[0].max()) for n, i in short.inst.items() if n.startswith("ear"))
        self.assertGreater(tip, 8.0, "they stand on the hat")
        long_ = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 14"]))
        self.assertEqual({e["on"] for e in long_.spec["assembly"] if e["part"] == "ear"}, {"head"})

    def test_pattern_rebuilds_the_same_hat(self):
        toy = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 2"]))
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            text = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
        self.assertIn("mm above the base", text)
        back, _ = to_spec(text)
        res, _, _ = compare(toy.spec, back)
        self.assertTrue(res["counts_ok"], res)
        self.assertLess(res["max_mm"], 0.6, res["pieces"])


class TestPaddedCrown(unittest.TestCase):
    def _crown(self, rounds):
        rs = expand(rounds)
        return padded_crown(counts(rounds), [r.loop for r in rs], DEFAULT_YARN["stitch_mm"], DEFAULT_YARN["round_mm"],
                            rs[0].start)

    def test_domes_lids_and_cones(self):
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "even 6"]), 14, "a cap: all of it")
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "even 6", "flo 60", "72"]), 14, "a straw hat: to its brim")
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "blo 48", "even 6"]), 0, "a top hat keeps its flat lid")
        self.assertEqual(self._crown(["mr 6", "inc 2 to 40"]), 0, "a wizard's hat is a cone")

    def test_only_when_worn(self):
        d = {"id": "hat", "rounds": ["mr 6", "inc 6 to 48", "even 6"], "end": "open", "stuff": "none", "colour": "a"}
        cup, hat = PieceDef("hat", d, dict(DEFAULT_YARN)), PieceDef("hat", dict(d, _worn=True), dict(DEFAULT_YARN))
        self.assertEqual((cup.crown, hat.crown), (0, 14))
        # half way out its crown has come down further than the bowl's: a dome
        def down(p):
            t = np.linspace(0.0, float(p.N), 200)
            r, z = np.asarray(p.r_t(t), float), np.abs(np.asarray(p.z_t(t), float) - float(p.z_t(0.0)))
            return float(np.interp(0.5 * r.max(), r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])) / float(z[-1])
        self.assertGreater(down(hat), down(cup))

    def test_the_solver_keeps_its_arguments(self):
        """The site's service remembers the solver's answers by its arguments (engine/service/profile_cache.py): one
        more and no toy can be built there."""
        self.assertEqual(list(inspect.signature(solve).parameters),
                         ["counts", "w", "h", "closed", "stuffing", "oval_len", "loops", "start"])
        a, b = (solve([6, 12, 18, 24, 24, 24], 6.0, 6.0, closed=False, stuffing=s)[1] for s in ("light", "light:6"))
        self.assertTrue(np.allclose(a, b), "the stuffing under every round")


class TestCowboyHat(unittest.TestCase):
    ROUNDS = ["ch 7", "22", "30", "38", "46", "blo 46", "even 5", "flo 46", "inc 10 to 86"]

    def _toy(self, **hat):
        hat = dict({"id": "hat", "name_en": "Cowboy hat", "rounds": self.ROUNDS, "colour": "hat", "end": "open",
                    "stuff": "none"}, **hat)
        return Toy({"name": "western", "yarn": dict(DEFAULT_YARN), "colours": {"fur": "#e8d5b5", "hat": "#8a5a34"},
                    "parts": [{"id": "head", "colour": "fur", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 12"],
                               "end": "open"}, hat],
                    "assembly": [{"part": "head", "axis": [0, -1, 0]},
                                 {"part": "hat", "on": "head", "at": {"round": 1}, "wear": True, "dir": [0, -1, 0],
                                  "pad": 2}]})

    def test_its_brim_turns_up_at_the_sides_and_its_crown_has_a_crease(self):
        toy = self._toy()
        self.assertEqual([f for f in toy.flags if "brim" in f], [])
        p = toy.inst["hat"].p
        k = p.western
        self.assertEqual(p.rounds[k].loop, "flo")

        def up(t, deg):
            """How high over the foot of the brim the hat is there (its opening is down its axis)."""
            foot = p.local_points(np.array([float(k)]), np.radians([90.0]))[0, 2]
            return foot - float(p.local_points(np.array([float(t)]), np.radians([float(deg)]))[0, 2])
        width = float(p.r_t(p.M) - p.r_t(k))
        for side in (90, 270):
            self.assertGreater(up(p.M, side), 0.25 * width)
        for end in (0, 180):
            self.assertLess(up(p.M, end), 0.0)
        # the middle of the crown is lower than its sides half way out
        t = np.linspace(0.0, float(k), 60)
        side = p.local_points(t, np.full(60, np.radians(90.0)))
        height = side[0, 2] - side[:, 2]
        self.assertGreater(float(height.max()), 0.08 * up(0, 0), "two ridges with a crease between them")

    def test_only_a_cowboys_hat_and_only_with_a_brim(self):
        self.assertIsNone(self._toy(name_en="Straw hat").inst["hat"].p.western)
        self.assertIsNone(self._toy(brim="flat").inst["hat"].p.western)
        self.assertIsNotNone(self._toy(name_en="Hat", name_ru="Шляпа шерифа").inst["hat"].p.western)
        self.assertIsNotNone(self._toy(name_en="Hat", brim="western").inst["hat"].p.western)
        cap = {"rounds": ["mr 6", "inc 6 to 54", "even 6"]}
        self.assertEqual([f for f in self._toy(**cap).flags if "brim" in f], [])
        self.assertTrue([f for f in self._toy(brim="western", **cap).flags if "brim" in f])

    def test_the_pattern_shapes_it_and_reads_back(self):
        toy = self._toy()
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            en, ru = ((Path(d) / f"PATTERN_{q}.md").read_text(encoding="utf8") for q in ("EN", "RU"))
        self.assertIn("Shape it like a cowboy hat", en)
        self.assertIn("Придайте форму ковбойской шляпы", ru)
        for text in (en, ru):
            back, _ = to_spec(text)
            self.assertEqual([p.get("brim") for p in back["parts"]], [None, "western"])
        res, _, _ = compare(toy.spec, to_spec(en)[0])
        self.assertTrue(res["counts_ok"], res)
        self.assertLess(res["max_mm"], 0.6, res["pieces"])


if __name__ == "__main__":
    unittest.main()
