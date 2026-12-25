"""Swim rings, swings, the bonnet, pieces laid on by their underside, numbered copies, chained bends and the costume
wearers of 2026-12: each builds without flags and its written pattern rebuilds the same toy.

    python -m unittest amikit.test_props
"""
from __future__ import annotations

import numpy as np
import copy
import unittest

from . import presets, starter
from .pattern_text import pattern_model, render_markdown
from .reverse import to_spec
from .roundtrip import compare
from .stylekit.s11_costume import Costume
from .toy import Toy


def _bear(part=None, entry=None):
    spec = copy.deepcopy(starter.make("bear", "chibi")["spec"])
    spec["parts"] = [p for p in spec["parts"] if p["id"] != "bow"]
    spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "bow"]
    if part:
        spec["parts"].append(part)
        spec["assembly"].append(entry)
    return spec


def _ball(*parts, assembly=(), face=()):
    return {"name": "t", "colours": {"main": "#88aacc", "light": "#ffffff"},
            "yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9},
            "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"], "colour": "main",
                       "end": "closed", "stuff": "firm"}, *parts],
            "assembly": [{"part": "body", "axis": [0, 1, 0]}, *assembly], "face": list(face)}


class PropsBase(unittest.TestCase):
    def pattern(self, spec, lang="en"):
        return render_markdown(pattern_model(Toy(copy.deepcopy(spec))), lang)

    def assert_rebuilds(self, spec, mm=1.0):
        spec2, _ = to_spec(self.pattern(spec), name=spec.get("name"))
        res, _, _ = compare(spec, spec2)
        self.assertTrue(res["counts_ok"], res["pieces"])
        self.assertTrue(res["colours_ok"], res["pieces"])
        self.assertLess(res["max_mm"], mm, res["pieces"])
        self.assertEqual(res["face"], [])


class TestSwimRing(PropsBase):
    def test_every_kind_sits_round_the_body_without_flags(self):
        base = set(Toy(_bear()).flags)
        for kind in presets.SWIM_RING_KINDS:
            with self.subTest(kind=kind):
                spec = _bear({"id": "floaty", "preset": "swim_ring", "kind": kind}, {"part": "floaty", "on": "body"})
                toy = Toy(spec)
                self.assertEqual([f for f in toy.flags if f not in base], [])
                en, ru = self.pattern(spec), self.pattern(spec, "ru")
                self.assertIn("as a closed hoop", en)
                self.assertIn("ring", en)
                self.assertIn("в кольцо", ru)

    def test_the_pattern_rebuilds_a_two_colour_ring(self):
        self.assert_rebuilds(_bear({"id": "floaty", "preset": "swim_ring", "kind": "donut"},
                                   {"part": "floaty", "on": "body"}))


class TestSwing(PropsBase):
    def test_the_ropes_end_on_the_seat(self):
        spec = _bear({"id": "swing", "preset": "swing", "rope_colour": "brown"}, {"part": "swing", "on": "body"})
        toy = Toy(spec)
        self.assertEqual([f for f in toy.flags if "swing" in f], [])
        self.assert_rebuilds(spec)


class TestBonnet(PropsBase):
    def test_the_bonnet_goes_on_a_head(self):
        for extra in ({}, {"ties": True}, {"bow": False}):
            with self.subTest(**extra):
                spec = _bear({"id": "hat", "preset": "hat", "kind": "bonnet", "colour": "blue", **extra},
                             {"part": "hat", "on": "head"})
                self.assertEqual([f for f in Toy(spec).flags if "hat" in f], [])


class TestLaidOn(PropsBase):
    BABY = {"id": "baby", "rounds": ["mr 4", "7", "11", "16", "20", "even 2", "16", "11", "7", "4"], "colour": "light",
            "end": "closed", "stuff": "firm", "flatten": 0.3}

    def test_across_body_rests_on_its_underside_and_reads_back(self):
        spec = _ball(self.BABY, assembly=[{"part": "baby", "on": "body", "at": {"round": 5, "az": 0}, "sink": 2,
                                           "across": "body", "dir": [1, 0, 0.2], "face": [0, 1, 0]}])
        toy = Toy(copy.deepcopy(spec))
        P, n = toy.inst["body"].point(5.0, 0.0)
        X, _, _ = toy.inst["baby"].samples(per_round=3, per_stitch=1.0)
        self.assertAlmostEqual(float(((X - P) @ n).min()), -2.0, delta=0.8)
        self.assertIn("by the middle of its underside", self.pattern(spec))
        self.assert_rebuilds(spec)

    def test_across_round_rests_on_that_round_and_reads_back(self):
        """A horse's head lies on its neck by the back rounds, the muzzle reaching past it."""
        spec = _ball(self.BABY, assembly=[{"part": "baby", "on": "body", "at": {"round": 5, "az": 0}, "sink": 2,
                                           "across": "body", "across_round": 3, "dir": [1, 0, 0.2], "face": [0, 1, 0]}])
        toy = Toy(copy.deepcopy(spec))
        P, _ = toy.inst["body"].point(5.0, 0.0)
        baby = toy.inst["baby"]
        side = np.array([1, 0, 0.2]) / np.linalg.norm([1, 0, 0.2])
        X, _, _ = baby.samples(per_round=3, per_stitch=1.0)
        self.assertGreater(float(((X - P) @ side).max()), 1.5 * abs(float(((X - P) @ side).min())))
        self.assertIn("by the underside of its round 3", self.pattern(spec))
        self.assert_rebuilds(spec)

    def test_a_copy_used_as_a_parent_is_called_by_its_number(self):
        """Two babies, each with its own tail and eyes: the text says which baby, and the reader finds it."""
        tail = {"id": "tail", "rounds": ["mr 4", "even 3"], "colour": "light", "end": "open", "stuff": "none"}
        asm, face = [], []
        for k, az in (("one", 80), ("two", -80)):
            asm += [{"part": "baby", "name": f"{k}_cub", "on": "body", "at": {"round": 12, "az": az}, "attach": "end"},
                    {"part": "tail", "name": f"{k}_end", "on": f"{k}_cub", "at": {"round": 5, "az": 30}}]
            face.append({"type": "safety_eye", "on": f"{k}_cub", "at": {"round": 4, "az": 30}, "size_mm": 5,
                         "mirror": True})
        spec = _ball(self.BABY, tail, assembly=asm, face=face)
        en = self.pattern(spec)
        self.assertIn("→ no. 1 baby", en)
        self.assertIn("→ no. 2 baby", en)
        self.assertIn("(on the no. 2 baby", en)
        self.assert_rebuilds(spec)


class TestChainedBend(PropsBase):
    def test_every_bend_of_a_chain_is_written(self):
        strip = {"id": "strip", "rounds": ["mr 6", "12", "18", "even 22", "12", "6"], "colour": "light", "end": "closed",
                 "stuff": "firm", "bend": {"deg": 26, "at": 9, "over": 6, "toward": [1, 0, 0],
                                           "then": [{"deg": 40, "at": 19, "over": 6, "twist": 180}]}}
        spec = _ball(strip, assembly=[{"part": "strip", "on": "body", "at": {"round": 2, "az": 0}, "dir": [0, 1, 0],
                                       "attach": "start"}])
        self.assertIn("around round 19, the opposite way", self.pattern(spec))
        self.assert_rebuilds(spec)


class TestFlower(PropsBase):
    def _rose(self, **k):
        petal = {"id": "petal", "rounds": ["mr 6", "12", "18"], "end": "open", "stuff": "none", "dish": 0.7, "colour": "light"}
        return {**_ball(petal, assembly=[{"part": "petal", "on": "body", "at": {"round": 8, "az": 90}, "attach": "edge",
                                          "dir": [1, 2, 0], "face": [-1, 0.2, 0]}],
                        face=[{"type": "stitch", "on": "body", "points": [[20, 0], [20, 60]], "colour": "main"}]), **k}

    def test_a_petal_hugs_the_bud(self):
        self.assertIn("hollow side toward the ", self.pattern(self._rose()))
        self.assertIn("лицевая сторона детали", self.pattern(self._rose(), "ru"))
        self.assert_rebuilds(self._rose())

    def test_a_flower_has_no_face(self):
        self.assertIn("The whole face is embroidered", self.pattern(self._rose()))
        text = self.pattern(self._rose(faceless=True))
        self.assertNotIn("face is", text)
        self.assertNotIn("eyes", text)
        self.assertNotIn("ордочка", self.pattern(self._rose(faceless=True), "ru").split("## Сборка")[0])


class TestCostumeWearers(PropsBase):
    def test_the_new_wearers(self):
        for species, costume in (("duck", "dino"), ("bunny", "shark")):
            with self.subTest(species=species, costume=costume):
                spec = Costume().build(species, costume=costume)
                spec.pop("starter", None)
                self.assertEqual([f for f in Toy(copy.deepcopy(spec)).flags if "soft piece" not in f], [])
                self.assert_rebuilds(spec)


if __name__ == "__main__":
    unittest.main()
