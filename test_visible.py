"""What counts as a toy's face for a viewer in front of it (visible.features): the eyes, the nose, the mouth and the pieces
sewn on the front of its head. What it wears, its feet and the marks of its coat are none of it.

    python -m unittest amikit.test_visible
"""
from __future__ import annotations

import unittest

from . import visible
from .test_accessories import dressed
from .toy import Toy


class TestFeatures(unittest.TestCase):
    def features(self, species, style, worn=None):
        toy = Toy(dressed(species, style, worn))
        return visible.features(toy, toy.build(ku=1, kv=1))

    def pieces(self, *toy):
        return sorted(key.split(" ", 1)[1] for key, (kind, _, _) in self.features(*toy).items() if kind == "muzzle")

    def test_a_muzzle_is_one_whichever_way_the_head_is_worked(self):
        """(a lying toy's and a flat face's were not looked at: 0 degrees is the back there, or the forehead)"""
        for species, style in (("bear", "chibi"), ("bear", "loaf"), ("bear", "sprawl"), ("pig", "flatface"), ("bear", "sleepy")):
            with self.subTest(toy=f"{species} {style}"):
                self.assertEqual(self.pieces(species, style), ["muzzle"])
        self.assertIn("mouth", self.features("bear", "flatface"))                       # (it is stitched on the muzzle)

    def test_feet_a_comb_and_what_it_wears_are_no_face(self):
        self.assertEqual(self.pieces("rooster", "mochi"), ["beak", "wattle_L", "wattle_R"])
        self.assertEqual(self.pieces("strawberrycow", "mochi"), ["muzzle"])             # (its leaves lie on the forehead)
        self.assertEqual(self.pieces("bear", "food"), [])                               # (nor are the paws of a slice)
        self.assertEqual(self.pieces("jellyfish", "friends"), [])                       # (a frill all round)
        for worn in ({"id": "pack", "preset": "backpack"}, {"id": "collar", "preset": "collar", "charm": "bell"}):
            with self.subTest(worn=worn["id"]):
                self.assertEqual(self.pieces("bunny", "loaf", worn), [])

    def test_a_closed_eye_is_an_eye_and_seeds_are_no_mouth(self):
        asleep = self.features("cat", "sleepy")
        self.assertEqual([asleep[f"eye {side} (head)"][0] for side in "LR"], ["eye", "eye"])
        self.assertEqual(asleep["mouth"][0], "mouth")
        cow = Toy(dressed("strawberrycow", "mini"))
        parts = cow.build(ku=1, kv=1)
        self.assertEqual([parts[i]["face_item"]["id"] for i in visible.features(cow, parts)["mouth"][1]], ["mouth"])


if __name__ == "__main__":
    unittest.main()
