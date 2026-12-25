"""An animal in a costume (suits.py): an op changes the animal inside, the suit keeps its colours."""
import copy
import functools
import unittest

from amikit import coats, custom, starter, suits
from amikit.toy import Toy


@functools.lru_cache(maxsize=None)
def _made(species, breed=None, hood=None):
    return starter.make(species, "costume", breed=breed, options={"hood": hood} if hood else {})["spec"]


def _make(breed):
    return copy.deepcopy(_made(starter.breeds()[breed]["species"], breed))


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _suit(spec):
    return {p["id"]: p["colour"] for p in spec["parts"] if p.get("colour") == suits.SUIT}


class TheSuit(unittest.TestCase):
    def test_a_breed_leaves_the_suit_alone(self):
        for breed in ("beagle", "husky", "bernese", "siamese", "tuxedo", "holstein_friesian"):
            with self.subTest(breed=breed):
                species = starter.breeds()[breed]["species"]
                spec, plain = _make(breed), _made(species)
                self.assertTrue(suits.worn(spec))
                self.assertEqual(spec["colours"][suits.SUIT], plain["colours"][suits.SUIT])
                self.assertLessEqual(set(_suit(plain)), set(_suit(spec)))
                self.assertFalse([k for k in spec if k.startswith("_")])        # nothing left of the work inside

    def test_the_face_in_the_opening_takes_the_coat(self):
        spec, plain = _make("husky"), _made("dog")
        faces = [next(z for z in _part(s, "head")["colours"] if "ellipse" in z) for s in (plain, spec)]
        self.assertEqual(faces[0]["ellipse"], faces[1]["ellipse"])
        self.assertNotEqual(*(coats._hex(s, z["colour"])
                              for s, z in zip((plain, spec), faces)))

    def test_marks_stay_inside_the_opening(self):
        for breed in ("bernese", "beagle", "siamese", "tuxedo", "holstein_friesian"):
            with self.subTest(breed=breed):
                spec = _make(breed)
                opening = suits._opening(spec)
                self.assertIsNotNone(opening)
                for z in _part(spec, "head")["colours"]:
                    self.assertTrue(z == opening or z.get("within") == opening["ellipse"], z.get("id"))
                for f in spec["face"]:
                    if f["on"] == "head" and "at" in f and f["type"] not in ("strap", "blush"):
                        self.assertTrue(suits._inside(opening, f["at"]["round"], f["at"].get("az", 0.0)), f.get("id"))
                flags = Toy(spec).flags
                self.assertFalse([f for f in flags if "unknown" in f and "starter" not in f], flags)

    def test_what_is_under_the_costume_is_refused(self):
        spec = _make("beagle")
        for op in ({"op": "coat", "kind": "brushed"}, {"op": "shape", "target": "body", "width": 1.2}):
            with self.subTest(**op), self.assertRaises(ValueError):
                custom.apply_op(copy.deepcopy(spec), op)

    def test_paws_are_the_animals_own(self):
        spec = _make("beagle")
        custom.apply_op(spec, {"op": "marking", "kind": "socks", "colour": "red"})
        self.assertEqual({z["colour"] for z in suits._paws(spec)}, {"red"})
        self.assertEqual(spec["colours"][suits.SUIT], _made("dog")["colours"][suits.SUIT])


if __name__ == "__main__":
    unittest.main()
