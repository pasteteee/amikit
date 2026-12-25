"""House cats (cats.py): each coat's marks lie where a cat wears them, in whatever style."""
import copy
import functools
import unittest

import numpy as np

from amikit import cats, coats, custom, starter
from amikit.facemap import Face
from amikit.toy import Toy

STYLES = ("chibi", "mochi", "loaf", "realistic")


@functools.lru_cache(maxsize=None)
def _made(breed, style):
    return starter.make("cat", style, breed=breed)["spec"]


def _make(breed, style="chibi"):
    return copy.deepcopy(_made(breed, style))


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _light(spec, colour):
    return coats.lightness(spec, colour)


def _coat_at(spec, x, y):
    """The colour of the face at (x, y) of its sheet, in halves of the distance between the eyes."""
    face = Face(spec)
    r, az = face.places([(x * face.u, y * face.u)])[0]
    return coats._zone_colour_at(spec, face.host, r, az)


class Marks(unittest.TestCase):
    def test_a_siamese_has_both_eyes_in_its_mask(self):
        for style in STYLES:
            with self.subTest(style=style):
                spec = _make("siamese", style)
                coat = _light(spec, _part(spec, "body")["colour"])
                for x, y in ((1.0, 0.0), (-1.0, 0.0), (0.0, 0.2)):
                    self.assertLess(_light(spec, _coat_at(spec, x, y)), coat - 25)
                self.assertGreater(_light(spec, _coat_at(spec, 0.0, -1.7)), coat - 5)      # the forehead is pale
                self.assertLess(_light(spec, _part(spec, "ear")["colour"]), coat - 25)

    def test_a_tabby_has_short_stripes_over_its_eyes_and_on_its_cheeks(self):
        for style in STYLES:
            with self.subTest(style=style):
                spec = _make("tabby", style)
                self.assertEqual(sorted(f["id"] for f in spec["face"] if str(f.get("id", "")).startswith("tabby_")),
                                 ["tabby_brow", "tabby_cheek", "tabby_jaw", "tabby_side"])
                cats.forehead(spec, custom.colour_name(spec, "#5a4a3c"))                    # drawn again: not twice
                self.assertEqual(sum(str(f.get("id", "")).startswith("tabby_") for f in spec["face"]), 4)

    def test_a_calico_has_two_ears_of_two_colours(self):
        for style in STYLES:
            with self.subTest(style=style):
                spec = _make("calico", style)
                zones = {z["side"]: z["colour"] for z in _part(spec, "ear")["colours"] if z.get("id") == "calico"}
                self.assertEqual(set(zones), {"L", "R"})
                self.assertGreater(_light(spec, zones["L"]), _light(spec, zones["R"]) + 20)
                self.assertFalse([f for f in Toy(spec).flags if "on part" in f])
                self.assertGreater(_light(spec, _part(spec, "body")["colour"]), 85)
                self.assertGreater(_light(spec, _coat_at(spec, -1.0, 0.1)), 85)             # one eye in white ...
                self.assertLess(_light(spec, _coat_at(spec, 1.0, 0.0)), 80)                 # ... the other in the patch

    def test_a_tuxedo_has_a_white_muzzle_and_a_blaze(self):
        for style in STYLES:
            with self.subTest(style=style):
                spec = _make("tuxedo", style)
                muzzle = next(p for p in spec["parts"] if custom.role_of(p["id"]) == "muzzle")
                self.assertGreater(_light(spec, muzzle["colour"]), 85)
                self.assertGreater(_light(spec, _part(spec, "blaze")["colour"]), 85)
                for f in coats.eye_items(spec):                                             # its eyes can be seen
                    if f.get("type") == "safety_eye":
                        self.assertTrue(f.get("white_mm") or f.get("iris"))

    def test_an_ear_has_one_lining(self):
        for breed in ("tuxedo", "siamese", "tabby"):
            ear = next(p for p in Toy(_make(breed)).spec["parts"] if p["id"] == "ear")
            self.assertLessEqual(sum(bool(z.get("inner")) for z in ear.get("colours", [])), 1, breed)

    def test_long_hair_keeps_off_the_eyes(self):
        spec = _make("persian")
        toy = Toy(spec)
        hair = np.vstack([m["V"][m["FIBRES"][:, 0]] for m in toy.build(ku=2, kv=2) if m.get("fluff")])
        eyes = [toy.inst[f["on"]].point(*coats._at(f))[0] for f in coats.eye_items(spec)]
        for P in eyes:
            self.assertGreater(float(np.linalg.norm(hair - [0, toy.ground_shift, 0] - P, axis=1).min()), 3.0)


if __name__ == "__main__":
    unittest.main()
