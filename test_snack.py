"""An animal that is something to eat (snack.py): the food keeps its colours, the animal shows in what is its own."""
import copy
import functools
import unittest

import numpy as np

from amikit import coats, custom, snack, starter
from amikit.rounds import counts
from amikit.toy import Toy

TOAST, SUSHI, BERRY = "toast", "sushi", "strawberry"


@functools.lru_cache(maxsize=None)
def _made(species, breed, food):
    return starter.make(species, "food", breed=breed, options={"food": food} if food != TOAST else {})["spec"]


def _make(breed, food=TOAST):
    return copy.deepcopy(_made(starter.breeds()[breed]["species"], breed, food))


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _food_zones(p):
    return [z for z in p.get("colours", []) if z["colour"] in snack.FOOD]


class FoodStaysFood(unittest.TestCase):
    def test_a_breed_dyes_the_animal_and_not_the_food(self):
        for breed, food in (("red_fox", TOAST), ("tiger", TOAST), ("raccoon", TOAST), ("red_fox", SUSHI), ("calico", SUSHI),
                            ("raccoon", BERRY), ("dalmatian", BERRY)):
            with self.subTest(breed=breed, food=food):
                spec, plain = _make(breed, food), _made(starter.breeds()[breed]["species"], None, food)
                body, was = _part(spec, "body"), _part(plain, "body")
                self.assertEqual(body["colour"], was["colour"])
                self.assertEqual(_food_zones(body), _food_zones(was))
                for name in {body["colour"], *snack.SERVED} & set(plain["colours"]):
                    self.assertEqual(spec["colours"][name], plain["colours"][name], name)
                marks = [z["colour"] in snack.FOOD for z in body.get("colours", [])]
                self.assertEqual(marks, sorted(marks))                      # the crust and the nori run over the marks
                self.assertFalse([p["id"] for p in spec["parts"] if snack.COAT_MARK.match(p["id"])])

    def test_the_breed_shows_in_its_ears_and_its_mask(self):
        for breed, coat in (("tiger", "#e9822f"), ("raccoon", "#8a8784")):
            spec = _make(breed)
            ear = coats._hex(spec, _part(spec, "ear")["colour"])
            self.assertLess(float(np.linalg.norm(custom._lab(ear) - custom._lab(coat))), 6.0, breed)
        self.assertIn("mask", [z.get("id") for z in _part(spec, "body")["colours"]])

    def test_a_long_snout_is_not_sewn_on_a_slice(self):
        """The nose and the smile stay stitched on the crumb (a Dalmatian had a black snout there, over its smile)."""
        for breed in ("dalmatian", "borzoi"):
            with self.subTest(breed=breed):
                spec = _make(breed)
                self.assertNotIn("muzzle", {p["id"] for p in spec["parts"]})
                self.assertLessEqual({"nose", "mouth"}, {f.get("id") for f in spec["face"]})
        masked = _make("sloughi")                                           # (the black mask of its breed is a small snout)
        self.assertEqual(coats._hex(masked, _part(masked, "muzzle")["colour"]), coats._hex(masked, "black"))

    def test_long_hair_grows_from_the_crust(self):
        cow = _make("highland_cattle")
        body = _part(cow, "body")
        self.assertEqual(body["fluff"]["only"], ["crust"])
        self.assertLess(body["fluff"]["length_mm"], 0.35 * max(counts(body["rounds"])) * 4.0 / np.pi)
        self.assertNotIn("fluff", _part(_make("highland_cattle", SUSHI), "body"))      # rice has no hair

    def test_food_keeps_its_shape(self):
        with self.assertRaises(ValueError):
            custom.apply_op(_make("red_fox"), {"op": "shape", "target": "body", "width": 1.3})


class OnThePlate(unittest.TestCase):
    def test_the_butter_is_clear_of_the_face(self):
        for breed in ("tiger", "husky", "highland_cattle", "raccoon"):
            with self.subTest(breed=breed):
                spec = _make(breed)
                at = next(e for e in spec["assembly"] if e["part"] == "butter")["at"]
                er, eaz = (float(v) for v in coats._at(coats.eye_items(spec)[0]))
                self.assertGreater(at["round"], er + 1.5)
                for f in spec["face"]:
                    if f["on"] == "body" and "at" in f and f["at"]["round"] > er + 0.5:
                        far = (f["at"]["round"] - at["round"], (abs(f["at"].get("az", 0.0)) - at["az"]) / 7.0)
                        self.assertGreater(float(np.hypot(*far)), 1.5, f.get("id"))

    def test_a_bushy_tail_does_not_lift_the_rice(self):
        for food in (TOAST, SUSHI, BERRY):
            with self.subTest(food=food):
                toy = Toy(_make("raccoon", food))
                toy.settled(ku=2, kv=2)                                     # (finds what the toy stands on)
                self.assertFalse([f for f in toy.flags if f.startswith("ground:")])

    def test_a_cow_on_toast_has_a_small_stitched_face(self):
        """A nose and a smile on the crumb, under eyes that are close together: a muzzle as big as a cow's hid half of the slice."""
        for breed, food in (("holstein_friesian", TOAST), ("highland_cattle", SUSHI)):
            with self.subTest(breed=breed, food=food):
                spec = _make(breed, food)
                self.assertNotIn("muzzle", {p["id"] for p in spec["parts"]})
                face, body = {f.get("id"): f for f in spec["face"]}, Toy(spec).inst["body"]
                eye, nose = (body.point(*coats._at(face[name]))[0] for name in ("eye", "nose"))
                smile = np.array([body.point(*at)[0] for at in face["mouth"]["points"]])
                wide = np.ptp(body.samples()[0][:, 0])
                self.assertLess(abs(eye[0]), 0.32 * wide)
                self.assertTrue(eye[1] > nose[1] > smile[:, 1].max() > eye[1] - 0.2 * wide)
                self.assertLess(np.ptp(smile[:, 0]), 1.4 * abs(eye[0]))


if __name__ == "__main__":
    unittest.main()
