"""The other coats of a breed (colourways.py, skill/coats.json) and the toys made in them (starter.make).

    python -m unittest amikit.test_colourways      (from the folder that holds amikit/)
"""
import copy
import unittest

import numpy as np

from . import coats, colourways as cw, custom, starter
from .custom import ear_kind, role_of


def _card(breed):
    return starter.breeds()[breed]


def _zones(spec, role, zid):
    return [z for p in spec["parts"] if role_of(p["id"]) == role for z in p.get("colours", []) if z.get("id") == zid]


def _coat(spec):
    """The yarn of the body."""
    return coats._hex(spec, next(p for p in spec["parts"] if role_of(p["id"]) == "body").get("colour", "main"))


class Words(unittest.TestCase):
    def test_a_coat_is_read_in_english_and_in_russian(self):
        for text, words in (("black and tan", ("black", "tan")), ("чёрно-подпалый", ("black", "tan")), ("orange", ("ginger",)),
                            ("голубой мраморный", ("blue", "merle")), ("рыженький", ("ginger",)), ("dappled", ("merle",)),
                            ("a sunny day", ())):
            self.assertEqual(cw.words(text), words, text)

    def test_only_the_words_beside_the_animal_are_its_coat(self):
        for text, name, words in (("a black pug with a red bow", "pug", ("black",)), ("golden retriever", "golden retriever", ()),
                                  ("чёрная такса с красным бантом", "такса", ("black",)), ("grey wolf", "grey wolf", ()),
                                  ("my cat in a blue hat", "cat", ()), ("ragdoll seal point", "ragdoll", ("seal", "point"))):
            self.assertEqual(cw.said(text, (name,)), words, text)

    def test_a_name_leaves_out_what_the_coat_is_worn_with(self):
        self.assertEqual(cw._names("fawn with black mask"), [("fawn",)])
        self.assertEqual(cw._names("ruby-eyed white"), [("white",)])
        self.assertEqual(cw._names("golden / red"), [("golden",), ("red",)])

    def test_the_russian_name_is_an_adjective_a_maker_would_write(self):
        for words, name in ((("black", "white"), "чёрно-белый"), (("blue", "merle"), "голубой мраморный"), (("tan",), "светло-коричневый"),
                            (("black", "tan"), "чёрно-подпалый"), (("seal", "point"), "сил-пойнт"), (("ginger", "white"), "рыже-белый"),
                            (("brindle", "white"), "тигровый с белым"), (("white", "spotted"), "белый пятнистый")):
            self.assertEqual(cw.russian(words), name)


class Choice(unittest.TestCase):
    def chosen(self, breed, coat):
        got = cw.choose(breed, _card(breed), coat)
        return got and got["name"]

    def test_a_coat_of_the_breed_by_its_name_or_the_nearest_to_its_words(self):
        for breed, coat, name in (("dachshund", ("black",), "black and tan"), ("dachshund", "black and tan", "black and tan"),
                                  ("border_collie", "голубой мраморный", "blue merle"), ("siamese", ("blue", "point"), "blue point"),
                                  ("maine_coon", ("ginger",), "red tabby")):
            self.assertEqual(self.chosen(breed, coat), name, (breed, coat))

    def test_a_coat_that_is_not_there_is_mixed_and_its_own_is_none(self):
        blue = cw.choose("dachshund", _card("dachshund"), ("blue",))
        self.assertEqual((blue["name"], blue["name_ru"]), ("blue", "голубой"))
        self.assertTrue(cw.alike(cw.main_yarn(blue["ops"]), cw.HUES["blue"][0]))
        self.assertNotIn("ops", cw.choose("golden_retriever", _card("golden_retriever"), ("golden",)))
        self.assertIsNone(cw.choose("polar_bear", _card("polar_bear"), ("white",)))

    def test_a_plain_rabbit_is_no_patched_one(self):
        """(a "broken black" rabbit is a white one with black patches)"""
        self.assertEqual(self.chosen("mini_rex", ("black",)), "black")
        self.assertEqual(self.chosen("mini_rex", ("spotted", "black")), "broken black")
        for words in (("white",), ("black",)):
            ops = cw.choose("mini_lop", _card("mini_lop"), words)["ops"]
            self.assertFalse([o for o in ops if o.get("kind") == "spots" or o.get("target") == "ears"], words)

    def test_the_build_of_the_breed_stays(self):
        """(a lop rabbit lost its ears in every coat but its card's: the op has no settings)"""
        ops = cw.dress(_card("holland_lop")["ops"], cw.choose("holland_lop", _card("holland_lop"), ("black",)))
        self.assertIn({"op": "lop_ears"}, ops)
        built = {o["op"] for o in _card("dachshund")["ops"] if not cw.paints(o)}
        worn = cw.dress(_card("dachshund")["ops"], cw.choose("dachshund", _card("dachshund"), ("black",)))
        self.assertLessEqual(built - {"eyes", "nose"}, {o["op"] for o in worn})


class List(unittest.TestCase):
    def test_every_coat_is_well_formed(self):
        for breed, worn in cw._coats().items():
            self.assertNotIn("ops", worn[0], breed)                                    # (the one the card paints)
            self.assertEqual(len({c["name"] for c in worn}), len(worn), breed)
            for coat in worn:
                self.assertRegex(coat["name_ru"], "^[А-Яа-яё]", (breed, coat["name"]))
            for coat in worn[1:]:
                self.assertTrue(cw.main_yarn(coat["ops"]), (breed, coat["name"]))
                self.assertLessEqual({o["op"] for o in coat["ops"]}, {"colour", "marking", "spot", "eyes", "nose"}, (breed, coat["name"]))

    def test_white_goes_over_a_drawn_coat(self):
        for breed, worn in cw._coats().items():
            for coat in worn[1:]:
                kinds = [o.get("kind") for o in coat["ops"]]
                for drawn in {"merle", "brindle"} & set(kinds):
                    white = [i for i, o in enumerate(coat["ops"]) if o.get("kind") in ("socks", "chest", "blaze", "collar")]
                    self.assertGreater(min(white, default=99), kinds.index(drawn), (breed, coat["name"]))

    def test_a_coat_goes_on_the_toy(self):
        """One coat in forty, in the styles by turns (all 800 were built when the list was written)."""
        every = [(b, c["name"]) for b in starter.breeds() for c in cw.of(b) if c.get("ops")]
        for i, (breed, name) in enumerate(every[::40]):
            style = ("chibi", "mini", "loaf")[i % 3]
            with self.subTest(breed=breed, coat=name, style=style):
                plain = {s["error"].split(":")[0] for s in starter.make(breed, style)["skipped"]}
                made = starter.make(breed, style, coat=name)
                self.assertEqual(made["coat"], name)
                self.assertFalse([s for s in made["skipped"] if s["error"].split(":")[0] not in plain and "no piece" not in s["error"]])


class Made(unittest.TestCase):
    def test_a_request_names_the_animal_and_its_coat(self):
        for text, species, breed, coat in (
                ("chocolate lab", "dog", "labrador", "chocolate"), ("чёрная такса", "dog", "dachshund", "black and tan"),
                ("seal point ragdoll", "cat", "ragdoll", "seal colourpoint"),
                ("black and tan dachshund", "dog", "dachshund", "black and tan"),
                ("grey and white cat", "cat", None, "grey and white"), ("black kitten", "cat", "black_cat", None),
                ("белый кролик", "bunny", None, "white"), ("golden retriever", "dog", "golden_retriever", None),
                ("a black pug with a red bow", "dog", "pug", "black")):
            with self.subTest(text=text):
                made = starter.make(text, "mini")
                self.assertEqual((made["species"], made["breed"], made["coat"]), (species, breed, coat))
                self.assertEqual(made["spec"]["starter"].get("coat"), coat)

    def test_the_title_says_the_coat(self):
        spec = starter.make("chocolate lab", "chibi")["spec"]
        self.assertEqual((spec["title"], spec["title_ru"]),
                         ("Chibi Chocolate Labrador Retriever", "Лабрадор-ретривер (окрас: шоколадный)"))

    def test_an_animal_made_from_another_has_its_own_russian_name(self):
        """(the Russian pattern of a horse, made from the dog, was called "Собачка")"""
        for text, name in (("horse", "Лошадка"), ("goat", "Коза"), ("dragon", "Дракон"), ("чёрная овечка", "Овечка (окрас: чёрный)")):
            self.assertEqual(starter.make(text, "mini")["spec"]["title_ru"], name)

    def test_every_word_for_an_animal_gives_that_animal(self):
        """("слоник" and "тигрёнок" were a bear and a cat: only the name on the card found it)"""
        for text, breed in (("слоник", "elephant"), ("тигрёнок", "tiger"), ("обезьяна", "monkey"), ("олень", "deer"), ("львёнок", "lion")):
            self.assertEqual(starter.make(text, "mini")["breed"], breed, text)

    def test_a_farm_animal_wears_the_coat_of_a_breed(self):
        dark = starter.make("black sheep", "chibi")
        self.assertEqual((dark["breed"], dark["coat"]), (None, "black"))
        self.assertLess(custom._lab(_coat(dark["spec"]))[0], 25)
        self.assertNotIn("horn", {role_of(p["id"]) for p in dark["spec"]["parts"]})           # (the ram's horns are the breed's)
        cow = starter.make("black and white cow", "chibi")["spec"]
        self.assertTrue(_zones(cow, "body", "spots"))

    def test_a_coat_may_be_given_beside_the_breed(self):
        self.assertEqual(starter.make("dog", "mini", breed="border_collie", coat="blue merle")["coat"], "blue merle")
        self.assertEqual(starter.make("holland lop", "mini", coat="чёрный")["coat"], "black")

    def test_a_lop_rabbit_is_one_in_every_coat(self):
        for text in ("holland lop", "black holland lop", "white mini lop"):
            spec = starter.make(text, "chibi")["spec"]
            self.assertEqual({ear_kind(spec, p["id"]) for p in spec["parts"] if role_of(p["id"]) == "ear"}, {"floppy"}, text)


class DarkFaces(unittest.TestCase):
    def test_the_nose_shows_on_a_dark_muzzle(self):
        for text, style in (("black labrador", "chibi"), ("chocolate lab", "realistic"), ("black pug", "loaf")):
            with self.subTest(text=text, style=style):
                spec = starter.make(text, style)["spec"]
                nose = next(f for f in spec["face"] if str(f.get("role") or f.get("id")).startswith("nose"))
                host = next(p for p in spec["parts"] if p["id"] == coats._host_id(spec, nose["on"]))
                apart = abs(coats.lightness(spec, host.get("colour", "main")) - coats.lightness(spec, nose.get("colour", "black")))
                self.assertGreater(apart, 7.0)

    def test_eyes_on_a_black_face_are_brown(self):
        eyes = [f for f in starter.make("black great dane", "chibi")["spec"]["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes and all(f.get("iris") for f in eyes))
        eyes = [f for f in starter.make("golden retriever", "chibi")["spec"]["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes and not any(f.get("iris") for f in eyes))

    def test_black_stays_black_beside_a_softer_shade(self):
        """(the shade of a black pug's muzzle was put down as "black", and the coat turned grey)"""
        self.assertLess(custom._lab(_coat(starter.make("black pug", "chibi")["spec"]))[0], 15)
        spec = {"colours": {}, "parts": [{"id": "body", "colour": "black"}]}
        name = custom.colour_name(spec, "#3a3432")
        self.assertNotEqual(name, "black")
        self.assertNotIn("black", spec["colours"])
        self.assertEqual(custom.colour_name(copy.deepcopy(spec), custom.PALETTE["black"][0]), "black")


class Drawn(unittest.TestCase):
    def test_a_brindle_coat_is_streaked_on_both_sides(self):
        spec = starter.make("dog", "chibi", ops=[{"op": "colour", "target": "all", "colour": "fawn"},
                                                 {"op": "marking", "kind": "brindle", "colour": "charcoal"}])["spec"]
        for role in ("body", "head"):
            middles = [float(np.mean([az for _, az in z["shape"]])) for z in _zones(spec, role, "brindle")]
            left = np.mean([(m + 180) % 360 - 180 > 0 for m in middles])
            self.assertGreater(len(middles), 10, role)
            self.assertTrue(0.3 < left < 0.7, (role, left))


if __name__ == "__main__":
    unittest.main()
