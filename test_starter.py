"""Tests of the model x style starters (starter.py), the breed presets (skill/breeds.json) and the traits step
(traits_llm.py) with a scripted model.

    python -m unittest amikit.test_starter      (from the folder that holds amikit/)
"""
import json
import unittest

from . import custom, starter, traits_llm
from .toy import Toy


class Species(unittest.TestCase):
    def test_words_name_the_species(self):
        self.assertEqual(starter.resolve_species("котёнок", "chibi"), ("cat", False))
        self.assertEqual(starter.resolve_species("my puppy", "loaf"), ("dog", False))
        self.assertEqual(starter.resolve_species("dog", "realistic"), ("dog", False))

    def test_a_missing_model_takes_the_nearest_anatomy(self):
        self.assertEqual(starter.resolve_species("dragon", "chibi"), ("dino", True))
        self.assertEqual(starter.resolve_species("fox", "classic"), ("cat", True))
        self.assertEqual(starter.resolve_species("хомяк", "chibi"), ("mouse", True))
        sp, sub = starter.resolve_species("axolotl", "sleepy")
        self.assertTrue(sub)
        self.assertIn(sp, starter.matrix()["mochi"])

    def test_an_animal_in_the_name_of_a_breed_is_not_the_toy(self):
        """(a bull terrier was a cow, a fox terrier a fox, a dwarf lop, "карликовый баран", a sheep)"""
        for words, species in (("bull terrier", "dog"), ("West Highland White Terrier", "dog"), ("wire fox terrier", "dog"),
                               ("rat terrier", "dog"), ("карликовый баран", "bunny"), ("siamese cat", "cat")):
            self.assertEqual(starter.words_species(words), species, words)
        for words, species in (("a silver fox", "fox"), ("a little grey ghost", "ghost"), ("баран", "sheep"), ("a bull", "cow")):
            self.assertEqual(starter.words_species(words), species, words)
        self.assertEqual(starter.find_breed("чёрный терьер"), starter.find_breed("черный терьер"))

    def test_a_dinosaur_a_crocodile_and_a_hippo_are_known_by_name(self):
        """(a T-rex was a Rex rabbit, a hippo and a crocodile no animal at all)"""
        for words, species in (("a T-Rex", "trex"), ("ти-рекс", "trex"), ("тираннозавр", "trex"), ("rex rabbit", "bunny"),
                               ("my dog Rex", "dog"), ("трицератопс", "triceratops"), ("stegosaurus", "stegosaurus"),
                               ("dinosaur", "dino"), ("крокодил Гена", "crocodile"), ("a baby alligator", "crocodile"),
                               ("a crochet cat", "cat"), ("бегемотик", "hippo"), ("hippopotamus", "hippo"), ("носорог", "rhino")):
            self.assertEqual(starter.words_species(words), species, words)
        res = starter.make("a T-Rex", "chibi")
        self.assertEqual((res["species"], res["breed"], res["skipped"]), ("dino", None, []))
        self.assertEqual((res["spec"]["title"], res["spec"]["title_ru"].split()[0]), ("Chibi T-Rex", "Ти-рекс"))

    def test_an_animal_with_a_class_of_its_own_is_that_class(self):
        """A highland cow is drawn by the class of its name and not made out of the plain cow; where a style has no such
        class, or the breed is asked for on a cow, the breed's card gives the cow its long coat."""
        for words in ("highland cow", "highland_cow", "шотландская корова"):
            res = starter.make(words, "chibi")
            self.assertEqual((res["species"], res["applied"], res["substitute"]), ("highland", [], False), words)
        for card in (starter.make("highland cow", "classic"), starter.make("cow", "chibi", breed="highland_cattle")):
            self.assertEqual(card["breed"], "highland_cattle")
            parts = {p["id"]: p for p in card["spec"]["parts"]}
            self.assertIn("horn", parts)
            self.assertIn("fluff", parts["body"])

    def test_no_animal_no_species(self):
        self.assertEqual(starter.resolve_species("a sunny ball", "chibi"), (None, False))
        self.assertEqual(starter.resolve_species("cat", "no_such_style"), (None, False))


class Breeds(unittest.TestCase):
    def test_every_breed_is_well_formed(self):
        from amikit import farm   # farm-animal presets also use the farm ops (mane, horns, coat...)
        for bid, b in starter.breeds().items():
            if b.get("group") != "wild":   # wild species (tiger, wolf, ...) resolve by their own word: test_breeds_wild
                self.assertIn(b["species"], set(starter.SPECIES_WORDS) | set(starter.FARM.values()) | set(starter.FARM), bid)
            self.assertTrue(b["aliases"] and b["name_ru"], bid)
            # a wild species with its own style class (panda, koala, capybara) needs no ops: the base is already it
            self.assertTrue(b["ops"] or b.get("group") == "wild", bid)
            for op in b["ops"]:
                self.assertIn(op["op"], set(starter.CUSTOM_OPS) | set(farm.OPS) | set(custom.OPS), bid)
            for op in b.get("site_ops", []):
                self.assertNotIn(op["op"], starter.CUSTOM_OPS, bid)   # site-only constructions go apart

    def test_aliases_find_the_breed(self):
        self.assertEqual(starter.find_breed("наш корги Бублик"), "corgi")
        self.assertEqual(starter.find_breed("British Shorthair, grey"), "british_shorthair")
        self.assertEqual(starter.find_breed("шотландская вислоухая"), "scottish_fold")
        self.assertIsNone(starter.find_breed("golden fur", species="cat"))
        self.assertIsNone(starter.find_breed("просто кот"))

    def test_breed_applies_on_every_style_of_its_species(self):
        # the breed's ops that a style has a piece for are applied; the rest skipped, never fatal
        for bid in ("corgi", "siamese", "tuxedo"):
            sp = starter.breeds()[bid]["species"]
            for sid in ("chibi", "mochi", "loaf", "mini"):
                if sp not in starter.matrix()[sid]:
                    continue
                r = starter.make(sp, sid, breed=bid)
                self.assertGreater(len(r["applied"]), 0, f"{bid}/{sid}")
                Toy(r["spec"])

    def test_corgi_is_ginger_with_short_legs(self):
        plain = starter.make("dog", "chibi")["spec"]
        r = starter.make("dog", "chibi", breed="corgi")
        self.assertEqual(r["breed"], "corgi")
        self.assertEqual(r["skipped"], [])
        self.assertIn("ginger", r["spec"]["colours"])
        legs = lambda s: [len(p.get("rounds", [])) for p in s["parts"] if custom.role_of(p["id"]) == "hind_leg"]
        self.assertNotEqual(legs(plain), legs(r["spec"]))

    def test_a_breed_of_another_species_is_ignored(self):
        r = starter.make("cat", "chibi", breed="corgi")
        self.assertIsNone(r["breed"])
        self.assertEqual(r["applied"], [])


class Starters(unittest.TestCase):
    def test_every_style_species_builds(self):
        for sid, have in starter.matrix().items():
            for sp in have[:2]:
                Toy(starter.make(sp, sid)["spec"])

    def test_ops_a_style_cannot_take_are_skipped(self):
        r = starter.make("cat", "mochi", ops=[{"op": "marking", "kind": "socks", "colour": "white"},
                                               {"op": "colour", "target": "all", "colour": "ginger"}])
        self.assertEqual(len(r["skipped"]), 1)
        self.assertIn("socks", json.dumps(r["skipped"][0]["op"]))
        self.assertEqual(r["applied"], [{"op": "colour", "target": "all", "colour": "ginger"}])
        Toy(r["spec"])

    def test_an_op_that_breaks_the_build_any_way_is_skipped_not_fatal(self):
        # a spot on the muzzle, then a beak that replaces the muzzle: building raised a KeyError (not an
        # EditError), which used to crash starter.make
        from unittest import mock
        r = starter.make("duck", "chibi", ops=[
            {"op": "spot", "on": "muzzle", "where": "base", "colour": "black", "size": "small"},
            {"op": "beak", "kind": "duck", "colour": "orange"}])
        self.assertIsInstance(r["spec"], dict)
        real = starter.edit.apply

        def boom(spec, ops, validate=True):
            if any(o.get("op") == "eyes" for o in ops):
                raise KeyError("parent 'muzzle' is not placed yet")
            return real(spec, ops, validate=validate)
        with mock.patch.object(starter.edit, "apply", side_effect=boom):
            r = starter.make("dog", "chibi", ops=[{"op": "eyes", "colour": "blue"},
                                                  {"op": "colour", "target": "all", "colour": "grey"}])
        self.assertEqual([o["op"] for o in r["applied"]], ["colour"])
        self.assertEqual([x["op"]["op"] for x in r["skipped"]], ["eyes"])

    def test_height_changes_the_yarn(self):
        small = starter.make("bear", "chibi", cm=6)["spec"]
        big = starter.make("bear", "chibi", cm=35)["spec"]
        self.assertNotEqual(small["yarn"].get("weight"), big["yarn"].get("weight"))

    def test_capabilities(self):
        mochi = starter.make("cat", "mochi")["spec"]
        self.assertFalse(starter.capabilities(mochi)["has_legs"])
        self.assertIn("no legs", starter.capability_text(mochi))
        self.assertTrue(starter.capabilities(starter.make("cat", "chibi")["spec"])["has_legs"])


class FaceMarks(unittest.TestCase):
    """A grey cat 'with a dark spot under its left eye and a small mole above the lip' (a real visitor's words)."""

    OPS = [{"op": "spot", "colour": "#3a3a3a", "near": "eye_L", "place": "under", "size_mm": 25, "method": "satin"},
           {"op": "spot", "colour": "black", "on": "head", "where": "chin", "size": "dot"}]

    def setUp(self):
        self.res = starter.make("cat", "classic", breed="grey_cat", ops=self.OPS)
        self.spec = self.res["spec"]
        self.face = {f["id"]: f for f in self.spec["face"]}

    def test_spot_by_the_eye_stays_eye_sized(self):
        from . import custom
        d = custom._eye_d(self.spec)
        spot = self.face["spot1"]
        self.assertLessEqual(spot["width_mm"], 1.2 * d + 0.1)
        eye = next(f for f in self.spec["face"] if f["type"] == "safety_eye")
        self.assertLess(abs(spot["at"]["round"] - eye["at"]["round"]), 3.0)     # tucked under the eye

    def test_mole_is_its_own_dot(self):
        from . import custom
        mole = self.face["spot2"]
        self.assertEqual(mole["type"], "satin")
        self.assertLessEqual(mole["width_mm"], 4.0)
        name = mole["on"]
        P = custom._world(self.spec, name, mole["at"])
        C = custom._world(self.spec, name, self.face["spot1"]["at"])
        self.assertFalse(custom._inside(P, C, self.face["spot1"]["width_mm"], self.face["spot1"]["height_mm"]))

    def test_whiskers_do_not_cross_the_spot(self):
        from . import custom
        spot = self.face["spot1"]
        name = spot["on"]
        C = custom._world(self.spec, name, spot["at"])
        for f in custom._whiskers(self.spec, name):
            for s in (1, -1):
                for rd, az in f["points"]:
                    P = custom._world(self.spec, name, {"round": rd, "az": s * az})
                    self.assertFalse(custom._inside(P, C, spot["width_mm"], spot["height_mm"]), f["id"])

    def test_odd_eyes_and_a_mark_above_the_lip(self):
        from . import custom
        ops = [{"op": "eyes", "colour": "eye_blue", "side": "R"}, {"op": "eyes", "colour": "green", "side": "L"},
               {"op": "spot", "colour": "black", "near": "nose", "place": "outer", "side": "R", "size": "dot"}]
        spec = starter.make("cat", "chibi", breed="calico", ops=ops)["spec"]
        eyes = {("L" if f["at"]["az"] >= 0 else "R"): f for f in custom._eyes(spec)}
        self.assertEqual(set(eyes), {"L", "R"})
        self.assertNotEqual(eyes["L"]["iris"], eyes["R"]["iris"])
        nose = custom._nose(spec)
        mark = spec["face"][-1]
        self.assertLess(mark["at"]["az"], 0)                                   # the toy's right
        self.assertLess(abs(mark["at"]["round"] - nose["at"]["round"]), 2.0)  # by the nose, not up at the eyes

    def test_plain_coat_gets_no_extra_markings(self):
        for bid in ("grey_cat", "tabby"):
            kinds = [o.get("kind") or o.get("target") for o in starter.breed_ops(bid)]
            self.assertNotIn("chest", kinds, bid)
            self.assertNotIn("muzzle", kinds, bid)
        self.assertEqual(starter.find_breed("серый кот", "cat"), "grey_cat")


class Posture(unittest.TestCase):
    def test_legs_carry_the_body(self):
        from . import posture
        for sid, sp in (("chibi", "dog"), ("classic", "bear"), ("mini", "cat")):
            sit = starter.make(sp, sid)["spec"]             # default: the style's own (sitting) pose
            stand = starter.make(sp, sid, pose="stand")["spec"]
            self.assertLess(posture.clearance(sit), 3.0, sid)
            self.assertGreater(posture.clearance(stand), 4.0 if sid == "mini" else 5.0, sid)

    def test_dangly_and_lying_toys_keep_their_pose(self):
        from . import posture
        for sid, sp in (("longleg", "cat"), ("loaf", "cat"), ("mochi", "cat"), ("realistic", "dog")):
            self.assertEqual(posture.candidates(starter.make(sp, sid, pose="sit")["spec"]), [], sid)

    def test_a_long_legged_toy_sits_with_its_hands_on_the_table(self):
        parts = Toy(starter.make("bunny", "longleg")["spec"]).settled(ku=3, kv=2)
        low = {p["name"]: p["V"][:, 1].min() for p in parts}
        for name in ("body", "leg_L", "leg_R", "arm_L", "arm_R"):
            self.assertLess(low[name] - min(low.values()), 1.0, name)


class Traits(unittest.TestCase):
    def test_breed_and_own_ops(self):
        answers = [{"seen": "corgi, black spot over the left eye", "subject_fits": True, "breed": "corgi",
                    "explanation": "Корги с пятнышком.",
                    "ops_json": json.dumps([{"op": "spot", "colour": "black", "near": "eye_L", "place": "over",
                                             "size_mm": 8, "method": "satin"}])}]
        seen = []

        def ask(system, text, history):
            seen.append((system, text, history))
            return answers.pop(0)
        res = traits_llm.translate(ask, "dog", "chibi", "корги, пятно над левым глазом")
        self.assertEqual(res["breed"], "corgi")
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(len(res["applied"]), len(starter.make("dog", "chibi", breed="corgi")["applied"]) + 1)
        self.assertIn("<breeds>", seen[0][1])
        self.assertIn("corgi", seen[0][1])
        self.assertIn("<owner_words>", seen[0][1])
        Toy(res["spec"])

    def test_skipped_ops_go_back_once(self):
        bad = {"seen": "", "subject_fits": True, "breed": "", "explanation": "",
               "ops_json": json.dumps([{"op": "marking", "kind": "socks", "colour": "white"}])}
        good = {**bad, "ops_json": json.dumps([{"op": "colour", "target": "all", "colour": "white"}])}
        answers = [bad, good]
        hist = []

        def ask(system, text, history):
            hist.append(len(history))
            return answers.pop(0)
        res = traits_llm.translate(ask, "cat", "mochi", "белая кошка в носочках")
        self.assertEqual(hist, [0, 1])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["skipped"], [])
        self.assertIn("white", json.dumps(res["applied"]))

    def test_stand_in_is_told(self):
        texts = []

        def ask(system, text, history):
            texts.append(text)
            return {"seen": "", "subject_fits": True, "breed": "", "explanation": "", "ops_json": "[]"}
        res = traits_llm.translate(ask, "dragon", "chibi", "зелёный дракончик")
        self.assertTrue(res["substitute"])
        self.assertIn("<stand_in>", texts[0])

    def test_offline_reads_breed_and_colour(self):
        self.assertEqual(traits_llm.offline("dog", "chibi", "это наш хаски")["breed"], "husky")
        self.assertEqual(traits_llm.offline("cat", "loaf", "рыжий кот")["breed"], "ginger_cat")
        r = traits_llm.offline("cat", "loaf", "кремовая кошечка с голубыми глазами")
        self.assertIsNone(r["breed"])
        self.assertIn("cream", r["spec"]["colours"])
        self.assertEqual(len(r["applied"]), 2)


if __name__ == "__main__":
    unittest.main()
