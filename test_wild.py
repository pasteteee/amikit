"""Wild animals (wild.py): each mark sits where that animal wears it, whatever the toy is worked from."""
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit import coats, custom, edit, starter, wild
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.toy import Toy


def _make(breed, style="chibi"):
    res = starter.make(starter.breeds()[breed]["species"], style, breed=breed)
    return res["spec"]


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _face(spec, prefix):
    return [f for f in spec["face"] if str(f.get("id", "")).startswith(prefix)]


def _clean(toy):
    return [f for f in toy.flags if "starter" not in f and not f.startswith("ground:") and "soft piece laid" not in f]


class Painted:
    """A built toy whose stitches can be asked for their colour, by the place on the face's sheet."""

    def __init__(self, spec):
        from amikit.facemap import Face
        self.spec, self.toy, self.face = spec, Toy(spec), Face(spec)
        self.inst = next(i for i in self.toy.inst.values() if i.p.id == self.face.host)
        mesh = next(m for m in self.toy.build(ku=4, kv=3) if m["name"] == self.inst.name)
        self._V, self._C = mesh["V"] - [0, self.toy.ground_shift, 0], mesh["CB"]        # (the yarn's own, under the blush)

    def shade(self, x, y):
        """How light the stitch at (x, y) is, 0 black .. 1 white; x, y in units of half the distance of the eyes."""
        return self.shade_at(*self.face.places([(x * self.face.u, y * self.face.u)])[0])

    def shade_at(self, r, az):
        """The same for a round and an az of the piece."""
        near = np.argmin(np.linalg.norm(self._V - self.inst.point(r, az)[0], axis=1))
        return float(self._C[near].mean())


class Faces(unittest.TestCase):
    def test_a_raccoons_mask_is_dark_under_pale_brows(self):
        for style in ("chibi", "mochi", "loaf", "flatface"):
            with self.subTest(style=style):
                face = Painted(_make("raccoon", style))
                for side in (1.0, -1.0):
                    self.assertLess(face.shade(side * 1.0, 0.0), 0.4)          # round the eye
                    self.assertGreater(face.shade(side * 1.0, -1.05), 0.75)    # the brow
                self.assertEqual(_clean(face.toy), [])

    def test_a_monkeys_face_is_a_pale_heart(self):
        for style in ("chibi", "weighted", "sprawl"):
            with self.subTest(style=style):
                face = Painted(_make("monkey", style))
                between, over = face.shade(0.0, -1.1), face.shade(1.0, -0.4)
                self.assertGreater(over, between + 0.15)                       # (the hair dips between the brows)
                self.assertGreater(face.shade(1.0, 0.0), 0.5)

    def test_a_tiger_has_stripes_in_front_and_a_white_muzzle(self):
        for style in ("chibi", "mochi", "realistic"):
            with self.subTest(style=style):
                spec = _make("tiger", style)
                stripes = [f for name in ("tiger_brow", "tiger_side", "tiger_cheek", "tiger_jaw") for f in _face(spec, name)]
                self.assertEqual([f["shape"] for f in stripes], ["wedge"] * 4)
                muzzle = next(p for p in spec["parts"] if custom.role_of(p["id"]) == "muzzle")
                self.assertGreater(custom._lab(Toy(spec).spec["colours"].get(muzzle["colour"], "#f4f1ea"))[0], 85)
                back = [z for p in spec["parts"] if custom.role_of(p["id"]) in ("body", "head") for z in p.get("colours", [])
                        if z.get("id") == "stripes"]
                self.assertGreater(len(back), 3)

    def test_a_giraffes_patches_keep_off_its_face(self):
        face = Painted(_make("giraffe"))
        for x, y in ((1.0, 0.0), (-1.0, 0.0), (1.0, 0.55)):
            self.assertGreater(face.shade(x, y), 0.6)
        chart = [c for row in face.toy.chart(face.inst) for c in row]
        dark = min(set(chart), key=lambda c: np.mean(face.toy.colours[c]))
        self.assertTrue(0.12 < chart.count(dark) / len(chart) < 0.6)

    def test_a_fawns_dots_come_in_pairs_and_stay_off_its_face(self):
        spec = _make("deer")
        dots = _face(spec, "fawn")
        self.assertGreater(len(dots), 10)
        self.assertEqual({f["shape"] for f in dots}, {"oval"})
        face = Painted(spec)
        eyes = [face.inst.point(*coats._on_face(spec, f)[1:])[0] for f in coats.eye_items(spec)]
        for f in dots:
            if f["on"] == face.face.host:
                P = face.inst.point(f["at"]["round"], abs(f["at"]["az"]))[0]
                self.assertGreater(min(np.linalg.norm(P - e) for e in eyes), 0.7 * face.face.u)

    def test_a_bullfinch_has_a_red_face_and_no_rings_round_its_eyes(self):
        """(the head is black first: the white rings its eyes got there stayed on the red face)"""
        for style in ("chibi", "classic"):
            with self.subTest(style=style):
                spec = _make("bullfinch", style)
                self.assertFalse([f for f in spec["face"] if f.get("id") == "eye" and f.get("white_mm")])

    def test_an_emperor_penguin_has_gold_beside_its_dark_face(self):
        for style in ("chibi", "classic", "mini"):
            with self.subTest(style=style):
                face = Painted(_make("emperor_penguin", style))
                for side in (1.0, -1.0):
                    self.assertGreater(face.shade(side * 2.1, 0.2), 0.45)
                    self.assertLess(face.shade(side * 0.5, -0.9), 0.2)

    def test_a_mandarin_drake_has_a_white_face_under_a_dark_crown(self):
        for style in ("chibi", "mochi", "loaf", "weighted"):
            with self.subTest(style=style):
                face = Painted(_make("mandarin_duck", style))
                for side in (1.0, -1.0):
                    self.assertGreater(face.shade(side * 1.0, 0.0), 0.8)
                    self.assertGreater(face.shade(side * 1.0, 0.8), 0.8)
                self.assertLess(face.shade(0.0, -1.2), 0.45)

    def test_a_capybaras_eyes_are_open_beside_its_snout(self):
        """(on a toy a palm high they were half behind it)"""
        from amikit.test_accessories import open_eyes
        for style in ("micro", "longleg", "mini", "chibi"):
            with self.subTest(style=style):
                toy = Toy(starter.make("capybara", style)["spec"])
                self.assertGreater(min(open_eyes(toy, ("snout", "muzzle"))), 0.95)

    def test_a_capybara_has_the_face_of_its_cards(self):
        """A ball looks out of a light face with its brows, the others have a small muzzle: light, or in the yarn of the head. A
        little nose and a smile on it; the broad brown snout with two nostrils is for the styles that have no card."""
        for style in ("mini", "mochi"):
            with self.subTest(style=style):
                spec = starter.make("capybara", style)["spec"]
                face = Painted(spec)
                for x, y in ((1.0, 0.5), (-1.0, 0.5), (0.0, -0.5)):
                    self.assertGreater(face.shade(x, y), 0.7, (x, y))
                for brow in _face(spec, "brow"):
                    self.assertGreater(min(face.shade_at(r, az) for r, az in brow["points"]), 0.7)
                for x, y in ((0.0, -1.8), (2.1, 0.0), (-2.1, 0.0)):
                    self.assertLess(face.shade(x, y), 0.6, (x, y))
        for style, yarn in (("mini", "light"), ("mochi", "light"), ("longleg", "light"), ("chibi", "main")):
            with self.subTest(style=style):
                spec = starter.make("capybara", style)["spec"]
                self.assertEqual(_part(spec, "muzzle")["colour"], yarn)
                nose, = _face(spec, "nose")
                self.assertLess(nose["height_mm"], nose["width_mm"])
                self.assertTrue(_face(spec, "smile"))
        for style in ("jointed", "fluffy", "lovey", "flatface", "micro"):
            self.assertTrue(_face(starter.make("capybara", style)["spec"], "nostril"), style)

    def test_a_koala_has_a_tall_nose_and_no_muzzle(self):
        for style in ("chibi", "mochi", "micro", "puppet"):
            with self.subTest(style=style):
                spec = _make("koala", style)
                self.assertFalse(custom.roles(spec).get("muzzle"))
                nose = next(f for f in spec["face"] if "nose" in str(f.get("id")))
                self.assertGreater(nose["height_mm"], 1.3 * nose["width_mm"])
                self.assertEqual(_clean(Toy(spec)), [])

    def test_a_pandas_eyes_lie_on_dark_patches_that_do_not_touch(self):
        for style in ("classic", "micro", "weighted", "lovey", "ugly"):
            with self.subTest(style=style):
                spec = _make("giant_panda", style)
                toy = Toy(spec)
                sewn = [i for i in toy.inst.values() if i.p.id == "eye_patch"]
                if sewn:
                    left, right = (i.samples()[0] for i in sewn)
                    self.assertGreater(left[:, 0].min(), 0.0)
                    self.assertLess(right[:, 0].max(), 0.0)
                else:
                    patch, = _face(spec, "eye_patch")
                    for eye in coats.eye_items(spec):
                        self.assertGreater(eye["lift_mm"], 0.5)
                        self.assertLess(spec["face"].index(patch), spec["face"].index(eye))
                ears = [p for p in spec["parts"] if custom.role_of(p["id"]) == "ear"]
                self.assertTrue(ears)
                self.assertFalse([p for p in ears if p.get("colours") or p.get("inner")])

    def test_embroidered_eyes_on_a_patch_get_a_rim_and_a_glint(self):
        spec = _make("giant_panda", "weighted")
        order = [str(f.get("id")) for f in spec["face"] if str(f.get("id")).startswith("eye")]
        self.assertEqual(order, ["eye_patch", "eye_rim", "eye", "eye_glint"])
        again = custom.apply_op(spec, {"op": "marking", "kind": "panda", "colour": "#2f2c34"})
        self.assertIsNone(again)
        self.assertEqual(len(_face(spec, "eye")), 4)

    def test_a_sloth_smiles_on_a_flat_face(self):
        for style in ("loaf", "realistic", "weighted"):
            with self.subTest(style=style):
                spec = _make("sloth", style)
                self.assertFalse([p["id"] for p in spec["parts"] if custom.role_of(p["id"]) == "muzzle"])
                self.assertFalse([f for f in spec["face"] if f.get("white_mm")])         # (rings make it look startled)
                face = Painted(spec)
                self.assertLess(face.shade(1.0, 0.2), face.shade(0.0, -0.4) - 0.25)      # the stripe beside the pale brow
                smile = [face.inst.point(r, az)[0] for r, az in _face(spec, "mouth")[0]["points"]]
                self.assertGreater(smile[-1][1], smile[0][1])                            # its corners turn up
                self.assertGreater(abs(smile[-1][0] - smile[0][0]), 0.5 * face.face.d)

    def test_a_belly_on_a_lying_toy_is_under_its_mouth(self):
        for style in ("loaf", "sprawl"):
            with self.subTest(style=style):
                spec = starter.make("cat", style)["spec"]
                custom.apply_op(spec, {"op": "marking", "kind": "belly", "colour": "#3a2a24"})
                face = Painted(spec)
                low = face.face.mouth / face.face.u
                self.assertLess(face.shade(0.0, low + 0.6), 0.45)
                self.assertGreater(face.shade(1.0, -0.7), 0.5)
                self.assertGreater(face.shade(0.0, -0.5), 0.5)

    def test_a_lying_toy_has_the_marks_of_its_back_on_top(self):
        """(a tabby and a tiger on their bellies had their stripes there too, a fawn its dots)"""
        def heights(toy, spots):
            return np.array([toy.inst["body"].point(r, a)[0][1] for r, a in spots])
        for style in ("loaf", "sprawl", "sleepy"):
            for name in ("tabby", "tiger", "deer"):
                with self.subTest(style=style, animal=name):
                    spec = starter.make("cat", style)["spec"] if name == "tabby" else _make(name, style)
                    toy = Toy(spec)
                    middle = float(toy.inst["body"].samples()[0][:, 1].mean())
                    if name == "deer":
                        spots = [(f["at"]["round"], f["at"]["az"]) for f in _face(spec, "fawn_") if f["on"] == "body"]
                    else:
                        spots = [q for z in _part(spec, "body")["colours"] if z.get("id") == "stripes" for q in z["shape"]]
                    self.assertGreater(len(spots), 12)
                    self.assertGreater(float((heights(toy, spots) > middle).mean()), 0.65)
                    eyes = [coats.eye_place(f)["round"] for f in coats.eye_items(spec) if f["on"] == "body"]
                    if eyes:                                               # (none on the face of a toy in one piece)
                        self.assertLess(max(r for r, _ in spots), min(eyes) - 2.0)

    def test_a_cushion_that_is_all_face_has_no_belly_and_no_tail(self):
        spec = _make("raccoon", "flatface")
        self.assertTrue(custom.flat_face(spec))
        self.assertFalse(custom.roles(spec).get("tail"))
        self.assertFalse([z for p in spec["parts"] for z in p.get("colours", []) if z.get("id") == "belly"])
        self.assertFalse(custom.flat_face(_make("raccoon", "loaf")))
        self.assertFalse(custom.flat_face(starter.make("duck", "family")["spec"]))           # (she lies, but has a head)


class Ears(unittest.TestCase):
    def _ears(self, breed, style="chibi"):
        spec = _make(breed, style)
        toy = Toy(spec)
        host = toy.inst[coats.face_frame(spec)[0]]
        ear = next(i for i in toy.inst.values() if custom.role_of(i.p.id) == "ear")
        return spec, toy, host, ear

    def test_sizes_and_seats(self):
        size, high = {}, {}
        for breed in ("elephant", "monkey", "koala", "hedgehog"):
            _, toy, host, ear = self._ears(breed)
            size[breed] = ear.p.max_radius() / host.p.max_radius()
            V = host.samples()[0]
            high[breed] = (ear.origin[1] - V[:, 1].min()) / float(np.ptp(V[:, 1]))
            self.assertEqual(_clean(toy), [], breed)
        self.assertGreater(size["elephant"], size["koala"])
        self.assertGreater(size["koala"], size["monkey"])
        self.assertGreater(size["monkey"], size["hedgehog"])
        self.assertLess(high["monkey"], high["hedgehog"])

    def test_a_koalas_big_round_ear_is_smooth_and_pale_inside(self):
        """(its own koala wears a disc sewn on; a bear dressed as one has the middle of the ear worked in white)"""
        for style in ("chibi", "classic", "loaf"):
            with self.subTest(style=style):
                spec, toy, host, ear = self._ears("koala", style)
                sewn = [toy.spec["colours"].get(p["colour"], p["colour"]) for p in spec["parts"] if custom.role_of(p["id"]) == "inner_ear"]
                worked = [z["colour"] for z in ear.p.d.get("colours", []) if z.get("inner")]
                self.assertEqual(len(sewn) + len(worked), 1)
                self.assertGreater(coats.lightness(spec, (sewn + worked)[0]), 90)
                self.assertGreater(ear.p.max_radius(), 0.3 * host.p.max_radius())
                self.assertFalse([p["id"] for p in spec["parts"] if p.get("fluff")])

    def test_a_lying_koala_has_its_eyes_beside_its_nose(self):
        """(the rounds of a loaf run round its face: eyes told to stand at a small angle went up to its forehead)"""
        for style in ("loaf", "sprawl"):
            with self.subTest(style=style):
                spec, toy, host, _ = self._ears("koala", style)
                eye = next(f for f in spec["face"] if f["type"] == "safety_eye")["at"]
                nose = next(f for f in spec["face"] if f.get("id") == "nose")["at"]
                E, N = host.point(eye["round"], eye["az"])[0], host.point(nose["round"], nose["az"])[0]
                self.assertLess(abs(E[1] - N[1]), 0.6 * abs(E[0]))

    def test_a_lop_and_a_hound_wear_their_ears_down(self):
        for breed, style in (("holland_lop", "chibi"), ("holland_lop", "loaf"), ("beagle", "mochi")):
            with self.subTest(breed=breed, style=style):
                toy = Toy(_make(breed, style))
                ear = toy.inst["ear_L"]
                skin, seam = ear.samples()[0][:, 1], ear.base(np.array([float(ear.p.N)]), np.array([0.0]))[0][1]
                self.assertGreater(seam - skin.min(), 4.0 * (skin.max() - seam))
                self.assertFalse([f for f in toy.flags if "helicopter" in f])

    def test_tufts_grow_from_the_tips_of_the_ears(self):
        spec, *_ = self._ears("lynx")
        for p in spec["parts"]:
            if custom.role_of(p["id"]) == "ear":
                self.assertEqual(p["fluff"]["rounds"][0], 1)
                self.assertEqual(p["fluff"]["comb"], "point")


class Babies(unittest.TestCase):
    def test_a_baby_wears_the_marks_of_its_mother(self):
        for breed, marks in (("tiger", ("baby_muzzle",)), ("elephant", ("baby_trunk",)), ("raccoon", ("baby_tail",))):
            with self.subTest(breed=breed):
                spec = _make(breed, "family")
                ids = {p["id"] for p in spec["parts"]}
                for pid in marks:
                    self.assertIn(pid, ids)
                toy = Toy(spec)
                self.assertEqual(_clean(toy), [])
                mother, baby = (max(float(np.ptp(i.samples()[0][:, 1])) for n, i in toy.inst.items() if n == name)
                                for name in ("head", "baby_head"))
                self.assertLess(baby, 0.7 * mother)

    def test_a_mane_is_for_the_grown_up(self):
        spec = _make("lion", "family")
        self.assertTrue(_part(spec, "head").get("fluff"))
        self.assertFalse(_part(spec, "baby_head").get("fluff"))

    def test_a_babys_tail_is_smaller_than_the_baby(self):
        toy = Toy(_make("raccoon", "family"))
        tail, body = (toy.inst[n].p.max_radius() for n in ("baby_tail", "baby_body"))
        self.assertLess(tail, body)
        self.assertFalse([f for f in toy.flags if f.startswith("ground:")])


class Pattern(unittest.TestCase):
    """What the written pattern says of all this, in both languages, and what is read back from it."""

    @classmethod
    def setUpClass(cls):
        cls.text, cls.spec = {}, {}
        for breed, style in (("lion", "chibi"), ("giant_panda", "classic"), ("giant_panda", "micro"),
                             ("giant_panda", "weighted"), ("tiger", "chibi"), ("holstein_friesian", "chibi"),
                             ("highland_cattle", "food"), ("raccoon", "food"), ("hamster", "chibi")):
            cls.spec[breed, style] = _make(breed, style)
            cls.text[breed, style] = cls._written(cls.spec[breed, style])

    @staticmethod
    def _written(spec):
        with tempfile.TemporaryDirectory() as tmp:
            write_patterns(Toy(spec), tmp)
            return [(Path(tmp) / f"PATTERN_{lang}.md").read_text("utf-8") for lang in ("EN", "RU")]

    def _says(self, key, english, russian):
        for text, words in zip(self.text[key], (english, russian)):
            text = re.sub(r"<!--.*?-->", "", text)
            for w in words:
                self.assertIn(w, text)

    def test_a_mane_is_worked_with_fur_yarn(self):
        self._says(("lion", "chibi"), ("eyelash (faux fur) yarn", "together with the main yarn on the rust stitches"),
                   ("Пряжа-травка (искусственный мех)", "на петлях, связанных рыжей нитью, добавьте"))

    def test_the_eyes_go_through_the_patches(self):
        self._says(("giant_panda", "classic"),
                   ("Make the eye patch pieces beforehand and push the eyes through them first", "The post of the eye goes through it"),
                   ("свяжите заранее и проденьте ножки глазков сначала сквозь неё", "Ножка глазка проходит сквозь неё"))
        self._says(("giant_panda", "micro"), ("First embroider the patches the eyes sit on", "before the eye goes in"),
                   ("Сначала вышейте пятна, на которых сидят глазки", "до того, как вставите глазок"))
        self._says(("giant_panda", "weighted"), ("the patches and the eye rims, then the eyes", "**Eye rim**", "**Eye glint**"),
                   ("сначала пятна и ободки глазков, потом сами глазки", "**Ободок глазка**", "**Блик на глазке**"))

    def test_a_stripe_is_a_wedge(self):
        self._says(("tiger", "chibi"), ("a wedge (point down)",), ("клин остриём вниз",))

    def test_a_cows_patches_are_worked_in_or_sewn_on(self):
        for text, stitches in zip(self.text["holstein_friesian", "chibi"], (r"\d sc in white, \d+ sc in black, \d",
                                                                           r"\d сбн белым, \d+ сбн чёрным, \d")):
            self.assertRegex(text, stitches)
        spec, _ = edit.apply(self.spec["holstein_friesian", "chibi"], [
            {"op": "marking", "kind": "spots", "colour": "black", "count": 4, "method": "sewn"}])
        self.text["holstein_friesian", "sewn"] = self._written(spec)
        self._says(("holstein_friesian", "sewn"), ("### Large patch", "Sew it flat all round its edge"),
                   ("### Большое пятно", "Пришейте большое пятно"))

    def test_the_hair_of_a_slice_of_toast_grows_from_its_crust(self):
        self._says(("highland_cattle", "food"),
                   ("together with the main yarn on the crust stitches", "trim the fringe so the eyes stay clear"),
                   ("на петлях, связанных золотисто-коричневой нитью", "подровняйте чёлку, чтобы глаза были открыты"))

    def test_a_hamster_gets_two_cheeks(self):
        self._says(("hamster", "chibi"), ("### Cheek pouch — make 2", "(on the cheek pouch, both sides)"),
                   ("### Щёчка — сделайте 2 детали", "на щёчке, с обеих сторон"))

    def test_no_colour_is_called_by_a_number(self):
        for key, (text, _) in self.text.items():
            self.assertFalse(re.findall(r"\bin (?:black|white|sand|cream)\d", text), key)

    def test_packed_cheeks_are_not_a_firmly_stuffed_piece(self):
        key = ("raccoon", "food")
        body = next(p for p in self.spec[key]["parts"] if p["id"] == "body")
        self.assertIn("pack stuffing firmly into the sculpted zones", self.text[key][0])
        back = next(p for p in to_spec(self.text[key][0])[0]["parts"] if p["id"] == "body")
        self.assertEqual(back["stuff"], body["stuff"])

    def test_the_face_reads_back(self):
        for key in (("giant_panda", "micro"), ("giant_panda", "weighted"), ("tiger", "chibi")):
            with self.subTest(toy=key):
                back, _ = to_spec(self.text[key][0])
                want, got = ([(f.get("shape"), f.get("lift_mm"), round(f["at"]["round"], 1)) for f in s["face"]
                              if f["type"] in ("satin", "safety_eye")] for s in (self.spec[key], back))
                self.assertEqual(len(want), len(got))
                for a, b in zip(want, got):
                    self.assertAlmostEqual(a[1] or 0.0, b[1] or 0.0, places=1)
                    self.assertAlmostEqual(a[2], b[2], delta=0.15)
                self.assertEqual([a[0] for a in want if a[0] == "wedge"], [b[0] for b in got if b[0] == "wedge"])
                Toy(json.loads(json.dumps(back)))


class Registered(unittest.TestCase):
    def test_every_kind_is_known_and_described(self):
        for name in wild.OPS:
            self.assertIn(name, edit.CUSTOM_OPS)
        for kind in (*wild.MARKINGS, *wild.EAR_KINDS):
            self.assertRegex(custom.__doc__, rf"\b{kind}\b")
        self.assertEqual(custom.__doc__.count("Wild-animal ops"), 1)

    def test_a_taken_colour_name_gives_the_next_one(self):
        spec = {"colours": {"black": "#151313"}}
        self.assertEqual(custom.colour_name(spec, "#2f2c34"), "charcoal")
        spec["colours"]["charcoal"] = "#55555a"
        self.assertEqual(custom.colour_name({"colours": dict(spec["colours"])}, "#2f2c34"), "black2")


if __name__ == "__main__":
    unittest.main()
