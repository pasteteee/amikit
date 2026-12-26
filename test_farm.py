"""Farm and small-pet presets (farm.py, skill/breeds_farm.json): each species reads as itself, ops never fail."""
import copy
import unittest

import numpy as np

from amikit import coats, custom, starter, farm, edit
from amikit.rounds import counts
from amikit.toy import Toy


def _roles(spec):
    return {e["part"] for e in spec.get("assembly", [])} | {p["id"] for p in spec["parts"]}


class FarmBreeds(unittest.TestCase):
    def test_one_breed_per_species_builds_with_no_skipped_ops(self):
        seen = {}
        for bid, b in starter.breeds().items():
            if b.get("tier") == 1 and b["species"] in ("horse", "sheep", "goat", "cow", "pig", "bunny", "guinea",
                                                         "hamster"):
                seen.setdefault(b["species"], bid)
        self.assertEqual(len(seen), 8, seen)
        for sp, bid in seen.items():
            r = starter.make(starter.breeds()[bid]["animal"], "chibi", breed=bid)
            self.assertFalse([s for s in r.get("skipped", []) if s["op"]["op"] in farm.OPS], bid)
            Toy(r["spec"])

    def test_bare_animal_word_is_not_a_breed(self):
        # "pig" is the plain pig toy, not the most popular pig breed
        for w in ("pig", "cow", "sheep", "goat", "horse", "pony", "свинья", "корова", "овечка"):
            self.assertIsNone(starter.find_breed(w), w)
        self.assertEqual(starter.find_breed("Large White pig"), "large_white")

    def test_horse_gets_a_muzzle_mane_and_hooves(self):
        spec = starter.make("horse", "chibi")["spec"]
        ids = _roles(spec)
        self.assertIn("muzzle", ids)
        self.assertTrue(any(str(f.get("id", "")).startswith("mane") for f in spec["face"]))

    def test_goat_beard_replaces_the_neck_bow(self):
        spec = starter.make("goat", "chibi")["spec"]
        self.assertNotIn("bow", {p["id"] for p in spec["parts"]})
        self.assertIn("horn", {p["id"] for p in spec["parts"]})

    def test_emotions_and_accessories_apply(self):
        base = starter.make("horse", "chibi")["spec"]
        for kind in ("happy", "laughing", "sleepy", "surprised", "wink", "shy", "calm"):
            spec, rep = edit.apply(base, [{"op": "emotion", "kind": kind}], validate=False)
            self.assertFalse(rep.get("skipped"), kind)
        for kind in ("bell_collar", "scarf", "flower", "carrot", "santa_hat"):
            spec, rep = edit.apply(base, [{"op": "accessory", "kind": kind}], validate=False)
            self.assertFalse(rep.get("skipped"), kind)
            Toy(spec)

    def test_its_bow_is_by_the_ear(self):
        for animal in ("cow", "sheep", "pig"):
            with self.subTest(animal=animal):
                spec, rep = edit.apply(starter.make(animal, "chibi")["spec"], [{"op": "accessory", "kind": "bow"}],
                                       validate=False)
                self.assertFalse(rep.get("skipped"))
                toy = Toy(spec)
                bow = np.vstack([m["V"] for m in toy.flat_meshes if m["name"] == "bow"]).mean(0)
                eye = max(_placed(spec)[2][0], 0.0)
                self.assertGreater(float(bow[0]), 0.5 * float(eye))
                self.assertGreater(float(bow[1]), float(toy.inst["head"].samples()[0][:, 1].mean()))

    def test_a_toy_in_one_piece_wears_its_collar_under_its_face(self):
        base = starter.make("cow", "mochi")["spec"]
        for kind, part in (("bell_collar", "collar"), ("collar", "collar"), ("scarf", "scarf"), ("bandana", "bandana")):
            with self.subTest(kind=kind):
                spec, rep = edit.apply(base, [{"op": "accessory", "kind": kind}], validate=False)
                self.assertFalse(rep.get("skipped"))
                toy = Toy(spec)
                body, band = toy.inst["body"], toy.inst[part].samples(per_round=2, per_stitch=1.0)[0]
                eyes = [body.point(f["at"]["round"], f["at"]["az"])[0][1] for f in toy.spec["face"] if "eye" in f["type"]]
                self.assertLess(float(band[band[:, 2] > 0.0][:, 1].max()), min(eyes))


def _placed(spec):
    """The placed toy, the piece with its face, and where the eye at its left is."""
    toy = custom._toy(spec)
    head = next(i for i in toy.inst.values() if i.p.id == farm.face_host(spec))
    return toy, head, head.point(*coats._at(coats.eye_items(spec)[0]))[0]


def _points(toy, pid):
    return np.vstack([i.samples()[0] for i in toy.inst.values() if i.p.id == pid])


def _floor(toy, *but):
    return min(float(i.samples()[0][:, 1].min()) for i in toy.inst.values() if i.p.id not in but)


class RoomOnTheFace(unittest.TestCase):
    STYLES = ("chibi", "mochi", "mini", "loaf", "weighted", "food")

    def test_a_hamsters_cheeks_are_under_its_eyes_and_off_the_floor(self):
        for style in self.STYLES:
            with self.subTest(style=style):
                spec = starter.make("hamster", style)["spec"]
                toy, _, eye = _placed(spec)
                d, cheeks = custom._eye_d(spec), _points(toy, "cheek_pouch")
                self.assertGreater(float(np.linalg.norm(cheeks - eye, axis=1).min()), 0.2 * d)
                self.assertGreater(float(cheeks[:, 1].min()), _floor(toy, "cheek_pouch") + 0.5)
                self.assertFalse([f for f in spec["face"] if f.get("type") == "blush" and f["on"] == farm.face_host(spec)])

    def test_a_snout_leaves_the_eyes_low_and_as_far_apart_as_they_were(self):
        for style in self.STYLES:
            with self.subTest(style=style):
                spec = starter.make("horse", style)["spec"]
                bare = starter.make("bear", style)["spec"]
                toy, head, eye = _placed(spec)
                skin = head.samples()[0]
                self.assertLess((eye[1] - skin[:, 1].min()) / np.ptp(skin[:, 1]), farm.EYE_LINE + 0.05)
                snout = _points(toy, "muzzle")
                near = snout[np.abs(np.abs(snout[:, 0]) - abs(eye[0])) < 0.3 * custom._eye_d(spec)][:, 1]
                self.assertTrue(len(near) == 0 or near.max() < eye[1] + 0.5)
                self.assertGreater(float(snout[:, 1].min()), _floor(toy, "muzzle") - 0.5)
                self.assertGreater(abs(eye[0]), 0.7 * abs(_placed(bare)[2][0]))

    def test_a_pigs_ears_are_little_triangles_that_lean_out_of_its_head(self):
        """Pointed, widest at their seam and about as high as wide there: big and blunt they lay on the head like flaps."""
        around = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for style in ("chibi", "mini", "mochi", "loaf", "realistic", "flatface", "micro"):
            with self.subTest(style=style):
                toy = Toy(starter.make("pig", style)["spec"])
                self.assertFalse([f for f in toy.flags if "helicopter" in f])
                ear = toy.inst["ear_L"]
                rims = [ear.base(np.full(24, float(r)), around) for r in range(1, ear.p.N + 1)]
                wide = [float(np.linalg.norm(rim[:, None] - rim[None], axis=2).max()) for rim in rims]
                way = ear.point(1.0, 0.0)[0] - rims[-1].mean(axis=0)            # (from the middle of its seam to its tip)
                tall = float(np.linalg.norm(way))
                self.assertGreater(min(way[0], way[1]), 0.4 * tall)
                self.assertEqual(wide, sorted(wide))
                self.assertLess(wide[0], 0.45 * wide[-1])
                self.assertTrue(0.5 < tall / wide[-1] < 1.1, tall / wide[-1])
                head = toy.inst[next(e for e in toy.entries if e["name"] == "ear_L")["on"]].samples()[0]
                self.assertLess(wide[-1], 0.42 * np.ptp(head[:, 0]))

    def test_a_ghosts_ears_are_over_its_eyes_and_not_at_its_arms(self):
        for species in ("sheep", "goat", "cow", "guinea"):
            with self.subTest(species=species):
                toy, _, eye = _placed(starter.make(species, "spooky")["spec"])
                ears, arms = _points(toy, "ear"), _points(toy, "arm")
                self.assertGreater(float(ears[:, 1].min()), eye[1])
                self.assertGreater(float(ears[:, 1].min()), float(arms[:, 1].max()))

    def test_every_pig_smiles_and_has_a_snout_like_its_face(self):
        """In every style, also where a bear is made one: the snout in the yarn of the head or a deeper pink, never big and dark."""
        for style in ("mini", "longleg", "chibi", "mochi", "food", "classic", "jumbo", "costume", "puppet", "blind", "micro",
                      "flatface", "jellycat", "family", "inobject", "pocket", "loaf", "realistic", "clothes", "spooky", "ugly",
                      "weighted", "sprawl"):
            with self.subTest(style=style):
                spec = starter.make("pig", style)["spec"]
                self.assertIn("mouth", {f.get("id") for f in spec["face"]})
                snout = next(p for p in spec["parts"] if p["id"] == "muzzle")
                hole = next(f for f in spec["face"] if f.get("id") == "nostril")
                self.assertEqual(hole["on"], "muzzle")
                pale, dark = (coats.lightness(spec, x["colour"]) for x in (snout, hole))
                self.assertGreater(pale, 70.0)
                self.assertGreater(pale - dark, 22.0)
                n, M = (max(counts(p["rounds"])) for p in (snout, next(p for p in spec["parts"] if p["id"] == farm.face_host(spec))))
                self.assertLess(n, 0.45 * M)

    def test_the_nostrils_of_every_breed_can_be_seen(self):
        """(rose on a ginger snout and brown on a black one were lost), also when the snout is dyed another colour."""
        pigs = [b for b, v in starter.breeds().items() if v["species"] == "pig"]
        self.assertGreater(len(pigs), 25)

        def apart(spec):
            snout = next(p for p in spec["parts"] if p["id"] == "muzzle")
            hole = next(f for f in spec["face"] if f.get("id") == "nostril")
            return abs(coats.lightness(spec, snout["colour"]) - coats.lightness(spec, hole["colour"]))

        for i, breed in enumerate(pigs):
            spec = starter.make("pig", ("chibi", "jellycat")[i % 2], breed=breed)["spec"]
            with self.subTest(breed=breed):
                self.assertGreater(apart(spec), 20.0)
        for dye in ("#f8f4ec", "#c98a5e", "#5b3a2c", "#2b2a2e"):
            with self.subTest(dye=dye):
                custom.apply_op(spec, {"op": "colour", "target": "muzzle", "colour": dye})
                self.assertGreater(apart(spec), 20.0)

    def test_a_bear_made_a_cow_or_a_pig_has_its_ears_and_nostrils(self):
        bear = starter.make("bear", "chibi")["spec"]
        for kind in ("cow", "pig"):
            with self.subTest(kind=kind):
                spec = copy.deepcopy(bear)
                custom.apply_op(spec, {"op": "animal", "kind": kind})
                self.assertIn("nostril", {f.get("id") for f in spec["face"]})
                self.assertNotEqual(next(p for p in spec["parts"] if p["id"] == "ear"),
                                    next(p for p in bear["parts"] if p["id"] == "ear"))
                self.assertFalse([f for f in Toy(spec).flags if "unknown" in f and "starter" not in f])


if __name__ == "__main__":
    unittest.main()
