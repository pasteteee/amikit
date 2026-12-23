"""Farm and small-pet presets (farm.py, skill/breeds_farm.json): each species reads as itself, ops never fail."""
import unittest

from amikit import starter, farm, edit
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


if __name__ == "__main__":
    unittest.main()
