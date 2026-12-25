"""Style classes 11-15 (costume, jumbo, jellycat, family, classic): every species builds into a valid toy.

python -m unittest amikit.test_stylekit_1115
"""
import unittest

from . import presets, rounds, stylekit
from .toy import Toy

STYLES = ("costume", "jumbo", "jellycat", "family", "classic")


class StyleKit1115(unittest.TestCase):
    def test_registered(self):
        for sid in STYLES:
            self.assertIn(sid, stylekit.ids())
        self.assertEqual(stylekit.get("floppy").id, "jellycat")   # the site's alias

    def test_every_species_builds(self):
        for sid in STYLES:
            for sp in stylekit.species(sid):
                with self.subTest(style=sid, species=sp):
                    spec = stylekit.build(sid, sp)
                    self.assertIn(f"stylekit: {sid}", spec.get("notes", ""))
                    ex = presets.expand(spec)
                    for p in ex["parts"]:
                        if "rounds" in p:
                            self.assertEqual(rounds.check(rounds.expand(p["rounds"])), [], p["id"])
                    ids = {p["id"] for p in ex["parts"]}
                    for e in ex["assembly"]:
                        self.assertIn(e["part"], ids)
                    used = {p.get("colour") for p in ex["parts"]} | {f.get("colour") for f in ex["face"]}
                    for c in used - {None, "black", "white"}:
                        self.assertIn(c, spec["colours"], c)
                    toy = Toy(spec)
                    toy.build(ku=3, kv=3)
                    bad = [f for f in toy.flags if "unknown" in f.lower() and "'style'" not in f]
                    self.assertEqual(bad, [])

    def test_costumes(self):
        for cos in ("shark", "frog", "bear", "dino", "bunny"):
            with self.subTest(costume=cos):
                # default: a snug hood = the head in the costume colour, the face an oval zone, a rim strap
                spec = stylekit.build("costume", "cat", costume=cos)
                head = next(p for p in spec["parts"] if p["id"] == "head")
                self.assertEqual(head["colour"], "costume")
                self.assertTrue(any("ellipse" in z for z in head["colours"]))
                self.assertTrue(any(f["type"] == "strap" and f["on"] == "head" for f in spec["face"]))
                # the worn hood stays available: at least 1.2x the head
                spec = stylekit.build("costume", "cat", costume=cos, hood="worn")
                hood = next(p for p in spec["parts"] if p["id"] == "hood")
                self.assertGreaterEqual(max(rounds.counts(hood["rounds"])),
                                        1.2 * max(rounds.counts(next(p for p in spec["parts"]
                                                                     if p["id"] == "head")["rounds"])))
                Toy(spec).build(ku=3, kv=3)

    def test_family_baby_is_smaller(self):
        for sp in ("bear", "duck"):
            spec = stylekit.build("family", sp)
            head = max(rounds.counts(next(p for p in spec["parts"] if p["id"] in ("head",) or
                                          (sp == "duck" and p["id"] == "body"))["rounds"]))
            baby = max(rounds.counts(next(p for p in spec["parts"] if p["id"].startswith("baby") and
                                          p["id"].endswith(("head", "body")))["rounds"]))
            self.assertLess(baby, 0.7 * head)

    def test_quality_invariants(self):
        # cat is available in both jumbo and jellycat
        self.assertIn("cat", stylekit.species("jumbo"))
        self.assertIn("cat", stylekit.species("jellycat"))
        # grounded sitting bodies, smiling muzzles & zero collision/drape flags across styles + variants
        checks = [
            ("costume", "cat", {}),
            ("costume", "bear", {}),
            ("costume", "cat", {"hood": "worn"}),
            ("jumbo", "bear", {}),
            ("jumbo", "cat", {}),
            ("jumbo", "dog", {}),
            ("jumbo", "penguin", {}),
            ("jellycat", "bunny", {}),
            ("jellycat", "bear", {}),
            ("jellycat", "cat", {}),
            ("family", "bear", {}),
            ("family", "bear", {"where": "front"}),
            ("family", "duck", {}),
            ("family", "penguin", {}),
            ("classic", "bear", {}),
            ("classic", "dog", {}),
            ("classic", "pig", {}),
        ]
        for sid, sp, opts in checks:
            with self.subTest(style=sid, species=sp, opts=opts):
                spec = stylekit.build(sid, sp, **opts)
                toy = Toy(spec)
                parts = toy.build(ku=3, kv=3)
                self.assertEqual([f for f in toy.flags if "soft piece laid" not in f], [])       # (a note: long ears on the shoulders)
                by = {p["name"]: p for p in parts if "face_item" not in p}
                stands = min([float(p["V"][:, 1].min()) for name, p in by.items() if name.startswith("foot")] or [99.0])
                self.assertLessEqual(float(by["body"]["V"][:, 1].min()), 4.0 if stands < 0.5 else 1.5)      # (a duck on its feet)
                for bkey in ("baby_body", "baby1_body"):
                    if bkey in by:
                        self.assertLessEqual(float(by[bkey]["V"][:, 1].min()), 1.5)
                if "muzzle" in toy.inst:
                    mz = toy.inst["muzzle"]
                    for fi in spec["face"]:
                        if fi.get("on") == "muzzle" and fi.get("type") == "stitch" and len(fi["points"]) >= 3:
                            ys = [float(mz.point(r, az)[0][1]) for r, az in fi["points"]]
                            corners = ys[-1:] if fi.get("mirror") else [ys[0], ys[-1]]      # (a pair: from the middle out)
                            self.assertGreater(min(corners), min(ys[1:-1]), "muzzle mouth must smile upward")


if __name__ == "__main__":
    unittest.main()
