"""Bird anatomy ops (amikit/birds.py): beaks, wings, tails, feet, crests, comb, wattle, owl ear tufts, eye discs.

    python -m unittest amikit.test_birds        (from the folder that holds amikit/)
"""
import copy
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit import birds, custom, edit, starter
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.roundtrip import compare
from amikit.toy import Toy

SITE_STYLES = ("mini", "longleg", "chibi", "mochi", "food")

# one body plan per family, as the site's bird presets use them
PLANS = {
    "eagle owl": ("owl", [{"op": "beak", "kind": "owl", "colour": "charcoal"},
                          {"op": "bird", "wings": "folded", "tip": "chocolate", "tail": "feathers", "feet": "toes",
                           "feet_colour": "chocolate"},
                          {"op": "tufts", "tip": "chocolate"}, {"op": "eye_discs", "colour": "white"}]),
    "macaw": ("parrot", [{"op": "beak", "kind": "hooked", "colour": "cream"},
                         {"op": "bird", "wings": "long", "colour": "#2f6fc0", "bar": "yellow", "tail": "long",
                          "tail_colour": "red", "tail_tip": "#2f6fc0", "feet": "toes", "feet_colour": "charcoal"}]),
    "rooster": ("chicken", [{"op": "beak", "kind": "cone", "colour": "golden"},
                            {"op": "bird", "wings": "folded", "tail": "fan", "tail_colour": "#1f4f3a", "feet": "toes",
                             "feet_colour": "golden"},
                            {"op": "comb", "lobes": 4}, {"op": "wattle"}]),
    "penguin": ("penguin", [{"op": "beak", "kind": "pointed", "colour": "charcoal"},
                            {"op": "bird", "wings": "flipper", "tail": "penguin", "feet": "webbed",
                             "feet_colour": "charcoal"}]),
    "cockatiel": ("parrot", [{"op": "beak", "kind": "hooked", "colour": "silver", "size": 0.8},
                             {"op": "bird", "wings": "folded", "bar": "white", "tail": "long", "feet": "toes"},
                             {"op": "crest", "kind": "cockatiel", "colour": "yellow"}]),
    "mallard": ("duck", [{"op": "beak", "kind": "duck", "colour": "yellow"},
                         {"op": "bird", "wings": "folded", "bar": "#3b5fb6", "tail": "duck", "feet": "webbed",
                          "feet_colour": "orange"}]),
    "cardinal": ("bird", [{"op": "beak", "kind": "cone", "colour": "orange"},
                          {"op": "bird", "wings": "stub", "tail": "feathers", "feet": "toes"},
                          {"op": "crest", "kind": "punk"}]),
}
MINE = ("beak", "wing", "tail", "foot", "crest", "comb", "comb_s", "wattle", "tuft", "eye_disc")
BAD = ("at round", "cannot be crocheted", "covers the face", "floats", "parallel", "buried", "presses",
       "not defined", "unknown key")


def _make(model, style, ops):
    r = starter.make(model, style, ops=ops)
    skipped = [x for x in r["skipped"] if (x.get("op") or {}).get("op") in birds.OPS]
    return r["spec"], skipped


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def _size(spec, *pids):
    """How wide, high and deep the pieces are together on the toy (mm)."""
    P = np.concatenate([inst.samples()[0] for inst in Toy(spec).inst.values() if inst.p.id in pids])
    return P.max(0) - P.min(0)


class TestBodyPlansOnSiteStyles(unittest.TestCase):
    def test_every_plan_builds_clean_on_every_site_style(self):
        for name, (model, ops) in PLANS.items():
            for st in SITE_STYLES:
                with self.subTest(bird=name, style=st):
                    spec, skipped = _make(model, st, ops)
                    self.assertEqual(skipped, [])
                    toy = Toy(spec)
                    toy.build(ku=3, kv=2)
                    bad = [f for f in toy.flags if any(m in f for m in MINE) and any(b in f for b in BAD)]
                    self.assertEqual(bad, [])
                    # long wings and tails reach back, not under the toy: it still sits on its body
                    for f in toy.flags:
                        m = re.match(r"ground: the toy rests on (\w+); .* (\d+) mm above", f)
                        if m and any(k in m.group(1) for k in MINE):
                            self.assertLessEqual(int(m.group(2)), 4, f)

    def test_wings_replace_the_arms(self):
        for st in SITE_STYLES:
            with self.subTest(style=st):
                base = starter.make("duck", st)["spec"]
                arms = custom.roles(base).get("front_leg", [])
                spec = edit.apply(base, [{"op": "bird", "wings": "folded"}], validate=False)[0]
                self.assertTrue(_part(spec, "wing"))
                for pid in arms:
                    self.assertIsNone(_part(spec, pid))
                e = next(a for a in spec["assembly"] if a["part"] == "wing")
                self.assertTrue(e["mirror"])
                self.assertEqual(custom.roles(spec).get("wing"), ["wing"])


class TestBeak(unittest.TestCase):
    def test_every_kind_and_alias(self):
        base = starter.make("duck", "chibi")["spec"]
        for kind in (*birds.BEAK_KINDS, *birds.BEAK_ALIASES):
            with self.subTest(kind=kind):
                spec = copy.deepcopy(base)
                birds.op_beak(spec, {"kind": kind, "colour": "orange", "tip": "black"})
                beak = _part(spec, "beak")
                self.assertTrue(beak)
                self.assertIsNone(_part(spec, "muzzle"))
                self.assertFalse([f for f in spec.get("face", []) if f.get("id") in ("nose", "mouth")])
                self.assertTrue(any(z["colour"] == "black" for z in beak.get("colours", [])))
                toy = Toy(spec)
                toy.build(ku=3, kv=2)
                self.assertFalse([f for f in toy.flags if "beak" in f and any(b in f for b in BAD)], toy.flags)

    def test_hooked_beak_curls_down_and_duck_bill_is_flat(self):
        spec = starter.make("parrot", "chibi")["spec"]
        birds.op_beak(spec, {"kind": "hooked"})
        self.assertGreater(_part(spec, "beak")["bend"]["deg"], 90)
        spec = starter.make("duck", "chibi")["spec"]
        birds.op_beak(spec, {"kind": "duck"})
        beak = _part(spec, "beak")
        self.assertTrue(beak["rounds"][0].startswith("ch "))       # an oval start: a wide bill
        self.assertIn("flatten", beak)

    def test_colour_all_does_not_paint_the_beak(self):
        spec = starter.make("duck", "chibi")["spec"]
        spec = edit.apply(spec, [{"op": "beak", "kind": "duck", "colour": "orange"},
                                 {"op": "colour", "target": "all", "colour": "#ffffff"}], validate=False)[0]
        self.assertEqual(spec["colours"][_part(spec, "beak")["colour"]].lower(),
                         custom.PALETTE["orange"][0].lower())


    def test_beak_drops_spots_anchored_on_the_old_muzzle(self):
        # a spot patch on the muzzle is copied as a zone onto every piece, anchored "on": "muzzle"; the beak
        # removes the muzzle, so those zones go too (they used to crash the build: parent 'muzzle' not placed)
        spec = starter.make("duck", "chibi")["spec"]
        custom.apply_op(spec, {"op": "spot", "on": "muzzle", "colour": "white"})
        custom.apply_op(spec, {"op": "beak", "kind": "duck"})
        for p in spec["parts"]:
            for z in p.get("colours", []):
                self.assertNotEqual((z.get("patch") or {}).get("on"), "muzzle", p["id"])
        toy = Toy(spec)
        toy.build(ku=3, kv=2)
        self.assertTrue(_part(spec, "beak"))


def _seats(toy):
    """Where the left eye and the beak sit on the face (mm)."""
    spec = toy.spec
    face = toy.inst[birds.face_host(spec)]
    eye = next(f["at"] for f in spec["face"] if f.get("id") == "eye")
    beak = next((e["at"] for e in spec["assembly"] if e["part"] in ("beak", "muzzle")), None)
    return [None if at is None else face.point(at["round"], at.get("az", 0))[0] for at in (eye, beak)]


class TestHeadOps(unittest.TestCase):
    def test_crests(self):
        for kind in birds.CREST_KINDS:
            with self.subTest(kind=kind):
                spec, skipped = _make("bird", "chibi", [{"op": "crest", "kind": kind, "colour": "yellow"}])
                self.assertEqual(skipped, [])
                if kind == "none":                                  # (a smooth crown)
                    self.assertFalse(_part(spec, "crest") or [f for f in spec["face"] if f.get("id") == "tuft"])
                    continue
                self.assertTrue(_part(spec, "crest"))
                e = next(a for a in spec["assembly"] if a["part"] == "crest")
                self.assertEqual(e["on"], birds.face_host(spec))

    def test_comb_wattle_tufts_discs(self):
        spec, skipped = _make("chicken", "mini", [{"op": "beak", "kind": "cone"}, {"op": "comb"}, {"op": "wattle"},
                                                 {"op": "tufts"}, {"op": "eye_discs"}])
        self.assertEqual(skipped, [])
        for pid in ("comb", "wattle", "tuft"):
            self.assertTrue(_part(spec, pid), pid)
        discs = [f for f in spec["face"] if f.get("id") == "eye_disc"]
        self.assertTrue(discs)
        self.assertEqual(discs[0]["type"], "felt")
        # the disc is listed before the eye, so the eye goes through it
        ids = [f.get("id") or f.get("type") for f in spec["face"]]
        eye = next(i for i, f in enumerate(spec["face"]) if f.get("type") == "safety_eye")
        self.assertLess(ids.index("eye_disc"), eye)

    def test_a_crest_is_no_antenna(self):
        """(its edge to the front it was a stick on the crown)"""
        for style in ("chibi", "loaf", "mini"):
            with self.subTest(style=style):
                spec, _ = _make("bird", style, [{"op": "crest", "kind": "punk"}])
                wide, high, _ = _size(spec, "crest")
                self.assertGreater(wide, 0.6 * high)
                spec, _ = _make("bird", style, [{"op": "crest", "kind": "cockatiel"}])
                self.assertGreater(_size(spec, "crest")[0], 2.2 * spec["yarn"]["stitch_mm"])

    def test_a_comb_is_a_row_of_round_drops(self):
        """(one flat motif: a clover on a stem from the front, a thin line from the side)"""
        for style in ("chibi", "loaf", "flatface"):
            with self.subTest(style=style):
                spec, _ = _make("hen", style, [{"op": "comb"}])
                wide, high, deep = _size(spec, "comb", "comb_s")
                self.assertGreater(wide, 1.5 * high)
                self.assertGreater(deep, 0.5 * high)
        spec, _ = _make("hen", "chibi", [{"op": "comb", "lobes": 5}, {"op": "comb", "lobes": 5}])
        self.assertEqual(sum(a["part"] in ("comb", "comb_s") for a in spec["assembly"]), 3)     # (two of them in pairs)

    def test_plumes_sweep_out_from_over_the_eyes(self):
        for style in ("chibi", "loaf", "flatface"):
            with self.subTest(style=style):
                spec, skipped = _make("penguin", style, [{"op": "tufts", "kind": "plumes", "colour": "yellow"}])
                self.assertEqual(skipped, [])
                toy = Toy(spec)
                plume, (eye, _) = toy.inst["tuft_L"].samples()[0], _seats(toy)
                self.assertGreater(float(plume[:, 1].min()), eye[1])
                self.assertGreater(float(plume[:, 0].max()), eye[0] + 12.0)

    def test_a_chicks_wings_show_their_broad_side(self):
        """(they were two sticks from the front)"""
        for style in ("chibi", "classic", "mini"):
            with self.subTest(style=style):
                spec, _ = _make("duck", style, [{"op": "bird", "wings": "stub"}])
                inst = Toy(spec).inst["wing_L"]
                _, high, deep = np.ptp(inst.samples()[0], axis=0)
                self.assertLess(deep, 0.75 * high)

    def test_white_cheeks_reach_down_to_the_beak(self):
        spec, skipped = _make("parrot", "chibi", [{"op": "eye_discs", "kind": "cheeks"}])
        self.assertEqual(skipped, [])
        toy = Toy(spec)
        disc = next(f for f in spec["face"] if f.get("id") == "eye_disc")
        x, y, _ = toy.inst["head"].point(disc["at"]["round"], disc["at"]["az"])[0]
        eye, _ = _seats(toy)
        self.assertLess(x, eye[0])
        self.assertLess(y, eye[1])


class TestWhereACatStandsIn(unittest.TestCase):
    """Most styles have no bird: there a cat or a bear is made into one."""
    STYLES = ("realistic", "clothes", "loaf", "pocket", "jellycat", "classic", "spooky", "blind", "sleepy", "sprawl", "flatface",
              "micro")

    def _bird(self, breed, style):
        return starter.make(starter.breeds()[breed]["species"], style, breed=breed)["spec"]

    def test_nothing_of_the_cat_is_left_on_its_head(self):
        for style in self.STYLES:
            with self.subTest(style=style):
                spec = self._bird("robin", style)
                self.assertFalse([p["id"] for p in spec["parts"] if custom.role_of(p["id"]) in ("ear", "inner_ear")])
                self.assertFalse([f["id"] for f in spec["face"] if str(f.get("id")).startswith(birds.FUR_MARKS)])
                self.assertIsNotNone(_part(spec, "beak"))
                self.assertIsNotNone(_part(spec, "wing"))
                self.assertEqual(_part(spec, "foot") is None and _part(spec, "leg") is None, style == "flatface")

    def test_a_bird_made_another_gets_new_feet(self):
        """(a second pair of feet beside the first was refused, and with it the wings and the tail)"""
        for style, kind in (("chibi", "webbed"), ("classic", "toes"), ("mochi", "webbed")):
            with self.subTest(style=style):
                spec, skipped = _make("owl", style, [{"op": "bird", "wings": "long", "feet": kind, "feet_colour": "black"}])
                self.assertEqual(skipped, [])
                feet = [p for p in spec["parts"] if p["id"] in ("foot", "leg_toe")]
                self.assertEqual([p["colour"] for p in feet], ["black"])

    def test_the_wings_of_a_lying_bird_are_along_its_sides(self):
        """(they stood up beside it like a cat's arms)"""
        for style in ("loaf", "sleepy"):
            with self.subTest(style=style):
                toy = Toy(self._bird("robin", style))
                wing, body = (toy.inst[name].samples()[0] for name in ("wing_L", "body"))
                self.assertGreater(float(wing[:, 0].mean()), 0.8 * float(body[:, 0].max()))
                self.assertLess(float(wing[:, 1].max()), float(body[:, 1].max()))
                self.assertLess(float(wing[wing[:, 0] > np.median(wing[:, 0])][:, 2].mean()), float(body[:, 2].mean()) + 10.0)
                tip = toy.inst["wing_L"].point(1, 0)[0]
                seam = toy.inst["wing_L"].point("end", 0)[0]
                self.assertGreater(float(seam[2] - tip[2]), 12.0)                   # (its tip toward the tail)

    def test_an_embroidered_eye_goes_over_its_disc(self):
        spec = self._bird("eagle_owl", "weighted")
        eye, disc = (next(f for f in spec["face"] if f.get("id") == q) for q in ("eye", "eye_disc"))
        self.assertEqual((eye["type"], disc["type"]), ("satin", "felt"))
        self.assertLess(spec["face"].index(disc), spec["face"].index(eye))
        self.assertGreater(eye["lift_mm"], 1.0)

    def test_a_flat_bill_is_under_the_eyes(self):
        """(on a toy of few big stitches it is wider than the room between them: it lay over them)"""
        from amikit.test_accessories import open_eyes
        for breed in ("pekin_duck", "mallard"):
            for style in ("weighted", "chibi", "classic", "loaf", "flatface"):
                with self.subTest(breed=breed, style=style):
                    self.assertGreater(min(open_eyes(Toy(self._bird(breed, style)), "beak")), 0.9)


    def test_a_beak_is_under_the_line_of_the_eyes(self):
        """(on a lying body and on a flat face the rounds are rings about the middle of the face: it went on over that line)"""
        for breed in ("robin", "eagle_owl", "scarlet_macaw", "rooster"):
            for style in ("loaf", "flatface", "chibi"):
                with self.subTest(breed=breed, style=style):
                    toy = Toy(self._bird(breed, style))
                    eye, beak = _seats(toy)
                    self.assertGreater(eye[1] - beak[1], 1.5)
                    if breed == "rooster":
                        wattle = next(e["at"] for e in toy.spec["assembly"] if e["part"] == "wattle")
                        host = toy.inst[birds.face_host(toy.spec)]
                        self.assertGreater(beak[1] - host.point(wattle["round"], wattle["az"])[0][1], 4.0)

    def test_the_eyes_and_the_brows_that_were_asked_for_stay(self):
        """(a creature has plain dark eyes and no brows of its own; white spots took white brows with them)"""
        asked = [{"op": "eyes", "colour": "green"}, {"op": "marking", "kind": "eyebrows", "colour": "white"},
                 {"op": "marking", "kind": "spots", "colour": "white", "count": 9}]
        for style in ("chibi", "classic"):
            with self.subTest(style=style):
                owl = self._bird("little_owl", style)
                self.assertEqual([f.get("iris") for f in owl["face"] if f.get("id") == "eye"], ["yellow"])
                spec = starter.make("penguin", style, ops=asked)["spec"]
                self.assertEqual([f.get("iris") for f in spec["face"] if f.get("id") == "eye"], ["green"])
                spots = [str(f.get("id")) for f in spec["face"] if str(f.get("id")).startswith("spot")]
                self.assertEqual(sum(q.startswith(custom.BROW_DOT) for q in spots), 2)
                self.assertGreater(len(spots), 6)


class TestValidation(unittest.TestCase):
    def test_errors_name_the_choices(self):
        spec = starter.make("duck", "chibi")["spec"]
        cases = [({"op": "beak", "kind": "spoon"}, "beak kind"),
                 ({"op": "beak", "shape": "duck"}, "beak takes"),
                 ({"op": "bird"}, "say wings"),
                 ({"op": "bird", "wings": "bat"}, "bird wings"),
                 ({"op": "bird", "tail": "comet"}, "bird tail"),
                 ({"op": "bird", "feet": "paws"}, "bird feet"),
                 ({"op": "bird", "wing": "folded"}, "bird takes"),
                 ({"op": "crest", "kind": "mohawk"}, "crest kind"),
                 ({"op": "tufts", "kind": "beard"}, "tufts kind"),
                 ({"op": "eye_discs", "kind": "square"}, "eye_discs kind")]
        for op, words in cases:
            with self.subTest(op=op):
                with self.assertRaises(ValueError) as cm:
                    custom.apply_op(copy.deepcopy(spec), op)
                self.assertIn(words, str(cm.exception))

    def test_ops_are_registered(self):
        for op in birds.OPS:
            self.assertIn(op, custom.OPS)
            self.assertIn(op, edit.CUSTOM_OPS)


class TestPatternRoundTrip(unittest.TestCase):
    """The written pattern of a bird reads back into the same toy (stitch counts, colours, shape)."""

    def test_round_trip(self):
        for name, style in (("rooster", "chibi"), ("macaw", "mochi"), ("cockatiel", "longleg"),
                            ("penguin", "food"), ("eagle owl", "chibi")):
            with self.subTest(bird=name, style=style):
                model, ops = PLANS[name]
                spec, _ = _make(model, style, ops)
                with tempfile.TemporaryDirectory() as d:
                    write_patterns(Toy(spec), Path(d))
                    text = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
                back, _ = to_spec(text, name=spec.get("name"))
                res, _, _ = compare(spec, back)
                self.assertTrue(res["counts_ok"], res["pieces"])
                self.assertTrue(res["colours_ok"], res["pieces"])
                self.assertLess(res["max_mm"], 1.5)


if __name__ == "__main__":
    unittest.main()
