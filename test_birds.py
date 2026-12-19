"""Bird anatomy ops (amikit/birds.py): beaks, wings, tails, feet, crests, comb, wattle, owl ear tufts, eye discs.

    python -m unittest amikit.test_birds        (from the folder that holds amikit/)
"""
import copy
import re
import tempfile
import unittest
from pathlib import Path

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
MINE = ("beak", "wing", "tail", "foot", "crest", "comb", "wattle", "tuft", "eye_disc")
BAD = ("at round", "cannot be crocheted", "covers the face", "floats", "parallel", "buried", "presses",
       "not defined", "unknown key")


def _make(model, style, ops):
    r = starter.make(model, style, ops=ops)
    skipped = [x for x in r["skipped"] if (x.get("op") or {}).get("op") in birds.OPS]
    return r["spec"], skipped


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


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


class TestHeadOps(unittest.TestCase):
    def test_crests(self):
        for kind in birds.CREST_KINDS:
            with self.subTest(kind=kind):
                spec, skipped = _make("bird", "chibi", [{"op": "crest", "kind": kind, "colour": "yellow"}])
                self.assertEqual(skipped, [])
                self.assertTrue(_part(spec, "crest"))
                e = next(a for a in spec["assembly"] if a["part"] == "crest")
                self.assertEqual(e["on"], birds.face_host(spec))

    def test_comb_wattle_tufts_discs(self):
        spec, skipped = _make("chicken", "mini", [{"op": "beak", "kind": "cone"}, {"op": "comb"}, {"op": "wattle"},
                                                 {"op": "tufts"}, {"op": "eye_discs"}])
        self.assertEqual(skipped, [])
        for pid in ("comb", "wattle", "tuft"):
            self.assertTrue(_part(spec, pid), pid)
        self.assertEqual(_part(spec, "comb")["motif"]["kind"], "lobed")
        discs = [f for f in spec["face"] if f.get("id") == "eye_disc"]
        self.assertTrue(discs)
        self.assertEqual(discs[0]["type"], "felt")
        # the disc is listed before the eye, so the eye goes through it
        ids = [f.get("id") or f.get("type") for f in spec["face"]]
        eye = next(i for i, f in enumerate(spec["face"]) if f.get("type") == "safety_eye")
        self.assertLess(ids.index("eye_disc"), eye)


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
                 ({"op": "crest", "kind": "mohawk"}, "crest kind")]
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
