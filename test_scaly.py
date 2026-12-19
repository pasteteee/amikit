"""Fish and reptile ops (amikit/fish.py, amikit/reptiles.py): fins and the round fish body, turtle shells, back
spikes / plates / sails, frills, horns, snouts.

    python -m unittest amikit.test_scaly        (from the folder that holds amikit/)
"""
import copy
import re
import tempfile
import unittest
from pathlib import Path

from amikit import custom, edit, fish, reptiles, starter
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.roundtrip import compare
from amikit.toy import Toy

SITE_STYLES = ("mini", "longleg", "chibi", "mochi", "food")

# (base species the site would use, ops) - the catalog maps fish to a cat / penguin starter, reptiles to dino / frog
PLANS = {
    "goldfish": ("cat", [{"op": "colour", "target": "all", "colour": "orange"},
                         {"op": "fish", "tail": "fan", "dorsal": "sail"}]),
    "betta": ("cat", [{"op": "colour", "target": "all", "colour": "red"},
                      {"op": "fish", "tail": "veil", "dorsal": "long", "fins": "long"}]),
    "clownfish": ("cat", [{"op": "colour", "target": "all", "colour": "orange"},
                          {"op": "fish", "tail": "heart", "tip": "black"}]),
    "shark": ("penguin", [{"op": "colour", "target": "all", "colour": "grey"},
                          {"op": "fish", "tail": "crescent", "dorsal": "shark", "gills": True, "mouth": "smile"}]),
    "slider": ("frog", [{"op": "shell", "colour": "#5c7a2e", "scute": "#3f5a1e", "rim": "#e6d36a"}]),
    "sea turtle": ("dino", [{"op": "shell", "flippers": True}]),
    "stegosaurus": ("dino", [{"op": "spines", "kind": "plates", "colour": "orange"}]),
    "triceratops": ("dino", [{"op": "spines", "kind": "none"}, {"op": "frill"}, {"op": "horns", "kind": "three"}]),
    "crocodile": ("dino", [{"op": "spines", "kind": "ridge"}, {"op": "snout", "kind": "croc", "teeth": True}]),
    "spinosaurus": ("dino", [{"op": "spines", "kind": "sail"}, {"op": "snout", "kind": "croc"}]),
    "iguana": ("dino", [{"op": "spines", "kind": "spikes"}, {"op": "snout", "kind": "lizard"}]),
}
MINE_OPS = set(fish.OPS) | set(reptiles.OPS)
MINE = ("caudal", "dorsal", "pectoral", "shell", "spike", "plate", "sail", "ridge", "frill", "horn", "snout")
BAD = ("at round", "cannot be crocheted", "covers the face", "floats", "parallel", "buried", "presses",
       "not defined", "unknown key")


def _make(model, style, ops):
    r = starter.make(model, style, ops=ops)
    return r["spec"], [x for x in r["skipped"] if (x.get("op") or {}).get("op") in MINE_OPS]


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


class TestPlansOnSiteStyles(unittest.TestCase):
    def test_every_plan_builds_clean_on_every_site_style(self):
        for name, (model, ops) in PLANS.items():
            for st in SITE_STYLES:
                with self.subTest(animal=name, style=st):
                    spec, skipped = _make(model, st, ops)
                    self.assertEqual(skipped, [])
                    toy = Toy(spec)
                    toy.build(ku=3, kv=2)
                    bad = [f for f in toy.flags if any(m in f for m in MINE) and any(b in f for b in BAD)]
                    self.assertEqual(bad, [])
                    # fins, shells and plates stay off the floor (the toy sits on its own body)
                    for f in toy.flags:
                        m = re.match(r"ground: the toy rests on (\w+); .* (\d+) mm above", f)
                        if m and any(k in m.group(1) for k in MINE):
                            self.assertLessEqual(int(m.group(2)), 9, f)


class TestFish(unittest.TestCase):
    def test_fish_has_no_animal_pieces(self):
        for st in SITE_STYLES:
            with self.subTest(style=st):
                spec, _ = _make("cat", st, [{"op": "fish"}])
                roles = custom.roles(spec)
                for r in ("ear", "front_leg", "hind_leg", "tail", "muzzle"):
                    self.assertNotIn(r, roles)
                self.assertEqual(set(roles.get("fin", [])), {"caudal", "dorsal", "pectoral"})
                self.assertFalse([f for f in spec["face"] if f.get("id") == "nose"])

    def test_separate_head_becomes_the_fish(self):
        spec, _ = _make("cat", "chibi", [{"op": "fish"}])
        self.assertEqual(spec["parts"][0]["id"], "head")
        self.assertIsNone(_part(spec, "body"))
        root = spec["assembly"][0]
        self.assertEqual(root["part"], "head")
        self.assertNotIn("on", root)
        self.assertEqual(root["axis"], [0, -1, 0])          # worked from the crown: the face stays upright
        toy = Toy(spec)
        eye = toy.inst["head"]
        self.assertTrue(eye.placed)

    def test_tail_kinds_and_aliases(self):
        base = starter.make("cat", "mochi")["spec"]
        for kind in (*fish.TAIL_KINDS, *fish.TAIL_ALIASES):
            with self.subTest(tail=kind):
                s = copy.deepcopy(base)
                fish.op_fish(s, {"tail": kind})
                if fish.TAIL_ALIASES.get(kind, kind) == "none":
                    self.assertIsNone(_part(s, "caudal"))
                else:
                    self.assertTrue(_part(s, "caudal"))

    def test_frog_eyes_move_off_the_bumps(self):
        spec, _ = _make("frog", "mini", [{"op": "fish"}])
        self.assertIsNone(_part(spec, "bump"))
        eyes = [f for f in spec["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes)
        self.assertEqual(eyes[0]["on"], "body")


class TestReptiles(unittest.TestCase):
    def test_shell_is_worn_with_scutes_and_rim(self):
        for st in ("chibi", "mochi"):
            with self.subTest(style=st):
                spec, _ = _make("frog", st, [{"op": "shell", "scute": "black", "rim": "yellow"}])
                p = _part(spec, "shell")
                self.assertTrue(p)
                e = next(a for a in spec["assembly"] if a["part"] == "shell")
                self.assertTrue(e["wear"])
                cols = [z["colour"] for z in p["colours"]]
                self.assertEqual(cols.count("black"), 7)            # the centre plate and a ring of six
                self.assertEqual(cols[-1], "yellow")
                self.assertIsNone(_part(spec, "bump"))

    def test_flippers(self):
        spec, _ = _make("dino", "chibi", [{"op": "shell", "flippers": True}])
        for pid in custom.roles(spec).get("front_leg", []):
            self.assertGreaterEqual(_part(spec, pid)["flatten"], 0.8)

    def test_spine_kinds_replace_the_dino_spikes(self):
        for kind in reptiles.SPINE_KINDS:
            with self.subTest(kind=kind):
                spec, skipped = _make("dino", "chibi", [{"op": "spines", "kind": kind}])
                self.assertEqual(skipped, [])
                ids = {p["id"] for p in spec["parts"]}
                want = {"spikes": "spike", "plates": "plate", "sail": "sail", "ridge": "ridge"}.get(kind)
                if want:
                    self.assertIn(want, ids)
                else:
                    self.assertFalse(ids & {"spike", "plate", "sail", "ridge"})

    def test_horns_frill_snout(self):
        spec, skipped = _make("dino", "mochi", [{"op": "snout", "kind": "croc", "teeth": True},
                                                {"op": "frill"}, {"op": "horns", "kind": "three"}])
        self.assertEqual(skipped, [])
        for pid in ("snout", "frill", "horn", "horn_nose"):
            self.assertTrue(_part(spec, pid), pid)
        self.assertEqual(next(a for a in spec["assembly"] if a["part"] == "horn_nose")["on"], "snout")
        self.assertTrue([f for f in spec["face"] if f.get("on") == "snout" and f.get("colour") == "white"])


class TestValidation(unittest.TestCase):
    def test_errors_name_the_choices(self):
        spec = starter.make("dino", "chibi")["spec"]
        cases = [({"op": "fish", "tail": "comet"}, "fish tail"), ({"op": "fish", "dorsal": "x"}, "fish dorsal"),
                 ({"op": "fish", "fin": "small"}, "fish takes"), ({"op": "spines", "kind": "fur"}, "spines kind"),
                 ({"op": "horns", "kind": "antlers"}, "horns kind"), ({"op": "snout", "kind": "pig"}, "snout kind"),
                 ({"op": "shell", "pattern": "x"}, "shell takes")]
        for op, words in cases:
            with self.subTest(op=op):
                with self.assertRaises(ValueError) as cm:
                    custom.apply_op(copy.deepcopy(spec), op)
                self.assertIn(words, str(cm.exception))

    def test_ops_are_registered(self):
        for op in MINE_OPS:
            self.assertIn(op, custom.OPS)
            self.assertIn(op, edit.CUSTOM_OPS)


class TestPatternRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        for name, style in (("goldfish", "chibi"), ("shark", "mini"), ("slider", "mochi"),
                            ("stegosaurus", "chibi"), ("triceratops", "food"), ("crocodile", "longleg")):
            with self.subTest(animal=name, style=style):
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
