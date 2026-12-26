"""Fish and reptile ops (amikit/fish.py, amikit/reptiles.py): fins and the round fish body, turtle shells, back
spikes / plates / sails, frills, horns, snouts.

    python -m unittest amikit.test_scaly        (from the folder that holds amikit/)
"""
import copy
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit import custom, edit, fish, reptiles, starter
from amikit.birds import face_host
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.roundtrip import compare
from amikit.test_custom import stitches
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
MINE = ("caudal", "dorsal", "pectoral", "shell", "spike", "plate", "sail", "ridge", "frill", "horn", "muzzle", "nostril")
BAD = ("at round", "cannot be crocheted", "covers the face", "floats", "parallel", "buried", "presses",
       "not defined", "unknown key")


def _make(model, style, ops):
    r = starter.make(model, style, ops=ops)
    return r["spec"], [x for x in r["skipped"] if (x.get("op") or {}).get("op") in MINE_OPS]


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def _eye(toy, spec):
    """Where the left eye is, mm."""
    f = next(f for f in spec["face"] if f.get("type") == "safety_eye" and f["at"].get("az", 0) >= 0)
    return toy.inst[f["on"]].point(f["at"]["round"], f["at"]["az"])[0]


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
                for r in ("ear", "front_leg", "hind_leg", "muzzle"):
                    self.assertNotIn(r, roles)
                self.assertEqual(set(roles.get("fin", [])), {"caudal", "dorsal", "pectoral"})
                self.assertEqual(roles["tail"], ["tail"])           # the end of the fish's own body, with its fin
                self.assertEqual(next(a for a in spec["assembly"] if a["part"] == "caudal")["on"], "tail")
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

    def test_the_tail_fin_is_seen_from_the_front(self):
        """The end of the body swings to the toy's left; the longer lobe of a shark's tail is the upper one, a whale's lie side
        by side."""
        for animal, tail in (("cat", "fan"), ("cat", "heart"), ("cat", "crescent"), ("cat", "fluke")):
            for st in ("chibi", "mini", "loaf"):
                with self.subTest(tail=tail, style=st):
                    spec, _ = _make(animal, st, [{"op": "fish", "tail": tail}])
                    toy = Toy(spec)
                    meshes = toy.build(ku=2, kv=2)
                    fin = [m["V"] for m in meshes if m["name"].startswith("caudal")]
                    body = next(m["V"] for m in meshes if m["name"] == spec["parts"][0]["id"])
                    self.assertLess(np.mean([V[:, 2].mean() for V in fin]), body[:, 2].min() + 0.5)
                    self.assertGreater(np.mean([V[:, 0].mean() for V in fin]), 5.0)
                    if st != "loaf":                                # (one that lies is long: its tail is seen over its back)
                        self.assertGreater(max(V[:, 0].max() for V in fin), body[:, 0].max() - 2.0)
                    if tail == "crescent":
                        self.assertGreater(np.ptp(fin[0], axis=0).max(), np.ptp(fin[1], axis=0).max())
                        self.assertGreater(fin[0][:, 1].max(), fin[1][:, 1].max())
                    if tail == "fluke":
                        self.assertLess(abs(fin[0][:, 1].mean() - fin[1][:, 1].mean()), 0.5 * np.ptp(fin[0], axis=0).max())

    def test_the_belly_is_the_underside(self):
        for st in ("chibi", "loaf", "mochi"):
            with self.subTest(style=st):
                spec, _ = _make("cat", st, [{"op": "fish", "tail": "fluke", "belly": "#7fd0d8", "mouth": "smile"}])
                host = spec["parts"][0]
                pale = next(z for z in host["colours"] if z["id"] == "belly")["colour"]
                toy = Toy(spec)
                belly, coat = (stitches(toy, host["id"], c) for c in (pale, host.get("colour", "main")))
                self.assertLess(belly[:, 1].max(), np.percentile(coat[:, 1], 75))
                self.assertLess(belly[:, 1].min(), coat[:, 1].min() + 4.0)

    def test_a_clownfish_has_two_bands_across_it(self):
        for st in ("chibi", "loaf"):
            with self.subTest(style=st):
                spec, _ = _make("clownfish", st, [])
                host = spec["parts"][0]
                bands = [z for z in host["colours"] if z["id"] == "band"]
                self.assertEqual(len(bands), 2 if st == "loaf" else 4)          # (seen from above each is one ring in another)
                toy = Toy(spec)
                pale, coat = (stitches(toy, host["id"], c) for c in (bands[0]["colour"], host.get("colour", "main")))
                lo, hi = coat[:, 2].min(), coat[:, 2].max()
                self.assertLess(pale[:, 2].max(), hi - 0.1 * (hi - lo))
                between = [z for z in np.sort(pale[:, 2]) if abs(z - 0.5 * (lo + hi)) < 0.05 * (hi - lo)]
                self.assertFalse(between)                                    # (the coat shows between the two)
                self.assertGreater(np.ptp(pale[:, 2]), 0.3 * (hi - lo))

    def test_a_fish_keeps_a_bow(self):
        spec, _ = _make("cat", "classic", [{"op": "fish"}])
        self.assertIn("bow", " ".join(p["id"] for p in spec["parts"]))

    def test_a_round_mouth_is_under_the_eyes(self):
        for st in ("chibi", "loaf", "sprawl", "flatface"):
            with self.subTest(style=st):
                spec, _ = _make("cat", st, [{"op": "fish", "mouth": "o"}])
                toy, mouth = Toy(copy.deepcopy(spec)), next(f for f in spec["face"] if f.get("id") == "mouth")
                x, y, _ = toy.inst[mouth["on"]].point(mouth["at"]["round"], mouth["at"]["az"])[0]
                self.assertLess(y, _eye(toy, spec)[1] - 3.0)
                self.assertLess(abs(x), 1.0)

    def test_frog_eyes_move_off_the_bumps(self):
        spec, _ = _make("frog", "mini", [{"op": "fish"}])
        self.assertIsNone(_part(spec, "bump"))
        eyes = [f for f in spec["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes)
        self.assertEqual(eyes[0]["on"], "body")


class TestReptiles(unittest.TestCase):
    def test_a_shell_is_worn_with_scutes_and_rim(self):
        """A cushion on the back of a toy that sits, its edge in sight all round behind it; a ball and a lying toy look out of
        one."""
        for st in ("chibi", "mochi", "loaf"):
            with self.subTest(style=st):
                spec, _ = _make("frog", st, [{"op": "shell", "scute": "black", "rim": "yellow"}])
                p = _part(spec, "shell")
                self.assertTrue(p)
                e = next(a for a in spec["assembly"] if a["part"] == "shell")
                self.assertEqual(bool(e.get("wear")), st != "chibi")
                toy = Toy(copy.deepcopy(spec))
                shell, body = (np.array(toy.inst[pid].box()) for pid in ("shell", e["on"]))          # (its corners)
                if st == "chibi":
                    self.assertGreater(shell[1, 0], body[1, 0] + 2.0)
                    self.assertLess(shell[:, 2].mean(), body[:, 2].mean())
                else:
                    self.assertGreater(shell[1, 1], body[1, 1])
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
        for pid in ("muzzle", "nostril", "frill", "horn", "horn_nose"):
            self.assertTrue(_part(spec, pid), pid)
        self.assertEqual(next(a for a in spec["assembly"] if a["part"] == "horn_nose")["on"], "muzzle")
        self.assertTrue([f for f in spec["face"] if f.get("on") == "muzzle" and f.get("colour") == "white"])

    def test_the_snout_is_under_the_eyes_and_the_horns_over_them(self):
        """On a head and on the faces whose rounds are rings about their middle: on those a snout sat on the forehead."""
        for st in ("chibi", "loaf", "sprawl", "flatface"):
            for kind in ("croc", "lizard", "hippo", "rhino"):
                with self.subTest(style=st, kind=kind):
                    spec, skipped = _make("dino", st, [{"op": "snout", "kind": kind}, {"op": "horns", "kind": "three"}])
                    self.assertEqual(skipped, [])
                    toy = Toy(copy.deepcopy(spec))
                    eye = _eye(toy, spec)
                    snout, horn, nose = (np.array(toy.inst[pid].box()) for pid in ("muzzle", "horn_L", "horn_nose"))
                    self.assertLess(snout[:, 1].mean(), eye[1] - 3.0)
                    self.assertLess(abs(snout[:, 0].mean()), 2.5)                   # (a chibi's head is tilted)
                    self.assertGreater(horn[0, 1], eye[1])
                    self.assertLess(abs(horn[:, 0].mean() - eye[0]), 7.0)
                    self.assertGreater(nose[1, 2], eye[2] + 3.0)

    def test_a_snout_fits_the_head_it_is_on(self):
        """The chain it starts from was made for a head of 60: round a finger puppet's of 24 it went half the way."""
        for st in ("chibi", "flatface", "puppet", "weighted"):
            for kind in ("croc", "hippo"):
                with self.subTest(style=st, kind=kind):
                    spec, _ = _make("dino", st, [{"op": "snout", "kind": kind}])
                    toy = Toy(copy.deepcopy(spec))
                    wide = [np.ptp(np.array(toy.inst[pid].box())[:, 0]) for pid in ("muzzle", face_host(spec))]
                    self.assertGreater(wide[0], 0.35 * wide[1])
                    self.assertLess(wide[0], 0.75 * wide[1])

    def test_the_tooth_of_an_ugly_face_goes_with_its_mouth(self):
        self.assertTrue([f for f in _make("cat", "ugly", [])[0]["face"] if str(f.get("id")).startswith("tooth")])
        for teeth in (False, True):
            spec, _ = _make("cat", "ugly", [{"op": "snout", "kind": "croc", "teeth": teeth}])
            self.assertEqual({f["on"] for f in spec["face"] if str(f.get("id")).startswith("tooth")}, {"muzzle"} if teeth else set())

    def test_a_frill_stands_round_the_head(self):
        """Sewn over it from side to side, it is seen from the front all round the crown. Along the flat top of a slice of
        toast it was torn to rags: the way out of a curve that is none was any way."""
        for st in ("chibi", "loaf", "flatface", "puppet", "food"):
            with self.subTest(style=st):
                spec, skipped = _make("dino", st, [{"op": "spines", "kind": "none"}, {"op": "frill", "colour": "pink", "edge": "red"}])
                self.assertEqual(skipped, [])
                toy = Toy(copy.deepcopy(spec))
                frill, head = toy.inst["frill"], np.array(toy.inst[face_host(spec)].box())
                V, flat = np.concatenate([m["V"] for m in toy.build(ku=3, kv=2) if m["name"] == "frill"]), frill.p.outline_local()
                self.assertGreater(V[:, 1].max(), head[1, 1] + 5.0)
                self.assertLess(abs(V[:, 0].max() + V[:, 0].min()), 6.0)
                self.assertGreater(np.ptp(V[:, 0]), (0.5 if st == "food" else 0.95) * np.ptp(head[:, 0]))
                self.assertLess(np.ptp(V[:, 0]), np.ptp(flat[:, 1]) + 4.0)
                if st == "food":
                    self.assertGreater(V[:, 1].min(), head[1, 1] - 8.0)

    def test_a_frill_leaves_what_is_far_behind_it_alone(self):
        """Up to half its width behind it counted as inside it: a saucer was folded up in front of the cup, 50 mm below the
        frill, and overalls hung open at the back."""
        for st, worn in (("inobject", "saucer"), ("clothes", "pants")):
            with self.subTest(style=st):
                spec, _ = _make("dino", st, [{"op": "spines", "kind": "none"}, {"op": "frill"}])
                bare = copy.deepcopy(spec)
                bare["assembly"] = [e for e in bare["assembly"] if e["part"] != "frill"]
                with_it, without = (Toy(s).inst[worn].samples()[0] for s in (spec, bare))
                self.assertLess(np.abs(with_it - without).max(), 0.5)

    def test_the_plates_of_a_stegosaurus_go_left_and_right_by_turns(self):
        """Each is turned between the side and the front: on edge they were thin horns from the front."""
        for st in ("chibi", "loaf", "realistic"):
            with self.subTest(style=st):
                spec, _ = _make("dino", st, [{"op": "spines", "kind": "plates", "colour": "orange"}])
                toy = Toy(copy.deepcopy(spec))
                row = [e for e in spec["assembly"] if re.fullmatch(r"plate\d+", str(e.get("name")))]
                self.assertGreaterEqual(len(row), 3)
                x = [toy.inst[e["name"]].origin[0] for e in row]
                self.assertTrue(all(a * b < 0 for a, b in zip(x, x[1:])), x)
                for e in row:
                    side, _, front = np.abs(np.array(e["front"]) / np.linalg.norm(e["front"]))
                    self.assertGreater(side, 0.5)
                    if e is row[0]:
                        self.assertGreater(front, 0.5)


class TestValidation(unittest.TestCase):
    def test_errors_name_the_choices(self):
        spec = starter.make("dino", "chibi")["spec"]
        cases = [({"op": "fish", "tail": "comet"}, "fish tail"), ({"op": "fish", "dorsal": "x"}, "fish dorsal"),
                 ({"op": "fish", "fin": "small"}, "fish takes"), ({"op": "spines", "kind": "fur"}, "spines kind"),
                 ({"op": "horns", "kind": "banana"}, "horns kind"), ({"op": "snout", "kind": "pig"}, "snout kind"),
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
