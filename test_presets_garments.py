"""Garments (sweater, hoodie, vest, collar charm), ears (inner on any ear, flop_triangle, lop), sculpted muzzles and
body / limb markings (stripes, spots): each builds with no flags, writes a checked RU / EN pattern and reads back
from the English text to the same toy.

    python -m unittest amikit.test_presets_garments
"""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import presets
from .toy import Toy
from .rounds import counts
from .pattern_text import write_patterns
from .reverse import to_spec
from .roundtrip import compare

YARN = {"weight": "DK", "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
COLOURS = {"ginger": "#d9822b", "cream": "#f3e2c3", "pink": "#f2a0a6", "yellow": "#f0c33c", "navy": "#2b3a67",
           "brown": "#5a3a22", "gold": "#e0b040", "teal": "#2f8c93", "white": "#ffffff", "red": "#c8423b",
           "nose": "#1f1b1a", "fawn": "#d8b58a", "black": "#222222", "mocha": "#7b4b36"}

# an upright sitting toy: body worked up from the floor, head on its last round, arms high, legs forward
UPRIGHT = {
    "name": "upright", "yarn": YARN, "colours": COLOURS,
    "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 10", "dec 6 to 24 every 2", "dec 6 to 12"],
         "colour": "ginger", "stuff": "firm"},
        {"id": "head", "preset": "cute_head", "max": 54, "colour": "ginger"},
        {"id": "ear", "preset": "ear", "kind": "pointed", "max": 16, "inner": "pink", "colour": "ginger"},
        {"id": "arm", "rounds": ["mr 6", "12", "even 8"], "colour": "ginger", "end": "open", "stuff": "light"},
        {"id": "leg", "rounds": ["mr 6", "12", "even 4"], "colour": "ginger", "end": "open", "stuff": "firm"},
    ],
    "assembly": [
        {"part": "body", "axis": [0, 1, 0]},
        {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 6},
        {"part": "ear", "on": "head", "at": {"round": 7, "az": 45}, "dir": [0.5, 1, 0.1], "mirror": True, "sink": 1},
        {"part": "arm", "on": "body", "at": {"round": 16, "az": 60}, "dir": [0.35, -0.8, 0.45], "mirror": True},
        {"part": "leg", "on": "body", "at": {"round": 4, "az": 30}, "dir": [0.25, -0.3, 1], "mirror": True},
    ],
    "face": [
        {"type": "safety_eye", "on": "head", "at": {"round": 12, "az": 26}, "size_mm": 10, "mirror": True, "id": "eye"},
    ],
}

# a horizontal loaf (a long dog): body along +z from the rump, the head sewn on top of its front half
LOAF = {
    "name": "loaf", "yarn": YARN, "colours": COLOURS,
    "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 24", "dec 6 to 6"], "colour": "mocha",
         "stuff": "firm", "flatten": 0.22},
        {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 5", "dec 6 to 48 every 2",
                                  "dec 6 to 6"], "colour": "mocha", "stuff": "firm"},
        {"id": "paw", "rounds": ["mr 6", "12", "15", "even 1", "12"], "colour": "cream", "end": "open",
         "stuff": "firm"},
        {"id": "leg", "rounds": ["mr 6", "12", "even 7"], "colour": "cream", "end": "open", "stuff": "firm"},
    ],
    "assembly": [
        {"part": "body", "axis": [0, 0, 1]},
        {"part": "head", "on": "body", "at": {"round": 28, "az": 0}, "attach": "end", "dir": [0, 1, 0.3],
         "sink": 10, "sink_dir": "axis"},
        {"part": "leg", "name": "front_leg", "on": "body", "at": {"round": 27, "az": 140}, "dir": [0.35, -1, 0.15],
         "mirror": True},
        {"part": "paw", "name": "hind_paw", "on": "body", "at": {"round": 7, "az": 140}, "dir": [0.3, -1, -0.2],
         "mirror": True},
    ],
    "face": [
        {"type": "safety_eye", "on": "head", "at": {"round": 14, "az": 26}, "size_mm": 12, "mirror": True,
         "id": "eye"},
    ],
}


def _with(base, parts=(), entries=(), drop=(), name=None):
    s = copy.deepcopy(base)
    s["name"] = name or s["name"]
    s["parts"] = [p for p in s["parts"] if p["id"] not in drop] + [copy.deepcopy(p) for p in parts]
    s["assembly"] = [e for e in s["assembly"] if e["part"] not in drop] + [copy.deepcopy(e) for e in entries]
    return s


def _flags(toy):
    return [f for f in toy.flags if not f.startswith("ground")]


class _RoundTrip:
    """Build, check the written pattern (RU + EN, arithmetic), read the English text back and compare."""

    def roundtrip(self, spec):
        toy = Toy(spec)
        toy.build(ku=2, kv=2)
        self.assertEqual(_flags(toy), [], spec["name"])
        with tempfile.TemporaryDirectory() as d:
            model = write_patterns(toy, d)
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        for p in model["parts"]:
            self.assertEqual(p["check"] + p.get("self_check", []), [], p["id"])
        spec2, _ = to_spec(en)
        res, _, _ = compare(spec, spec2)
        self.assertTrue(res["counts_ok"], res)
        self.assertTrue(res["colours_ok"], res)
        self.assertLess(res["max_mm"], 3.0, res)
        return toy, en, ru


class GarmentTests(_RoundTrip, unittest.TestCase):
    def test_sweater_on_loaf_with_stripes_and_turtleneck(self):
        spec = _with(LOAF, [{"id": "sweater", "preset": "sweater", "colour": "red", "collar": "turtle",
                             "sleeves": True, "hem_rib": True,
                             "stripes": [{"colour": "cream", "every": 4, "width": 1}]}],
                     [{"part": "sweater", "on": "body"}], name="loaf_sweater")
        ex = presets.expand(spec, keep=())
        sw = next(p for p in ex["parts"] if p["id"] == "sweater")
        e = next(e for e in ex["assembly"] if e["part"] == "sweater")
        # a tube along the lying body (worked from the hem toward the chest), never closed over a pole
        self.assertEqual(e["dir"], [0.0, 0.0, 1.0])
        self.assertTrue(e["around"])
        self.assertTrue(sw["rounds"][0].startswith("ring "))
        self.assertTrue(sw["rounds"][1].startswith("rib "))
        self.assertGreaterEqual(min(int(s.split()[-1]) for s in sw["rounds"]), int(0.6 * 42))
        self.assertTrue(any("stripes" in z for z in sw["colours"]))
        # the turtleneck goes round the head's base, not round the lying body's chest end
        nk = next(e for e in ex["assembly"] if e["part"] == "sweater_neck")
        self.assertEqual(nk["on"], "head")
        self.assertIn("x3", next(p for p in ex["parts"] if p["id"] == "sweater_neck")["rounds"][1])
        # sleeves on the front legs only (pointing down, on the front half)
        sl = [e for e in ex["assembly"] if e["part"] == "sweater_sleeve"]
        self.assertEqual([e["on"] for e in sl], ["front_leg"])
        self.assertTrue(sl[0]["mirror"])
        toy, en, ru = self.roundtrip(spec)
        # the sweater lies on the body: none of it inside it
        body, sw_i = toy.inst["body"], toy.inst["sweater"]
        P, _, _ = sw_i.samples(per_round=2, per_stitch=1.0)
        sd, _, _ = body.signed_distance(P)
        self.assertGreater(float(np.percentile(sd, 10)), 0.0)
        self.assertIn("(ribbing)", en)
        self.assertIn("(резинка)", ru)

    def test_open_front_hoodie_with_hood_and_sleeves_on_upright_body(self):
        spec = _with(UPRIGHT, [{"id": "hoodie", "preset": "hoodie", "colour": "yellow", "hood": True,
                                "open_front": True, "sleeves": True, "buttons": 3, "button_colour": "brown",
                                "trim_colour": "white"}],
                     [{"part": "hoodie", "on": "body"}], name="up_hoodie")
        ex = presets.expand(spec, keep=())
        hd = next(p for p in ex["parts"] if p["id"] == "hoodie")
        self.assertEqual(hd["opening"]["from"], 1)                  # turned rows from round 2: the open front
        self.assertGreaterEqual(hd["opening"]["stitches"], 4)
        self.assertEqual(hd["layer"], "clothing")
        ids = {p["id"] for p in ex["parts"]}
        self.assertTrue({"hoodie_hood", "hoodie_sleeve"} <= ids)
        hood_e = next(e for e in ex["assembly"] if e["part"] == "hoodie_hood")
        self.assertEqual(hood_e["at"]["az"], 180)                   # sewn along the back of the neckline
        self.assertEqual(sum(1 for f in ex["face"] if f["id"].startswith("hoodie_button")), 3)
        toy, en, ru = self.roundtrip(spec)
        self.assertIn("the open front", en)
        self.assertIn("распашной перёд", ru)
        # the lowered hood lies behind the head, not over it
        head, hood = toy.inst["head"], toy.inst["hoodie_hood"]
        P, _, _ = hood.samples(per_round=2, per_stitch=1.0)
        self.assertLess(float(np.mean(P[:, 2])), float(head.origin[2]))

    def test_vest_with_trim_straps_and_heart_charm(self):
        spec = _with(UPRIGHT, [{"id": "vest", "preset": "vest", "colour": "navy", "trim_colour": "white",
                                "straps": True, "charm": {"kind": "heart", "colour": "pink", "accent": "white"}}],
                     [{"part": "vest", "on": "body"}], name="up_vest")
        ex = presets.expand(spec, keep=())
        v = next(p for p in ex["parts"] if p["id"] == "vest")
        n = len(presets.expand_rounds(v["rounds"]))
        trims = [z["rounds"] for z in v["colours"] if z.get("colour") == "white"]
        self.assertIn([n, n], trims)                                # the top round in the trim colour
        self.assertIn([1, 1], trims)                                # ... and the hem
        self.assertFalse(any(p["id"] == "vest_sleeve" for p in ex["parts"]))
        ch = next(p for p in ex["parts"] if p["id"] == "vest_charm")
        self.assertEqual(ch["motif"]["kind"], "heart")
        ce = next(e for e in ex["assembly"] if e["part"] == "vest_charm")
        self.assertEqual((ce["on"], ce["at"]["az"]), ("vest", 0.0))
        self.assertTrue(any(f["id"] == "vest_strap" for f in ex["face"]))
        self.roundtrip(spec)

    def test_collar_with_bell_hangs_below_its_front_edge(self):
        spec = _with(UPRIGHT, [{"id": "collar", "preset": "collar", "ring": 30, "rows": 1, "colour": "teal",
                                "charm": {"kind": "bell", "colour": "gold"}}],
                     [{"part": "collar", "on": "body", "at": {"round": "end"}}], name="up_collar")
        toy, en, ru = self.roundtrip(spec)
        bell, col = toy.inst["collar_charm"], toy.inst["collar"]
        Pc, _, _ = col.samples(per_round=2, per_stitch=1.0)
        # at the front (az 0), below the collar's lower edge, outside the neck
        self.assertGreater(float(bell.origin[2]), float(np.percentile(Pc[:, 2], 90)) - 2.0)
        self.assertLess(float(bell.origin[1]), float(Pc[:, 1].max()))
        self.assertGreater(float(toy.inst["body"].signed_distance(bell.origin[None])[0][0]), 0.0)

    def test_the_top_edge_of_a_collar_lies_on_the_neck(self):
        ths = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        for rows in (1, 2, 3):
            spec = _with(UPRIGHT, [{"id": "collar", "preset": "collar", "ring": 30, "rows": rows, "colour": "teal"}],
                         [{"part": "collar", "on": "body", "at": {"round": "end"}}], name="up_collar")
            toy = Toy(spec)
            far = [float(np.median(np.min([toy.inst[o].signed_distance(toy.inst["collar"].base(np.full(96, t), ths))[0]
                                           for o in ("body", "head")], axis=0))) for t in (0.5, 1.0)]
            self.assertLess(far[0], far[1] + 0.1, rows)             # (it stood off the neck like the rim of a funnel)

    def test_a_garment_that_names_no_colour_is_all_of_one(self):
        for kind in ("bandana", "scarf", "pinafore", "sweater", "hoodie", "vest", "collar"):
            with self.subTest(kind=kind):
                toy = Toy(_with(UPRIGHT, [{"id": "wear", "preset": kind}], [{"part": "wear", "on": "body"}]))
                self.assertFalse([f for f in toy.flags if "colour" in f])
                mine = {p.get("colour") for p in toy.spec["parts"] if p["id"].startswith("wear")}
                self.assertEqual(mine, {"pink" if kind == "pinafore" else "red"})

    def test_collar_on_loaf_goes_round_the_head(self):
        spec = _with(LOAF, [{"id": "collar", "preset": "collar", "ring": 36, "rows": 1, "colour": "teal",
                             "charm": {"kind": "tag", "colour": "gold"}}],
                     [{"part": "collar", "on": "body", "at": {"round": "end"}}], name="loaf_collar")
        ex = presets.expand(spec, keep=())
        self.assertEqual(next(e for e in ex["assembly"] if e["part"] == "collar")["on"], "head")
        self.roundtrip(spec)

    def test_garments_follow_a_root_turned_with_front(self):
        # a sitting pet whose root entry turns az 0 to the back: the hood still lies behind the head,
        # the vest bell and the straps still sit on the chest, in the same place as without `front`
        for name, part, key in (("up_hoodie", {"id": "hoodie", "preset": "hoodie", "colour": "yellow", "hood": True},
                                 "hoodie_hood"),
                                ("up_vest", {"id": "vest", "preset": "vest", "colour": "navy", "straps": True,
                                             "charm": {"kind": "bell", "colour": "gold"}}, "vest_charm")):
            where = []
            for fr in (None, [0, 0, -1]):
                spec = _with(UPRIGHT, [part], [{"part": part["id"], "on": "body"}], name=name)
                if fr:
                    spec["assembly"][0]["front"] = fr
                toy = Toy(spec)
                toy.build(ku=2, kv=2)
                where.append(np.asarray(toy.inst[key].origin, float))
            self.assertLess(float(np.linalg.norm(where[0] - where[1])), 1.0, name)
            if key == "hoodie_hood":
                self.assertLess(float(where[1][2]), 0.0)
            else:
                self.assertGreater(float(where[1][2]), 0.0)
        spec = _with(UPRIGHT, [{"id": "hoodie", "preset": "hoodie", "colour": "yellow", "hood": True}],
                     [{"part": "hoodie", "on": "body"}], name="up_hoodie_front")
        spec["assembly"][0]["front"] = [0, 0, -1]
        ex = presets.expand(spec, keep=())
        self.assertEqual(next(e for e in ex["assembly"] if e["part"] == "hoodie_hood")["at"]["az"], 0.0)
        self.roundtrip(spec)

    def test_garment_presets_survive_an_edit_as_one_preset(self):
        for kind in ("sweater", "hoodie", "vest"):
            self.assertIn(kind, presets.COMPOSITE_PRESETS)
        self.assertEqual(set(presets.CAPS["garments"]), {"sweater", "hoodie", "vest"})


class EarMuzzleTests(_RoundTrip, unittest.TestCase):
    def test_flop_triangle_ear_folds_down_against_the_cheek(self):
        spec = _with(UPRIGHT, [{"id": "ear", "preset": "ear", "kind": "flop_triangle", "colour": "black"}],
                     [{"part": "ear", "on": "head", "mirror": True}], drop=("ear",), name="flop")
        ex = presets.expand(spec, keep=())
        ear = next(p for p in ex["parts"] if p["id"] == "ear")
        self.assertEqual(ear["rounds"][0], "mr 4")
        self.assertTrue(ear["bend"]["drape"])
        e = next(e for e in ex["assembly"] if e["part"] == "ear")
        self.assertEqual(e["at"]["az"], presets.FLOP_AT[1])
        self.assertGreater(e["dir"][1], 0)                          # sewn standing up off the temple ...
        toy, _, _ = self.roundtrip(spec)
        i = toy.inst["ear_L"]
        ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        seam = i.base(np.full_like(ths, float(i.p.M)), ths).mean(0)
        tip = i.base(np.zeros_like(ths), ths).mean(0)
        self.assertLess(tip[1], seam[1])                            # ... its flap folded down below the seam
        self.assertGreater(tip[0], 0)                               # on the toy's left side, by the cheek

    def test_folded_ears_stand_up_and_are_a_pair(self):
        """Both ears of a pug or a boxer stand off the head and fold over the same way, each the other's mirror image, also
        on a head that leans to one side."""
        from . import starter
        for species, style in (("boxer", "chibi"), ("pug", "loaf"), ("pug", "classic")):
            with self.subTest(toy=f"{species} {style}"):
                toy = Toy(starter.make(species, style)["spec"])
                left, right = (toy.inst[f"ear_{side}"] for side in "LR")
                t, th = np.meshgrid(np.linspace(0.5, left.p.M - 0.5, 9), np.linspace(0, 2 * np.pi, 24, endpoint=False))
                a, b = left.base(t, th).reshape(-1, 3), (right.base(t, -th) * [-1.0, 1.0, 1.0]).reshape(-1, 3)
                a, b = a - a.mean(0), b - b.mean(0)
                u, _, v = np.linalg.svd(b.T @ a)                          # (as they lie, whichever way the head leans)
                turn = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ v))]) @ v
                self.assertLess(float(np.linalg.norm(b @ turn - a, axis=1).max()), 2.5)
                t, th = np.meshgrid(np.linspace(0.0, left.p.M, 30), np.linspace(0, 2 * np.pi, 16, endpoint=False))
                height = left.base(t, th)[..., 1].mean(0)                 # of its middle, from its tip to its seam
                self.assertGreater(float(height.max()), float(height[-1]) + 1.0)                # (up from its seam ...
                self.assertLess(float(height[0]), float(height.max()) - 5.0)                    # ... and over)

    def test_inner_on_an_ear_written_round_by_round(self):
        ear = {"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 2"], "soft": "ear",
               "spoon": 0.5, "end": "open", "stuff": "light", "colour": "ginger", "inner": "pink"}
        spec = _with(UPRIGHT, [ear], drop=("ear",), name="upright_inner")
        spec["assembly"].insert(2, {"part": "ear", "on": "head", "at": {"round": 7, "az": 45},
                                    "dir": [0.5, 1, 0.1], "mirror": True, "sink": 1})
        ex = presets.expand(spec, keep=())
        p = next(q for q in ex["parts"] if q["id"] == "ear")
        self.assertNotIn("inner", p)
        self.assertEqual(p["colours"][0], {"inner": True, "colour": "pink"})
        toy, _, _ = self.roundtrip(spec)
        chart = toy.chart(toy.inst["ear_L"])
        self.assertGreater(sum(c == "pink" for r in chart for c in r), 6)
        # the upright preset with `inner` too
        spec2 = _with(UPRIGHT, [{"id": "ear", "preset": "ear", "kind": "upright", "max": 18, "inner": "pink",
                                 "colour": "ginger"}], drop=("ear",), name="upright_preset")
        spec2["assembly"].insert(2, {"part": "ear", "on": "head", "at": {"round": 7, "az": 45},
                                     "dir": [0.5, 1, 0.1], "mirror": True})
        ex2 = presets.expand(spec2, keep=())
        self.assertTrue(any(z.get("inner") for z in next(q for q in ex2["parts"] if q["id"] == "ear")["colours"]))

    def test_lop_ear_is_a_slim_paddle(self):
        self.assertLessEqual(presets.EAR_MAX_REL["lop"], 0.32)
        spec = _with(UPRIGHT, [{"id": "ear", "preset": "ear", "kind": "lop", "inner": "pink", "colour": "ginger"}],
                     [{"part": "ear", "on": "head", "at": {"round": 6, "az": 70}, "mirror": True}], drop=("ear",),
                     name="lop")
        toy, _, _ = self.roundtrip(spec)
        ear, head = toy.inst["ear_L"], toy.inst["head"]
        P, _, _ = ear.samples(per_round=2, per_stitch=1.0)
        # hangs beside the cheek: its inner edge stays outside the eyes (the eyes at az 26 of the head)
        eye_x = float(head.point(12, 26)[0][0])
        self.assertGreater(float(np.percentile(P[:, 0], 5)), eye_x)

    def test_short_jowl_muzzle_is_sculpted_volume(self):
        spec = _with(UPRIGHT, [{"id": "muzzle", "preset": "muzzle", "kind": "short_jowl", "colour": "black"}],
                     [{"part": "muzzle", "on": "head", "at": {"round": 15.5, "az": 0}}], name="pug")
        spec["face"].append({"type": "safety_nose", "on": "muzzle", "at": {"round": 1.5, "az": 0},
                             "size_mm": [8, 6], "colour": "nose", "id": "nose"})
        ex = presets.expand(spec, keep=())
        m = next(p for p in ex["parts"] if p["id"] == "muzzle")
        kinds = [s["kind"] for s in m["sculpt"]]
        self.assertIn("jowl", kinds)                                # two cheek lobes (mirror) ...
        self.assertIn("indent", kinds)                              # ... a groove between them
        self.assertIn("muzzle", kinds)                              # ... a puff over the nose bridge
        self.assertTrue(m["rounds"][0].startswith("ch "))           # an oval start: wider than tall
        snout = presets.expand(_with(UPRIGHT, [{"id": "muzzle", "preset": "muzzle"}],
                                     [{"part": "muzzle", "on": "head", "at": {"round": 15.5, "az": 0}}]),
                               keep=())
        sn = next(p for p in snout["parts"] if p["id"] == "muzzle")
        # wider than tall (a longer foundation chain) and shorter than the default snout
        self.assertGreater(int(m["rounds"][0].split()[1]), int(sn["rounds"][0].split()[1]))
        self.assertLessEqual(len(counts(m["rounds"])), len(counts(sn["rounds"])))
        self.assertNotIn("sculpt", sn)
        self.roundtrip(spec)
        cat = presets.expand(_with(UPRIGHT, [{"id": "muzzle", "preset": "muzzle", "kind": "cat_cheeks",
                                              "split_cheeks": False}],
                                   [{"part": "muzzle", "on": "head", "at": {"round": 15.5, "az": 0}}]), keep=())
        self.assertNotIn("sculpt", next(p for p in cat["parts"] if p["id"] == "muzzle"))
        with self.assertRaises(ValueError):
            presets.expand(_with(UPRIGHT, [{"id": "muzzle", "preset": "muzzle", "kind": "beak"}],
                                 [{"part": "muzzle", "on": "head", "at": {"round": 15.5, "az": 0}}]), keep=())


class MarkingTests(_RoundTrip, unittest.TestCase):
    def test_dorsal_stripes_and_limb_spots(self):
        spec = _with(UPRIGHT, name="markings")
        body = next(p for p in spec["parts"] if p["id"] == "body")
        body["colours"] = [{"stripes": {"every": 3, "width": 1, "rounds": [8, 22], "az": [120, 240]},
                            "colour": "brown"}]
        leg = next(p for p in spec["parts"] if p["id"] == "leg")
        leg["colours"] = [{"spots": [[4, 0, 1.6, 40], [2, 120, 1.2, 35]], "colour": "brown"}]
        toy, en, ru = self.roundtrip(spec)
        ch = toy.chart(toy.inst["body"])
        stripe_rounds = [i + 1 for i, r in enumerate(ch) if "brown" in r]
        self.assertEqual(stripe_rounds, list(range(8, 23, 3)))
        # only across the back (az 120..240): the front of a striped round stays in the body colour
        r8 = ch[7]
        self.assertLess(r8.count("brown"), 0.45 * len(r8))
        self.assertGreater(r8.count("brown"), 0.2 * len(r8))
        legs = [toy.chart(toy.inst[n]) for n in ("leg_L", "leg_R")]
        for c in legs:
            self.assertGreater(sum(x == "brown" for r in c for x in r), 3)
        # a mirrored pair: the spot at az 120 is on the outer side of each copy
        self.assertEqual(sum(x == "brown" for r in legs[0] for x in r), sum(x == "brown" for r in legs[1] for x in r))

    def test_root_front_survives_the_written_pattern(self):
        # az 0 turned to the back of a sitting pet; dorsal stripes keep their side through the text
        spec = _with(UPRIGHT, name="front_stripes")
        spec["assembly"][0]["front"] = [0, 0, -1]
        body = next(p for p in spec["parts"] if p["id"] == "body")
        body["colours"] = [{"stripes": {"every": 3, "width": 1, "rounds": [8, 22], "az": [-105, 105]},
                            "colour": "brown"}]
        toy, en, ru = self.roundtrip(spec)
        self.assertIn("round-start line faces", en)
        self.assertIn("линия начала ряда смотрит", ru)
        spec2, _ = to_spec(en)
        root = next(e for e in spec2["assembly"] if "on" not in e)
        self.assertEqual([round(float(x)) for x in root["front"]], [0, 0, -1])

    def test_stripe_and_spot_masks(self):
        from .toy import stripe_mask, spot_mask
        az = np.linspace(-180, 180, 36, endpoint=False)
        st = {"every": 4, "width": 2, "rounds": [3, 20]}
        on = [i for i in range(1, 25) if stripe_mask(st, i, az, 24).all()]
        self.assertEqual(on, [3, 4, 7, 8, 11, 12, 15, 16, 19, 20])
        part = stripe_mask(dict(st, az=[-30, 30]), 3, az, 24)
        self.assertTrue(0 < part.sum() < 10)
        sp = spot_mask([[5, 90, 1.0, 30]], 5, az)
        self.assertTrue(sp.any() and not sp[np.abs(az) < 45].any())


if __name__ == "__main__":
    unittest.main()
