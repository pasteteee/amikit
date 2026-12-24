"""Reverse generation: written pattern -> spec -> 3D.

    python -m unittest amikit.test_reverse
"""
import json
import tempfile
import unittest
from pathlib import Path

from .reverse import parse_round, to_spec, round_label, build_toy
from .roundtrip import compare
from .toy import Toy
from .pattern_text import write_patterns

HERE = Path(__file__).parent

ROUNDS = [  # (text after the label, previous count, stitches made)
    ("2 sc in each st around", 6, 12), ("sc in each st around", 12, 12),
    ("(2 sc in next st, sc in next st) six times", 12, 18), ("inc in all 6 st", 6, 12),
    ("sc in next 6 st, (sc in next st, dec) repeat 6 times, sc in next 6 st", 30, 24), ("dec 6 times", 12, 6),
    ("(Sc in next 7 sts, sc2tog) rep 6 times", 54, 48), ("Sc in next 6 sts, sc2tog, sc in next 6 sts", 14, 13),
    ("(invdec, sc in next 2 st) six times", 24, 18), ("sc in all 54 st", 54, 54),
    ("Work 2 sc in each st around", 6, 12), ("inc ×6", 6, 12), ("(3 sc, inc) ×6", 24, 30),
    ("1 sc, (inc, 2 sc) ×5, inc, 1 sc", 18, 24), ("start 6 sc in a magic ring (6)", None, 6),
    ("Start 6 sc in a magic ring [6]", None, 6), ("6 sc in magic ring. (6 st)", None, 6),
    ("sc in each st around. (12 st). Stuff body firmly through hole.", 12, 12),
    ("*sc 2, inc* x6 (24)", 18, 24), ("*sc 2, inc; rep from * 5 more times (24)", 18, 24),
    ("(sc, inc) around (18)", 12, 18), ("BLO sc around (24)", 24, 24), ("6 сбн в КА (6)", None, 6),
    ("(1 сбн, пр) ×6 (18)", 12, 18),
]


class ReverseTests(unittest.TestCase):
    def test_round_grammar(self):
        for text, prev, want in ROUNDS:
            r = parse_round(text, prev)
            self.assertEqual(r["n"], want, text)
            self.assertEqual(r["notes"], [], text)

    def test_colour_runs(self):
        r = parse_round("[white] 7 sc, dec, 7 sc [orange] dec, 7 sc, dec, 7 sc, dec, 1 sc [white] 6 sc, dec, 7 sc, dec", 54)
        self.assertEqual(r["runs"], [["white", 15], ["orange", 18], ["white", 15]])
        r = parse_round("2 sc in orange, 15 sc in white, 20 sc in orange, 14 sc in white, 3 sc in orange", 54)
        self.assertEqual(sum(k for _, k in r["runs"]), 54)

    def test_labels(self):
        self.assertEqual(round_label("Rnd 14 – 15: sc in all 66 st (66)")[:2], (14, 15))
        self.assertEqual(round_label("10-20: Sc in each st around")[:2], (10, 20))
        self.assertEqual(round_label("R7–14: 48 sc (48) — 8 rounds")[:2], (7, 14))
        self.assertIsNone(round_label("1. **Body** is the base"))

    def test_round_trip_exact(self):
        """Our written pattern carries everything that shapes the toy: rebuilt within a yarn's thickness."""
        for name in ("fox", "black_cat"):
            spec = json.loads((HERE / "toys" / f"{name}.json").read_text(encoding="utf-8-sig"))
            toy = Toy(spec)
            with tempfile.TemporaryDirectory() as d:
                write_patterns(toy, d)
                text = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            spec2, _ = to_spec(text)
            res, _, _ = compare(spec, spec2)
            self.assertTrue(res["counts_ok"], name)
            self.assertLess(res["max_mm"], 2.0, f"{name}: {res['max_mm']} mm")

    # ---- what the text must carry (no geometry comparison: these read the text and the reader's spec) ----
    BASE = {
        "name": "honesty", "yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 3.8, "round_mm": 3.4,
                                    "thickness_mm": 1.8},
        "colours": {"main": "#f3ddb8", "suit": "#9eb394", "dark": "#6b3a25"},
        "parts": [
            {"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 10", "dec 6 to 30"], "colour": "main",
             "end": "open", "stuff": "firm", "name_en": "Body", "name_ru": "Тело"},
            {"id": "arm", "rounds": ["mr 6", "12", "18", "even 5", "15", "even 1"], "colour": "main", "end": "open",
             "stuff": "light", "name_en": "Arm", "name_ru": "Ручка"},
        ],
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "arm", "on": "body", "at": {"round": 18.5, "az": 80}, "dir": [0.75, -0.65, 0.12],
             "mirror": True},
        ],
        "face": [],
    }

    def _texts(self, spec):
        with tempfile.TemporaryDirectory() as d:          # (write_patterns: the spec's own piece names are used)
            write_patterns(Toy(spec), d)
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        return en, ru, to_spec(en)[0]

    def _spec(self, parts=(), assembly=(), face=()):
        s = json.loads(json.dumps(self.BASE))
        s["parts"] += list(parts); s["assembly"] += list(assembly); s["face"] += list(face)
        return s

    def test_a_shallow_bandana_bib_is_written_and_read_back(self):
        """`bib_depth`: a bib shallower than half its width decreases two stitches an end (sc3tog): the text says
        so row by row and the reader makes the same triangle."""
        spec = json.loads(json.dumps(self.BASE))
        spec["colours"]["scarf"] = "#84b1d2"
        spec["parts"].append({"id": "bandana", "preset": "bandana", "colour": "scarf", "bib_width": 18,
                              "bib_depth": 6, "tie": False})
        spec["assembly"].append({"part": "bandana", "on": "body", "at": {"round": "end"}})
        en, _ru, back = self._texts(spec)
        mine = next(p for p in Toy(spec).spec["parts"] if p["id"] == "bandana_bib")
        theirs = next(p for p in back["parts"] if p.get("motif", {}).get("kind") == "triangle")
        self.assertEqual(mine["motif"]["rows"], 6)
        from .motif import gen_rows
        self.assertEqual([r["n"] for r in gen_rows(theirs["motif"])], [r["n"] for r in gen_rows(mine["motif"])])
        self.assertLessEqual(len(gen_rows(mine["motif"])), 7)

    def test_piece_around_each_of_a_pair_is_made_twice(self):
        """A sleeve put around each arm: the step says 2 in both languages and the reader rebuilds both."""
        spec = self._spec(
            parts=[{"id": "sleeve", "rounds": ["ring 18", "even 3"], "colour": "suit", "end": "open",
                    "stuff": "none", "name_en": "Sleeve", "name_ru": "Рукав"}],
            assembly=[{"part": "sleeve", "on": "arm", "at": {"round": "end"}, "around": True, "mirror": True}])
        en, ru, spec2 = self._texts(spec)
        step_en = next(l for l in en.splitlines() if "**Sleeve →" in l)
        step_ru = next(l for l in ru.splitlines() if l[:1].isdigit() and "Наденьте" in l)
        self.assertIn("(2 — one on each", step_en)
        self.assertIn("(2 шт.", step_ru)
        e = next(e for e in spec2["assembly"] if e.get("around"))
        self.assertTrue(e.get("mirror"))
        self.assertEqual(len(build_toy(spec2).inst), len(Toy(spec).inst))

    def test_the_second_side_of_a_pair_may_differ_from_round_1_on(self):
        """The patch on the tip of one paw only: "for the right piece these rounds differ in colour: R1 ...". The reader took
        that round 1 for the start of one more piece."""
        spec = self._spec()
        next(p for p in spec["parts"] if p["id"] == "arm")["colours"] = [
            {"rounds": [1, 3], "az": [-60, 60], "colour": "dark", "side": "R"}]
        en, _, back = self._texts(spec)
        self.assertIn("For the right piece", en)
        self.assertEqual([p["id"] for p in back["parts"]], [p["id"] for p in spec["parts"]])
        self.assertTrue(compare(spec, back)[0]["counts_ok"])

    def test_band_with_a_muzzle_sewn_over_it_is_written_and_read_back(self):
        """`under`: a band round a ball toy goes on before the muzzle, which is sewn on over it. Both texts say so
        and the reader puts the key back; the band is laid round the body but not out of the muzzle."""
        spec = self._spec(
            parts=[{"id": "muzzle", "rounds": ["ch 3", "8", "14", "even 1"], "colour": "dark", "end": "open",
                    "stuff": "light", "name_en": "Muzzle", "name_ru": "Мордочка"},
                   {"id": "band", "rounds": ["ring 48", "even 1"], "colour": "suit", "end": "open", "stuff": "none",
                    "name_en": "Band", "name_ru": "Ободок"}],
            assembly=[{"part": "band", "on": "body", "at": {"round": 11}, "around": True, "under": ["muzzle"]},
                      {"part": "muzzle", "on": "body", "at": {"round": 12, "az": 0}}])
        en, ru, spec2 = self._texts(spec)
        self.assertIn("Put it on before you sew on the Muzzle: sew it on over the band.", en)
        self.assertIn("Наденьте его до того, как пришить мордочку: её пришивают поверх ободка.", ru)
        e = next(e for e in spec2["assembly"] if e.get("around"))
        self.assertEqual(e.get("under"), ["muzzle"])
        toy = Toy(spec)
        self.assertEqual(toy._sewn_over("band"), {"muzzle"})

    def test_numbered_copy_of_a_piece_named_with_a_bracket(self):
        """'Spike (small) (no. 2)' is copy no. 2 of the piece 'Spike (small)', not of the piece 'Spike'."""
        spike = {"colour": "main", "end": "open", "stuff": "light"}
        spec = self._spec(
            parts=[{**spike, "id": "spike", "rounds": ["mr 4", "6", "8", "even 1"], "name_en": "Spike",
                    "name_ru": "Шип"},
                   {**spike, "id": "spike_small", "rounds": ["mr 4", "6", "8"], "name_en": "Spike (small)",
                    "name_ru": "Шип (малый)"}],
            assembly=[{"part": "spike", "name": f"spike_{i}", "on": "body", "at": {"round": r, "az": 180},
                       "dir": [0, 0, -1]} for i, r in ((1, 14), (2, 11))]
                     + [{"part": "spike_small", "name": f"spike_s{i}", "on": "body", "at": {"round": r, "az": 180},
                         "dir": [0, 0, -1]} for i, r in ((1, 8), (2, 5))])
        ta, tb = Toy(spec), build_toy(self._texts(spec)[2])
        self.assertEqual([i.p.counts for i in ta.inst.values()], [i.p.counts for i in tb.inst.values()])

    def test_seat_of_an_open_rim_is_written_when_it_is_not_the_default(self):
        """`seat` moves the piece by millimetres: the pattern says it, the reader gives it back; a default seat
        adds no words."""
        ear = {"id": "nub", "rounds": ["mr 6", "12", "even 3"], "colour": "main", "end": "open", "stuff": "light",
               "name_en": "Nub", "name_ru": "Шишка"}
        at = {"part": "nub", "on": "body", "at": {"round": 12, "az": 0}, "dir": [0, 0, 1]}
        en, ru, spec2 = self._texts(self._spec(parts=[ear], assembly=[{**at, "seat": "curve"}]))
        self.assertIn("Seat it deep, following the curve of the Body", en)
        self.assertIn("Посадите деталь глубоко, по изгибу", ru)
        self.assertEqual(next(e for e in spec2["assembly"] if e["part"] == "nub").get("seat"), "curve")
        for e in ({**at}, {**at, "seat": "mid"}):          # ('mid' is what these rounds give anyway)
            en, ru, spec2 = self._texts(self._spec(parts=[ear], assembly=[e]))
            self.assertNotIn("Seat it", en)
            self.assertNotIn("Посадите деталь", ru)
            self.assertNotIn("seat", next(x for x in spec2["assembly"] if x["part"] == "nub"))

    def test_flat_strap_keeps_its_width(self):
        """A strap of sc rows is a band: its written width comes back (a chain cord has none)."""
        pts = [[8, 30], [12, 40], [16, 60]]
        band = {"id": "strap", "type": "strap", "on": "body", "points": pts, "colour": "suit", "thickness_mm": 2.4,
                "width_mm": 8.0}
        _, _, spec2 = self._texts(self._spec(face=[band]))
        self.assertEqual(next(f for f in spec2["face"] if f["type"] == "strap").get("width_mm"), 8.0)
        cord = {k: v for k, v in band.items() if k != "width_mm"}
        _, _, spec2 = self._texts(self._spec(face=[cord]))
        self.assertNotIn("width_mm", next(f for f in spec2["face"] if f["type"] == "strap"))

    def test_oval_blush_is_wider_than_tall_and_comes_back_from_the_text(self):
        """`size_mm: [width, height]` is an oval rubbed in round the piece: the tint is that much wider than tall,
        both patterns give the two sizes and the reader returns them; one number stays a round blush."""
        import numpy as np
        at = {"type": "blush", "on": "body", "at": {"round": 10, "az": 0}, "colour": "suit", "strength": 1.0}

        def extent(size):
            spec = self._spec(face=[{**at, "size_mm": size}])
            a = next(m for m in Toy(spec).build(ku=4, kv=3) if m["name"] == "body")
            b = next(m for m in Toy(self._spec()).build(ku=4, kv=3) if m["name"] == "body")
            w = np.linalg.norm(a["C"] - b["C"], axis=1)
            P = a["V"][w >= 0.5 * w.max()]
            return float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1]))          # (az 0 faces +z: x is round, y is up)
        wide, tall = extent([18, 9])
        self.assertGreater(wide, 1.6 * tall)
        rw, rt = extent(12)
        self.assertLess(abs(rw - rt), 3.5)                                   # (within a stitch)
        en, ru, spec2 = self._texts(self._spec(face=[{**at, "size_mm": [18, 9]}]))
        self.assertIn("about 18 mm wide and 9 mm tall", en)
        self.assertIn("18 мм в ширину и 9 мм в высоту", ru)
        self.assertEqual(next(f for f in spec2["face"] if f["type"] == "blush")["size_mm"], [18.0, 9.0])
        _, _, spec2 = self._texts(self._spec(face=[{**at, "size_mm": 12}]))
        self.assertEqual(next(f for f in spec2["face"] if f["type"] == "blush")["size_mm"], 12.0)
    def test_designer_patterns_build(self):
        for name in ("smugly_bear", "tiny_whale", "lola_cat"):
            src = HERE / "reverse_tests" / name / "source.txt"
            if not src.exists():
                self.skipTest("designer patterns not downloaded")
            spec, log = to_spec(src.read_text(encoding="utf8"))
            toy = build_toy(spec)
            self.assertGreaterEqual(len(toy.inst), 1, name)
            self.assertTrue(any(f["type"] == "safety_eye" for f in spec["face"]), name)

    # ---- regression tests for empirical web-pattern fixes 1-10 ----

    def test_fix1_multi_star_and_repeat_variants(self):
        cases = [
            ("inc, sc 4, *inc* 3 times, sc 4, *inc* 2 times [20]", 14, 20),
            ("inc, sc 8, *inc, sc* 2 times, inc, sc 8, *inc, sc* 2 times [32]", 26, 32),
            ("sc 1, inc, sc 9, *sc 1, inc* rep 3 times, sc 9, *sc 1, inc* rep 2 times (36 sts)", 30, 36),
            ("*Inc* all around (12)", 6, 12),
            ("*Inc, Sc 2* all around (24)", 18, 24),
            ("Repeat *Inc, Sc in the next st* all around (18)", 12, 18),
            ("*2SC in the next ST* repeat from *to* a total of 6 times. (12)", 6, 12),
            ("*SC in the next ST, 2SC in the next ST,* repeat from *to* a total of 6 times. (18)", 12, 18),
            ("[1 increase] repeat till end of the round (12 stitches).", 6, 12),
            ("[3 sc, 1 decrease] repeat until the end of the round (24 stitches).", 30, 24),
            ("пр * 6 (12)", 6, 12),
        ]
        for text, prev, want in cases:
            r = parse_round(text, prev)
            self.assertEqual(r["n"], want, text)
            self.assertEqual(r["notes"], [], text)

    def test_fix2_mr_ch2_curly_braces_and_cyrillic_homoglyphs(self):
        cases = [
            ("MR - 6 x SC into the ring {6} - watch this step by step video tutorial on How to crochet a magic ring", None, 6, "mr"),
            ("Magic ring - 6 x SC into the ring {6}", None, 6, "mr"),
            ("Make a MC and SC 6 into the MC. (6)", None, 6, "mr"),
            ("Create a magic circle with 6 SC", None, 6, "mr"),
            ("In main owl color, magic circle, ch 1, 6 SC into ring, join to first SC, ch 1 (6)", None, 6, "mr"),
            ("ch 2, starting in the 2nd ch from hook, sc 8 (8 sts) (you can use the magic circle if you prefer)", None, 8, "mr"),
            ("ch 2, 6 sc in 2nd ch from hook", None, 6, "mr"),
            # Latin K + Cyrillic А, Latin c + Cyrillic бн, Cyrillic х multiplication
            ("6 cбн в KА (6)", None, 6, "mr"),
        ]
        for text, prev, want, start in cases:
            r = parse_round(text, prev)
            self.assertEqual(r["n"], want, text)
            self.assertEqual(r["start"], start, text)
            self.assertEqual(r["notes"], [], text)
        # Cyrillic homoglyph in round 2 with Cyrillic х
        r2 = parse_round("(1 cбн, пр) х6 (18)", 12)
        self.assertEqual(r2["n"], 18)
        self.assertEqual(r2["notes"], [])

    def test_fix3_unreadable_trusts_stated_ch_clamped_empty_parts_safe(self):
        # Empty pattern with no readable pieces must not crash with ValueError: max() empty
        spec_empty, _ = to_spec("# Empty\n\nJust some blog text with no rounds.")
        self.assertEqual(spec_empty["parts"], [])
        # Unreadable R2 trusts stated total (12) instead of cascading RoundError on R3 (18)
        pat = """# Test Toy
### Head
R1: 6 sc in magic ring (6)
R2: weird bobble thingamajig (12)
R3: (sc, inc) x6 (18)
R4: (sc, dec) x6 (12)
R5: dec x6 (6)
"""
        spec, _ = to_spec(pat)
        toy = build_toy(spec)
        self.assertEqual(toy.inst["head"].p.counts, [6, 12, 18, 12, 6])
        # ch < 3 (e.g. ch 4 -> 4 stitches) clamps cleanly to mr instead of RoundError
        pat_ch = """# Small Chain
### Ear
R1: ch 5, sc in 2nd ch from hook, 3 sc (4)
R2: inc x4 (8)
R3: dec x4 (4)
"""
        spec_ch, _ = to_spec(pat_ch)
        self.assertTrue(spec_ch["parts"][0]["rounds"][0].startswith("mr "))
        build_toy(spec_ch)

    def test_fix4_heading_hijacking_rejected_and_colour_preserved(self):
        pat = """# Bear
### Ears (Make 2)
With cream yarn:
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: sc around (12)
### Head
Start in brown
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: (sc, inc) x6 (18)
R4: sc around (18)
R5: (sc, dec) x6 (12)
R6: dec x6 (6)
### Basic Stitches Tutorial
Some prose without rounds.
"""
        spec, _ = to_spec(pat)
        ids = [p["id"] for p in spec["parts"]]
        self.assertEqual(ids, ["ear", "head"])
        ear = next(p for p in spec["parts"] if p["id"] == "ear")
        head = next(p for p in spec["parts"] if p["id"] == "head")
        self.assertEqual(ear["colour"], "cream")
        self.assertEqual(head["colour"], "brown")
        ear_asm = next(e for e in spec["assembly"] if e["part"] == "ear")
        self.assertTrue(ear_asm.get("mirror"))
        # Russian color-change/start headings rejected
        pat_ru = """# Лисенок
### Ушки (2 шт):
Начать рыжим:
1 ряд: 6 сбн в КА (6)
Смена цвета на бежевый:
2 ряд: пр * 6 (12)
3 ряд: 12 сбн (12)
"""
        spec_ru, _ = to_spec(pat_ru)
        self.assertEqual(len(spec_ru["parts"]), 1)
        self.assertIn("ушки", spec_ru["parts"][0]["id"])

    def test_fix5_verbose_and_compact_en_stitch_phrasing(self):
        cases = [
            ("Sc 2 in each sc around. (12 sts)", 6, 12),
            ("*Sc 1, 2 sc in next sc*, rep 6 times. (18 sts)", 12, 18),
            ("*2 SC in next st, 1 SC in next st. Repeat from * around. (18 sts)", 12, 18),
            ("*2 SC in next st, 1 SC in each of the next 4 sts. Repeat from * around. (36 sts)", 30, 36),
            ("sc inc x 6 = 12 sc", 6, 12),
            ("(1 sc, sc inc) x 6 = 18 sc", 12, 18),
            ("(2 sc, sc dec) x 6 = 18 sc", 24, 18),
            ("Sc evenly around.", 18, 18),
            ("2SC in next st, 1SC in next st", 2, 3),
        ]
        for text, prev, want in cases:
            r = parse_round(text, prev)
            self.assertEqual(r["n"], want, text)
            self.assertEqual(r["notes"], [], text)

    def test_fix6_inline_photo_refs_and_prose_prefixes(self):
        r1 = parse_round(
            "sc in next 6 st, work through both a flattened wing and the body: sc in next 3 st, "
            "sc in next 12 st, work through both a flattened wing and the body: sc in next 3 st (24)",
            24,
        )
        self.assertEqual(r1["n"], 24)
        self.assertEqual(r1["notes"], [])
        r2 = parse_round(
            "sc in next 4 st, (going through the flattened gill stitches and the body: sc in next 3 st) "
            "repeat this 3 times, sc in next 5 st (photo 5) (18)",
            18,
        )
        self.assertEqual(r2["n"], 18)
        self.assertEqual(r2["notes"], [])
        r3 = parse_round("(3 rounds): SC in each ST around {24}", 24)
        self.assertEqual(r3["n"], 24)
        self.assertEqual(r3["notes"], [])
        r4 = parse_round("sc 41, Attach the tail in the next 6 stitches: (sc 6), sc 13 [60]", 60)
        self.assertEqual(r4["n"], 60)
        self.assertEqual(r4["notes"], [])
        r5 = parse_round("SC in the first st, SC INC in the next, rep around (18)", 12)
        self.assertEqual(r5["n"], 18)
        self.assertEqual(r5["notes"], [])
        r6 = parse_round("*2 SC in first st, SC in next st, repeat from * around, join, ch 1 (18)", 12)
        self.assertEqual(r6["n"], 18)
        self.assertEqual(r6["notes"], [])

    def test_fix7_midround_color_codes_and_switches(self):
        r_mr = parse_round("LG: start 6 sc into a Magic Ring [6]", None)
        self.assertEqual((r_mr["start"], r_mr["n"], r_mr["colour"]), ("mr", 6, "lg"))
        r_mid = parse_round("sc 10, DG: sc 7, LG: sc 43 [60]", 60, cur_colour="lg")
        self.assertEqual(r_mid["n"], 60)
        self.assertEqual(r_mid["runs"], [["lg", 10], ["dg", 7], ["lg", 43]])
        self.assertEqual(r_mid["notes"], [])
        r_sw = parse_round("sc 25, Switch to brown yarn, BLO: sc 11 [36]", 36, cur_colour="cream")
        self.assertEqual(r_sw["n"], 36)
        self.assertEqual(r_sw["loop"], "blo")
        self.assertEqual(r_sw["runs"], [["cream", 25], ["brown", 11]])
        self.assertEqual(r_sw["notes"], [])
        r_lead = parse_round("Change to CHOC, 2 sc, (in FLO) inc in next 3 sts, (in both loops) 7 sc. (15)", 12)
        self.assertEqual((r_lead["colour"], r_lead["n"]), ("choc", 15))
        self.assertEqual(r_lead["notes"], [])

    def test_fix8_bracket_repeats_not_misparsed_as_color_tags(self):
        for text, prev, want in (
            ("[Inc] x6 (12)", 6, 12),
            ("[Sc] x36 (36) 5 rounds", 36, 36),
            ("[Invdec] x6 (6)", 12, 6),
        ):
            r = parse_round(text, prev)
            self.assertEqual(r["n"], want, text)
            self.assertIsNone(r["runs"], text)
            self.assertEqual(r["notes"], [], text)

    def test_fix9_uk_dialect_and_space_delimited_row_labels(self):
        lab = round_label("Row 1 Work 6 dc in a magic ring [6]")
        self.assertIsNotNone(lab)
        self.assertEqual(lab[:2], (1, 1))
        r1 = parse_round(lab[3], None)
        self.assertEqual((r1["start"], r1["n"]), ("mr", 6))
        r3 = parse_round("(dc in next st, 2 dc in next st) rep 6 times [18]", 12)
        self.assertEqual(r3["n"], 18)
        self.assertEqual(r3["notes"], [])
        r_dec = parse_round("(dc in next st, dc2tog) rep 6 times [12]", 18)
        self.assertEqual(r_dec["n"], 12)
        self.assertEqual(r_dec["notes"], [])

    def test_fix10_no_false_heart_and_multivariant_dedup(self):
        pat = """# Cute Rabbit
Give her a chance and Rose the Rabbit will hop into your heart.
Materials: Cream (I used Red Heart Super Saver - Aran)
### Head
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: sc around (12)
R4: dec x6 (6)
### Body
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: sc around (12)
R4: dec x6 (6)
### Head
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: dec x6 (6)
### Body
R1: 6 sc in magic ring (6)
R2: inc x6 (12)
R3: dec x6 (6)
"""
        spec, log = to_spec(pat)
        self.assertFalse(any("not modelled: heart" in ln for ln in log), log)
        self.assertEqual([p["id"] for p in spec["parts"]], ["head", "body"])
        build_toy(spec)


if __name__ == "__main__":
    unittest.main()
