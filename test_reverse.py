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


if __name__ == "__main__":
    unittest.main()
