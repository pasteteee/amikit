"""Shaped flat pieces (motifs), chain-ring pieces (collars, snoods, split collars), eye-anchored appliques.

    python -m unittest amikit.test_shapes
"""
import copy
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .motif import MotifDef, KINDS, row_text, parse_row_text, infer, check_rows, HT
from .piece import PieceDef
from .rounds import expand, check
from .toy import Toy
from .pattern_text import (write_patterns, ru_decline, pattern_model, part_layers, layer_by_id,
                           face_layer)
from .reverse import to_spec
from .roundtrip import compare

HERE = Path(__file__).parent
TEST_TOY = HERE / "toys" / "_shapes_lab" / "shapes_test.json"
YARN = {"stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
CASES = [{"kind": "triangle", "width": 9}, {"kind": "triangle", "width": 16, "rows": 6},
         {"kind": "triangle", "width": 13, "rows": 11}, {"kind": "triangle", "width": 8, "ends": "one", "sew": "side"},
         {"kind": "triangle", "width": 6, "stitch": "hdc", "every": 2}, {"kind": "leaf", "chain": 9},
         {"kind": "leaf", "chain": 10, "tall": "tr", "tip": "none"}, {"kind": "hexagon", "rounds": 3},
         {"kind": "circle", "rounds": 4, "edging": {"kind": "shell", "k": 5, "every": 4}},
         {"kind": "half_circle", "rows": 4, "edging": {"kind": "shell", "k": 7, "every": 4}},
         {"kind": "half_circle", "rows": 5}, {"kind": "crescent", "chain": 12}, {"kind": "heart"},
         {"kind": "mask", "chain": 8, "rounds": 3}, {"kind": "circle", "rounds": 3, "edging": {"kind": "picot", "every": 3}},
         {"kind": "heart", "rounds": 3}, {"kind": "star"}, {"kind": "star", "points": 6, "length": 6, "tall": "tr"},
         {"kind": "lobed", "lobes": 3}, {"kind": "lobed", "lobes": 5, "tall": "tr", "rounds": 2},
         {"kind": "petal", "chain": 6}, {"kind": "petal", "chain": 5, "tall": "tr"},
         {"kind": "petal", "chain": 7, "border": 1}, {"kind": "petal", "chain": 12, "tall": "tr", "border": 2},
         {"kind": "half_circle", "rows": 5, "edging": {"kind": "point", "every": 5, "length": 5, "where": "curve"}},
         {"kind": "circle", "rounds": 4, "edging": {"kind": "feather", "every": 4}},
         {"kind": "circle", "rounds": 3, "edging": {"kind": "point", "every": 3, "length": 4}},
         {"kind": "folded_leaf", "chain": 7, "tall": "dc", "border": 1},
         {"kind": "folded_leaf", "chain": 9, "tall": "hdc", "border": 2, "fold": 0.6},
         {"kind": "bat_wing", "rows": 4, "fingers": 3, "stitch": "dc"},
         {"kind": "bat_wing", "rows": 5, "fingers": 4, "stitch": "hdc"},
         {"kind": "peak", "width": 20, "rows": 5}, {"kind": "peak", "width": 9, "rows": 3},
         {"kind": "fan", "width": 14, "rows": 4}, {"kind": "fan", "width": 9, "rows": 5, "grow": 1},
         {"kind": "fan", "width": 26, "rows": 6, "grow": 2, "edging": {"kind": "shell", "k": 5, "every": 4}},
         {"kind": "square", "rounds": 6}, {"kind": "square", "rounds": 5, "edging": {"kind": "shell", "k": 5, "every": 4}},
         {"kind": "square", "width": 12}, {"kind": "square", "width": 10, "stitch": "hdc", "rows": 5}]


def _load():
    return json.loads(TEST_TOY.read_text(encoding="utf-8-sig"))


class MotifRowsTests(unittest.TestCase):
    def test_every_kind_is_written_checked_and_read_back(self):
        self.assertEqual({c["kind"] for c in CASES}, set(KINDS))
        for m in CASES:
            p = MotifDef("x", {"motif": m}, YARN)
            self.assertEqual(p.check(), [], m)
            ops, phr = [], []
            for r in p.rows:
                for lang in ("ru", "en"):
                    self.assertTrue(row_text(r, lang))
                ph, o = parse_row_text(row_text(r, "en"))
                self.assertEqual(o, r["ops"], m)
                ops.append(o); phr.append(ph)
            back = infer(m["kind"], ops, phr)
            self.assertIsNotNone(back, m)
            self.assertEqual(MotifDef("x", {"motif": back}, YARN).counts, p.counts, m)
            self.assertEqual([r["ops"] for r in MotifDef("x", {"motif": back}, YARN).rows], ops, m)
            if m.get("edging", {}).get("where"):
                self.assertEqual(back["edging"]["where"], m["edging"]["where"])

    def test_check_catches_wrong_counts(self):
        p = MotifDef("x", {"motif": {"kind": "triangle", "width": 9}}, YARN)
        rows = copy.deepcopy(p.rows)
        rows[2]["ops"] = rows[2]["ops"][:-1]
        self.assertTrue(check_rows(rows))

    def test_geometry_follows_the_rows(self):
        w, h = YARN["stitch_mm"], YARN["round_mm"]
        tri = MotifDef("x", {"motif": {"kind": "triangle", "width": 10}}, YARN)
        up, across = tri.size_mm()
        self.assertAlmostEqual(across, 10 * w, delta=0.5)                  # row 1: 10 stitch widths
        self.assertAlmostEqual(up, len(tri.rows) * h, delta=0.5)           # one sc height per row
        hdc = MotifDef("x", {"motif": {"kind": "triangle", "width": 10, "stitch": "hdc"}}, YARN)
        self.assertAlmostEqual(hdc.size_mm()[0], len(hdc.rows) * 1.5 * h, delta=0.5)
        leaf = MotifDef("x", {"motif": {"kind": "leaf", "chain": 10, "tall": "tr"}}, YARN)
        self.assertAlmostEqual(leaf.size_mm()[1], 2 * HT["tr"] * h, delta=1.5)  # widest: a tr each side
        hexa = MotifDef("x", {"motif": {"kind": "hexagon", "rounds": 4}}, YARN)
        self.assertAlmostEqual(hexa.size_mm()[0], 2 * 24 * w / 6, delta=0.6)    # corner to corner: 2 sides
        half = MotifDef("x", {"motif": {"kind": "half_circle", "rows": 5}}, YARN)
        R = 15 * w / math.pi
        self.assertAlmostEqual(half.size_mm()[1], 2 * R, delta=0.8)
        self.assertAlmostEqual(half.size_mm()[0], R, delta=0.8)
        # a crescent curls: its outer edge (more stitches) is longer than its chain
        cr = MotifDef("x", {"motif": {"kind": "crescent", "chain": 12}}, YARN)
        x, y = cr.flat_points(np.full(5, 0.0), np.linspace(0, 2 * np.pi, 5))
        self.assertGreater(x[2], x[0] + 2.0)       # the chain is an arch: its middle rises above its ends

    def test_orientation_is_consistent(self):
        """Every motif's bands run the same way round as a magic-ring disc (the applique normal points out)."""
        for m in CASES:
            p = MotifDef("x", {"motif": m}, YARN)
            for th in np.linspace(0.4, 5.9, 9):
                t = np.array([p.M - 0.5])
                x0, y0 = p.flat_points(t, [th]); x1, y1 = p.flat_points(t, [th + 0.01])
                x2, y2 = p.flat_points(t + 0.01, [th])
                cr = float(((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))[0])
                self.assertLessEqual(cr, 1e-9, (m, th))

    def test_half_circle_sewn_by_its_corner_hangs_from_its_straight_edge(self):
        """`sew: "corner"`: from the seam the straight edge runs outward level, all of the curve hangs under it."""
        half = {"kind": "half_circle", "rows": 6}
        long, deep = MotifDef("x", {"motif": half}, YARN).size_mm()[::-1]
        o = MotifDef("x", {"motif": {**half, "sew": "corner"}}, YARN).outline_local()      # x out of the seam, y hangs down
        self.assertAlmostEqual(float(o[:, 0].max()), long, delta=0.5)
        self.assertGreater(float(o[:, 0].min()), -0.5)
        edge = o[np.abs(o[:, 1] - o[:, 1].min()) < 0.4]
        self.assertGreater(float(np.ptp(edge[:, 0])), 0.8 * long)
        self.assertAlmostEqual(float(np.ptp(o[:, 1])), deep, delta=0.5)
        self.assertGreater(float(o[:, 1].max()), 0.8 * deep)

    def test_shell_edging_scallops(self):
        p = MotifDef("x", {"motif": {"kind": "circle", "rounds": 4, "edging": {"kind": "shell", "k": 5, "every": 4}}}, YARN)
        th = np.linspace(0, 2 * np.pi, 361)
        x, y = p.flat_points(np.full_like(th, p.M), th)
        r = np.hypot(x, y)
        # 6 shells: the outline rises and falls 6 times, by about a dc
        peaks = np.sum((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]))
        self.assertEqual(peaks, 6)
        self.assertGreater(r.max() - r.min(), 1.2 * YARN["round_mm"])

    def test_new_kinds_grow_with_their_size_keys(self):
        w, h = YARN["stitch_mm"], YARN["round_mm"]

        def size(m):
            return MotifDef("x", {"motif": m}, YARN).size_mm()

        def lobes(m, frac=0.8):
            """How many separate stretches of the outer edge stand out (points, lobes)."""
            r = np.linalg.norm(MotifDef("x", {"motif": m}, YARN).outline(720), axis=1)   # from the magic ring
            hi = r > r.min() + frac * (r.max() - r.min())
            return int(np.sum(hi & ~np.roll(hi, 1)))
        # a heart with sc rounds: each round adds about two stitch heights across
        h0, h3 = size({"kind": "heart"}), size({"kind": "heart", "rounds": 3})
        self.assertAlmostEqual(h3[1] - h0[1], 2 * 3 * h, delta=0.25 * 6 * h)
        self.assertGreater(size({"kind": "heart", "rounds": 5})[1], 2.5 * h0[1])
        # a star: 5 points, each a chain long
        self.assertEqual(lobes({"kind": "star"}, 0.6), 5)
        self.assertEqual(lobes({"kind": "star", "points": 6, "length": 6, "tall": "tr"}, 0.6), 6)
        s5, s8 = size({"kind": "star", "length": 5}), size({"kind": "star", "length": 8})
        self.assertGreater(s8[0], s5[0] + 3 * w)
        R1 = 10 * w / (2 * np.pi)
        self.assertAlmostEqual(MotifDef("x", {"motif": {"kind": "star"}}, YARN).R_out, R1 + 4 * w + 0.3 * h, delta=2.5)
        # lobed: the lobes are there; rounds of sc make it bigger
        self.assertEqual(lobes({"kind": "lobed", "lobes": 3}, 0.6), 3)
        self.assertEqual(lobes({"kind": "lobed", "lobes": 5, "tall": "tr"}, 0.6), 5)
        l0, l2 = size({"kind": "lobed", "lobes": 4}), size({"kind": "lobed", "lobes": 4, "rounds": 2})
        self.assertAlmostEqual(l2[0] - l0[0], 2 * 2 * h, delta=0.35 * 4 * h)
        # petal: a chain long plus the fan at the tip, two tall stitches wide
        pe = size({"kind": "petal", "chain": 6})
        self.assertAlmostEqual(pe[0], 5.5 * w + HT["dc"] * h, delta=2.0)
        self.assertAlmostEqual(pe[1], 2 * HT["dc"] * h, delta=1.5)
        self.assertGreater(size({"kind": "petal", "chain": 9})[0], pe[0] + 2.5 * w)
        # ... with a border of two rounds of sc: two stitch heights more on either side and at the tip
        pb = size({"kind": "petal", "chain": 6, "border": 2})
        self.assertAlmostEqual(pb[1] - pe[1], 2 * 2 * h, delta=0.25 * 4 * h)
        self.assertAlmostEqual(pb[0] - pe[0], 2 * h, delta=0.35 * 2 * h)
        # wing edgings: one point per `every` stitches on the curve, longer chains reach further
        wing = {"kind": "half_circle", "rows": 5, "edging": {"kind": "point", "every": 5, "length": 5}}
        self.assertEqual(lobes(wing, 0.6), 3)
        long = {"kind": "half_circle", "rows": 5, "edging": {"kind": "point", "every": 5, "length": 8}}
        self.assertGreater(size(long)[0], size(wing)[0] + 2 * w)
        fe = MotifDef("x", {"motif": {"kind": "circle", "rounds": 4, "edging": {"kind": "feather", "every": 4}}}, YARN)
        self.assertGreater(fe.R_out, 24 * w / (2 * np.pi) + 1.8 * h)


class RingRoundsTests(unittest.TestCase):
    def test_round_steps(self):
        r = expand(["ring 36", "inc 6 to 48", "rib 48 x2", "shells 5 every 4"])
        self.assertEqual([x.n for x in r], [36, 42, 48, 48, 48, 72])
        self.assertEqual(r[0].start, "ring")
        self.assertEqual([x.loop for x in r][3:], ["rib", "rib", "shell"])
        self.assertEqual(check(r), [])

    def test_ring_geometry(self):
        p = PieceDef("c", {"rounds": ["ring 36", "even 2"], "end": "open", "stuff": "none"}, YARN)
        self.assertAlmostEqual(float(p.rb[0]), 36 * 4.0 / (2 * np.pi), delta=0.3)     # a circle, not a point
        rib = PieceDef("s", {"rounds": ["ring 36", "rib 36 x2"], "end": "open", "stuff": "none"}, YARN)
        tube = PieceDef("s", {"rounds": ["ring 36", "even 2"], "end": "open", "stuff": "none"}, YARN)
        self.assertGreater(np.ptp(rib.zb), np.ptp(tube.zb) + 2 * 3.6 * 0.8)          # dc rounds: twice as tall

    def test_split_ring_opens_a_notch(self):
        slow = PieceDef("c", {"rounds": ["ring 30", "inc 4 x4"], "split": True, "end": "open"}, YARN)
        full = PieceDef("c", {"rounds": ["ring 30", "inc 6 x4"], "split": True, "end": "open"}, YARN)

        def gap(p):
            th = np.array([0.0, 2 * np.pi])
            a, b = p.local_points(np.full(2, float(p.M)), th)
            return float(np.linalg.norm(a - b))
        self.assertGreater(gap(slow), gap(full) + 8.0)   # fewer increases than a flat circle needs: a wider notch


class ToyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _load()
        cls.toy = Toy(cls.spec)
        cls.parts = cls.toy.build(ku=3, kv=2)

    def test_builds_without_flags_but_ground(self):
        self.assertEqual([f for f in self.toy.flags if not f.startswith("ground")], [])

    def test_mirrored_motif_is_a_mirror_image(self):
        L, R = self.toy.inst["wing_L"], self.toy.inst["wing_R"]
        t = np.linspace(0.5, L.p.M - 0.5, 6); th = np.linspace(0.3, 6.0, 6)
        T, TH = np.meshgrid(t, th)
        PL = L.base(T, TH).reshape(-1, 3)
        PR = R.base(T, TH).reshape(-1, 3)
        M = PR.copy(); M[:, 0] *= -1
        from scipy.spatial import cKDTree
        dense = R.base(*np.meshgrid(np.linspace(0, R.p.M, 40), np.linspace(0, 2 * np.pi, 80))).reshape(-1, 3)
        dense[:, 0] *= -1
        d, _ = cKDTree(dense).query(PL)
        self.assertLess(d.max(), 1.5)

    def test_collar_lies_on_the_body(self):
        body = self.toy.inst["body"]; col = self.toy.inst["collar"]
        P, _, _ = col.samples(per_round=2, per_stitch=1.0)
        pen = body.penetration(P)
        self.assertGreater(float(pen.min()), -YARN["thickness_mm"])

    def test_mask_follows_the_eyes(self):
        spec = copy.deepcopy(self.spec)
        spec["face"][0]["at"]["round"] = 7
        t2 = Toy(spec)
        a = self.toy.inst["mask"].origin; b = t2.inst["mask"].origin
        self.assertGreater(b[1] - a[1], 3.0)            # the eyes moved up two rounds: the mask went up with them

    def test_drape_keeps_lengths(self):
        k = self.toy.inst["kerchief"]
        th = np.linspace(0, 2 * np.pi, 200)
        P = k.base(np.zeros_like(th), th)                 # the foundation row, laid around the body
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        self.assertAlmostEqual(L, 22 * 4.0, delta=4.0)

    def test_pattern_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            model = write_patterns(self.toy, d)
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        for p in model["parts"]:
            self.assertEqual(p["check"] + p.get("self_check", []), [], p["id"])
        self.assertIn("Flat motif — triangle", en)
        self.assertIn("(shells): (skip 1 st, 5 dc in one st, skip 1 st, 1 sl st) ×12", en)
        self.assertIn("ch 36 and join into a ring", en)
        self.assertIn("(ribbing): (fpdc, bpdc) ×18", en)
        self.assertIn("Плоский мотив — треугольник", ru)
        self.assertIn("(РЛСН, РИСН) ×18", ru)
        spec2, log = to_spec(en)
        res, _, _ = compare(self.spec, spec2)
        self.assertTrue(res["counts_ok"], res)
        self.assertTrue(res["colours_ok"], res)
        self.assertLess(res["max_mm"], 3.0, res)
        kinds = {p["id"]: p.get("motif", {}).get("kind") for p in spec2["parts"]}
        self.assertEqual(kinds["wing"], "triangle")
        self.assertEqual(sum(1 for p in spec2["parts"] if p.get("split")), 1)


class RussianTextTests(unittest.TestCase):
    def test_neuter_after_hissing(self):
        self.assertEqual(ru_decline("туловище", "gen"), "туловища")
        self.assertEqual(ru_decline("туловище", "dat"), "туловищу")
        self.assertEqual(ru_decline("сердце", "gen"), "сердца")
        self.assertEqual(ru_decline("ушко", "gen"), "ушка")
        self.assertEqual(ru_decline("тело", "gen"), "тела")

    def test_engine_check_hidden_from_the_crocheter(self):
        # a correct pattern shows no engine section; the summary stays in a comment for the engine
        spec = json.loads((HERE / "toys" / "teddy.json").read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory() as d:
            write_patterns(Toy(spec), d)
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        self.assertNotIn("## Проверка", ru)
        self.assertNotIn("Точно:", re.sub(r"<!--.*?-->", "", ru, flags=re.S))
        self.assertIn("<!-- engine check:", ru)
        self.assertIn("round arithmetic OK", ru)


class PresetTests(unittest.TestCase):
    def test_round_crown_is_opt_in_and_domed(self):
        from .presets import expand as ex, head_rounds
        base = {"parts": [{"id": "head", "preset": "cute_head", "max": 66}], "assembly": []}
        rnd = {"parts": [{"id": "head", "preset": "cute_head", "max": 66, "crown": "round"}], "assembly": []}
        self.assertEqual(ex(base)["parts"][0]["rounds"], head_rounds(66))       # unchanged default
        r = ex(rnd)["parts"][0]["rounds"]
        self.assertEqual(check(expand(r)), [])
        a = PieceDef("head", {"rounds": head_rounds(66)}, YARN)
        b = PieceDef("head", {"rounds": r}, YARN)
        H = lambda p: float(np.ptp(p.zb))
        self.assertLess(2 * b.rb.max() / H(b), 2 * a.rb.max() / H(a))          # less of a flat-topped box
        self.assertGreater(2 * b.rb.max() / H(b), 1.05)                         # still wider than tall


class SculptAndGarmentTests(unittest.TestCase):
    def test_sculpt_widens_cheeks_and_roundtrips(self):
        base = {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 5", "dec 6 to 6"], "end": "closed"}
        sc = dict(base, sculpt=[{"at": {"round": 11.0, "az": 75}, "radii": [3.5, 42], "mm": 5.0,
                                 "mirror": True, "kind": "cheek"}])
        p0 = PieceDef("head", base, YARN)
        p1 = PieceDef("head", sc, YARN)
        th = np.array([np.radians(75.0)])
        t = np.array([10.5])
        r0 = float(np.hypot(*p0.local_points(t, th)[0, :2]))
        r1 = float(np.hypot(*p1.local_points(t, th)[0, :2]))
        self.assertGreater(r1 - r0, 3.5)

    def test_cup_deepens_spoon_ear(self):
        ear0 = PieceDef("ear", {"rounds": ["mr 5", "10", "15", "20", "even 3"], "end": "open",
                                "stuff": "light", "spoon": 0.5}, YARN)
        ear1 = PieceDef("ear", {"rounds": ["mr 5", "10", "15", "20", "even 3"], "end": "open",
                                "stuff": "light", "spoon": 0.5, "cup": 0.85}, YARN)
        t = np.full(64, 4.5)
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        x0 = ear0.local_points(t, th)[:, 0]
        x1 = ear1.local_points(t, th)[:, 0]
        self.assertGreater(float(np.ptp(x1)), float(np.ptp(x0)) + 1.5)

    def test_guide_fox_benchmark_pattern_roundtrip(self):
        spec = json.loads((HERE / "toys" / "guide_fox.json").read_text(encoding="utf-8-sig"))
        toy = Toy(spec)
        parts = toy.build(ku=3, kv=2)
        self.assertTrue(len(parts) >= 10)
        self.assertFalse(any(f.startswith("face: ") or f.startswith("ground:") for f in toy.flags), toy.flags)
        with tempfile.TemporaryDirectory() as d:
            model = write_patterns(toy, d)
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        for p in model["parts"]:
            self.assertEqual(p["check"] + p.get("self_check", []), [], p["id"])
        self.assertIn("чашечка", ru)
        self.assertIn("Утяжка глазниц", ru)
        spec2, _ = to_spec(en)
        h2 = next(p for p in spec2["parts"] if p["id"] == "head")
        e2 = next(p for p in spec2["parts"] if p["id"] == "ear")
        eye2 = next(f for f in spec2["face"] if f["type"] == "safety_eye")
        self.assertTrue(bool(h2.get("sculpt")))
        self.assertAlmostEqual(float(e2.get("cup", 0)), 0.52, delta=0.02)
        self.assertAlmostEqual(float(eye2.get("sculpt_mm", 0)), 3.2, delta=0.1)

    def test_around_collar_on_horizontal_body_flags(self):
        spec = {
            "name": "flag_test",
            "yarn": {"stitch_mm": 3.5, "round_mm": 3.5},
            "colours": {"orange": "#d97a3a", "green": "#4a7a4a", "black": "#111111"},
            "parts": [
                {"id": "body", "rounds": ["mr 6", "12", "18", "even 6", "dec 6 to 6"], "end": "closed", "colour": "orange"},
                {"id": "collar", "rounds": ["ring 24", "even 2"], "end": "open", "stuff": "none", "colour": "green"},
                {"id": "muzzle", "rounds": ["mr 6", "12", "even 2"], "end": "open", "colour": "orange"},
            ],
            "assembly": [
                {"part": "body", "name": "body", "axis": [0, 0, 1]},
                {"part": "collar", "name": "collar", "on": "body", "at": {"round": 8}, "around": True, "dir": [0, -1, 0]},
                {"part": "muzzle", "name": "muzzle", "on": "body", "at": {"round": "end"}, "dir": [0, 0, 1]},
            ],
            "face": [
                {"type": "stitch", "on": "muzzle", "colour": "black",
                 "points": [[2.2, 180], [2.4, 90], [2.0, 50]], "mirror": True},
            ],
        }
        toy = Toy(spec)
        toy.build(ku=2, kv=2)
        self.assertTrue(any("perpendicular" in f for f in toy.flags), toy.flags)
        self.assertTrue(any("bull-ring" in f for f in toy.flags), toy.flags)

    def test_drape_thick_outward_and_high_neck_open_rim(self):
        spec = json.loads((HERE / "toys" / "guide_fox.json").read_text(encoding="utf-8-sig"))
        toy = Toy(spec)
        parts = toy.build(ku=3, kv=2)
        bib = next(m for m in parts if m["name"] == "bandana_bib")
        V, Tt, AMP = bib["V"], bib["T"], bib["AMP"]
        # High-neck drape on open-neck body must never step over the open rim and fold down the chest
        self.assertGreater(float(V[:, 1].min()), 44.0)
        # Front layer must sit strictly outside the back layer on chest bands, and border tube has stitch relief
        n_front = int(len(bib["V"]) - (len(bib["V"]) - int(np.sum(AMP > 0))))  # front + rim both > 0
        self.assertGreater(n_front, 1000)
        # Verify paired front layer sits strictly outside back layer on front chest bands
        n_back = int(np.sum(AMP == 0))
        Vf = V[:n_back]
        Vb = V[n_back : 2 * n_back]
        center = (np.abs(Vf[:, 0]) < 4.0) & (Vf[:, 1] > 52.0) & (Vf[:, 1] < 62.0) & (Vf[:, 2] > 14.0)
        self.assertTrue(bool(np.any(center)))
        self.assertGreater(float(Vf[center, 2].mean()), float(Vb[center, 2].mean()) + 1.0)

    def test_duplicate_draped_applique_zfight_flags(self):
        spec = {
            "name": "dup_drape_test",
            "yarn": {"stitch_mm": 3.5, "round_mm": 3.5},
            "colours": {"orange": "#d97a3a", "green": "#4a7a4a", "sage": "#8c9c74"},
            "parts": [
                {"id": "body", "rounds": ["mr 6", "12", "18", "24", "even 8", "18"], "end": "open", "colour": "orange"},
                {"id": "bib1", "motif": {"kind": "triangle", "width": 10, "every": 1, "stitch": "sc"}, "colour": "green"},
                {"id": "bib2", "motif": {"kind": "triangle", "width": 10, "every": 1, "stitch": "sc"}, "colour": "sage"},
            ],
            "assembly": [
                {"part": "body", "name": "body", "axis": [0, 1, 0]},
                {"part": "bib1", "name": "bib1", "on": "body", "at": {"round": 10, "az": 0},
                 "applique": True, "drape": True, "roll": 180, "lift": 1.5, "thick": 1.0},
                {"part": "bib2", "name": "bib2", "on": "body", "at": {"round": 10.5, "az": 5},
                 "applique": True, "drape": True, "roll": 180, "lift": 1.6, "thick": 1.0},
            ],
        }
        toy = Toy(spec)
        toy.build(ku=2, kv=2)
        self.assertTrue(any("overlap" in f.lower() or "z-fighting" in f.lower() for f in toy.flags), toy.flags)

    def test_garment_presets_and_wrap_around_solids(self):
        spec = {
            "name": "garment_presets_test",
            "yarn": {"stitch_mm": 3.2, "round_mm": 2.9},
            "colours": {"cream": "#f4e7d0", "pink": "#e09aa5", "yellow": "#eab144", "mint": "#8cd1b4"},
            "parts": [
                {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 8", "dec 6 to 24"], "end": "open", "colour": "cream"},
                {"id": "head", "preset": "cute_head", "max": 48, "colour": "cream"},
                {"id": "arm", "rounds": ["mr 6", "12", "even 5"], "end": "open", "colour": "cream"},
                {"id": "hat", "preset": "beanie", "max": 54, "cuff": 2, "colour": "yellow"},
                {"id": "skirt", "preset": "skirt", "waist": 36, "hem": 60, "ruffle": True, "colour": "pink"},
                {"id": "collar", "preset": "collar", "ring": 28, "rows": 2, "rib": True, "colour": "mint"},
                {"id": "wing", "preset": "dragon_wing", "rows": 10, "colour": "mint"},
            ],
            "assembly": [
                {"part": "body", "axis": [0, 1, 0]},
                {"part": "skirt", "on": "body", "at": {"round": 10}},
                {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 6},
                {"part": "arm", "on": "body", "at": {"round": 12, "az": 70}, "dir": [0.4, -0.8, 0.3], "mirror": True},
                {"part": "hat", "on": "head", "at": {"round": 1, "az": 0}},
                {"part": "collar", "on": "body", "at": {"round": "end"}},
                {"part": "wing", "on": "body", "at": {"round": 12, "az": 72}, "mirror": True},
            ],
        }
        toy = Toy(spec)
        parts = toy.build(ku=2, kv=2)
        names = {m["name"] for m in parts}
        self.assertTrue({"hat", "skirt", "collar", "wing_L", "wing_R"}.issubset(names))
        # Worn beanie crown must sit snugly on the head (never hover > 10 mm)
        self.assertFalse(any("hovers" in f for f in toy.flags), toy.flags)
        # Skirt placed BEFORE arms in assembly must still clear body/arms after _wrap_around_solids
        skirt_v = next(m["V"] for m in parts if m["name"] == "skirt")
        sd_body, _, _ = toy.inst["body"].signed_distance(skirt_v)
        self.assertGreater(float(np.percentile(sd_body, 15)), 0.0)

    def test_edit_preset_replaces_rounds_and_standalone_hang_and_bow(self):
        from amikit import edit
        spec = {
            "name": "edit_preset_test",
            "yarn": {"stitch_mm": 3.5, "round_mm": 3.2},
            "colours": {"cream": "#f4e7d0", "pink": "#e09aa5"},
            "parts": [
                {"id": "head", "preset": "cute_head", "max": 48, "colour": "cream"},
                {"id": "ear", "rounds": ["mr 6", "12", "even 3"], "end": "open", "colour": "cream"},
                {"id": "ear2", "rounds": ["mr 6", "12", "even 8", "10"], "end": "open", "hang": True, "colour": "cream"},
                {"id": "bow", "preset": "bow", "width": 9, "rows": 5, "colour": "pink"},
            ],
            "assembly": [
                {"part": "head", "axis": [0, 1, 0]},
                {"part": "ear", "on": "head", "at": {"round": 5, "az": 75}, "mirror": True},
                {"part": "ear2", "on": "head", "at": {"round": 6, "az": 78}, "mirror": True},
                {"part": "bow", "on": "head", "at": {"round": 4, "az": 55}},
            ],
        }
        # Edit existing ear (which already had rounds!) to use preset lop: stale rounds must be replaced
        new_spec, rep = edit.apply(spec, [
            {"op": "set", "path": "parts.ear.preset", "value": "ear"},
            {"op": "set", "path": "parts.ear.kind", "value": "lop"},
            {"op": "set", "path": "parts.ear.length", "value": 16},
        ])
        ear = next(p for p in new_spec["parts"] if p["id"] == "ear")
        ear2 = next(p for p in new_spec["parts"] if p["id"] == "ear2")
        # a bow is sized for the head it is on: an edit keeps it a preset, the build turns it into rounds
        self.assertEqual(next(p for p in new_spec["parts"] if p["id"] == "bow").get("preset"), "bow")
        from amikit import presets as _presets
        new_spec = _presets.expand(new_spec, keep=())
        bow = next(p for p in new_spec["parts"] if p["id"] == "bow")
        self.assertTrue(ear.get("bend", {}).get("drape"), ear)
        self.assertGreaterEqual(len(ear["rounds"]), 8)
        self.assertTrue(ear2.get("bend", {}).get("drape"), ear2)
        # (2026-12-07) preset bow is a puffy 3D bow: a closed lightly stuffed tube pinched in the middle, sewn on by
        # its knot with its loops across the head; the old flat strip only with "flat": true
        self.assertNotIn("flat", bow)
        self.assertEqual(bow.get("end"), "closed")
        self.assertIn("rounds", bow)
        bow_e = next(e for e in new_spec["assembly"] if e["part"] == "bow")
        self.assertTrue(bow_e.get("across"), bow_e)


def _layers_spec():
    """A dressed toy written the old way (no "layer" keys): pinafore, bow and bandana presets, a full face."""
    return {
        "name": "viewer_layers_test",
        "yarn": {"stitch_mm": 3.8, "round_mm": 3.4, "thickness_mm": 1.8},
        "colours": {"main": "#f6e8d4", "pink": "#e3a3b3", "blue": "#5d86c9", "dark": "#4a2e22"},
        "parts": [
            {"id": "head", "preset": "cute_head", "max": 48, "colour": "main"},
            {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 12", "dec 6 to 24"], "end": "open",
             "colour": "main"},
            {"id": "arm", "rounds": ["mr 6", "12", "even 6"], "end": "open", "colour": "main"},
            {"id": "leg", "rounds": ["mr 6", "12", "even 5"], "end": "open", "colour": "main"},
            {"id": "ear", "preset": "ear", "kind": "round", "colour": "main"},
            {"id": "bow", "preset": "bow", "colour": "pink"},
            {"id": "dress", "preset": "pinafore", "colour": "pink", "straps": True, "buttons": True},
            {"id": "bandana", "preset": "bandana", "colour": "blue"},
        ],
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 4},
            {"part": "arm", "on": "body", "at": {"round": 14, "az": 80}, "dir": [0.3, -1, 0.15], "mirror": True},
            {"part": "leg", "on": "body", "at": {"round": 3, "az": 62}, "dir": [0.08, -1, 0.03], "mirror": True},
            {"part": "ear", "on": "head", "at": {"round": 5, "az": 60}, "mirror": True},
            {"part": "bow", "on": "head", "at": {"round": 3, "az": 0}},
            {"part": "dress", "on": "body"},
            {"part": "bandana", "on": "head", "at": {"round": "end"}},
        ],
        "face": [
            {"id": "eye", "type": "safety_eye", "on": "head", "at": {"round": 11, "az": 30}, "size_mm": 8,
             "mirror": True},
            {"id": "nose", "type": "satin", "on": "head", "at": {"round": 12.5, "az": 0}, "width_mm": 7,
             "height_mm": 4, "colour": "dark"},
            {"id": "mouth", "type": "stitch", "on": "head", "points": [[13.5, -6], [14.2, 0], [13.5, 6]],
             "colour": "dark"},
            {"id": "blush", "type": "blush", "on": "head", "at": {"round": 13, "az": 55}, "size_mm": 7,
             "colour": "pink", "mirror": True},
        ],
    }


class PuffyHeartTests(unittest.TestCase):
    """A stuffed heart worked in one piece from its point: `cleft` is the stitch that pulls the middle of its top down."""
    HEART = {"id": "heart", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1", "12", "6"], "colour": "red", "stuff": "firm",
             "flatten": 0.5, "cleft": 4.5}

    def _toy(self, **keys):
        return {"name": "heart", "yarn": YARN, "colours": {"red": "#d8434e"}, "parts": [{**copy.deepcopy(self.HEART), **keys}],
                "assembly": [{"part": "heart"}], "face": []}

    def test_the_top_dips_between_two_lobes(self):
        def top(spec, share):
            """How high the heart is at this share of its half width."""
            P = Toy(spec).inst["heart"].samples()[0]
            wide = np.abs(P[:, 0]).max()
            return P[np.abs(np.abs(P[:, 0]) - share * wide) < 0.08 * wide, 1].max()
        heart, plain = self._toy(), self._toy(cleft=0.0)
        self.assertGreater(top(heart, 0.45) - top(heart, 0.0), 2.0)
        self.assertLess(top(plain, 0.45), top(plain, 0.0))
        self.assertAlmostEqual(top(heart, 0.8), top(plain, 0.8), delta=0.6)             # (its sides stay where they are)

    def test_words_and_back(self):
        with tempfile.TemporaryDirectory() as d:
            write_patterns(Toy(self._toy()), Path(d))
            en, ru = ((Path(d) / f"PATTERN_{lang}.md").read_text(encoding="utf8") for lang in ("EN", "RU"))
        self.assertIn("Shape the two lobes of the heart", en)
        self.assertIn("Сделайте ложбинку между двумя половинками сердечка", ru)
        back = to_spec(en, name="heart")[0]
        self.assertEqual(next(p for p in back["parts"] if p["id"] == "heart")["cleft"], 4.5)
        self.assertLess(compare(self._toy(), back)[0]["max_mm"], 0.5)

    def test_it_grows_with_the_yarn(self):
        from .stylekit._s0610_common import set_yarn
        spec = self._toy()
        set_yarn(spec, "Bulky")
        self.assertGreater(next(p for p in spec["parts"] if p["id"] == "heart")["cleft"], 6.0)

    def test_a_long_top_is_closed_with_a_straight_seam(self):
        """All the stitches of an oval's last round pulled together would make a point of a slice of toast."""
        toast = {"id": "toast", "rounds": ["ch 9", "even 5"], "colour": "red", "stuff": "light", "end": "closed"}
        spec = {"name": "toast", "yarn": YARN, "colours": {"red": "#d8a05e"}, "parts": [toast], "assembly": [{"part": "toast"}],
                "face": []}
        n = expand(toast["rounds"])[-1].n
        with tempfile.TemporaryDirectory() as d:
            write_patterns(Toy(spec), Path(d))
            en, ru = ((Path(d) / f"PATTERN_{lang}.md").read_text(encoding="utf8") for lang in ("EN", "RU"))
        self.assertIn(f"({n // 2} st against {n - n // 2} st)", en)
        self.assertIn("ровным швом вдоль длинной стороны овала", ru)
        self.assertNotIn("weave it through the front loops", en)
        self.assertEqual(to_spec(en, name="toast")[0]["parts"][0].get("end", "closed"), "closed")


class ViewerLayerTests(unittest.TestCase):
    """pattern.json tells the site's viewer what is the character, what is clothing, what is an accessory."""

    def test_ids_read_as_layers(self):
        for pid, want in (("dress_bodice", "clothing"), ("skirt", "clothing"), ("hat", "clothing"),
                          ("bandana_bib", "clothing"), ("socks", "clothing"), ("hat_flower", "clothing"),
                          ("bow", "accessory"), ("bag", "accessory"), ("heart", "accessory"),
                          ("glasses", "accessory"), ("ear_L", "character"), ("front_paw", "character"),
                          ("wing", "character"), ("muzzle", "character"), ("elbow", None), ("starfish", None)):
            self.assertEqual(layer_by_id(pid), want, pid)
        self.assertEqual(layer_by_id("strap"), "accessory")
        self.assertEqual(layer_by_id("strap", garment_items=True), "clothing")

    def test_old_spec_falls_back_to_ids_and_how_a_piece_is_put_on(self):
        spec = {"parts": [{"id": "mug"}, {"id": "handle"}, {"id": "wrap"}, {"id": "lid"}, {"id": "shell"},
                          {"id": "blob"}],
                "assembly": [{"part": "mug"}, {"part": "handle", "on": "mug"},
                             {"part": "wrap", "on": "mug", "around": True}, {"part": "lid", "on": "mug", "wear": True},
                             {"part": "shell", "on": "mug", "wear": True}, {"part": "blob", "on": "mug"}],
                "face": [{"type": "safety_eye", "on": "blob"}]}
        got = part_layers(spec)
        # the root piece is the toy itself whatever its id says; a worn turtle shell is the turtle
        self.assertEqual(got, {"mug": "character", "handle": "character", "wrap": "clothing", "lid": "clothing",
                               "shell": "character", "blob": "character"})

    def test_layer_key_wins_and_its_pieces_follow(self):
        spec = {"parts": [{"id": "body"}, {"id": "wing", "layer": "accessory"}, {"id": "wing_tip"},
                          {"id": "tail", "layer": "clothing"}, {"id": "hat", "layer": "nonsense"}],
                "assembly": [{"part": "body"}]}
        self.assertEqual(part_layers(spec), {"body": "character", "wing": "accessory", "wing_tip": "accessory",
                                             "tail": "clothing", "hat": "clothing"})
        self.assertEqual(face_layer({"id": "eye", "type": "safety_eye"}, "character"), "character")
        self.assertEqual(face_layer({"id": "dress_button", "type": "satin"}, "character"), "clothing")
        self.assertEqual(face_layer({"id": "dress_strap", "type": "strap"}, "character"), "clothing")
        self.assertEqual(face_layer({"type": "strap"}, "character"), "character")
        self.assertEqual(face_layer({"id": "pompom", "type": "pompom"}, "clothing"), "clothing")
        self.assertEqual(face_layer({"id": "spot", "type": "satin", "layer": "accessory"}, "character"), "accessory")

    def test_pattern_json_layers_groups_and_glb_nodes(self):
        toy = Toy(_layers_spec())
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, d)
            model = json.loads((Path(d) / "pattern.json").read_text(encoding="utf8"))
        parts = {p["id"]: p for p in model["parts"]}
        for pid in ("head", "body", "arm", "leg", "ear"):
            self.assertEqual(parts[pid]["layer"], "character", pid)
        for pid in ("dress", "dress_bodice", "bandana", "bandana_bib"):
            self.assertEqual(parts[pid]["layer"], "clothing", pid)
        self.assertEqual(parts["bow"]["layer"], "accessory")
        self.assertEqual(parts["dress_bodice"]["group"], "dress")
        self.assertEqual(parts["bandana_bib"]["group"], "bandana")
        self.assertEqual(parts["arm"]["instances"], ["arm_L", "arm_R"])
        self.assertEqual((parts["head"]["name_en"], parts["head"]["name_ru"]), ("head", "голова"))
        face = {f["instances"][0]: f for f in model["face"] if f["instances"]}
        self.assertEqual(face["eye@head"]["layer"], "character")
        self.assertEqual(face["thread@head"]["layer"], "character")
        self.assertEqual((face["strap@body"]["layer"], face["strap@body"]["group"]), ("clothing", "dress"))
        self.assertEqual((face["button@body"]["layer"], face["button@body"]["group"]), ("clothing", "dress"))
        groups = {g["id"]: g for g in model["groups"]}
        self.assertEqual(groups["dress"]["layer"], "clothing")
        self.assertEqual((groups["dress"]["name_en"], groups["dress"]["name_ru"]), ("dress", "платье"))
        self.assertEqual((groups["bandana"]["name_en"], groups["bandana"]["name_ru"]), ("bandana", "бандана"))
        self.assertTrue({"dress", "dress_bodice", "strap@body", "button@body"} <= set(groups["dress"]["instances"]))
        self.assertTrue({"head", "eye@head", "satin@head", "thread@head"} <= set(groups["head"]["instances"]))
        # every mesh of the built toy (= a GLB node, "#k" aside) is in exactly one group
        owner = {}
        for g in model["groups"]:
            for n in g["instances"]:
                self.assertNotIn(n, owner, n)
                owner[n] = g["id"]
        built = {m["name"] for m in toy.build(ku=2, kv=2)}
        self.assertEqual(built - set(owner), set())
        # no eye, nose or mouth leaves with the clothes, no strap or button stays on the naked toy
        character = {n for g in model["groups"] if g["layer"] == "character" for n in g["instances"]}
        self.assertTrue({"eye@head", "satin@head", "thread@head"} <= character)
        self.assertFalse({"strap@body", "button@body", "bow", "bandana_tie"} & character)

    def test_spec_layer_and_group_reach_pattern_json(self):
        spec = _layers_spec()
        by_id = {p["id"]: p for p in spec["parts"]}
        by_id["bow"]["layer"] = "clothing"
        by_id["bow"]["group"] = "outfit"
        by_id["dress"]["group"] = "outfit"
        by_id["ear"]["layer"] = "accessory"
        model = pattern_model(Toy(spec))
        parts = {p["id"]: p for p in model["parts"]}
        self.assertEqual((parts["bow"]["layer"], parts["bow"]["group"]), ("clothing", "outfit"))
        self.assertEqual(parts["ear"]["layer"], "accessory")
        groups = {g["id"]: g for g in model["groups"]}
        self.assertTrue({"bow", "dress"} <= set(groups["outfit"]["instances"]))
        self.assertEqual(groups["outfit"]["layer"], "clothing")


if __name__ == "__main__":
    unittest.main()
