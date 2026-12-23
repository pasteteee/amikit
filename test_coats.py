"""Coat colours, coat patterns and fur (coats.py, toy._fluff, export.light_fibres).

    python -m unittest amikit.test_coats      (from the folder that holds amikit/)
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import coats, custom, export, starter
from .pattern_text import write_patterns
from .reverse import to_spec
from .toy import Toy


def _make(model="dog", style="chibi", breed=None, ops=None):
    r = starter.make(model, style, breed=breed, ops=ops)
    return r["spec"]


def _apply(spec, *ops):
    spec = copy.deepcopy(spec)
    for op in ops:
        custom.apply_op(spec, op)
    return spec


def _zone_ids(spec, pid):
    return [z.get("id") for z in custom._part(spec, pid).get("colours", [])]


class EyesOnDarkCoats(unittest.TestCase):
    def test_a_dark_bead_on_a_black_coat_gets_a_white_rim(self):
        spec = _apply(_make(), {"op": "colour", "target": "all", "colour": "#1c1a1a"})
        eyes = [f for f in spec["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes)
        for f in eyes:
            self.assertGreater(float(f.get("white_mm", 0)), 0, f)

    def test_a_light_coat_keeps_plain_beads(self):
        spec = _apply(_make(), {"op": "colour", "target": "all", "colour": "#e8dcc8"})
        for f in spec["face"]:
            if f.get("type") == "safety_eye":
                self.assertFalse(f.get("white_mm"), f)

    def test_stitched_eyes_on_a_dark_coat_take_a_pale_thread(self):
        spec = _make("cat", "weighted")
        spec = _apply(spec, {"op": "colour", "target": "all", "colour": "#1c1a1a"})
        stitched = [f for f in spec["face"] if f.get("type") == "stitch" and str(f.get("id", "")).startswith("eye")]
        self.assertTrue(stitched)
        for f in stitched:
            self.assertGreater(coats.lightness(spec, f.get("colour", "black")), coats.DARK_L, f)


class Markings(unittest.TestCase):
    def test_muzzle_colour_without_a_muzzle_piece_is_a_patch_round_the_nose(self):
        spec = _make("cat", "chibi")
        self.assertNotIn("muzzle", custom.roles(spec))
        spec = _apply(spec, {"op": "colour", "target": "muzzle", "colour": "white"})
        host = coats.face_frame(spec)[0]
        self.assertIn("muzzle", _zone_ids(spec, host))

    def test_bib_cap_and_cheek_patch(self):
        spec = _apply(_make("bear", "chibi"), {"op": "marking", "kind": "bib", "colour": "white"},
                      {"op": "marking", "kind": "cap", "colour": "#3a2a20"},
                      {"op": "marking", "kind": "cheek_patch", "colour": "white"})
        all_ids = [z.get("id") for p in spec["parts"] for z in p.get("colours", [])]
        for want in ("bib", "cap"):
            self.assertTrue(any(want in str(i) for i in all_ids), (want, all_ids))
        Toy(spec).build(ku=2, kv=2)

    def test_wrinkles_sit_above_the_eyes(self):
        spec = _apply(_make("cat", "chibi", breed="sphynx"), {"op": "marking", "kind": "wrinkles"})
        host, er, _eaz, down, _nr, _low = coats.face_frame(spec)
        lines = [f for f in spec["face"] if str(f.get("id", "")).startswith("wrinkle")]
        self.assertEqual(len(lines), 3)
        for f in lines:
            self.assertEqual(f["on"], host)
            self.assertTrue(all((r - er) * down < 0 for r, _ in f["points"]), f["points"])
        again = _apply(spec, {"op": "marking", "kind": "wrinkles", "count": 2})
        self.assertEqual(len([f for f in again["face"] if str(f.get("id", "")).startswith("wrinkle")]), 2)


class Patterns(unittest.TestCase):
    CASES = {"merle": ("dog", {"colour": "#5a5a62"}), "brindle": ("dog", {"colour": "#2b2018"}),
             "tortie": ("cat", {"colours": ["#2b2018", "#c8742c"]}), "roan": ("dog", {"colour": "#5a3a28"}),
             "leopard": ("cat", {"colour": "#2b2018"}), "cheetah": ("cat", {"colour": "#2b2018"})}

    def test_each_pattern_marks_the_coat_and_builds(self):
        for kind, (model, extra) in self.CASES.items():
            with self.subTest(kind=kind):
                base = _make(model, "chibi")
                spec = _apply(base, dict({"op": "marking", "kind": kind}, **extra))
                # colour changes in the rounds, or marks embroidered on them (leopard, cheetah)
                added = sum(len(p.get("colours", [])) for p in spec["parts"]) - sum(
                    len(p.get("colours", [])) for p in base["parts"]) + len(spec["face"]) - len(base["face"])
                self.assertGreater(added, 0)
                Toy(spec).build(ku=2, kv=2)

    def test_patterns_are_repeatable(self):
        base = _make("dog", "chibi")
        a = _apply(base, {"op": "marking", "kind": "merle", "colour": "#5a5a62"})
        b = _apply(base, {"op": "marking", "kind": "merle", "colour": "#5a5a62"})
        self.assertEqual(json.dumps(a["parts"], sort_keys=True), json.dumps(b["parts"], sort_keys=True))


class Fur(unittest.TestCase):
    def test_brushed_coat_marks_the_coat_pieces_only(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        fl = {p["id"]: p.get("fluff") for p in spec["parts"]}
        self.assertTrue(fl.get("head") and fl.get("body"))
        for pid, v in fl.items():
            if custom.role_of(pid) not in coats.FUR_ROLE:
                self.assertIsNone(v, pid)
        off = _apply(spec, {"op": "coat", "kind": "brushed", "amount": 0})
        self.assertFalse(any(p.get("fluff") for p in off["parts"]))

    def test_kinds_and_bounds(self):
        spec = _make("dog", "chibi")
        self.assertTrue(_apply(spec, {"op": "coat", "kind": "boucle"})["parts"][0].get("fluff", {}) is not None)
        with self.assertRaises(ValueError):
            _apply(spec, {"op": "coat", "kind": "brushed", "amount": 2})
        with self.assertRaises(ValueError):
            _apply(spec, {"op": "coat", "kind": "brushed", "length": 9})

    def test_halo_builds_off_the_face_and_is_known(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        toy = Toy(spec)
        parts = toy.build(ku=2, kv=2)
        self.assertFalse([f for f in toy.flags if "fluff" in f and "unknown" in f])
        halo = [m for m in parts if m.get("fluff")]
        self.assertTrue(halo)
        self.assertTrue(all(m["name"].startswith("fringe@") and len(m["FIBRES"]) for m in halo))
        eyes = [m for m in parts if (m.get("face_item") or {}).get("type") == "safety_eye"]
        self.assertTrue(eyes)
        from scipy.spatial import cKDTree
        kd = cKDTree(np.vstack([m["V"] for m in eyes]))
        roots = np.vstack([m["V"][m["FIBRES"][:, 0]] for m in halo])
        self.assertGreater(float(kd.query(roots)[0].min()), 0.5)       # no fibre grows out of an eye

    def test_brushing_round_trips_through_the_written_pattern(self):
        for kind in ("brushed", "boucle", "silky"):
            with self.subTest(kind=kind):
                spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": kind})
                d = Path(tempfile.mkdtemp())
                write_patterns(Toy(spec), d)
                text = (d / "PATTERN_EN.md").read_text(encoding="utf8")
                self.assertIn("<!-- fluff ", text)
                back, _log = to_spec(text, name=spec.get("name"))
                a = {p["id"]: p["fluff"] for p in spec["parts"] if p.get("fluff")}
                b = {p["id"]: p["fluff"] for p in back["parts"] if p.get("fluff")}
                self.assertEqual(a, b)


class LightFibres(unittest.TestCase):
    def test_export_thins_fibres_and_keeps_ao_aligned(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        parts = Toy(spec).build(ku=2, kv=2)
        n = sum(len(p["V"]) for p in parts)
        ao = np.linspace(0, 1, n + 7)                  # 7 floor vertices after the last part
        light, ao2, _ = export.light_fibres(parts, ao)
        fib_before = sum(len(p["V"]) for p in parts if p.get("FIBRES") is not None)
        fib_after = sum(len(p["V"]) for p in light if p.get("fluff") or p["name"].startswith("fringe@"))
        self.assertLess(fib_after, fib_before / 3)
        self.assertLess(fib_after, export.FIBRE_BUDGET * 1.6)
        self.assertEqual(len(ao2), sum(len(p["V"]) for p in light) + 7)
        solid = [p for p in parts if p.get("FIBRES") is None]
        self.assertTrue(all(any(q is p for q in light) for p in solid))   # other meshes pass through untouched

    def test_curls_stay_curls(self):
        """A curly lock keeps enough rings to follow its bends, a straight one keeps few; every tube is closed."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        import trimesh
        rings = {}
        for curl in (0.0, 240.0):
            spec = _make("dog", "chibi")
            spec["face"] = [{"type": "fringe", "on": "head", "points": [[4, -40], [4, 0], [4, 40]], "count": 6,
                             "seed": 3, "length_mm": 20, "thickness_mm": 3, "colours": [spec["parts"][0]["colour"]],
                             "curl": curl, "droop": 0.0, "brushed": 0.7}]
            light, _, _ = export.light_fibres(Toy(spec).build(ku=2, kv=2))
            locks = [p for p in light if p["name"].startswith("fringe@")]
            self.assertTrue(locks)
            sizes = []
            for p in locks:
                self.assertTrue(trimesh.Trimesh(p["V"], p["F"], process=False).is_watertight)
                a, b, c = np.transpose(p["F"])
                edges = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, c])), shape=(len(p["V"]),) * 2)
                sizes += [np.bincount(connected_components(edges, directed=False)[1]) // 3]
            rings[curl] = float(np.median(np.concatenate(sizes)))
        self.assertLessEqual(rings[0.0], 6)
        self.assertGreaterEqual(rings[240.0], 8)

    def test_parts_without_fibres_are_unchanged(self):
        parts = Toy(_make("cat", "chibi")).build(ku=2, kv=2)
        parts = [p for p in parts if p.get("FIBRES") is None]
        light, ao, asp = export.light_fibres(parts)
        self.assertIs(light, parts)
        self.assertIsNone(ao)


if __name__ == "__main__":
    unittest.main()
