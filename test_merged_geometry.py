"""Tests of the 2026-12-07 merged-geometry fixes: a soft `cheek` sculpt is a broad dome (no diamond corners), the
puffy 3D bow (preset bow, entry `across`), a flat piece at a pole lies on its parent (and a floating one is
flagged), the bandana preset (neckband + triangle bib edge to edge + tie end, upright and quadruped), the skirt's
default waist and the "skirt swallows legs" flag, and lop ears that hug the head (plump, half turned, flagged when
they stick out).

Run from the folder that contains amikit/:  python -m unittest amikit.test_merged_geometry
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .toy import BOW_TURNS, Toy, _norm
from . import presets
from .rounds import counts

# a standing bunny (lop ears, cheek sculpt, preset bow on the head, preset skirt with no waist round) and a quadruped
# corgi (horizontal body) wearing a preset bandana round its head's neck
_SPECS = {
    "bunny_bow_skirt": '{"name":"t_bunny","title":"Test bunny in dress","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":3.8,"round_mm":3.4,"thickness_mm":1.8},"colours":{"main":"#efe3d3","pink":"#f2a3b0","dress":"#9cc7e8","black":"#1a1a1a"},"parts":[{"id":"head","preset":"cute_head","max":54,"colour":"main","end":"closed","sculpt":[{"at":{"round":20,"az":62},"radii":[2.6,40],"mm":4.2,"mirror":true,"kind":"cheek"}]},{"id":"body","rounds":["mr 6","inc 6 to 42","even 8","dec 6 to 24","even 2"],"colour":"main","end":"open","stuff":"firm"},{"id":"ear","preset":"ear","kind":"lop","colour":"main","inner":"pink"},{"id":"leg","rounds":["mr 6","inc 6 to 18","blo 18","even 1","dec 6 to 12","even 5"],"colour":"main","end":"open","stuff":"firm"},{"id":"arm","rounds":["mr 6","12","even 6","9"],"colour":"main","end":"open","stuff":"light"},{"id":"skirt","preset":"skirt","waist":42,"colour":"dress"},{"id":"bow","preset":"bow","colour":"pink"}],"assembly":[{"part":"body","axis":[0,1,0]},{"part":"head","on":"body","at":{"round":"end"},"attach":"end","dir":[0,1,0],"sink":5},{"part":"ear","on":"head","at":{"round":6,"az":72},"mirror":true},{"part":"leg","on":"body","at":{"round":3,"az":68},"dir":[0.12,-1,0.04],"mirror":true},{"part":"arm","on":"body","at":{"round":16,"az":80},"dir":[0.3,-1,0.15],"mirror":true},{"part":"skirt","on":"body"},{"part":"bow","on":"head","at":{"round":3,"az":0}}],"face":[{"type":"safety_eye","on":"head","at":{"round":15,"az":24},"size_mm":10,"mirror":true}]}',
    "corgi_bandana_preset": '{"name":"t_corgi","title":"Test corgi in bandana","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":3.8,"round_mm":3.4,"thickness_mm":1.8},"colours":{"ginger":"#de8a37","cream":"#f1e7d8","red":"#c8443c","black":"#1a1a1a"},"parts":[{"id":"head","preset":"cute_head","max":48,"colour":"ginger","end":"closed"},{"id":"body","rounds":["mr 6","inc 6 to 42","even 12","dec 6 to 6"],"colour":"ginger","end":"closed","stuff":"firm"},{"id":"paw","rounds":["mr 6","12","blo 12","15","even 4","12"],"colour":"ginger","end":"open","stuff":"firm"},{"id":"ear","preset":"ear","kind":"pointed","colour":"ginger"},{"id":"tail","rounds":["mr 6","12","even 1","9"],"colour":"ginger","end":"open"},{"id":"bandana","preset":"bandana","colour":"red"}],"assembly":[{"part":"body","axis":[0,0,1]},{"part":"head","on":"body","at":{"round":19,"az":0},"attach":"end","dir":[0,1,0.1],"sink":10,"sink_dir":"axis"},{"part":"ear","on":"head","at":{"round":5,"az":62},"dir":[0.5,1,0],"mirror":true},{"part":"paw","name":"front_paw","on":"body","at":{"round":17,"az":140},"dir":[0.3,-1,0.4],"mirror":true},{"part":"paw","name":"hind_paw","on":"body","at":{"round":7,"az":140},"dir":[0.3,-1,-0.15],"mirror":true},{"part":"tail","on":"body","at":{"round":4,"az":0},"dir":[0,0.5,-1]},{"part":"bandana","on":"head","at":{"round":"end"}}],"face":[{"type":"safety_eye","on":"head","at":{"round":14,"az":24},"size_mm":9,"mirror":true}]}',
    # review audit 2: the documented pinafore on a 66-st bunny on short legs, a beanie on a penguin with brows
    "a2_bunny_pinafore": '{"name":"template_standing_biped","title":"Starting standing biped","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":3.8,"round_mm":3.4,"thickness_mm":1.8},"colours":{"main":"#f6e8d4","belly":"#e4ada9","pink":"#e3a3b3","dark":"#4a2e22","blush":"#f2b6b0"},"parts":[{"id":"head","rounds":["mr 6","inc 6 to 54","even 6","dec 6 to 6"],"colour":"main","end":"closed","stuff":"firm"},{"id":"body","rounds":["mr 6","inc 6 to 66","blo","even 12","dec 6 to 18"],"colour":"main","end":"open","stuff":"firm"},{"id":"arm","rounds":["mr 6","12","even 7","9"],"colour":"main","end":"open"},{"id":"leg","rounds":["mr 6","inc 6 to 24","blo 24","even 1","dec 6 to 18","even 5"],"colour":"main","end":"open","stuff":"firm"},{"id":"ear","preset":"ear","kind":"lop","length":18,"colour":"main"},{"id":"bow","preset":"bow","colour":"pink"},{"id":"dress","preset":"pinafore","colour":"pink","straps":true,"buttons":true}],"assembly":[{"part":"body","axis":[0,1,0]},{"part":"head","on":"body","at":{"round":"end"},"attach":"end","dir":[0,1,0],"sink":4},{"part":"arm","on":"body","at":{"round":25.6,"az":80},"dir":[0.3,-1,0.15],"mirror":true},{"part":"leg","on":"body","at":{"round":3,"az":62},"dir":[0.08,-1,0.03],"mirror":true},{"part":"ear","on":"head","at":{"round":6,"az":80},"mirror":true},{"part":"bow","on":"head","at":{"round":3,"az":0}},{"part":"dress","on":"body"}],"face":[{"id":"eye","type":"safety_eye","on":"head","at":{"round":10,"az":25},"size_mm":10,"mirror":true,"highlight":true},{"id":"nose","type":"satin","on":"head","at":{"round":12,"az":0},"width_mm":7,"height_mm":5,"shape":"oval","colour":"dark"},{"id":"mouth","type":"stitch","on":"head","points":[[13.5,-6],[14.2,0],[13.5,6]],"colour":"dark","thickness_mm":1.0},{"id":"brow","type":"stitch","on":"head","points":[[8,18],[7.5,24],[8,30]],"colour":"dark","thickness_mm":1.0,"mirror":true},{"id":"blush","type":"blush","on":"head","at":{"round":12,"az":45},"size_mm":9,"colour":"blush","mirror":true}]}',
    "a2_penguin_beanie": '{"name":"template_sitting_biped","title":"Starting sitting biped","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":3.8,"round_mm":3.4,"thickness_mm":1.8},"colours":{"main":"#88a5b8","belly":"#eddfcb","mustard":"#e3b23c","dark":"#222222","blush":"#f2b0a8","cream":"#f4ecd8"},"parts":[{"id":"head","rounds":["mr 6","inc 6 to 48","even 6","dec 6 to 6"],"colour":"main","end":"closed","stuff":"firm"},{"id":"body","rounds":["mr 6","inc 6 to 66","blo","even 15","dec 6 to 18"],"colour":"main","end":"open","stuff":"firm"},{"id":"arm","rounds":["mr 6","12","even 8","9"],"colour":"main","end":"open"},{"id":"leg","rounds":["mr 6","12","18","even 5","15"],"colour":"main","end":"open","stuff":"firm"},{"id":"hat","preset":"beanie","cuff":2,"pompom":true,"colour":"mustard"},{"id":"scarf","preset":"scarf","colour":"mustard","stripe":"cream"}],"assembly":[{"part":"body","axis":[0,1,0]},{"part":"head","on":"body","at":{"round":"end"},"attach":"end","dir":[0,1,0],"sink":4},{"part":"arm","on":"body","at":{"round":28.0,"az":80},"dir":[0.3,-1,0.15],"mirror":true},{"part":"leg","on":"body","at":{"round":15,"az":30},"dir":[0.12,-0.08,1],"mirror":true},{"part":"hat","on":"head","at":{"round":1}},{"part":"scarf","on":"body","at":{"round":"end"}}],"face":[{"id":"eye","type":"safety_eye","on":"head","at":{"round":10,"az":25},"size_mm":10,"mirror":true,"highlight":true},{"id":"nose","type":"satin","on":"head","at":{"round":12,"az":0},"width_mm":7,"height_mm":5,"shape":"oval","colour":"dark"},{"id":"mouth","type":"stitch","on":"head","points":[[13.5,-6],[14.2,0],[13.5,6]],"colour":"dark","thickness_mm":1.0},{"id":"brow","type":"stitch","on":"head","points":[[8,18],[7.5,24],[8,30]],"colour":"dark","thickness_mm":1.0,"mirror":true},{"id":"blush","type":"blush","on":"head","at":{"round":12,"az":45},"size_mm":9,"colour":"blush","mirror":true}]}',
}


def _n(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _m(name):
    return json.loads(_SPECS[name])


def _rebuild(toy):
    from .pattern_text import write_patterns
    from .reverse import to_spec, build_toy
    with tempfile.TemporaryDirectory() as d:
        write_patterns(toy, Path(d))
        en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
    r = to_spec(en)
    return en, build_toy(r[0] if isinstance(r, tuple) else r)


class TestSoftCheekSculpt(unittest.TestCase):
    """Problem 1: a narrow `cheek` sculpt peak (radii [2.6, 40], 4.5 mm) used to raise a 2-3 round ridge: a
    diamond-faceted head. A soft kind is now a broad low dome whatever radii it is given."""

    def _head(self, sculpt):
        from .piece import PieceDef
        yarn = {"stitch_mm": 3.8, "round_mm": 3.4, "thickness_mm": 1.8}
        return PieceDef("head", {"id": "head", "rounds": presets.head_rounds(54), "end": "closed", "stuff": "firm",
                                 "sculpt": sculpt}, yarn)

    def test_kernel_is_widened_and_slope_limited(self):
        from .piece import sculpt_kernel, SCULPT_MAX_SLOPE
        dr, da, mm, soft = sculpt_kernel({"radii": [2.6, 40], "mm": 9.0, "kind": "cheek"}, 26, 3.4)
        self.assertTrue(soft)
        self.assertGreaterEqual(dr, 0.22 * 26 - 1e-9)
        self.assertGreaterEqual(da, 48.0)  # (58 in practice)
        self.assertLessEqual(mm, SCULPT_MAX_SLOPE * dr * 3.4 + 1e-9)
        # other kinds (a needle-sculpted indent) keep their radii
        self.assertEqual(sculpt_kernel({"radii": [2.6, 40], "mm": -2.0, "kind": "indent"}, 26, 3.4)[:2], (2.6, 40.0))

    def _bumps(self, sculpt):
        plain, sc = self._head([]), self._head(sculpt)
        ts = np.linspace(8.0, plain.M - 4.0, 140)
        th = np.full_like(ts, np.radians(62.0))
        P, Q = sc.local_points(ts, th, sculpt_sign=1.0), plain.local_points(ts, th, sculpt_sign=1.0)
        bump = np.hypot(P[:, 0], P[:, 1]) - np.hypot(Q[:, 0], Q[:, 1])
        z = (ts - ts[0]) * sc.h
        azs = np.linspace(0, 140, 141)
        tt = np.full_like(azs, 18.5)
        P2 = sc.local_points(tt, np.radians(azs), sculpt_sign=1.0)
        Q2 = plain.local_points(tt, np.radians(azs), sculpt_sign=1.0)
        r2 = np.hypot(Q2[:, 0], Q2[:, 1])
        b2 = np.hypot(P2[:, 0], P2[:, 1]) - r2
        arc = np.radians(azs) * float(r2.mean())
        k_len = float(np.abs(np.gradient(np.gradient(bump, z), z)).max())
        k_round = float(np.abs(np.gradient(np.gradient(b2, arc), arc)).max())
        return bump, k_len, k_round

    def test_cheek_profile_has_no_sharp_break(self):
        narrow = [{"at": {"round": 19, "az": 62}, "radii": [2.6, 40], "mm": 4.5, "mirror": True, "kind": "cheek"}]
        bump, k_len, k_round = self._bumps(narrow)
        self.assertGreater(bump.max(), 2.5, "the cheek still swells")
        # curvature of the swell (mm per mm^2; a radius of curvature of at least ~7 mm): no crease, no corner
        self.assertLess(k_len, 0.15)
        self.assertLess(k_round, 0.15)
        # the same zone without a soft kind keeps the old narrow peak: 2-3x sharper both ways (a ridge)
        hard = [dict(narrow[0], kind="instep")]
        _, k_len_h, k_round_h = self._bumps(hard)
        self.assertGreater(k_len_h, 2 * k_len)
        self.assertGreater(k_round_h, 1.5 * k_round)


class TestBowAndFlat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _m("bunny_bow_skirt")
        cls.toy = Toy(cls.spec)

    def test_bow_expands_to_a_puffy_tube_with_a_knot(self):
        self.assertEqual(next(p for p in presets.expand(self.spec, keep=presets.KEEP_PRESETS)["parts"] if p["id"] == "bow").get("preset"),
                         "bow", "kept a preset in a spec that is edited: the build sizes it for the head")
        out = presets.expand(self.spec, keep=())
        bow = next(p for p in out["parts"] if p["id"] == "bow")
        c = counts(bow["rounds"])
        self.assertEqual(bow["end"], "closed")
        self.assertEqual(bow["stuff"], "light")
        mid = c[len(c) // 3: 2 * len(c) // 3]
        self.assertLess(min(mid), 0.7 * max(c), "a pinched knot between two loops")
        e = next(x for x in out["assembly"] if x["part"] == "bow")
        self.assertTrue(e["across"])

    def test_toy_sized_presets_follow_the_head_after_an_edit(self):
        """The live loop: a beanie, a bow and a wing were turned into rounds by the first edit (autofit), sized for
        the first head, and stayed that size when the fit resized the head. They stay presets through edits and
        the build sizes them for the toy as it is."""
        from . import edit
        spec = _m("a2_penguin_beanie")
        girth = {}
        for f in (1.0, 1.4):
            new, _ = edit.apply(spec, [{"op": "scale_part", "part": "head", "factor": f}] if f != 1.0 else
                                [{"op": "set", "path": "assembly.head.sink", "value": 3}])
            hat = next(p for p in new["parts"] if p["id"] == "hat")
            self.assertEqual(hat.get("preset"), "beanie")
            self.assertNotIn("rounds", hat)
            built = next(p for p in presets.expand(new, keep=())["parts"] if p["id"] == "hat")
            girth[f] = max(counts(built["rounds"]))
        self.assertGreater(girth[1.4], girth[1.0] + 12, "the hat is made for the head as it is after the edit")
        new, _ = edit.apply(_m("bunny_bow_skirt"), [{"op": "set", "path": "assembly.head.sink", "value": 3}])
        self.assertEqual(next(p for p in new["parts"] if p["id"] == "bow").get("preset"), "bow")

    def test_a_resized_beanie_stays_a_preset_and_has_a_folded_cuff(self):
        """A resize of a toy-sized preset is kept as its `size`, not as rounds that stop following the head; the
        beanie's ribbing is worked double and its last rounds are turned up (a cuff standing proud of the crown)."""
        from . import edit
        spec = _m("a2_penguin_beanie")
        built = next(p for p in presets.expand(spec, keep=())["parts"] if p["id"] == "hat")
        self.assertGreater(built.get("fold", 0), 0)
        self.assertIn(f"x{2 * built['fold']}", built["rounds"][-1])
        new, _ = edit.apply(spec, [{"op": "scale_part", "part": "hat", "factor": 1.2}])
        hat = next(p for p in new["parts"] if p["id"] == "hat")
        self.assertEqual(hat.get("preset"), "beanie")
        self.assertAlmostEqual(hat["size"], 1.2, places=2)
        big = next(p for p in presets.expand(new, keep=())["parts"] if p["id"] == "hat")
        self.assertGreater(max(counts(big["rounds"])), max(counts(built["rounds"])))

    def test_beanie_depth_key_sets_how_far_the_hat_comes_down(self):
        spec = _m("a2_penguin_beanie")
        deep = {}
        for d in (25, 45):
            sp = json.loads(json.dumps(spec))
            hat = next(p for p in sp["parts"] if p["id"] == "hat")
            hat.pop("rounds", None)
            hat["depth"] = d
            built = next(p for p in presets.expand(sp, keep=())["parts"] if p["id"] == "hat")
            vis = built["rounds"][:-1] + [f"rib {max(counts(built['rounds']))} x{built['fold']}"]
            deep[d] = presets.body_profile(vis, 3.6, 4.0)[-1]
        self.assertGreater(deep[45], deep[25] + 12)
        self.assertLess(abs(deep[45] - 45), 6)

    def test_beanie_worn_back_comes_down_at_the_nape_and_rests_on_the_crown(self):
        spec = _m("a2_penguin_beanie")
        hat = next(p for p in spec["parts"] if p["id"] == "hat")
        hat.pop("rounds", None)
        hat.pop("pompom", None)
        hat.update(depth=22, depth_back=38)
        t = Toy(spec)
        ms = {m["name"]: m["V"] for m in t.build(ku=2, kv=2)}
        hv, head = ms["hat"], ms["head"]
        cx, cz = float(head[:, 0].mean()), float(head[:, 2].mean())
        ang = np.degrees(np.arctan2(hv[:, 0] - cx, hv[:, 2] - cz))
        top = float(hv[:, 1].max())
        front = top - float(hv[np.abs(ang) < 15][:, 1].min())
        back = top - float(hv[np.abs(ang) > 165][:, 1].min())
        self.assertLess(abs(front - 22), 6, "as deep on the forehead as asked")
        self.assertLess(abs(back - 38), 6, "... and on the nape")
        self.assertGreater(back - front, 10, "worn back: lower at the nape")
        # (a leaning dome's highest point is its forward shoulder, a few mm over its pole: flush is about 5, a little
        # more since its crown is round)
        self.assertLess(top - float(head[:, 1].max()), 6.5, "its dome rests on the crown (no hover)")
        built = next(p for p in t.spec["parts"] if p["id"] == "hat")
        head_p = next(p for p in t.spec["parts"] if p["id"] == "head")
        self.assertGreaterEqual(max(counts(built["rounds"])), max(counts(head_p["rounds"])) - 6,
                                "as wide as the head under its edge")
        e = next(x for x in t.spec["assembly"] if x["part"] == "hat")
        self.assertGreater(e["dir"][2], 0.1, "its axis leans: opening down and forward")
        self.assertFalse([f for f in t.flags if "hat" in f], t.flags)

    def test_beanie_level_with_depth_does_not_hover(self):
        for d in (30, 45):
            spec = _m("a2_penguin_beanie")
            hat = next(p for p in spec["parts"] if p["id"] == "hat")
            hat.pop("rounds", None)
            hat.pop("pompom", None)
            hat["depth"] = d
            t = Toy(spec)
            ms = {m["name"]: m["V"] for m in t.build(ku=2, kv=2)}
            top = float(ms["hat"][:, 1].max())
            self.assertLess(top - float(ms["head"][:, 1].max()), 5.5, f"depth {d}: the dome rests on the crown")
            self.assertLess(abs(top - float(ms["hat"][:, 1].min()) - d), 7, f"depth {d}: as deep as asked")

    def test_bow_is_3d_faces_front_and_sits_on_the_head(self):
        t = self.toy
        bow, head = t.inst["bow"], t.inst["head"]
        P, _, _ = bow.samples(per_round=3, per_stitch=1.0)
        # (on the crown it lies on the head, its face turned up and forward: measured in its own frame)
        e = next(x for x in t.entries if x["part"] == "bow")
        R = np.stack([_n(e["dir"]), np.cross(_n(e["face"]), _n(e["dir"])), _n(e["face"])], 1)
        ext = ((P - P.mean(0)) @ R).max(0) - ((P - P.mean(0)) @ R).min(0)
        self.assertGreater(ext[0], 1.5 * ext[2], "its broad face looks out (wider side to side than deep)")
        self.assertGreater(_n(e["face"])[1], 0.4, "seated on the crown it lies on it, face turned up")
        self.assertLessEqual(float(head.signed_distance(P)[0].max()), 17.5, "no crest standing on the crown")
        self.assertGreater(ext[2], 6.0, "a puffy 3D bow, not a flat ruler")
        self.assertGreaterEqual(ext[2], 0.4 * ext[0], "chubby from the side (depth >= 0.4 width), not a fin")
        self.assertLess(float(head.signed_distance(P)[0].min()), 0.0, "its knot is sewn into the head")
        # every round rests on the head: the lowest point of each round is no more than 3 mm off it
        ths = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        n = head.point(3, 0)[1]
        for tt in np.linspace(0.5, bow.p.M - 0.5, 12):
            X = bow.base(np.full_like(ths, tt), ths)
            low = X[np.argmin(X @ n)]
            self.assertLess(float(head.signed_distance(low[None])[0][0]), 3.0)
        self.assertFalse([f for f in t.flags if f.startswith("bow")])

    def test_bow_loops_are_widest_at_their_ends(self):
        out = presets.expand(self.spec, keep=())
        c = counts(next(p for p in out["parts"] if p["id"] == "bow")["rounds"])
        k = c.index(min(c[2:-2]))
        self.assertTrue(all(a <= b for a, b in zip(c[k:], c[k + 1:k + 3])), "each loop flares out from the knot")
        self.assertGreaterEqual(max(c), presets.BOW_MIN_MAX)
        self.assertLessEqual(min(c[2:-2]), max(c) // 2)

    def test_preset_part_without_an_entry_is_an_error(self):
        spec = _m("bunny_bow_skirt")
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "bow"]
        with self.assertRaisesRegex(ValueError, "bow.*no assembly entry"):
            Toy(spec)

    def test_bow_pattern_rebuilds_the_same_bow(self):
        en, tb = _rebuild(self.toy)
        self.assertIn("Lay the bow by its knot on this point", en)
        ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        k = next(n for n in tb.inst if "bow" in n)
        a = self.toy.inst["bow"]
        for tt in (0.5, a.p.M / 2, a.p.M - 0.5):
            d = np.abs(a.base(np.full_like(ths, tt), ths) - tb.inst[k].base(np.full_like(ths, tt), ths))
            self.assertLess(float(d.max()), 0.5)

    def test_flat_piece_at_the_pole_lies_on_the_head(self):
        spec = _m("bunny_bow_skirt")
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "bow"] + [
            {"id": "patch", "flat": {"width_st": 8, "rows": 4}, "colour": "pink"}]
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "bow"] + [
            {"part": "patch", "on": "head", "at": {"round": 2, "az": 0}, "conform": True}]
        t = Toy(spec)
        t.build(ku=3, kv=3)
        self.assertFalse([f for f in t.flags if f.startswith("patch") and "floats" in f])
        # a long stiff strip (no conform) on the top of the head: its ends stand in the air
        spec["parts"][-1]["flat"] = {"width_st": 16, "rows": 4}
        spec["assembly"][-1] = {"part": "patch", "on": "head", "at": {"round": 2, "az": 0}}
        t = Toy(spec)
        t.build(ku=3, kv=3)
        self.assertTrue([f for f in t.flags if f.startswith("patch") and "floats" in f])


class TestBlockB(unittest.TestCase):
    """Review block B: a clean lop ear sewn high (round 5 az 82, or with a designer's [0.85, -0.35, 0]) hangs, a
    bow off the crown lies diagonally on the slope, a quadruped's bandana round a low numeric head round keeps
    its bib on the chest (and a bib on the face is flagged), a pinafore without a waist round dresses the chest."""

    def test_high_lop_ear_hangs_within_24_deg(self):
        for d in (None, [0.85, -0.35, 0.0]):
            spec = _m("bunny_bow_skirt")
            ear = next(p for p in spec["parts"] if p["id"] == "ear")
            ear.pop("length", None)
            e = next(x for x in spec["assembly"] if x["part"] == "ear")
            e["at"] = {"round": 5, "az": 82}
            if d:
                e["dir"] = d
            t = Toy(spec)
            parts = t.build(ku=3, kv=3)
            ax, eye_y, H = TestLopEars._ear_axes(None, t, parts)
            for n, (a, tip) in ax.items():
                self.assertLessEqual(a, 24.0, f"{n} {d}")
                self.assertLess(tip[1], eye_y - 0.25 * float(np.ptp(H[:, 1])))
            self.assertFalse([f for f in t.flags if "sticks out" in f], d)

    def test_bow_off_the_crown_lies_on_the_slope(self):
        spec = _m("bunny_bow_skirt")
        next(x for x in spec["assembly"] if x["part"] == "bow")["at"] = {"round": 6, "az": 55}
        t = Toy(spec)
        t.build(ku=3, kv=3)
        bow, head = t.inst["bow"], t.inst["head"]
        P, _, _ = bow.samples(per_round=3, per_stitch=1.0)
        self.assertLessEqual(float(head.signed_distance(P)[0].max()), 17.5, "no crest standing off the head")
        e = next(x for x in t.entries if x["part"] == "bow")
        self.assertLess(e["dir"][1], -0.2, "its loops run down the slope (diagonal)")
        R = np.stack([_n(e["dir"]), np.cross(_n(e["face"]), _n(e["dir"])), _n(e["face"])], 1)
        L = (P - P.mean(0)) @ R
        ext = L.max(0) - L.min(0)
        self.assertGreaterEqual(ext[2] / ext[1], 0.55, "chubby in profile")
        hw = float(np.ptp(head.samples(per_round=1, per_stitch=0.5)[0][:, 0]))
        self.assertLessEqual(ext[0], 0.45 * hw)

    def test_bow_written_beside_the_crown_sits_diagonally_on_the_temple(self):
        for sgn in (1, -1):
            spec = _m("bunny_bow_skirt")
            next(x for x in spec["assembly"] if x["part"] == "bow")["at"] = {"round": 3.5, "az": 55 * sgn}
            t = Toy(spec)
            parts = t.build(ku=2, kv=2)
            e = next(x for x in t.entries if x["part"] == "bow")
            head = t.inst["head"]
            self.assertGreater(e["at"]["round"], 5.0, "down from the crown to the temple")
            self.assertLessEqual(e["at"]["round"], 0.36 * head.p.N)
            d = _n(e["dir"])
            self.assertGreater(d[0] * sgn, 0.5, "its loops run out to the side ...")
            self.assertLess(d[1], -0.4, "... and down the slope: diagonal, not a crest across the crown")
            n = _n(head.point(e["at"]["round"], 55 * sgn)[1])
            self.assertGreater(float(_n(e["face"]) @ n), 0.6, "its face lies on the head, turned a little forward")
            self.assertEqual(t.inst["bow"].p.flatten, presets.BOW_FLATTEN)
            wrap = [m for m in parts if m["name"] == "wrap@bow"]
            self.assertEqual(len(wrap), BOW_TURNS, "the yarn wrapped round the knot")
            P, _, _ = t.inst["bow"].samples(per_round=3, per_stitch=1.0)
            self.assertLessEqual(float(head.signed_distance(P)[0].max()), 17.5)

    def test_quadruped_bandana_on_a_low_head_round_keeps_the_bib_on_the_chest(self):
        spec = _m("corgi_bandana_preset")
        next(e for e in spec["assembly"] if e["part"] == "bandana")["at"] = {"round": 17}
        t = Toy(spec)
        self.assertEqual(next(e for e in t.entries if e["part"] == "bandana_bib")["on"], "body")
        t.build(ku=2, kv=2)
        self.assertFalse([f for f in t.flags if f.startswith("bandana") and ("covers the face" in f or "gap" in f)])
        spec = _m("corgi_bandana_preset")
        next(e for e in spec["assembly"] if e["part"] == "bandana")["at"] = {"round": 17}
        next(p for p in spec["parts"] if p["id"] == "bandana")["bib_on"] = "head"
        t = Toy(spec)
        t.build(ku=2, kv=2)
        # (the bib hangs from the band's lower edge whatever piece it is stated on: it cannot climb the face)
        self.assertFalse([f for f in t.flags if f.startswith("bandana_bib") and "covers the face" in f])
        bib = t.inst["bandana_bib"].samples(per_round=3, per_stitch=1.0)[0]
        band = t.inst["bandana"].samples(per_round=3, per_stitch=1.0)[0]
        self.assertLess(float(np.percentile(bib[:, 1], 90)), float(band[:, 1].max()) + 1.0)

    def test_pinafore_without_a_waist_round_dresses_the_chest(self):
        spec = _m("bunny_bow_skirt")
        sk = next(p for p in spec["parts"] if p["id"] == "skirt")
        sk.clear()
        sk.update({"id": "skirt", "preset": "pinafore", "colour": "pink"})
        out = presets.expand(spec, keep=())
        e = next(x for x in out["assembly"] if x["part"] == "skirt")
        bod = next(p for p in out["parts"] if p["id"] == "skirt_bodice")
        N = len(counts(next(p for p in out["parts"] if p["id"] == "body")["rounds"]))
        R = e["at"]["round"]
        self.assertGreaterEqual(R, 0.45 * N)
        self.assertGreaterEqual(R + len(counts(bod["rounds"])) - 1, 0.72 * N, "the bodice reaches the chest")
        t = Toy(spec)
        t.build(ku=2, kv=2)
        self.assertFalse([f for f in t.flags if "swallows legs" in f])


class TestSkirtWaist(unittest.TestCase):
    def test_default_waist_is_half_way_up_and_legs_show(self):
        spec = _m("bunny_bow_skirt")
        out = presets.expand(spec)
        e = next(x for x in out["assembly"] if x["part"] == "skirt")
        body = next(p for p in out["parts"] if p["id"] == "body")
        z = presets.body_profile(body["rounds"], 3.4, 3.8)
        self.assertGreaterEqual(z[e["at"]["round"] - 1] / z[-1], 0.45)
        t = Toy(spec)
        t.build(ku=3, kv=3)
        self.assertFalse([f for f in t.flags if "swallows legs" in f])

    def test_low_skirt_is_flagged(self):
        spec = _m("bunny_bow_skirt")
        next(x for x in spec["assembly"] if x["part"] == "skirt")["at"] = {"round": 4}
        t = Toy(spec)
        t.build(ku=3, kv=3)
        self.assertTrue([f for f in t.flags if "skirt covers/swallows legs" in f])


class TestBandanaPreset(unittest.TestCase):
    def _gap(self, t, band="bandana", bib="bandana_bib"):
        """The gap a viewer sees between the band's lower front edge and the bib's top edge (mm, the worst place
        across the front): how far short of the edge the bib's stitches stop, measured up the band. <= 0: the bib
        runs in under the band everywhere (one garment)."""
        B, I = t.inst[band], t.inst[bib]
        ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        r0, r1 = B.base(np.full_like(ths, 0.0), ths), B.base(np.full_like(ths, float(B.p.M)), ths)
        lo, hi = (r1, r0) if r1[:, 1].mean() <= r0[:, 1].mean() else (r0, r1)
        if getattr(B, "neck", None) is not None:
            # (a band round a neck joint bridges the crease: its lower edge is seen against the piece under it)
            for _ in range(2):
                sd, _, N = I.app[0].signed_distance(lo)
                lo = lo - sd[:, None] * N
        P, _, _ = I.samples(per_round=4, per_stitch=2.0)
        c = lo.mean(0)
        dx = np.abs(lo[:, 0] - c[0])
        worst = -1e9
        for j in np.nonzero((lo[:, 2] > c[2]) & (dx < 0.5 * dx.max()))[0]:
            up = _norm(hi[j] - lo[j])
            lat = _norm(np.cross(up, np.cross(lo[(j + 1) % 96] - lo[j - 1], up)))
            rel = P - lo[j]
            rel = rel[np.abs(rel @ lat) < 3.0]
            if not len(rel):
                return 99.0
            d = np.linalg.norm(rel, axis=1)
            close = d < 6.0
            worst = max(worst, -float((rel[close] @ up).max()) if close.any() else float(d.min()))
        return worst

    def test_quadruped_bandana_is_one_garment(self):
        spec = _m("corgi_bandana_preset")
        out = presets.expand(spec, keep=())
        ids = {p["id"] for p in out["parts"]}
        self.assertTrue({"bandana", "bandana_bib", "bandana_tie"} <= ids)
        bib_e = next(e for e in out["assembly"] if e["part"] == "bandana_bib")
        self.assertEqual(bib_e["on"], "body", "on a quadruped the bib lies on the chest")
        t = Toy(spec)
        self.assertLessEqual(self._gap(t), 0.0)
        self.assertFalse([f for f in t.flags if f.startswith("bandana") and ("gap" in f or "buried" in f)])

    def test_upright_bandana_is_one_garment(self):
        spec = _m("bunny_bow_skirt")
        spec["parts"].append({"id": "bandana", "preset": "bandana", "colour": "pink"})
        spec["assembly"].append({"part": "bandana", "on": "body", "at": {"round": "end"}})
        t = Toy(spec)
        bib_e = next(e for e in t.entries if e["part"] == "bandana_bib")
        self.assertEqual(bib_e["on"], "body")
        self.assertLessEqual(self._gap(t), 0.0)
        t.build(ku=2, kv=2)
        self.assertFalse([f for f in t.flags if f.startswith("bandana") and ("gap" in f or "face" in f
                                                                             or "floats" in f)], t.flags)

    def test_long_bib_lies_on_the_table_in_front_of_a_ball_toy(self):
        """A triangle longer than the way down to the table does not lift the toy: its tip lies in front of it."""
        spec = {"name": "ball", "yarn": {"weight": "DK", "hook_mm": 2.5}, "colours": {"tan": "#c99a6a", "red": "#c0392b"},
                "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 8", "dec 6 to 12"], "colour": "tan",
                           "end": "closed", "stuff": "firm"},
                          {"id": "band", "rounds": ["ring 44", "even 1"], "colour": "red", "end": "open", "stuff": "none"},
                          {"id": "bib", "motif": {"kind": "triangle", "width": 14}, "colour": "red"}],
                "assembly": [{"part": "body", "axis": [0, 1, 0]},
                             {"part": "band", "on": "body", "at": {"round": 9.5}, "around": True},
                             {"part": "bib", "on": "body", "at": {"round": 8, "az": 0}, "applique": True, "drape": True,
                              "hang": "band", "thick": 1.15}]}
        t = Toy(spec)
        parts = {m["name"]: m["V"] for m in t.build(ku=3, kv=2)}
        body, bib = parts["body"], parts["bib"]
        self.assertFalse([f for f in t.flags if f.startswith("ground")], t.flags)
        self.assertLess(float(body[:, 1].min()), 1.0, "the toy sits on the table, not on its bib")
        self.assertGreater(float(bib[:, 1].min()), -0.05)
        self.assertGreater(float(bib[:, 2].max()), float(body[:, 2].max()) + 1.0, "the tip lies in front of the toy")
        # the cloth is bent, not squashed: its stitches keep their length
        q = t.inst["bib"].drape["geo"][2]
        rows = np.linalg.norm(np.diff(q[2:, q.shape[1] // 2], axis=0), axis=1)
        self.assertGreater(float(rows.min()), 0.5)
        self.assertLess(float(rows.max()), 2.2)

    def test_quadruped_neckband_lies_on_the_neck_joint(self):
        """The band goes round the real neck (where the head meets the body), fitted to it, not round the jaw as a
        stiff hoop; the bib runs in under its lower front edge and nothing covers the face."""
        for sink, at, d in ((10, {"round": 19, "az": 0}, [0, 1, 0.1]), (6, {"round": 22, "az": 0}, [0, 0.6, 0.8]),
                            (3, {"round": 19, "az": 0}, [0, 1, 0.1])):
            spec = _m("corgi_bandana_preset")
            next(e for e in spec["assembly"] if e["part"] == "head").update({"sink": sink, "at": at, "dir": d})
            t = Toy(spec)
            B = t.inst["bandana"]
            self.assertIsNotNone(getattr(B, "neck", None))
            ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            mid = B.base(np.full_like(ths, 0.5 * float(B.p.M)), ths)
            sd = np.minimum(t.inst["head"].signed_distance(mid)[0], t.inst["body"].signed_distance(mid)[0])
            self.assertLess(float(np.percentile(sd, 90)), 5.0, "snug all round the neck")
            self.assertGreater(float(sd.min()), 0.0, "never inside the head or the body")
            self.assertLessEqual(self._gap(t), 0.0)
            t.build(ku=2, kv=2)
            self.assertFalse([f for f in t.flags if "bandana" in f], t.flags)
            # the knot's end starts at the band, wherever the neck is
            tie = t.inst["bandana_tie"].samples(per_round=3, per_stitch=1.0)[0]
            rim = np.concatenate([B.base(np.full_like(ths, v), ths) for v in (0.0, float(B.p.M))])
            # (under the knot, which sits on the band's lower edge)
            self.assertLess(float(np.linalg.norm(rim[:, None] - tie[None], axis=-1).min()), 6.0)

    def test_bandana_stays_one_preset_through_edits(self):
        from . import edit
        spec = _m("corgi_bandana_preset")
        kept = presets.expand(spec)
        self.assertTrue(any(p.get("preset") == "bandana" for p in kept["parts"]))
        self.assertFalse(any(p["id"] == "bandana_bib" for p in kept["parts"]))
        new, _ = edit.apply(spec, [{"op": "set", "path": "assembly.head.sink", "value": 3}])
        self.assertTrue(any(p.get("preset") == "bandana" for p in new["parts"]), "an edit keeps the preset")
        self.assertFalse(any(p["id"] == "bandana_bib" for p in new["parts"]))
        t = Toy(new)
        self.assertLessEqual(self._gap(t), 0.0)

    def test_quadruped_bandana_put_on_the_body_goes_round_the_neck(self):
        spec = _m("corgi_bandana_preset")
        next(e for e in spec["assembly"] if e["part"] == "bandana").update({"on": "body", "at": {"round": "end"}})
        t = Toy(spec)
        self.assertEqual(next(e for e in t.entries if e["part"] == "bandana")["on"], "head")
        t.build(ku=2, kv=2)
        self.assertFalse([f for f in t.flags if f.startswith("bandana") and ("gap" in f or "floats" in f
                                                                             or "hammock" in f)])

    def test_floating_neckband_is_flagged(self):
        out = presets.expand(_m("corgi_bandana_preset"), keep=())
        e = next(x for x in out["assembly"] if x["part"] == "bandana")
        e.update({"on": "body", "at": {"round": "end"}, "dir": [0, -1, 0]})   # (a loose band moved onto the body)
        next(p for p in out["parts"] if p["id"] == "bandana")["rounds"] = ["ring 60", "even 2"]
        t = Toy(out)
        t.build(ku=2, kv=2)
        self.assertTrue([f for f in t.flags if f.startswith("bandana:") and "floats" in f])
        t = Toy(_m("corgi_bandana_preset"))
        t.build(ku=2, kv=2)
        self.assertFalse([f for f in t.flags if "floats" in f])

    def test_bandana_pattern_rebuilds_the_same_toy(self):
        ta = Toy(_m("corgi_bandana_preset"))
        _, tb = _rebuild(ta)
        ma, mb = ta.build(ku=2, kv=2), tb.build(ku=2, kv=2)
        self.assertEqual(len(ma), len(mb))
        for a, b in zip(ma, mb):
            if a["V"].shape == b["V"].shape:
                self.assertLess(float(np.abs(a["V"] - b["V"]).max()), 1.0, a["name"])


class TestLopEars(unittest.TestCase):
    def test_lop_preset_is_plump_and_half_turned(self):
        out = presets.expand(_m("bunny_bow_skirt"))
        ear = next(p for p in out["parts"] if p["id"] == "ear")
        self.assertLessEqual(ear["spoon"], presets.INNER_SPOON["lop"])   # (Thread 2: a slimmer paddle, 0.24)
        self.assertEqual(ear["stuff"], "light")
        self.assertEqual(ear["bend"]["twist"], presets.LOP_INNER_TWIST)

    def test_lop_preset_is_a_plump_teardrop_to_the_chin(self):
        from .rounds import counts as _c
        spec = _m("bunny_bow_skirt")
        ear = next(p for p in spec["parts"] if p["id"] == "ear")
        ear.pop("length", None)
        ear.pop("inner", None)              # (a coloured inside is pressed a little deeper: INNER_SPOON)
        out = presets.expand(spec)
        ear = next(p for p in out["parts"] if p["id"] == "ear")
        head = next(p for p in out["parts"] if p["id"] == "head")
        c, hc = _c(ear["rounds"]), _c(head["rounds"])
        # (a slim soft paddle by the cheek, not a balloon over the eyes: 0.31 of the head, spoon 0.22)
        self.assertGreaterEqual(max(c), 0.29 * max(hc) - 1)
        self.assertLessEqual(max(c), 0.33 * max(hc) + 1)
        self.assertLessEqual(ear["spoon"], 0.22)
        self.assertEqual(ear["stuff"], "light")
        self.assertGreaterEqual(len(c), 0.9 * len(hc))
        self.assertLessEqual(len(c), 1.1 * len(hc))
        self.assertLess(c.index(max(c)), len(c) / 3, "widest in its lower (tip) third")
        self.assertLessEqual(c[-1], 0.6 * max(c), "tapering to the seam: a teardrop")

    def test_hug_dir_limits_the_arch_and_is_idempotent(self):
        from .toy import HUG_MAX_DEG
        nP = np.array([0.6, 0.8, 0.0])
        d = Toy._hug_dir([1.0, 0.2, 0.0], nP)
        ang = np.degrees(np.arcsin(float(d @ nP)))
        self.assertLessEqual(ang, HUG_MAX_DEG + 1e-6)
        self.assertLess(float(d[1]), 0.0, "it runs down the skull")
        self.assertTrue(np.allclose(Toy._hug_dir(d, nP), d))

    @staticmethod
    def _ear_axes(_self, t, parts):
        P = {m["name"]: np.asarray(m["V"]) for m in parts}
        out = {}
        for n in ("ear_L", "ear_R"):
            E = P[n]
            top = E[E[:, 1] >= np.percentile(E[:, 1], 96)].mean(0)
            tip = E[E[:, 1] <= np.percentile(E[:, 1], 4)].mean(0)
            v = tip - top
            out[n] = (float(np.degrees(np.arccos(-v[1] / np.linalg.norm(v)))), tip)
        eyes = [P[k][:, 1].mean() for k in P if k.startswith("eye")]
        return out, (float(np.mean(eyes)) if eyes else None), P["head"]

    def test_lop_ears_hang_down_to_the_chin_on_both_sides(self):
        spec = _m("bunny_bow_skirt")
        ear = next(p for p in spec["parts"] if p["id"] == "ear")
        ear["length"] = 14                     # (a designer's short guess: a lop ear still reaches the chin)
        t = Toy(spec)
        parts = t.build(ku=3, kv=3)
        ax, eye_y, H = TestLopEars._ear_axes(None, t, parts)
        (aL, tL), (aR, tR) = ax["ear_L"], ax["ear_R"]
        self.assertLessEqual(aL, 20.0)
        self.assertLessEqual(aR, 20.0)
        self.assertLess(abs(aL - aR), 2.0, "the mirrored ear hangs the same way")
        self.assertLess(abs(tL[0] + tR[0]), 2.0)
        self.assertIsNotNone(eye_y)
        self.assertLess(tL[1], eye_y - 0.25 * (H[:, 1].max() - H[:, 1].min()), "its tip is well below the eyes")

    def test_custom_hanging_ear_stays_outside_the_head(self):
        spec = _m("bunny_bow_skirt")
        ear = next(p for p in spec["parts"] if p["id"] == "ear")
        for k in ("preset", "kind", "inner", "length", "max"):
            ear.pop(k, None)
        ear.update({"rounds": ["mr 6", "10", "14", "17", "19", "20", "even 2", "18", "even 1", "16", "even 1",
                               "14", "12"], "hang": True, "spoon": 0.4})
        t = Toy(spec)
        t.build(ku=3, kv=3)
        head = t.inst["head"]
        ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        for n in ("ear_L", "ear_R"):
            i = t.inst[n]
            C = np.array([i.base(np.full_like(ths, tt), ths).mean(0) for tt in np.linspace(0, i.p.M - 2, 8)])
            self.assertGreater(float(head.signed_distance(C)[0].min()), 0.0, f"{n} is laid out inside the head")

    def test_lop_ears_hang_without_flags(self):
        t = Toy(_m("bunny_bow_skirt"))
        t.build(ku=3, kv=3)
        self.assertFalse([f for f in t.flags if "sticks out" in f])

    def test_horizontal_hanging_ear_is_flagged(self):
        spec = _m("bunny_bow_skirt")
        ear = next(p for p in spec["parts"] if p["id"] == "ear")
        ear["bend"] = {"drape": True, "deg": 90, "relax_mm": 400.0, "toward": [0.0, -1.0, 0.0]}
        e = next(x for x in spec["assembly"] if x["part"] == "ear")
        e.update({"dir": [1.0, 0.05, 0.0], "hug": False, "at": {"round": 13, "az": 90}})
        t = Toy(spec)
        t.build(ku=3, kv=3)
        self.assertTrue([f for f in t.flags if "sticks out" in f])


class TestAudit1(unittest.TestCase):
    """Review audit 1: the documented preset examples build what the concepts show - a pinafore with an explicit waist
    still has a bodice to the chest and a skirt above the knees, a head max + 6 beanie leaves the eyes open, dragon
    wings are small and off the floor, a scarf hangs a fringed end; a preset without an entry is an error only when
    the toy is built."""

    def _dressed(self, part, entry, drop=("skirt", "bow")):
        spec = _m("bunny_bow_skirt")
        spec["parts"] = [p for p in spec["parts"] if p["id"] not in drop] + [part]
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] not in drop] + [entry]
        return spec

    def test_documented_pinafore_with_a_waist_round(self):
        from .rounds import counts
        body = next(p for p in _m("bunny_bow_skirt")["parts"] if p["id"] == "body")
        N = len(counts(body["rounds"]))
        spec = self._dressed({"id": "dress", "preset": "pinafore", "colour": "dress", "hem": 90, "bodice": 4,
                              "straps": True, "buttons": True},
                             {"part": "dress", "on": "body", "at": {"round": round(0.52 * N, 1)}})
        out = presets.expand(spec, keep=())
        bod = next(p for p in out["parts"] if p["id"] == "dress_bodice")
        be = next(e for e in out["assembly"] if e["part"] == "dress_bodice")
        self.assertGreaterEqual(be["at"]["round"] + len(counts(bod["rounds"])) - 1, 0.75 * N, "bodice to the chest")
        sk = counts(next(p for p in out["parts"] if p["id"] == "dress")["rounds"])
        self.assertLessEqual(sk[-2], presets.PINAFORE_HEM_REL * sk[0] + 6, "an A-line, not a lampshade")
        t = Toy(spec)
        ms = {m["name"]: m["V"] for m in t.build(ku=2, kv=2)}
        floor = min(float(v[:, 1].min()) for v in ms.values())
        body_low = float(ms["body"][:, 1].min())
        self.assertGreater(float(ms["dress"][:, 1].min()) - floor, 0.4 * (body_low - floor), "legs show")

    def test_head_max_plus_6_beanie_leaves_the_eyes_open(self):
        hm = presets._head_max(presets.expand(_m("bunny_bow_skirt"), keep=()))
        spec = self._dressed({"id": "hat", "preset": "beanie", "max": hm + 6, "cuff": 2, "colour": "pink"},
                             {"part": "hat", "on": "head", "at": {"round": 1}}, drop=("bow", "ear"))
        t = Toy(spec)
        ms = t.build(ku=2, kv=2)
        hat = next(m["V"] for m in ms if m["name"] == "hat")
        eye_top = max(float(m["V"][:, 1].max()) for m in ms if m["name"].startswith("eye@"))
        self.assertGreater(float(hat[:, 1].min()), eye_top - 1.0, "the cuff ends above the eyes")
        self.assertFalse([f for f in t.flags if "hovers" in f])

    def test_dragon_wings_small_and_off_the_floor(self):
        spec = self._dressed({"id": "wing", "preset": "dragon_wing", "rows": 11, "colour": "pink"},
                             {"part": "wing", "on": "body", "at": {"round": 13, "az": 70}, "mirror": True})
        t = Toy(spec)
        ms = {m["name"]: m["V"] for m in t.build(ku=2, kv=2)}
        floor = min(float(v[:, 1].min()) for v in ms.values())
        body = ms["body"]
        for side in ("wing_L", "wing_R"):
            w = ms[side]
            self.assertGreater(float(w[:, 1].min()) - floor, 0.25 * float(np.ptp(body[:, 1])), side + " off the floor")
            self.assertLess(float(w[:, 2].mean()), float(body[:, 2].mean()), side + " on the back")
        self.assertFalse([f for f in t.flags if "rests on wing" in f])

    def test_dragon_wing_is_a_bat_wing_with_ribs(self):
        """Round 1 of the live loop: a pink scalloped fan. The preset is a bat wing (a fan of rows whose last row
        makes pointed fingers with hollow arches between them, not a half circle with shells), a rib of the body's
        colour runs to each finger and along the arm and the leading edge."""
        spec = self._dressed({"id": "wing", "preset": "dragon_wing", "rows": 11, "colour": "pink"},
                             {"part": "wing", "on": "body", "at": {"round": 13, "az": 70}, "mirror": True})
        w = next(p for p in presets.expand(spec, keep=())["parts"] if p["id"] == "wing")
        self.assertEqual(w["motif"]["kind"], "bat_wing")
        self.assertNotIn("edging", w["motif"])
        self.assertTrue(w.get("ribs"))
        t = Toy(spec)
        ms = t.build(ku=2, kv=2)
        for side in ("wing_L", "wing_R"):
            ribs = [m for m in ms if m["name"] == "rib@" + side]
            self.assertGreaterEqual(len(ribs), presets.WING_FINGERS + 1, side + ": a rib to each point and the leading one")
            W = next(m["V"] for m in ms if m["name"] == side)
            for r in ribs:                                  # each rib lies on its wing, none a stick in the air
                d = np.linalg.norm(r["V"][:, None, :] - W[None, ::7, :], axis=-1).min(axis=1)
                self.assertLess(float(d.max()), 6.0)

    def test_bandana_knot_is_a_knot_with_two_ends(self):
        """Round 1: the tie read as one loose tab. A small ball with two equal leaf ends (one part, sewn twice): at
        the centre back by default, at the side of the neck with `tie_pos: "side"`."""
        for name in ("corgi_bandana_preset", "a2_bandana_upright"):
            try:
                spec = _m(name)
            except Exception:  # noqa: BLE001 - a fixture this checkout does not have
                continue
            ids = {p["id"] for p in presets.expand(spec, keep=())["parts"]}
            self.assertTrue({"bandana_tie", "bandana_knot"} <= ids, ids)
            t = Toy(spec)
            self.assertEqual(t.inst["bandana_tie"].p.id, t.inst["bandana_tie2"].p.id)
            t.build(ku=2, kv=2)
            K = t.inst["bandana_knot"].samples(per_round=3, per_stitch=1.0)[0]
            c = K.mean(0)
            for nm in ("bandana_tie", "bandana_tie2"):
                T = t.inst[nm].samples(per_round=3, per_stitch=1.0)[0]
                self.assertLess(float(np.linalg.norm(T - c, axis=1).min()), 6.0, nm + " starts under the knot")
            on = t.inst[next(e["on"] for e in t.entries if e["part"] == "bandana_knot")]
            self.assertLess(abs(float(on.signed_distance(c[None])[0][0])), 6.0, "the knot sits on the toy")
            self.assertLess(abs(float(c[0])), 1.0, "at the centre back")
            next(p for p in spec["parts"] if p["id"] == "bandana")["tie_pos"] = "side"
            ts = Toy(spec)
            cs = ts.inst["bandana_knot"].samples(per_round=3, per_stitch=1.0)[0].mean(0)
            self.assertGreater(abs(float(cs[0])), 5.0, "tie_pos side: at the side of the neck")

    def test_scarf_hangs_a_fringed_end(self):
        spec = self._dressed({"id": "scarf", "preset": "scarf", "colour": "pink", "stripe": "dress"},
                             {"part": "scarf", "on": "body", "at": {"round": "end"}})
        out = presets.expand(spec, keep=())
        ids = {p["id"] for p in out["parts"]}
        self.assertTrue({"scarf", "scarf_tail"} <= ids)
        self.assertTrue([f for f in out["face"] if f.get("id") == "scarf_fringe" and f["on"] == "scarf_tail"])
        self.assertEqual(presets.expand(spec)["parts"][-1].get("preset"), "scarf", "kept as one preset by default")
        t = Toy(spec)
        ms = t.build(ku=2, kv=2)
        V = {m["name"]: m["V"] for m in ms}
        self.assertLess(float(V["scarf_tail"][:, 1].min()), float(V["scarf"][:, 1].min()) - 20.0, "it hangs down")
        self.assertGreater(float(V["scarf_tail"][:, 2].mean()), 0.0, "down the front")
        fr = [m["V"] for m in ms if m["name"] == "fringe@scarf_tail"]
        self.assertTrue(fr)
        tail_low = float(V["scarf_tail"][:, 1].min())
        for f in fr:                          # every strand hangs from the end, none stands off as a stick
            self.assertLess(float(f[:, 1].max()), tail_low + 8.0)
        _, tb = _rebuild(t)
        mb = tb.build(ku=2, kv=2)
        self.assertEqual(len(ms), len(mb))
        for a, b in zip(ms, mb):
            if a["V"].shape == b["V"].shape:
                self.assertLess(float(np.abs(a["V"] - b["V"]).max()), 1.0, a["name"])

    def test_preset_without_entry_expands_but_does_not_build(self):
        spec = _m("bunny_bow_skirt")
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "ear"]
        presets.expand(spec)                                 # a spec being written piece by piece
        with self.assertRaisesRegex(ValueError, "ear.*no assembly entry"):
            Toy(spec)


class TestPenguinExtras(unittest.TestCase):
    """Penguin review: a yarn pompom is a fluffy ball (face item `pompom`, also preset beanie `pompom: true`), a paddle
    foot is a plump cushion (preset foot), and the thin-sliver foot / crocheted-disc pompom are flagged."""

    def _penguin(self):
        spec = _m("bunny_bow_skirt")
        spec["parts"] = [p for p in spec["parts"] if p["id"] not in ("skirt", "bow", "ear", "leg")] + [
            {"id": "hat", "preset": "beanie", "cuff": 2, "colour": "pink", "pompom": True},
            {"id": "foot", "preset": "foot", "colour": "pink"}]
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] not in ("skirt", "bow", "ear", "leg")] + [
            {"part": "hat", "on": "head", "at": {"round": 1}},
            {"part": "foot", "on": "body", "at": {"round": 4, "az": 30}, "dir": [0.3, -0.1, 1], "mirror": True}]
        return spec

    def test_pompom_is_a_fluffy_ball_on_the_crown(self):
        t = Toy(self._penguin())
        ms = t.build(ku=2, kv=2)
        pom = next(m["V"] for m in ms if m["name"].startswith("pompom@"))
        hat = next(m["V"] for m in ms if m["name"] == "hat")
        ext = np.ptp(pom, 0)
        self.assertGreater(ext.min(), 0.8 * ext.max(), "a ball, not a disc")
        self.assertGreater(float(pom[:, 1].mean()), float(hat[:, 1].max()) - 2.0, "on top of the hat")
        self.assertFalse([f for f in t.flags if "pompom" in f])

    def test_paddle_foot_is_plump(self):
        t = Toy(self._penguin())
        ms = t.build(ku=2, kv=2)
        foot = next(m["V"] for m in ms if m["name"] == "foot_L")
        self.assertGreater(float(np.ptp(foot, 0).min()), 8.0, "a cushion, not a sliver")
        self.assertFalse([f for f in t.flags if "sliver" in f])

    def test_sliver_foot_and_crocheted_pompom_are_flagged(self):
        spec = self._penguin()
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "foot"] + [
            {"id": "foot", "rounds": ["mr 6", "inc 6 to 12", "15", "even 3"], "colour": "pink", "end": "open",
             "stuff": "none", "flatten": 0.85},
            {"id": "pompom", "rounds": ["mr 6", "inc 6 to 24", "even 2", "dec 6 to 6"], "colour": "pink",
             "end": "closed", "stuff": "firm"}]
        spec["assembly"].append({"part": "pompom", "on": "hat", "at": {"round": "start"}, "attach": "end",
                                 "dir": [0, 1, 0], "sink": 5})
        t = Toy(spec)
        t.build(ku=2, kv=2)
        self.assertTrue([f for f in t.flags if f.startswith("foot:") and "sliver" in f])
        self.assertTrue([f for f in t.flags if f.startswith("pompom:") and "yarn pompom" in f])

    def test_pompom_pattern_rebuilds_the_same_toy(self):
        ta = Toy(self._penguin())
        en, tb = _rebuild(ta)
        self.assertIn("pompom maker", en)
        ma, mb = ta.build(ku=2, kv=2), tb.build(ku=2, kv=2)
        self.assertEqual(len(ma), len(mb))
        for a, b in zip(ma, mb):
            self.assertEqual(a["V"].shape, b["V"].shape, a["name"])
            self.assertLess(float(np.abs(a["V"] - b["V"]).max()), 1.0, a["name"])


if __name__ == "__main__":
    unittest.main()


class TestAudit2(unittest.TestCase):
    """Review audit 2: the documented pinafore ends well above the floor on a body standing on short legs (legs show
    below the ruffle), a skirt that hides them is flagged, and a beanie's cuff ends above the brows."""

    @staticmethod
    def _ys(ms):
        return min(float(m["V"][:, 1].min()) for m in ms), max(float(m["V"][:, 1].max()) for m in ms)

    def test_documented_pinafore_shows_the_legs(self):
        t = Toy(_m("a2_bunny_pinafore"))
        ms = t.build(ku=2, kv=2)
        lo, hi = self._ys(ms)
        dress = next(m["V"] for m in ms if m["name"] == "dress")
        self.assertGreater(float(dress[:, 1].min()) - lo, 0.2 * (hi - lo), "legs show below the ruffle")
        sk = t.inst["dress"].p.counts
        self.assertLessEqual(max(sk[:-1]), presets.PINAFORE_HEM_REL * sk[0] + 6, "an A-line, not a bell")
        self.assertFalse([f for f in t.flags if "swallows legs" in f])

    def test_pinafore_on_a_slim_body(self):
        """A slim body (42 round, not a 66 barrel): bodice up to the upper chest, short straps buttoned where they
        meet it, a flared skirt with a shell ruffle that leaves the standing legs in view."""
        from .rounds import counts as _c
        spec = _m("a2_bunny_pinafore")
        body = next(p for p in spec["parts"] if p["id"] == "body")
        body["rounds"] = ["mr 6", "inc 6 to 42", "blo", "even 14", "dec 6 to 18"]
        N = len(_c(body["rounds"]))
        for e in spec["assembly"]:
            r = (e.get("at") or {}).get("round")
            if e.get("on") == "body" and isinstance(r, (int, float)):
                e["at"]["round"] = 21.5 if r > 10 else 3
        out = presets.expand(json.loads(json.dumps(spec)), keep=())
        dress = next(p for p in out["parts"] if p["id"] == "dress")
        bod = next(p for p in out["parts"] if p["id"] == "dress_bodice")
        R = next(e for e in out["assembly"] if e["part"] == "dress_bodice")["at"]["round"]
        top = R + len(_c(bod["rounds"])) - 1
        self.assertGreaterEqual(top / N, 0.70)
        self.assertLessEqual(top / N, 0.82)
        cd = _c(dress["rounds"])
        self.assertGreaterEqual(cd[-2] / cd[0], 1.2, "a flared skirt")
        self.assertTrue(any("shells" in str(r) for r in dress["rounds"]), "with a shell ruffle")
        strap = next(f for f in out["face"] if f["id"] == "dress_strap")
        btn = next(f for f in out["face"] if f["id"] == "dress_button")
        self.assertLessEqual(abs(btn["at"]["round"] - strap["points"][0][0]), 1.0, "the button where the strap starts")
        self.assertEqual(btn["at"]["az"], strap["points"][0][1])
        self.assertLessEqual(max(pt[0] for pt in strap["points"]) - strap["points"][0][0], 6.0, "short straps")
        t = Toy(spec)
        parts = t.build(ku=2, kv=2)
        by = {m["name"]: m for m in parts}
        y0 = min(float(m["V"][:, 1].min()) for m in parts)
        leg_top = max(float(m["V"][:, 1].max()) for n, m in by.items() if n.startswith("leg"))
        hem = float(by["dress"]["V"][:, 1].min())
        self.assertGreaterEqual((hem - y0) / (leg_top - y0), 0.45)
        self.assertFalse([f for f in t.flags if "skirt" in f or "dress" in f], t.flags)

    def test_skirt_to_the_floor_is_flagged(self):
        spec = _m("a2_bunny_pinafore")
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "dress"] + [
            {"id": "skirt", "rounds": ["ring 72", "even 1", "inc 6 to 96 every 2", "even 10", "shells 5 every 4"],
             "colour": "pink", "end": "open", "stuff": "none"}]
        spec["assembly"] = [e for e in spec["assembly"] if e["part"] != "dress"] + [
            {"part": "skirt", "on": "body", "at": {"round": 22}, "around": True, "dir": [0, -1, 0]}]
        t = Toy(spec)
        t.build(ku=2, kv=2)
        self.assertTrue([f for f in t.flags if "swallows legs" in f], t.flags)

    def test_beanie_cuff_ends_above_the_brows(self):
        t = Toy(_m("a2_penguin_beanie"))
        ms = t.build(ku=2, kv=2)
        hat = next(m["V"] for m in ms if m["name"] == "hat")
        eye_top = max(float(m["V"][:, 1].max()) for m in ms if m["name"].startswith("eye@"))
        brow_top = max(float(m["V"][:, 1].max()) for m in ms if m["name"].startswith("thread@"))
        self.assertGreater(brow_top, eye_top, "the brows are the threads over the eyes")
        # (the cuff hugs the head like elastic: its ribs' relief may touch the brow thread's top, never cover it)
        self.assertGreater(float(hat[:, 1].min()), brow_top - 1.0, "the cuff ends above the brows")


class TestCurledEar(unittest.TestCase):
    """An ear whose side edges roll forward (`curl`): a U section of the same fabric, written in the pattern."""

    def _piece(self, curl):
        from .piece import PieceDef
        d = {"rounds": ["mr 6", "9", "12", "15", "17", "20", "22", "24", "even 4"], "end": "open", "stuff": "light",
             "spoon": 0.42, "cup": 0.9, **({"curl": curl} if curl else {})}
        return PieceDef("ear", d, {"stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9})

    def test_curl_rolls_the_edges_forward_without_stretching(self):
        th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        flat, cur = self._piece(0), self._piece(0.8)
        t = np.full_like(th, 0.7 * flat.N)
        P0, P1 = flat.local_points(t, th), cur.local_points(t, th)
        # (the fabric's length round the section is the same: the roll bends it, it does not stretch it)
        per0 = float(np.sum(np.linalg.norm(np.diff(np.vstack([P0, P0[:1]]), axis=0), axis=1)))
        per1 = float(np.sum(np.linalg.norm(np.diff(np.vstack([P1, P1[:1]]), axis=0), axis=1)))
        fabric = 2 * np.pi * float(cur.r_t(0.7 * cur.N))
        self.assertLess(abs(per1 - fabric) / fabric, 0.03)
        # narrower across, deeper front to back (a U), its edges ahead of its middle
        self.assertLess(np.ptp(P1[:, 1]), np.ptp(P0[:, 1]))
        self.assertGreater(np.ptp(P1[:, 0]), np.ptp(P0[:, 0]))
        def lead(P):                               # how far its edges stand ahead of its back's middle
            return float(P[np.argmax(np.abs(P[:, 1])), 0] - P[np.abs(P[:, 1]) < 2.0, 0].min())
        self.assertGreater(lead(P1), lead(P0) + 2.0)

    def test_curl_is_in_the_pattern_and_read_back(self):
        from .pattern_text import write_patterns
        from .reverse import to_spec
        spec = _m("a2_penguin_beanie")
        spec["parts"].append({"id": "ear", "rounds": ["mr 6", "9", "12", "15", "17", "20", "22", "24", "even 4"],
                              "colour": "main", "end": "open", "stuff": "light", "spoon": 0.42, "cup": 0.9,
                              "curl": 0.8})
        spec["assembly"].append({"part": "ear", "on": "head", "at": {"round": 6.5, "az": 80}, "dir": [0.48, 1, -0.2],
                                 "seat": "curve", "mirror": True, "sink": 2.5})
        toy = Toy(spec)
        toy.build(ku=1, kv=1)
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            self.assertIn("roll both side edges of the ear forward", en)
            self.assertIn("in a U (a horseshoe)", en)
            back, _ = to_spec(en, name=spec.get("name"))
        ear = next(p for p in back["parts"] if p.get("curl"))
        self.assertAlmostEqual(ear["curl"], 0.8, places=2)
