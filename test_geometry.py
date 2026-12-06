"""Tests of the 2026-12 geometry fixes: hanging (lop) ears laid out robustly and again after the arms, a stale
upright `dir` reset when an ear becomes a hanging one, the pinafore preset (bodice + flat straps + buttons + A-line
skirt), curled tails turned out of the body, and bandana/scarf tie ends laid on the body.

Run from the folder that contains amikit/:  python -m unittest amikit.test_geometry
"""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from .toy import Toy
from . import edit, presets
from .rounds import counts

# two generated toys (trimmed): a lop-eared bunny in a pinafore, and a corgi with a curled tail and a bandana tie end
_SPECS = {
    "bunny_pinafore.json": '{"name":"bunny_dress","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":4.0,"round_mm":3.6,"thickness_mm":1.9},"colours":{"cream":"#F5E8D3","pink":"#E8B4C4","blush":"#F4C2B0","brown":"#8C5F3D","ear_pink":"#eab7b4","white":"#FDFAF5"},"parts":[{"id":"head","rounds":["mr 6","inc 6 to 42","even 1","48","even 1","54","even 7","49","even 1","43","even 1","dec 6 to 19","14","8"],"colour":"cream","end":"closed","stuff":"firm","sculpt":[{"at":{"round":16,"az":65},"radii":[5.0,46],"mm":4.5,"mirror":true,"kind":"cheek"}]},{"id":"body","rounds":["mr 6","12","24","inc 6 to 48","even 1","54","even 14","48","even 1","dec 6 to 12"],"colour":"cream","end":"open","stuff":"firm"},{"id":"ear","rounds":["mr 6","inc 3 to 18","even 1","21","even 14","18","even 2","dec 2 to 14","even 1","12"],"colour":"cream","end":"open","stuff":"light","spoon":0.42,"hang":true,"colours":[{"inner":true,"colour":"cream","from":2,"width":0.75}]},{"id":"arm","rounds":["mr 6","10","12","even 3","10"],"colour":"cream","end":"open","stuff":"light"},{"id":"leg","rounds":["mr 6","12","18","22","blo 22","even 3","dec 6 to 16","even 6"],"colour":"cream","end":"open","stuff":"firm"},{"id":"tail","rounds":["mr 6","12","even 2","dec 6 to 6"],"colour":"white","end":"closed","stuff":"light"},{"id":"dress","preset":"pinafore","colour":"pink"},{"id":"bow_loop","rounds":["mr 6","12","18","22","even 1","16","9"],"colour":"pink","end":"closed","stuff":"light","flatten":0.6},{"id":"bow_knot","rounds":["mr 6","9","even 1","6"],"colour":"pink","end":"closed","stuff":"none","flatten":0.5}],"assembly":[{"part":"body","axis":[0,1,0]},{"part":"head","on":"body","at":{"round":"end"},"attach":"end","dir":[0,1,0],"sink":14,"sink_dir":"axis"},{"part":"ear","on":"head","at":{"round":6.5,"az":82},"dir":[0.75,-0.6,0.0],"front":[0,-1,0.45],"mirror":true,"sink":3},{"part":"arm","on":"body","at":{"round":25.5,"az":60},"dir":[0.2,-0.4,1],"mirror":true,"seam":"flat","avoid":true,"contact":0.5},{"part":"leg","on":"body","at":{"round":4.5,"az":34},"dir":[0.12,-0.08,1],"mirror":true},{"part":"tail","on":"body","at":{"round":8.5,"az":180},"dir":[0,0.1,-1],"sink":3},{"part":"dress","on":"body","at":{"round":17}},{"part":"bow_loop","name":"bow_a","on":"head","at":{"round":5.5,"az":72},"dir":[0.9,0.5,0.3],"lift":2.5},{"part":"bow_loop","name":"bow_b","on":"head","at":{"round":5.5,"az":98},"dir":[0.9,0.5,0.3],"lift":2.5},{"part":"bow_knot","on":"head","at":{"round":5.5,"az":85},"dir":[0.9,0.5,0.3],"lift":3.5}],"face":[{"id":"eye","type":"safety_eye","on":"head","at":{"round":14.0,"az":39.4},"size_mm":24,"mirror":true,"highlight":true,"sculpt_mm":2.5,"iris":"brown","pupil":0.65}]}',
    "corgi_bandana.json": '{"name":"corgi","yarn":{"weight":"DK","hook_mm":2.5,"stitch_mm":4.0,"round_mm":3.6,"thickness_mm":1.9},"colours":{"ginger":"#D88331","cream":"#ECD7BA","blue":"#6EB5CC","brown":"#2C1A0E","blush":"#E8A07A","dark":"#2C2C2C"},"parts":[{"id":"body","rounds":["mr 6","12","24","inc 6 to 54","even 1","60","even 1","66","even 1","72","even 3","66","even 1","60","even 1","dec 6 to 24"],"colour":"ginger","end":"open","stuff":"firm","colours":[{"ellipse":{"center":[8.0,0],"radii":[6.0,55]},"colour":"cream"}]},{"id":"head","rounds":["mr 6","12","24","inc 6 to 54","even 2","60","even 1","66","even 8","60","even 1","54","even 1","dec 6 to 12"],"colour":"ginger","end":"closed","stuff":"firm","sculpt":[{"at":{"round":17,"az":65},"radii":[5,45],"mm":3.0,"mirror":true,"kind":"cheek"}],"colours":[{"shape":[[10.7,0],[13.9,10],[17.1,22],[19.2,36],[20.3,52],[19.2,68],[13.9,80],[27.7,82],[27.7,-82],[13.9,-80],[19.2,-68],[20.3,-52],[19.2,-36],[17.1,-22],[13.9,-10]],"colour":"cream"}]},{"id":"muzzle","rounds":["ch 4","inc 4 to 16","even 2"],"colour":"cream","end":"open","stuff":"light"},{"id":"ear","colour":"ginger","stuff":"light","spoon":0.36,"cup":0.45,"rounds":["mr 6","inc 3 to 12","even 1","15","even 1","18","even 1","21","even 1"],"end":"open"},{"id":"leg","rounds":["mr 6","inc 6 to 18","even 3","dec 2 to 14"],"colour":"ginger","end":"open","stuff":"firm","colours":[{"rounds":[1,4],"colour":"cream"}]},{"id":"tail","rounds":["mr 6","10","15","20","24","26","26","22","17","12"],"colour":"ginger","end":"closed","stuff":"medium","bend":{"deg":300,"at":8,"over":5,"toward":[0,1,0]}},{"id":"bandana_collar","rounds":["ring 36","even 2"],"colour":"blue","end":"open","stuff":"none"},{"id":"bandana_bib","motif":{"kind":"triangle","width":22,"every":1,"stitch":"sc"},"colour":"blue"},{"id":"bandana_tail","motif":{"kind":"leaf","chain":5,"tall":"sc","tip":"none"},"colour":"blue"}],"assembly":[{"part":"body","axis":[0,1,0]},{"part":"head","on":"body","at":{"round":"end"},"attach":"end","dir":[0,1,0],"sink":18,"sink_dir":"axis"},{"part":"muzzle","on":"head","at":{"round":22.5,"az":0},"dir":[0,-0.1,1]},{"part":"ear","on":"head","at":{"round":8.5,"az":60},"dir":[0.65,1,0.08],"mirror":true,"seat":"curve","sink":2.5},{"part":"leg","name":"front_leg","on":"body","at":{"round":4.0,"az":36},"dir":[0.15,-0.1,1],"mirror":true},{"part":"leg","name":"back_leg","on":"body","at":{"round":4.0,"az":148},"dir":[0.12,-0.1,-1],"mirror":true},{"part":"tail","on":"body","at":{"round":6.0,"az":180},"dir":[0,1,-0.5],"sink":2},{"part":"bandana_collar","on":"body","at":{"round":"end"},"around":true,"shift":-4,"dir":[0,-1,0]},{"part":"bandana_bib","on":"body","at":{"round":17.0,"az":0},"applique":true,"drape":true,"drape_over":true,"thick":1.15,"roll":180,"lift":1.4},{"part":"bandana_tail","on":"body","at":{"round":16.5,"az":95},"attach":"edge","dir":[0.96,-0.1,0.05],"face":[0.1,0.3,1.0],"sink":2.5}],"face":[]}',
}


def _load(name):
    return json.loads(_SPECS[name])


class TestHangingEars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = Toy(_load("bunny_pinafore.json"))

    def test_ear_hangs_down_beside_the_head(self):
        """The ear's tip ends well below its seam and out to the side of the head (not crumpled on top of it, not
        sticking out like a wing), and its free part is not inside the head or the body."""
        t = self.toy
        head = t.inst["head"]
        for nm in ("ear_L", "ear_R"):
            ear = t.inst[nm]
            seam = ear.base(np.full(8, float(ear.p.M) - 0.1), 2 * np.pi * np.arange(8) / 8).mean(0)
            tip = ear.base(np.full(8, 0.3), 2 * np.pi * np.arange(8) / 8).mean(0)
            drop = seam[1] - tip[1]
            out = abs(tip[0] - seam[0])
            self.assertGreater(drop, 45.0, f"{nm}: tip only {drop:.1f} mm below the seam")
            self.assertLess(out, 0.9 * drop, f"{nm}: sticks out sideways ({out:.1f} mm out, {drop:.1f} down)")
            # the drape table is a smooth curve: no loops (the angle never turns more than a full circle)
            s, ph, ax, az = ear.lp["drape_table"]
            self.assertLess(float(np.ptp(ph)), np.pi * 1.2, f"{nm}: drape curve loops")
            P, _, _ = ear.samples()
            pen = np.minimum(head.penetration(P), t.inst["body"].penetration(P))
            self.assertLess(float((pen < -2.0).mean()), 0.03, f"{nm}: inside the head/body")

    def test_stale_upright_dir_is_reset(self):
        spec = _load("bunny_pinafore.json")
        for e in spec["assembly"]:
            if e["part"] == "ear":
                e["dir"] = [0.3, 1.0, 0.0]                      # an upright bunny ear before the edit
        new, _ = edit.apply(spec, [{"op": "set", "path": "parts.ear.preset", "value": "ear"},
                                   {"op": "set", "path": "parts.ear.kind", "value": "lop"}], validate=False)
        e = next(x for x in new["assembly"] if x["part"] == "ear")
        self.assertLess(e["dir"][1], -0.5, e["dir"])
        # an explicit dir in the same edit wins
        new2, _ = edit.apply(spec, [{"op": "set", "path": "parts.ear.preset", "value": "ear"},
                                    {"op": "set", "path": "parts.ear.kind", "value": "lop"},
                                    {"op": "set", "path": "assembly.ear.dir", "value": [0.9, -0.3, 0.1]}],
                             validate=False)
        e2 = next(x for x in new2["assembly"] if x["part"] == "ear")
        self.assertEqual(e2["dir"], [0.9, -0.3, 0.1])

    def test_expand_replaces_an_upward_dir_on_a_hanging_ear(self):
        spec = {"parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 6", "dec 6 to 6"]},
                          {"id": "ear", "preset": "ear", "kind": "lop"}],
                "assembly": [{"part": "head"},
                             {"part": "ear", "on": "head", "at": {"round": 5, "az": 80}, "dir": [-0.4, 1, 0]}]}
        out = presets.expand(spec)
        e = out["assembly"][1]
        self.assertAlmostEqual(e["dir"][0], -presets.HANG_DIR[0])
        self.assertLess(e["dir"][1], 0)


class TestPinafore(unittest.TestCase):
    def test_expands_to_bodice_straps_buttons_and_bell_skirt(self):
        spec = _load("bunny_pinafore.json")
        out = presets.expand(spec)
        ids = [p["id"] for p in out["parts"]]
        self.assertIn("dress_bodice", ids)
        names = [e["part"] for e in out["assembly"]]
        self.assertLess(names.index("dress_bodice"), names.index("dress"))
        face = {f["id"]: f for f in out["face"]}
        self.assertEqual(face["dress_strap"]["type"], "strap")
        self.assertGreater(face["dress_strap"]["width_mm"], face["dress_strap"]["thickness_mm"])
        self.assertIn("dress_button", face)
        skirt = next(p for p in out["parts"] if p["id"] == "dress")
        c = counts(skirt["rounds"])
        self.assertGreaterEqual(max(c), 1.45 * c[0] - 1)
        # increases every other round (an A-line bell, not a flat disc): never more than +6 a round
        self.assertLessEqual(max(np.diff(c[:-1])), 6)

    def test_builds_and_skirt_stands_off_the_body(self):
        toy = Toy(_load("bunny_pinafore.json"))
        skirt, body = toy.inst["dress"], toy.inst["body"]
        P, _, _ = skirt.samples()
        sd = body.signed_distance(P)[0]
        self.assertGreater(float(np.percentile(sd, 90)), 8.0, "the skirt hugs the body")
        parts = toy.build(ku=2, kv=2)
        self.assertTrue(any(m["name"].startswith("strap@") for m in parts))


class TestTailsAndTies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = Toy(_load("corgi_bandana.json"))

    def test_curled_tail_is_turned_out_of_the_body(self):
        t = self.toy
        tail = t.inst["tail"]
        e = next(x for x in t.entries if x["name"] == "tail")
        frac, _ = t._bent_buried(tail, e)
        self.assertLess(frac, 0.35, t.flags)
        # the spec that the pattern is written from states the placement used
        se = next(x for x in t.spec["assembly"] if x["part"] == "tail")
        self.assertEqual(se["dir"], e["dir"])

    def test_tie_end_lies_on_the_body(self):
        t = self.toy
        tie = t.inst["bandana_tail"]
        self.assertTrue(getattr(tie, "laid", False))
        e = next(x for x in t.entries if x["name"] == "bandana_tail")
        nP = np.asarray(e["face"], float)
        self.assertLess(abs(float(np.asarray(e["dir"]) @ nP)), 0.45, "the tie end stands out from the body")
        P, _, _ = tie.samples()
        sd = t.inst["body"].signed_distance(P)[0]
        self.assertLess(float(np.percentile(sd, 90)), 9.0, "the tie end floats off the body")
        self.assertGreater(float(np.percentile(sd, 10)), -2.5, "the tie end is inside the body")


if __name__ == "__main__":
    unittest.main()


class TestControlRunDefaults(unittest.TestCase):
    """Control runs 2026-12-07: lop ears long enough to reach the shoulder and half-turned; a bell skirt, not a disc."""

    def test_lop_ear_defaults_scale_with_head(self):
        spec = {"parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 60", "even 10", "dec 6 to 6"]},
                          {"id": "ear", "preset": "ear", "kind": "lop"}],
                "assembly": [{"part": "ear", "on": "head", "at": {"round": 6, "az": 78}, "mirror": True}]}
        out = presets.expand(spec)
        ear = next(p for p in out["parts"] if p["id"] == "ear")
        head_n = len(counts(spec["parts"][0]["rounds"]))
        self.assertGreaterEqual(len(counts(ear["rounds"])), round(1.1 * head_n) - 1)
        self.assertEqual(ear["bend"].get("twist"), 0.5)
        e = next(x for x in out["assembly"] if x["part"] == "ear")
        self.assertEqual(e["front"], [0, 0.3, 1])

    def test_skirt_hem_clamped_and_falls(self):
        c = counts(presets.skirt_rounds(36, 72))[:-1]          # without the shell ruffle round
        self.assertLessEqual(max(c), 1.7 * 36 + 1)
        self.assertGreaterEqual(max(c), 1.4 * 36)
        self.assertLessEqual(len(c), 12)                        # mid-thigh, legs show below
        wide = counts(presets.skirt_rounds(60, 90))[:-1]
        self.assertLessEqual(len(wide), 12)                     # a wide waist: fewer increases, not a longer cone
        self.assertLessEqual(max(np.diff(c)), 6)
        grow = [i for i in range(1, len(c)) if c[i] > c[i - 1]]
        self.assertTrue(all(b - a >= 3 for a, b in zip(grow, grow[1:])), "increase rounds closer than every third")
