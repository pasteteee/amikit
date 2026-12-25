"""Variability Presets Pack tests: hats, wings (4), glasses (2), headphones, backpack,
head_top (5), keychain (2), and held_prop (10).

Each preset & kind is tested on real chibi / classic starter toys:
- builds Toy(spec) with zero unexpected flags;
- writes checked RU + EN crochet patterns with zero arithmetic errors;
- verifies PATTERN_RU.md has zero untranslated Latin part IDs;
- checks CAPS feature flags and geometric placement / attachment sanity.

    python -m unittest amikit.test_presets_variability
"""
from __future__ import annotations

import copy
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import presets, starter
from .pattern_text import write_patterns
from .piece import brim_round
from .toy import Toy

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNTRANSLATED_PART_RE = re.compile(r"детал[ьияей]\s+[a-z][a-z0-9_ -]*", re.IGNORECASE)


def _strip_comments(md: str) -> str:
    return _COMMENT_RE.sub("", md)


def _base_toy(style: str = "chibi", species: str = "bear") -> dict:
    """Clean chibi or classic starter spec with pre-existing bow removed so crown/head/body are clean."""
    spec = copy.deepcopy(starter.make(species, style)["spec"])
    # Remove default starter bow so head-top / hat presets test on a clean crown
    spec["parts"] = [p for p in spec["parts"] if p.get("id") != "bow"]
    spec["assembly"] = [e for e in spec["assembly"] if e.get("part") != "bow"]
    return spec


def _add_preset(base: dict, part: dict, entry: dict, name: str) -> dict:
    s = copy.deepcopy(base)
    s["name"] = name
    s["parts"].append(copy.deepcopy(part))
    s["assembly"].append(copy.deepcopy(entry))
    return s


def _mesh_of(parts_meshes: list[dict], name: str) -> dict | None:
    for m in parts_meshes:
        if m["name"] == name:
            return m
    return None


def _unexpected_flags(toy: Toy, baseline_flags: set[str]) -> list[str]:
    out = []
    for f in toy.flags:
        if f in baseline_flags or f.startswith("ground") or "avoid" in f or "soft piece laid" in f:
            continue
        out.append(f)
    return out


class VariabilityPresetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chibi = _base_toy("chibi", "bear")
        cls.classic = _base_toy("classic", "bear")
        cls.loaf = _base_toy("loaf", "cat")
        # Record any baseline flags inherent to the starters themselves
        cls.chibi_flags = cls._measure_base_flags(cls.chibi)
        cls.classic_flags = cls._measure_base_flags(cls.classic)
        cls.loaf_flags = cls._measure_base_flags(cls.loaf)

    @staticmethod
    def _measure_base_flags(spec: dict) -> set[str]:
        t = Toy(spec)
        t.build(ku=2, kv=2)
        return set(t.flags)

    def _build_and_verify(self, spec: dict, baseline_flags: set[str], preset_ids: list[str]):
        toy = Toy(spec)
        meshes = toy.build(ku=2, kv=2)
        bad = _unexpected_flags(toy, baseline_flags)
        self.assertEqual(bad, [], f"{spec['name']}: unexpected flags: {bad}")

        with tempfile.TemporaryDirectory() as d:
            model = write_patterns(toy, d)
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")

        # 1) Zero arithmetic errors on every part
        for p in model["parts"]:
            errs = list(p.get("check") or []) + list(p.get("self_check") or [])
            self.assertEqual(errs, [], f"{spec['name']} part {p['id']}: {errs}")

        # 2) Zero untranslated Latin part IDs in PATTERN_RU.md (outside HTML comments)
        ru_clean = _strip_comments(ru)
        self.assertIsNone(_UNTRANSLATED_PART_RE.search(ru_clean),
                          f"{spec['name']}: untranslated 'деталь <id>' found in PATTERN_RU.md")
        for pid in preset_ids:
            self.assertNotRegex(ru_clean, rf"\b{re.escape(pid)}\b",
                                f"{spec['name']}: Latin part id {pid!r} leaked into PATTERN_RU.md")
            # Sub-part ids like hat_brim, wings_lower, etc.
            for p in toy.spec.get("parts", []):
                if p["id"].startswith(pid + "_"):
                    self.assertNotRegex(ru_clean, rf"\b{re.escape(p['id'])}\b",
                                        f"{spec['name']}: Latin sub-part id {p['id']!r} leaked into PATTERN_RU.md")

        # Non-empty patterns in both languages
        self.assertGreater(len(en), 200)
        self.assertGreater(len(ru), 200)
        return toy, meshes, model, en, ru

    # ------------------------------------------------------------------ CAPS & keep
    def test_caps_and_keep_presets(self):
        self.assertEqual(presets.CAPS["hats"], ("mushroom", "frog", "witch", "bucket", "santa", "grad", "bonnet",
                                                "cap", "deerstalker", "helmet", "straw", "cowboy"))
        self.assertEqual(presets.CAPS["wings"], ("bat", "angel", "bee", "fairy"))
        self.assertEqual(presets.CAPS["glasses"], ("round", "sunglasses"))
        self.assertTrue(presets.CAPS["headphones"])
        self.assertTrue(presets.CAPS["backpack"])
        self.assertEqual(presets.CAPS["head_top"], ("sprout", "flower", "halo", "crown", "orange"))
        self.assertEqual(presets.CAPS["keychain"], ("loop", "car_hanger"))
        self.assertEqual(presets.CAPS["held_prop"],
                         ("heart", "ball", "strawberry", "carrot", "mushroom", "acorn", "fish", "coffee", "sign", "knife"))
        # Original garments CAPS preserved untouched
        self.assertEqual(set(presets.CAPS["garments"]), {"sweater", "hoodie", "vest"})
        for p_name in presets.VARIABILITY_PRESETS:
            self.assertIn(p_name, presets.COMPOSITE_PRESETS)
            self.assertIn(p_name, presets.KEEP_PRESETS)

    def test_unknown_kinds_raise_value_error(self):
        cases = [
            ({"id": "hat", "preset": "hat", "kind": "sombrero"}, {"part": "hat", "on": "head"}),
            ({"id": "wings", "preset": "wings", "kind": "jetpack"}, {"part": "wings", "on": "body"}),
            ({"id": "glasses", "preset": "glasses", "kind": "monocle"}, {"part": "glasses", "on": "head"}),
            ({"id": "top", "preset": "head_top", "kind": "antenna"}, {"part": "top", "on": "head"}),
            ({"id": "kc", "preset": "keychain", "kind": "lanyard"}, {"part": "kc", "on": "head"}),
            ({"id": "prop", "preset": "held_prop", "kind": "sword"}, {"part": "prop", "on": "body"}),
        ]
        for part, entry in cases:
            spec = _add_preset(self.chibi, part, entry, f"bad_{part['preset']}")
            with self.assertRaises(ValueError, msg=part):
                presets.expand(spec, keep=())

    # ------------------------------------------------------------------ 1. Hats
    def test_all_hat_kinds_on_chibi_and_classic(self):
        for idx, kind in enumerate(presets.HAT_KINDS):
            base = self.chibi if idx % 2 == 0 else self.classic
            bflags = self.chibi_flags if idx % 2 == 0 else self.classic_flags
            with self.subTest(kind=kind):
                spec = _add_preset(base, {"id": "hat", "preset": "hat", "kind": kind},
                                   {"part": "hat", "on": "head"}, f"hat_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, bflags, ["hat"])
                head_m = _mesh_of(meshes, "head")
                hat_m = _mesh_of(meshes, "hat")
                self.assertIsNotNone(hat_m)
                # Hat sits on/above upper half of head
                head_mid_y = 0.5 * (head_m["V"][:, 1].min() + head_m["V"][:, 1].max())
                self.assertGreater(float(hat_m["V"][:, 1].max()), head_mid_y)
                # Check kind-specific sub-elements
                part_ids = {p["id"] for p in toy.spec["parts"]}
                if kind in ("mushroom", "witch", "bucket", "straw", "cowboy"):
                    # one piece, with its brim or its gills worked on
                    self.assertEqual({q for q in part_ids if q.startswith("hat_")}, set())
                if kind == "mushroom":
                    p = toy.inst["hat"].p
                    self.assertEqual([z["rounds"][1] for z in p.zones if z["colour"] == "cream"], [p.N])
                    self.assertGreaterEqual(
                        sum(1 for f in toy.spec.get("face", []) if str(f.get("id") or "").startswith("hat_spot")), 3)
                elif kind == "frog":
                    self.assertIn("hat_eye_dome", part_ids)
                    self.assertIn("hat_eye_dome_L", toy.inst)
                    self.assertIn("hat_eye_dome_R", toy.inst)
                elif kind in ("witch", "bucket", "straw", "cowboy"):
                    p = toy.inst["hat"].p
                    self.assertIsNotNone(brim_round(p.counts, [q.loop for q in p.rounds]))
                elif kind == "santa":
                    self.assertTrue(any(f.get("type") == "pompom" and f.get("on") == "hat"
                                        for f in toy.spec.get("face", [])))
                elif kind == "grad":
                    self.assertIn("hat_board", part_ids)
                    self.assertIn("hat_tassel", part_ids)
                    self.assertIsNotNone(_mesh_of(meshes, "hat_tassel"))
                    self.assertIsNotNone(_mesh_of(meshes, "tassel@hat_tassel"))

    # ------------------------------------------------------------------ 2. Wings (4 kinds)
    def test_all_wing_kinds(self):
        for kind in presets.WING_KINDS:
            with self.subTest(kind=kind):
                spec = _add_preset(self.chibi, {"id": "wings", "preset": "wings", "kind": kind},
                                   {"part": "wings", "on": "body"}, f"wings_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, self.chibi_flags, ["wings"])
                wL = _mesh_of(meshes, "wings_L")
                wR = _mesh_of(meshes, "wings_R")
                body_m = _mesh_of(meshes, "body")
                self.assertIsNotNone(wL)
                self.assertIsNotNone(wR)
                # Symmetric left/right pair behind body center
                self.assertGreater(float(wL["V"][:, 0].mean()), 0.0)
                self.assertLess(float(wR["V"][:, 0].mean()), 0.0)
                self.assertAlmostEqual(float(wL["V"][:, 0].mean()), -float(wR["V"][:, 0].mean()), delta=2.0)
                self.assertLess(float(wL["V"][:, 2].mean()), float(body_m["V"][:, 2].mean()))
                if kind == "fairy":
                    self.assertIsNotNone(_mesh_of(meshes, "wings_lower_L"))
                    self.assertIsNotNone(_mesh_of(meshes, "wings_lower_R"))

    def test_wings_on_horizontal_loaf_body(self):
        spec = _add_preset(self.loaf, {"id": "wings", "preset": "wings", "kind": "bat"},
                           {"part": "wings", "on": "body"}, "loaf_bat_wings")
        toy, meshes, _, _, _ = self._build_and_verify(spec, self.loaf_flags, ["wings"])
        self.assertIsNotNone(_mesh_of(meshes, "wings_L"))
        self.assertIsNotNone(_mesh_of(meshes, "wings_R"))

    # ------------------------------------------------------------------ 3. Glasses (2 kinds)
    def test_glasses_round_and_sunglasses(self):
        for kind in presets.GLASSES_KINDS:
            with self.subTest(kind=kind):
                spec = _add_preset(self.chibi, {"id": "glasses", "preset": "glasses", "kind": kind},
                                   {"part": "glasses", "on": "head"}, f"glasses_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, self.chibi_flags, ["glasses"])
                gL = _mesh_of(meshes, "glasses_L")
                gR = _mesh_of(meshes, "glasses_R")
                head_m = _mesh_of(meshes, "head")
                self.assertIsNotNone(gL)
                self.assertIsNotNone(gR)
                # Symmetric in front of the head
                self.assertGreater(float(gL["V"][:, 0].mean()), 0.0)
                self.assertLess(float(gR["V"][:, 0].mean()), 0.0)
                self.assertGreater(float(gL["V"][:, 2].mean()), float(head_m["V"][:, 2].mean()))
                face_ids = {f.get("id") for f in toy.spec.get("face", [])}
                self.assertIn("glasses_bridge", face_ids)
                self.assertIn("glasses_temple", face_ids)
                if kind == "sunglasses":
                    self.assertIn("glasses_lens", face_ids)

    # ------------------------------------------------------------------ 4. Headphones
    def test_headphones_on_classic(self):
        spec = _add_preset(self.classic, {"id": "headphones", "preset": "headphones", "colour": "red"},
                           {"part": "headphones", "on": "head"}, "classic_headphones")
        toy, meshes, model, en, ru = self._build_and_verify(spec, self.classic_flags, ["headphones"])
        hpL = _mesh_of(meshes, "headphones_L")
        hpR = _mesh_of(meshes, "headphones_R")
        head_m = _mesh_of(meshes, "head")
        self.assertIsNotNone(hpL)
        self.assertIsNotNone(hpR)
        head_rx = 0.5 * (head_m["V"][:, 0].max() - head_m["V"][:, 0].min())
        self.assertGreater(float(hpL["V"][:, 0].mean()), 0.7 * head_rx)
        self.assertLess(float(hpR["V"][:, 0].mean()), -0.7 * head_rx)
        self.assertTrue(any(f.get("id") == "headphones_band" and f.get("type") == "strap"
                            for f in toy.spec.get("face", [])))

    # ------------------------------------------------------------------ 5. Backpack
    def test_backpack_on_upright_and_loaf(self):
        spec = _add_preset(self.chibi, {"id": "backpack", "preset": "backpack", "colour": "blue"},
                           {"part": "backpack", "on": "body"}, "chibi_backpack")
        toy, meshes, model, en, ru = self._build_and_verify(spec, self.chibi_flags, ["backpack"])
        bp_m = _mesh_of(meshes, "backpack")
        body_m = _mesh_of(meshes, "body")
        self.assertIsNotNone(bp_m)
        self.assertIsNotNone(_mesh_of(meshes, "backpack_flap"))
        self.assertTrue(any(f.get("id") == "backpack_button" and f.get("on") == "backpack_flap"
                            for f in toy.spec.get("face", [])))
        # Backpack sits on the back of the body
        self.assertLess(float(bp_m["V"][:, 2].mean()), float(body_m["V"][:, 2].mean()))
        self.assertTrue(any(f.get("id") == "backpack_strap" and f.get("type") == "strap"
                            for f in toy.spec.get("face", [])))

        # Also works cleanly on horizontal loaf body
        spec_l = _add_preset(self.loaf, {"id": "backpack", "preset": "backpack", "colour": "blue"},
                             {"part": "backpack", "on": "body"}, "loaf_backpack")
        toy_l, meshes_l, _, _, _ = self._build_and_verify(spec_l, self.loaf_flags, ["backpack"])
        self.assertIsNotNone(_mesh_of(meshes_l, "backpack"))

    # ------------------------------------------------------------------ 6. Head-top ornaments (5 kinds)
    def test_all_head_top_kinds(self):
        for kind in presets.HEAD_TOP_KINDS:
            with self.subTest(kind=kind):
                spec = _add_preset(self.chibi, {"id": "ornament", "preset": "head_top", "kind": kind},
                                   {"part": "ornament", "on": "head"}, f"head_top_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, self.chibi_flags, ["ornament"])
                head_m = _mesh_of(meshes, "head")
                orn_m = _mesh_of(meshes, "ornament")
                self.assertIsNotNone(orn_m)
                head_top_y = float(head_m["V"][:, 1].max())
                if kind != "flower":                     # (that one is sewn on in front of the ear)
                    self.assertGreater(float(orn_m["V"][:, 1].max()), head_top_y - 3.0)
                if kind == "sprout":
                    self.assertIsNotNone(_mesh_of(meshes, "ornament_leaf_L"))
                    self.assertIsNotNone(_mesh_of(meshes, "ornament_leaf_R"))
                elif kind == "flower":
                    self.assertIsNotNone(_mesh_of(meshes, "ornament_centre"))
                    self.assertGreater(float(orn_m["V"][:, 1].mean()), float(head_m["V"][:, 1].mean()))
                elif kind == "halo":
                    ring_m = _mesh_of(meshes, "ornament_ring")
                    self.assertIsNotNone(ring_m)
                    self.assertGreater(float(ring_m["V"][:, 1].mean()), head_top_y)
                elif kind == "orange":
                    self.assertIsNotNone(_mesh_of(meshes, "ornament_leaf"))

    # ------------------------------------------------------------------ 7. Keychain (2 kinds)
    def test_keychain_loop_and_car_hanger(self):
        for kind in presets.KEYCHAIN_KINDS:
            with self.subTest(kind=kind):
                spec = _add_preset(self.chibi, {"id": "keychain", "preset": "keychain", "kind": kind},
                                   {"part": "keychain", "on": "head"}, f"keychain_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, self.chibi_flags, ["keychain"])
                head_m = _mesh_of(meshes, "head")
                kc_m = _mesh_of(meshes, "keychain")
                self.assertIsNotNone(kc_m)
                self.assertGreater(float(kc_m["V"][:, 1].max()), float(head_m["V"][:, 1].max()))
                if kind == "loop":
                    self.assertIsNotNone(_mesh_of(meshes, "keychain_ring"))
                    self.assertTrue(any(h.get("type") == "key_ring" for h in model.get("hardware", [])))
                elif kind == "car_hanger":
                    self.assertIsNotNone(_mesh_of(meshes, "keychain_knot"))
                    # Hanging cord extends well above head crown
                    self.assertGreater(float(kc_m["V"][:, 1].max()) - float(head_m["V"][:, 1].max()), 30.0)

    # ------------------------------------------------------------------ 8. Held props (10 kinds)
    def test_all_held_prop_kinds(self):
        for idx, kind in enumerate(presets.HELD_PROP_KINDS):
            base = self.chibi if idx % 2 == 0 else self.classic
            bflags = self.chibi_flags if idx % 2 == 0 else self.classic_flags
            with self.subTest(kind=kind):
                spec = _add_preset(base, {"id": "prop", "preset": "held_prop", "kind": kind},
                                   {"part": "prop", "on": "body"}, f"prop_{kind}")
                toy, meshes, model, en, ru = self._build_and_verify(spec, bflags, ["prop"])
                body_m = _mesh_of(meshes, "body")
                prop_m = _mesh_of(meshes, "prop")
                self.assertIsNotNone(prop_m)
                # Held prop sits in front of the body center
                self.assertGreater(float(prop_m["V"][:, 2].mean()), float(body_m["V"][:, 2].mean()))
                sewn_on = {"carrot": ("prop_top", "prop_leaf_L", "prop_leaf_R"), "fish": ("prop_tail",), "acorn": ("prop_stem",),
                           "strawberry": ("prop_calyx", "prop_stem"), "sign": ("prop_heart",)}
                for name in sewn_on.get(kind, ()):
                    self.assertIsNotNone(_mesh_of(meshes, name), name)
                stitched = {"strawberry": ("prop_seed", 9), "mushroom": ("prop_dot", 5), "carrot": ("prop_line", 3),
                            "fish": ("prop_eye", 1), "coffee": ("prop_logo", 1)}
                if kind in stitched:
                    what, least = stitched[kind]
                    self.assertGreaterEqual(
                        sum(1 for f in toy.spec.get("face", []) if str(f.get("id") or "").startswith(what)), least)

    def test_optional_variants_and_resize_preset(self):
        # Sign with stitched text lines instead of heart
        spec_s = _add_preset(self.chibi, {"id": "sign", "preset": "held_prop", "kind": "sign", "sign_detail": "lines"},
                             {"part": "sign", "on": "body"}, "prop_sign_lines")
        toy_s, _, _, _, _ = self._build_and_verify(spec_s, self.chibi_flags, ["sign"])
        self.assertTrue(any(f.get("id") == "sign_line1" for f in toy_s.spec.get("face", [])))

        # Sunglasses with felt lenses
        spec_g = _add_preset(self.classic, {"id": "shades", "preset": "glasses", "kind": "sunglasses", "lens": "felt"},
                             {"part": "shades", "on": "head"}, "shades_felt")
        toy_g, _, _, _, _ = self._build_and_verify(spec_g, self.classic_flags, ["shades"])
        self.assertTrue(any(f.get("id") == "shades_lens" and f.get("type") == "felt"
                            for f in toy_g.spec.get("face", [])))

        # resize_preset scales a kept variability preset cleanly
        spec_r = _add_preset(self.chibi, {"id": "hat", "preset": "hat", "kind": "witch"},
                             {"part": "hat", "on": "head"}, "hat_resize")
        kept = presets.expand(spec_r, keep=presets.KEEP_PRESETS)
        self.assertTrue(presets.resize_preset(kept, "hat", 1.15))
        hp = next(p for p in kept["parts"] if p["id"] == "hat")
        self.assertEqual(hp["preset"], "hat")
        self.assertAlmostEqual(hp["size"], 1.15, places=3)


if __name__ == "__main__":
    unittest.main()
