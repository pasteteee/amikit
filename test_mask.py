"""The dog mask (`marking` kind `mask`): a soft patch round each eye leaning to the muzzle, not a band."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit import custom, starter
from amikit.pattern_text import write_patterns
from amikit.reverse import to_spec
from amikit.toy import Toy


def _masked(style, **kw):
    spec = starter.make("dog", style)["spec"]
    spec.pop("starter", None)
    custom.op_colour(spec, {"target": "all", "colour": "fawn"})
    custom.op_marking(spec, {"kind": "mask", "colour": kw.pop("colour", "black"), **kw})
    return spec


def _patches(spec):
    return [f for f in spec["face"] if str(f.get("id", "")).startswith("spot")]


def _eyes(spec):
    return [f for f in spec["face"] if f["type"] == "safety_eye"]


class TestDogMask(unittest.TestCase):
    def test_two_soft_patches_with_coat_between(self):
        for style in ("chibi", "classic", "mochi", "mini"):
            with self.subTest(style=style):
                spec = _masked(style)
                (patch,) = _patches(spec)
                self.assertEqual((patch["type"], patch["shape"], patch.get("mirror")), ("felt", "teardrop", True))
                self.assertLess(patch["rotate"], 0)                  # the point leans in, towards the muzzle
                eye = _eyes(spec)[0]
                er, eaz = custom._eye_rounds(spec)
                sep = np.linalg.norm(custom._world(spec, eye["on"], {"round": er, "az": eaz})
                                     - custom._world(spec, eye["on"], {"round": er, "az": -eaz}))
                self.assertLess(patch["size_mm"][0], sep)            # the two do not meet over the nose
                for pid in custom.roles(spec).get("muzzle", []):
                    self.assertEqual(next(p for p in spec["parts"] if p["id"] == pid)["colour"], "black")

    def test_amount_sizes_the_patches(self):
        small, big = (_patches(_masked("classic", amount=a))[0]["size_mm"] for a in (0.1, 0.9))
        self.assertLess(small[0], big[0])
        self.assertLess(small[1], big[1])
        self.assertEqual(_patches(_masked("classic", amount=0)), [])
        with self.assertRaises(ValueError):
            _masked("classic", amount=1.5)

    def test_dark_mask_rims_dark_eyes_in_white(self):
        dark = _eyes(_masked("chibi"))
        self.assertTrue(all(e.get("white_mm", 0) > e["size_mm"] for e in dark))
        self.assertFalse(any(e.get("white_mm") for e in _eyes(_masked("chibi", colour="cream"))))
        self.assertFalse(any(e.get("white_mm") for e in _eyes(_masked("chibi", eye_rim=False))))

    def test_felt_goes_under_the_eye_and_the_pattern_says_so(self):
        spec = _masked("chibi")
        toy = Toy(spec)
        felt = [m for m in toy.build(ku=3, kv=2) if m["name"].startswith("felt@")]
        patches = [m for m in felt if len(m["V"]) > 1000]          # (the eye whites are small felt discs)
        self.assertEqual(len(patches), 2)
        eye = _eyes(spec)[0]
        for m in patches:                                         # a hole the bead fills: no felt over the eye
            C = min((custom._world(spec, eye["on"], {"round": eye["at"]["round"], "az": s * eye["at"]["az"]})
                     for s in (1, -1)), key=lambda c: np.linalg.norm(m["V"].mean(0) - c))
            used = np.unique(m["F"])
            self.assertGreater(np.linalg.norm(m["V"][used] - C, axis=1).min(), 0.4 * eye["size_mm"])
        with tempfile.TemporaryDirectory() as tmp:
            write_patterns(toy, tmp)
            en = (Path(tmp) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(tmp) / "PATTERN_RU.md").read_text(encoding="utf8")
            self.assertIn("2 teardrops", en)
            self.assertIn("snip a small hole for the eye's post", en)
            self.assertIn("2 капли", ru)
            self.assertIn("дырочку под ножку глазка", ru)
            back, _ = to_spec(en)
        felt = [f for f in back["face"] if f.get("type") == "felt"]
        self.assertEqual([f.get("shape") for f in felt], ["teardrop"])

    def test_a_felt_only_colour_keeps_its_hex(self):
        # a felt colour no yarn uses (owl eye discs, a fawn patch) was read back as the palette shade
        spec = starter.make("dog", "chibi")["spec"]
        spec.pop("starter", None)
        spec["colours"]["fawn"] = "#c8a070"
        eye = _eyes(spec)[0]
        spec["face"].append({"type": "felt", "on": eye["on"], "at": {"round": eye["at"]["round"] - 3, "az": 0},
                             "size_mm": [10, 7], "colour": "fawn", "id": "patch"})
        toy = Toy(spec)
        toy.build(ku=3, kv=2)
        with tempfile.TemporaryDirectory() as tmp:
            write_patterns(toy, tmp)
            en = (Path(tmp) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(tmp) / "PATTERN_RU.md").read_text(encoding="utf8")
            self.assertIn("- Felt: fawn `#c8a070`", en)
            self.assertIn("`#c8a070`", ru)
            back, _ = to_spec(en)
        self.assertEqual(back["colours"].get("fawn"), "#c8a070")

    def test_wide_patch_on_a_big_head_is_a_colour_change(self):
        spec = _masked("classic", method="yarn")
        self.assertFalse([f for f in _patches(spec) if f["type"] == "felt"])
        head = next(p for p in spec["parts"] if p["id"] == "head")
        self.assertTrue(any(z.get("colour") == "black" for z in head.get("colours", [])))


if __name__ == "__main__":
    unittest.main()
