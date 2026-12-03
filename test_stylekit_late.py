"""Style classes 16-21 (stylekit/s16..s21): every species of every style writes a spec that parses, builds and has
no undefined colours, invalid rounds, visibility failures, or unknown keys.

    python -m unittest amikit.test_stylekit_late          # geometry only, no rendering
"""
import unittest

import numpy as np

from . import rounds as R
from . import stylekit, visible
from .toy import Toy

LATE = ("spooky", "ugly", "blind", "weighted", "puppet", "reversible")


class LateStyleTests(unittest.TestCase):
    def test_registered(self):
        for sid in LATE:
            self.assertIn(sid, stylekit.ids())

    def test_specs_build_clean(self):
        for sid in LATE:
            st = stylekit.get(sid)
            for sp in st.species:
                with self.subTest(style=sid, species=sp):
                    spec = st.build(sp)
                    for p in spec["parts"]:
                        if "rounds" in p:
                            R.counts(p["rounds"])
                            self.assertEqual(R.check(R.expand(p["rounds"])), [], f"{sid}/{sp}/{p['id']}")
                    toy = Toy(spec)
                    toy.build(ku=2, kv=2)
                    bad = [f for f in toy.flags if "not defined" in f or "unknown key" in f]
                    self.assertEqual(bad, [], f"{sid}/{sp}")
                    self.assertEqual(toy.flags, [], f"{sid}/{sp}: {toy.flags}")

    def test_series_share_one_base(self):
        sets = stylekit.get("blind").series()
        bodies = {tuple(next(p["rounds"] for p in s["parts"] if p["id"] == "body")) for s in sets}
        self.assertEqual(len(bodies), 1)

    def test_reversible_pair_swaps_colours_and_validates_mood(self):
        st = stylekit.get("reversible")
        a, b = st.pair("octopus")
        self.assertEqual(a["colours"]["main"], b["colours"]["side_b"])
        self.assertEqual(a["colours"]["side_b"], b["colours"]["main"])
        for spec in (a, b):
            toy = Toy(spec)
            toy.build(ku=2, kv=2)
            self.assertEqual(toy.flags, [])
        with self.assertRaises(ValueError):
            st.build("octopus", mood="confused")

    def test_puppet_is_an_open_unstuffed_finger_tube(self):
        spec = stylekit.build("puppet", "bear")
        tube = next(p for p in spec["parts"] if p["id"] == "tube")
        self.assertEqual(tube["end"], "open")
        self.assertEqual(tube["stuff"], "none")
        self.assertGreaterEqual(max(R.counts(tube["rounds"])), 16)
        # Scarf colour should not be defined when no scarf is present
        cat_spec = stylekit.build("puppet", "cat")
        self.assertNotIn("scarf", cat_spec["colours"])

    def test_puppet_lion_face_visible_and_pig_nostrils_real(self):
        lion_spec = stylekit.build("puppet", "lion")
        t = Toy(lion_spec)
        parts = t.build(ku=2, kv=2)
        _, vflags = visible.visibility(t, parts)
        self.assertEqual(vflags, [], f"lion visibility flags: {vflags}")
        for sp in ("pig", "cow"):
            spec = stylekit.build("puppet", sp)
            nostrils = [f for f in spec["face"] if f.get("id") == "nostril"]
            self.assertTrue(nostrils, f"{sp} missing nostrils")
            for n in nostrils:
                if n["type"] == "stitch":
                    self.assertNotEqual(n["points"][0], n["points"][-1])

    def test_weighted_child_safe_and_grounded(self):
        st = stylekit.get("weighted")
        self.assertIn("cat", st.species)
        for sp in st.species:
            spec = st.build(sp)
            # Child safety: no hard plastic safety eyes
            for f in spec["face"]:
                self.assertNotEqual(f["type"], "safety_eye", f"weighted/{sp} uses safety_eye")
            t = Toy(spec)
            parts = t.build(ku=2, kv=2)
            all_v = np.vstack([p["V"] for p in parts if len(p.get("V", [])) > 0])
            body_v = next(p["V"] for p in parts if p["name"] == "body")
            self.assertLess(float(body_v[:, 1].min() - all_v[:, 1].min()), 2.0, f"weighted/{sp} floating")

    def test_spooky_props_and_unknown_palette(self):
        for sp, kw in (("ghost", {"prop": "pumpkin"}), ("bat", {"prop": "pumpkin"}),
                       ("cat", {"bow": True}), ("bat", {"bow": True}), ("monster", {"bow": True}),
                       ("ghost", {"palette": "unknown_palette"})):
            spec = stylekit.build("spooky", sp, **kw)
            t = Toy(spec)
            t.build(ku=2, kv=2)
            self.assertEqual(t.flags, [], f"spooky/{sp} {kw}: {t.flags}")

    def test_ugly_species_are_asymmetric(self):
        for sp in ("monster", "cat", "bird", "blob"):
            spec = stylekit.build("ugly", sp)
            eyes = [f for f in spec["face"] if "eye" in (f.get("id") or "") or "pupil" in (f.get("id") or "")]
            self.assertGreaterEqual(len(eyes), 2, f"ugly/{sp} should have two separate eye entries")
            for e in eyes:
                self.assertFalse(e.get("mirror", False), f"ugly/{sp} eye should not be mirrored")


if __name__ == "__main__":
    unittest.main()
