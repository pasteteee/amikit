"""Style presets (skill/styles.json): every preset is complete, its rounds parse and its examples exist.

    python -m unittest amikit.test_styles
"""
import unittest
from pathlib import Path

from . import rounds, styles

HERE = Path(__file__).parent
REQUIRED = ("priority", "name", "name_ru", "refs", "size_cm", "yarn", "level", "hours", "plan", "proportions",
            "pieces", "ears", "eyes", "face", "colours", "concept_look", "catalog_examples", "lab_examples")
SITE_IDS = ("classic", "chibi", "longleg", "mochi", "loaf", "realistic", "mini", "jumbo", "costume", "inobject",
            "food", "clothes", "pocket", "floppy", "family")


class StylePresetTests(unittest.TestCase):
    def test_every_preset_is_complete(self):
        for sid in styles.ids():
            s = styles.get(sid)
            for k in REQUIRED:
                self.assertIn(k, s, f"{sid}: {k}")
            lo, typ, hi = s["size_cm"]
            self.assertTrue(lo <= typ <= hi, sid)
            self.assertIn(s["yarn"], styles._data()["yarns"], sid)
            self.assertEqual(len(s["eyes"]["size_mm"]), 2, sid)

    def test_priorities_are_unique_and_dense(self):
        pr = sorted(styles.get(s)["priority"] for s in styles.ids())
        self.assertEqual(pr, list(range(1, len(pr) + 1)))

    def test_rounds_parse_without_errors(self):
        for sid in styles.ids():
            for name, r in styles.get(sid)["pieces"].items():
                with self.subTest(style=sid, piece=name):
                    counts = rounds.counts(r)
                    self.assertTrue(counts and min(counts) > 0)
                    self.assertEqual(rounds.check(rounds.expand(r)), [])

    def test_lab_examples_exist(self):
        for sid in styles.ids():
            for ex in styles.get(sid)["lab_examples"]:
                self.assertTrue((HERE / "toys" / ex).is_file(), f"{sid}: {ex}")

    def test_site_styles_resolve(self):
        for site_id in SITE_IDS:
            self.assertIsNotNone(styles.resolve(site_id), site_id)
        self.assertEqual(styles.resolve("floppy"), "jellycat")
        self.assertIsNone(styles.resolve("nope"))
        self.assertIsNone(styles.resolve(None))

    def test_card_and_look(self):
        c = styles.card("longleg", cm=28)
        self.assertIn("28 cm asked", c)
        self.assertIn("- leg:", c)
        self.assertIn("Sport", c)
        self.assertIn("about 8 cm", styles.concept_look("mochi"))
        self.assertEqual(styles.yarn("jumbo")["hook_mm"], 6.0)


if __name__ == "__main__":
    unittest.main()
