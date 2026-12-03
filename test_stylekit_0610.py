"""Style classes 06-10 (stylekit): every style x species x palette builds a spec that the engine accepts:
the rounds expand, the toy is placed (no exceptions), no unknown keys and no undefined colours.

    python -m unittest amikit.test_stylekit_0610
"""
import unittest

from . import rounds as R, stylekit
from .presets import expand
from .stylekit._s0610_common import PALETTES, species_of
from .toy import Toy

STYLES = ("realistic", "clothes", "inobject", "loaf", "pocket")
VARIANTS = {"clothes": [{"outfit": "sweater"}], "inobject": [{"container": "egg"}, {"container": "basket"}],
            "loaf": [{"variant": "headed"}, {"yarn": "velvet"}], "pocket": [{"variant": "bean"}, {"bow": True}]}


def _flags(spec):
    ex = expand(spec)
    for p in ex["parts"]:
        if "rounds" in p:
            errs = R.check(R.expand(p["rounds"]))
            if errs:
                return [f"{p['id']}: {errs}"]
    toy = Toy(ex)
    return [f for f in toy.flags if "unknown key" in f or "not defined" in f]


class StyleKit0610Tests(unittest.TestCase):
    def test_registered(self):
        for s in STYLES:
            self.assertIn(s, stylekit.ids())
            self.assertEqual(stylekit.get(s).id, s)

    def test_every_species_and_palette_builds(self):
        for s in STYLES:
            style = stylekit.get(s)
            for sp in style.species:
                pals = list(PALETTES[species_of(sp)])
                if s == "realistic":
                    from .stylekit.s06_realistic import BREEDS
                    pals = [p for (q, p) in BREEDS if q == sp]
                for pal in pals[:3]:
                    with self.subTest(style=s, species=sp, palette=pal):
                        spec = stylekit.build(s, sp, palette=pal)
                        self.assertEqual(_flags(spec), [])

    def test_variants(self):
        for s, vs in VARIANTS.items():
            for kw in vs:
                with self.subTest(style=s, **{k: str(v) for k, v in kw.items()}):
                    sp = stylekit.get(s).species[0]
                    self.assertEqual(_flags(stylekit.build(s, sp, **kw)), [])

    def test_velvet_scales_eyes_and_sink(self):
        dk = stylekit.build("pocket", "bear")
        vl = stylekit.build("pocket", "bear", yarn="velvet")
        ratio = vl["yarn"]["stitch_mm"] / dk["yarn"]["stitch_mm"]
        dk_eye = next(f["size_mm"] for f in dk["face"] if f["type"] == "safety_eye")
        vl_eye = next(f["size_mm"] for f in vl["face"] if f["type"] == "safety_eye")
        self.assertAlmostEqual(vl_eye / dk_eye, ratio, places=1)
        dk_sink = next(e["sink"] for e in dk["assembly"] if e["part"] == "head")
        vl_sink = next(e["sink"] for e in vl["assembly"] if e["part"] == "head")
        self.assertAlmostEqual(vl_sink / dk_sink, ratio, places=1)


if __name__ == "__main__":
    unittest.main()
