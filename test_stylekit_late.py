"""Style classes 16-21 (stylekit/s16..s21): every species of every style writes a spec that parses, builds and has
no undefined colours or unknown keys.

    python -m unittest amikit.test_stylekit_late          # geometry only, no rendering
"""
import unittest

from . import stylekit
from .rounds import counts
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
                            counts(p["rounds"])
                    toy = Toy(spec)
                    toy.build(ku=2, kv=2)
                    bad = [f for f in toy.flags if "not defined" in f or "unknown key" in f]
                    self.assertEqual(bad, [], f"{sid}/{sp}")

    def test_series_share_one_base(self):
        sets = stylekit.get("blind").series()
        bodies = {tuple(next(p["rounds"] for p in s["parts"] if p["id"] == "body")) for s in sets}
        self.assertEqual(len(bodies), 1)

    def test_reversible_pair_swaps_colours(self):
        a, b = stylekit.get("reversible").pair("octopus")
        self.assertEqual(a["colours"]["main"], b["colours"]["side_b"])
        self.assertEqual(a["colours"]["side_b"], b["colours"]["main"])

    def test_puppet_is_an_open_unstuffed_finger_tube(self):
        spec = stylekit.build("puppet", "bear")
        tube = next(p for p in spec["parts"] if p["id"] == "tube")
        self.assertEqual(tube["end"], "open")
        self.assertEqual(tube["stuff"], "none")
        self.assertGreaterEqual(max(counts(tube["rounds"])), 16)


if __name__ == "__main__":
    unittest.main()
