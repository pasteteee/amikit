"""Style classes 01-05 (amikit/stylegen): every style x species builds a valid toy (geometry only, no GL)."""
import unittest

from amikit import rounds
from amikit.stylegen import REGISTRY, SPECIES, make
from amikit.toy import Toy

CASES = [("mini", "cat", {}), ("mini", "panda", {}), ("mini", "bunny", {"plan": "chibi"}),
         ("longleg", "fox", {}), ("longleg", "dog", {"stripes": "body"}), ("chibi", "cow", {}),
         ("chibi", "bunny", {"bow": None}), ("mochi", "frog", {"closed_eyes": True}),
         ("mochi", "panda", {"closed_eyes": True}), ("mochi", "pig", {"plush": True}),
         ("food", "cat", {}), ("food", "cat", {"food": "sushi"}), ("food", "bear", {"food": "sushi", "topping": "tamago"}),
         ("food", "bunny", {"food": "strawberry"})]


class StyleGen(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(REGISTRY), {"mini", "longleg", "chibi", "mochi", "food"})

    def test_rounds_valid(self):
        for st in REGISTRY:
            for sp in SPECIES:
                spec = make(st, sp)
                for p in spec["parts"]:
                    if "rounds" in p:
                        self.assertEqual(rounds.check(rounds.expand(p["rounds"])), [], (st, sp, p["id"]))

    def test_builds(self):
        for st, sp, o in CASES:
            toy = Toy(make(st, sp, **o))
            parts = toy.build(ku=3, kv=2)
            self.assertTrue(parts, (st, sp))
            bad = [f for f in toy.flags if "unknown" in f or "undefined" in f]
            self.assertEqual(bad, [], (st, sp))

    def test_mini_has_key_ring(self):
        spec = make("mini", "cat")
        self.assertTrue(any(p.get("cord", {}).get("metal") for p in spec["parts"]))
        toy = Toy(spec)
        ring = next(m["V"] for m in toy.cord_meshes if m["name"] == "key_ring")
        loop = toy.inst["loop"].samples()[0].reshape(-1, 3)
        self.assertLess(ring[:, 1].min(), loop[:, 1].max() - 1.5)               # it goes through its loop

    def test_a_style_has_its_own_shade_of_an_animal(self):
        """A mini bear is dark brown and a mochi bear golden; a yarn that is asked for wins over both."""
        def main(style, **opts):
            return make(style, "bear", **opts)["colours"]["main"]

        self.assertNotEqual(main("mini"), main("mochi"))
        self.assertEqual(main("mini", colours={"main": "#f4f1ea"}), "#f4f1ea")
        self.assertEqual(main("mini", colours={"light": "#f4f1ea"}), main("mini"))

    def test_mochi_plush_does_not_mutate_yarn(self):
        from amikit.stylegen.styles0105 import Mochi
        m = Mochi()
        s1 = m.build("cat", plush=True)
        s2 = m.build("cat", plush=False)
        self.assertEqual(s1["yarn"]["weight"], "Bulky chenille")
        self.assertEqual(s2["yarn"]["weight"], "DK")


if __name__ == "__main__":
    unittest.main()
