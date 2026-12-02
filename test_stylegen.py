"""Style classes 01-05 (amikit/stylegen): every style x species builds a valid toy (geometry only, no GL)."""
import unittest

from amikit import rounds
from amikit.stylegen import REGISTRY, SPECIES, make
from amikit.toy import Toy

CASES = [("mini", "cat", {}), ("mini", "panda", {}), ("mini", "bunny", {"plan": "bean"}),
         ("longleg", "fox", {}), ("longleg", "dog", {"stripes": "legs"}), ("chibi", "cow", {}),
         ("chibi", "bunny", {}), ("mochi", "frog", {}), ("mochi", "pig", {"plush": True}),
         ("food", "cat", {}), ("food", "cat", {"food": "toast"}), ("food", "bunny", {"food": "strawberry"})]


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


if __name__ == "__main__":
    unittest.main()
