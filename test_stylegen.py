"""Style classes 01-05 (amikit/stylegen): every style x species builds a valid toy (geometry only, no GL)."""
import unittest

import numpy as np

from amikit import rounds, starter
from amikit.stylegen import REGISTRY, SPECIES, make
from amikit.stylegen.base import sewn_flat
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

    def test_a_bird_smiles_right_under_its_beak(self):
        """The beak lies across the face, wider than it is high, and does not cover the smile."""
        for style in ("mini", "longleg", "chibi", "mochi"):
            for bird in ("duck", "penguin"):
                with self.subTest(toy=f"{bird} {style}"):
                    parts = Toy(make(style, bird)).build(ku=4, kv=4)
                    beak = next(m["V"] for m in parts if m["name"] == "muzzle")
                    smile = min((m["V"] for m in parts if m["name"].startswith("thread@")), key=lambda v: v[:, 1].mean())
                    self.assertGreater(np.ptp(beak[:, 0]), 1.6 * np.ptp(beak[:, 1]))
                    gap = beak[:, 1].min() - smile[:, 1].max()
                    self.assertGreater(gap, 0.3)
                    self.assertLess(gap, 3.0)
                    middle, ends = (smile[f(np.abs(smile[:, 0]))][:, 1].mean() for f in (lambda x: x < 1, lambda x: x > x.max() - 1))
                    self.assertLess(middle, ends - 0.8)

    def test_a_mini_toy_stands_on_its_body_and_two_round_feet(self):
        for sp in ("cat", "bear", "frog", "penguin"):
            with self.subTest(species=sp):
                parts = {m["name"]: m["V"] for m in Toy(make("mini", sp)).settled(ku=3, kv=3)}
                body = parts["body"]
                self.assertLess(body[:, 1].min(), 0.1)
                for foot in (parts["foot_L"], parts["foot_R"]):
                    size, (x, y, _) = np.ptp(foot, axis=0), foot.mean(0)
                    self.assertLess(foot[:, 1].min(), 1.5)
                    self.assertGreater(size.min(), 0.6 * size.max())                 # a ball, not a pancake
                    behind = body[(np.abs(body[:, 0] - x) < 3.0) & (body[:, 1] < y)]
                    self.assertGreater(foot[:, 2].max(), behind[:, 2].max() + 2.0)   # it peeks out from under the belly

    def test_a_mini_toy_has_plump_arms(self):
        """Stubs as wide at the body as at the tip and shorter than two of them side by side, not matches."""
        for sp in ("cat", "bear", "penguin"):
            spec = make("mini", sp)
            arm, at = (next(x for x in spec[k] if x.get("part", x.get("id")) == "arm") for k in ("parts", "assembly"))
            n = rounds.counts(arm["rounds"])
            self.assertEqual(n[-1], max(n), sp)
            self.assertNotEqual(at.get("seam"), "flat", sp)
            self.assertLess(len(n) * spec["yarn"]["round_mm"], 2 * max(n) * spec["yarn"]["stitch_mm"] / np.pi, sp)

    def test_all_animals_on_toast_have_the_same_small_face(self):
        """Eyes at one height and a smile under a small nose; a pig has a tiny snout with two nostrils there, no other a muzzle."""
        eyes = set()
        for sp in ("cat", "bear", "cow", "capybara", "koala", "pig"):
            with self.subTest(species=sp):
                spec = make("food", sp)
                face = {f.get("id"): f for f in spec["face"]}
                eyes.add((face["eye"]["at"]["round"], face["eye"]["at"]["az"]))
                wide = {p["id"]: max(rounds.counts(p["rounds"])) for p in spec["parts"] if "rounds" in p}
                self.assertEqual("muzzle" in wide, sp == "pig")
                self.assertIn("nostril" if sp == "pig" else "nose", face)
                self.assertLess(wide.get("muzzle", 0), 0.25 * wide["body"])
                self.assertGreater(min(p[0] for p in face["mouth"]["points"]), 6.5)  # on the crumb, over the crust
        self.assertEqual(len(eyes), 1)

    def test_a_pig_smiles_under_its_snout(self):
        """The snout is right under the eyes and leaves room on the chin for a smile about half as wide."""
        for style in ("mini", "chibi", "mochi"):
            with self.subTest(style=style):
                spec = make(style, "pig")
                mouth = next(f for f in spec["face"] if f.get("id") == "mouth")
                self.assertNotEqual(mouth["on"], "muzzle")
                toy = Toy(spec)
                smile = np.array([toy.inst[mouth["on"]].point(*at)[0] for at in mouth["points"]])
                snout = toy.inst["muzzle"].samples()[0]
                self.assertGreater(np.ptp(smile[:, 0]), 0.38 * np.ptp(snout[:, 0]))
                self.assertLess(smile[:, 1].max(), snout[:, 1].min() + 1.0)

    def test_a_cats_smile_is_two_round_curves(self):
        """Each half goes straight down beside the nose, is lowest in its middle and comes up again at the corner, like a cup."""
        for style in ("mini", "chibi", "mochi", "longleg"):
            spec = make(style, "cat")
            host = spec["assembly"][0]["part"] if style in ("mini", "mochi") else "head"
            mouth = next(f for f in spec["face"] if f.get("id") == "mouth")
            self.assertEqual((mouth["on"], mouth["mirror"]), (host, True), style)
            r, az = np.array(mouth["points"]).T
            down, out = np.abs(r - r[0]) / np.abs(r - r[0]).max(), az / az[-1]
            self.assertGreater(np.interp(0.25, out, down), 0.7, style)
            self.assertTrue(0.3 < out[int(down.argmax())] < 0.7, style)
            self.assertLess(down[-1], 0.35, style)

    def test_a_limb_sewn_on_flat_ends_as_wide_as_it_is(self):
        """Its seam is no wider than the limb, so that no corners stick out beside it; and it keeps its length."""
        for steps, want in ((["mr 6", "12", "even 5"], ["mr 6", "12", "even 4", "8"]), (["mr 6", "10", "even 1"], ["mr 6", "10", "7"]),
                            (["mr 6", "13", "9"], ["mr 6", "13", "9"]), (["mr 6", "13", "11"], ["mr 6", "13", "9"]),
                            (["mr 5", "even 3"], ["mr 5", "even 3"])):
            self.assertEqual(sewn_flat(steps), want)
            self.assertEqual(len(rounds.counts(sewn_flat(steps))), len(rounds.counts(steps)))
        for style, sp in (("longleg", "dog"), ("chibi", "bear"), ("classic", "bear"), ("clothes", "cat"),
                          ("jumbo", "pig"), ("jellycat", "bunny"), ("costume", "bear"), ("family", "dog"), ("ugly", "monster"),
                          ("sprawl", "cat")):
            spec = starter.make(sp, style)["spec"]
            steps = {p["id"]: p.get("rounds") for p in spec["parts"]}
            limbs = {a["part"] for a in spec["assembly"] if a.get("seam") == "flat" and a["part"].endswith(("arm", "leg"))}
            self.assertTrue(limbs, (style, sp))
            for limb in limbs:
                n = rounds.counts(steps[limb])
                self.assertLess(n[-1] / 2, 1.25 * max(n[-4:]) / np.pi, (style, sp, limb))

    def test_a_puppys_ears_hang_down_to_its_eyes(self):
        """From the upper corners of its head down to its eyes, on a ball past them, and a little away from its cheeks."""
        for style, low in (("mini", -0.5), ("mochi", -0.5), ("inobject", -0.5), ("pocket", -0.5), ("longleg", 0.5), ("classic", 0.2)):
            with self.subTest(style=style):
                spec = starter.make("dog", style)["spec"]
                toy, eye = Toy(spec), next(f for f in spec["face"] if f.get("id") == "eye")
                level = toy.inst[eye["on"]].point(eye["at"]["round"], eye["at"]["az"])[0][1]
                ear, head = (toy.inst[part].samples()[0].reshape(-1, 3) for part in ("ear_L", eye["on"]))
                wide = np.ptp(head[:, 0])
                self.assertLess(ear[:, 1].min(), level + low * eye["size_mm"])
                self.assertGreater(ear[:, 1].max(), level + 0.35 * wide)
                self.assertGreater(ear[:, 0].max(), 0.6 * wide)

    def test_a_cow_has_round_ears(self):
        """Widest in the middle and blunt at the tip, not a cone."""
        for style in ("mini", "longleg", "chibi", "mochi"):
            n = rounds.counts(next(p["rounds"] for p in make(style, "cow")["parts"] if p["id"] == "ear"))
            self.assertLessEqual(n.index(max(n)), len(n) // 2 + 1, style)
            self.assertGreaterEqual(n[1], 0.6 * max(n), style)

    def test_mochi_plush_does_not_mutate_yarn(self):
        from amikit.stylegen.styles0105 import Mochi
        m = Mochi()
        s1 = m.build("cat", plush=True)
        s2 = m.build("cat", plush=False)
        self.assertEqual(s1["yarn"]["weight"], "Bulky chenille")
        self.assertEqual(s2["yarn"]["weight"], "DK")


if __name__ == "__main__":
    unittest.main()
