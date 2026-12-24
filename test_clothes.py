"""Clothes on the kit's toys: one garment, two of them one over the other, and what is worn at the neck of a toy that
hugs something or has its wings sewn on flat.

    python -m unittest amikit.test_clothes
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import presets
from .pattern_text import write_patterns
from .reverse import to_spec
from .roundtrip import compare
from .test_accessories import dressed, eyes, mouth
from .toy import Toy

RED, BLUE, CREAM = "#c8423b", "#4b7fc4", "#f3ead6"


def wear(preset="sweater", colour=RED, pid="wear", **keys):
    return dict({"id": pid, "preset": preset, "colour": colour}, **keys)


def clothed(species, style, *garments):
    """The spec of a starter toy without its bow, in these garments, put on in the order given."""
    spec = dressed(species, style)
    for part in garments:
        spec["parts"].append(dict(part))
        spec["assembly"].append({"part": part["id"], "on": "body"})
    return spec


def cloth(toy, name):
    """Points on the stitches of a piece."""
    return toy.inst[name].kd()[1]


def order(toy):
    return [e["part"] for e in toy.spec["assembly"]]


def flags(toy, *known):
    return [f for f in toy.flags if "soft piece laid" not in f and not any(k in f for k in known)]


def over(toy, name, under, beside=2.0):
    """How high (mm) the stitches of a piece lie over those of another one, where it covers that."""
    X, (tree, P, N, _) = cloth(toy, name), toy.inst[under].kd()
    _, i = tree.query(X)
    high = ((X - P[i]) * N[i]).sum(1)
    away = np.linalg.norm(X - P[i] - high[:, None] * N[i], axis=1)
    return high[(away < beside) & (np.abs(high) < 12.0)]


def worn_rounds(toy, limb, sleeve):
    """The rounds of a limb between which its sleeve lies: (its cuff, its upper edge)."""
    def rings(piece, rounds):
        turn = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        return np.array([piece.base(np.full(24, r), turn).mean(0) for r in rounds])
    inst, fabric = toy.inst[limb], toy.inst[sleeve]
    rounds = np.linspace(0.25, inst.p.N - 0.25, 60)
    ends = rings(fabric, (0.0, float(fabric.p.N)))
    return sorted(float(rounds[np.linalg.norm(rings(inst, rounds) - e, axis=1).argmin()]) for e in ends)


def table(toy, *leave):
    """The height of the table under what a toy sits on, without these pieces."""
    return min(float(cloth(toy, n)[:, 1].min()) for n in toy.inst if not n.startswith(leave))


class SweaterTests(unittest.TestCase):
    def test_a_sleeve_covers_the_shoulder_and_leaves_the_paw_bare(self):
        for species, style, arm, paw in (("bear", "chibi", "arm", 0.42), ("bunny", "jellycat", "arm", 0.23),
                                         ("cat", "realistic", "front_leg", 0.33)):
            with self.subTest(style=style):
                toy = Toy(clothed(species, style, wear()))
                for side in "LR":
                    limb = f"{arm}_{side}"
                    cuff, top = worn_rounds(toy, limb, f"{arm}_sleeve" + "_R" * (side == "R"))
                    self.assertGreater(top, toy.inst[limb].p.N - 1.0)
                    self.assertAlmostEqual(cuff / toy.inst[limb].p.N, paw, delta=0.06)
                self.assertEqual([n for n in toy.inst if "sleeve" in n], [f"{arm}_sleeve", f"{arm}_sleeve_R"])      # (none on its legs)

    def test_a_stubby_arm_is_worked_in_the_yarn_of_the_sweater(self):
        """(a tube round one, or round an arm that holds a heart, was a crumpled cuff)"""
        def zones(spec, part):
            arm = next(p for p in presets.expand(spec, keep=())["parts"] if p["id"] == part)
            return [(z["rounds"], z["colour"]) for z in arm.get("colours") or [] if z.get("colour") in (RED, CREAM)]
        for species, style, rounds in (("bear", "mini", [3, 4]), ("ghost", "spooky", [3, 5]), ("bear", "pocket", [5, 9])):
            with self.subTest(style=style):
                spec = clothed(species, style, wear())
                self.assertEqual(zones(spec, "arm"), [(rounds, RED)])
                self.assertFalse([n for n in Toy(spec).inst if "sleeve" in n])
                self.assertEqual(zones(clothed(species, style, wear("vest")), "arm"), [])
        self.assertEqual(zones(clothed("bear", "mini", wear("hoodie", trim_colour=CREAM)), "arm"), [([3, 4], RED), ([3, 3], CREAM)])
        # (a slice of toast has its arms beside its face, over the neckline: they come out of the toy)
        self.assertEqual(zones(clothed("bear", "food", wear()), "arm"), [])

    def test_the_hem_ends_over_the_table(self):
        for species, style in (("bear", "chibi"), ("bear", "mini"), ("cat", "mochi"), ("bear", "food"), ("koala", "micro")):
            for kind in ("sweater", "vest"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy = Toy(clothed(species, style, wear(kind)))
                    toy.build(ku=2, kv=2)
                    self.assertGreater(float(cloth(toy, "wear")[:, 1].min()) - table(toy, "wear"), 0.4)
                    self.assertEqual(flags(toy, "starter"), [])

    def test_it_leaves_the_face_free(self):
        for species, style in (("cat", "mochi"), ("bear", "food"), ("frog", "food"), ("ghost", "spooky"), ("dog", "sprawl")):
            for kind in ("sweater", "hoodie"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy = Toy(clothed(species, style, wear(kind)))
                    X = cloth(toy, "wear")
                    for at, size in eyes(toy):
                        self.assertGreater(float(np.linalg.norm(X - at, axis=1).min()) - 0.5 * size, 5.0)
                    for at in mouth(toy):
                        self.assertGreater(float(np.linalg.norm(X - at, axis=1).min()), 2.5)

    def test_on_a_lying_toy_it_lies_on_the_body(self):
        """(it stood round a sleeper's flat body like a hoop, its hood upright behind the head like a plate)"""
        for species, style, kind in (("cat", "loaf", "sweater"), ("bunny", "sleepy", "hoodie")):
            with self.subTest(style=style):
                toy = Toy(clothed(species, style, wear(kind)))
                toy.build(ku=2, kv=2)
                off = toy.inst["body"].signed_distance(cloth(toy, "wear"))[0]
                self.assertGreater(float(off.min()), 0.0)
                self.assertLess(float(off.max()), 6.5)
                self.assertEqual(flags(toy, "starter"), [])
                if kind == "hoodie":
                    hood = cloth(toy, "wear_hood")
                    self.assertLess(float(toy.inst["body"].signed_distance(hood)[0].max()), 14.0)
                    self.assertLess(float(hood[:, 2].max()), float(cloth(toy, "head")[:, 2].min()) + 2.0)

    def test_a_hood_has_strings_and_a_pocket_and_hides_its_own_edge(self):
        toy = Toy(clothed("bunny", "classic", wear("hoodie")))
        self.assertEqual({f["id"] for f in toy.spec["face"] if f["on"] == "wear"}, {"wear_string", "wear_knot"})
        self.assertIn("wear_pocket", {p["id"] for p in toy.spec["parts"]})
        self.assertGreater(order(toy).index("wear_hood"), order(toy).index("wear_neck"))
        # (what is under the hood at the back is not seen: it is sewn on over the edge)
        self.assertGreater(float(np.percentile(over(toy, "wear_neck", "wear_hood"), 95)), -1.0)
        self.assertEqual(flags(toy, "starter"), [])

    def test_an_open_jacket_has_buttons_down_one_front(self):
        for species, style in (("bear", "classic"), ("cat", "loaf")):
            with self.subTest(style=style):
                toy = Toy(clothed(species, style, wear("hoodie", open_front=True, buttons=3)))
                toy.build(ku=2, kv=2)
                self.assertEqual(sum(f["type"] == "button" for f in toy.spec["face"]), 3)
                self.assertEqual(flags(toy, "starter"), [])

    def test_a_flat_face_a_cup_and_a_low_face_have_no_room_for_one(self):
        for species, style, why in (("bear", "flatface", "a body that shows"), ("bear", "inobject", "a body that shows"),
                                    ("whale", "weighted", "no room under the face")):
            for kind in ("sweater", "skirt"):
                with self.subTest(style=style, kind=kind), self.assertRaisesRegex(ValueError, why):
                    Toy(clothed(species, style, wear(kind)))
        for kind in ("scarf", "bandana", "collar"):
            for style in ("flatface", "inobject"):
                with self.subTest(style=style, kind=kind), self.assertRaisesRegex(ValueError, "a neck that shows"):
                    Toy(clothed("bear", style, wear(kind)))

    def test_flat_wings_are_sewn_on_over_it(self):
        """(it tore round a penguin's wings, and a mother duck wore a disc on her chest)"""
        toy = Toy(clothed("penguin", "jumbo", wear()))
        self.assertGreater(order(toy).index("wing"), order(toy).index("wear"))
        for wing in ("wing_L", "wing_R"):
            self.assertGreater(float(np.percentile(over(toy, wing, "wear"), 5)), 0.0)
        toy = Toy(clothed("duck", "family", wear()))
        body, worn = cloth(toy, "body")[:, 2], cloth(toy, "wear")[:, 2]
        self.assertGreater(float(np.ptp(worn)), 0.6 * float(np.ptp(body)))                             # along its back ...
        self.assertLess(float(worn.max()), float(body.max()) - 5.0)                                      # ... behind its neck


class LayerTests(unittest.TestCase):
    """Two garments: the second lies over the first (their rows came through each other)."""

    def test_the_second_garment_lies_over_the_first(self):
        for species, style, first, second, name in (("bear", "chibi", "sweater", "skirt", "top"),
                                                    ("dog", "classic", "sweater", "pinafore", "top_bodice"),
                                                    ("dog", "classic", "sweater", "vest", "top"),
                                                    ("bear", "chibi", "hoodie", "scarf", "top"),
                                                    ("dog", "classic", "hoodie", "bandana", "top_bib"),
                                                    ("bear", "chibi", "sweater", "backpack", "top"),
                                                    ("cat", "mochi", "sweater", "skirt", "top"),
                                                    ("bear", "food", "sweater", "skirt", "top")):
            with self.subTest(clothes=f"{first} {second}"):
                toy = Toy(clothed(species, style, wear(first), wear(second, BLUE, "top")))
                toy.build(ku=2, kv=2)
                for under in ("wear", "wear_neck") if second in ("pinafore", "scarf") else ("wear",):
                    high = over(toy, name, under)
                    self.assertGreater(len(high), 100)
                    self.assertGreater(float(np.percentile(high, 5)), 0.8)
                self.assertEqual(flags(toy, "starter"), [])

    def test_the_sweater_goes_on_first_whatever_was_asked_for_first(self):
        a, b = (Toy(clothed("bear", "chibi", *g)) for g in ((wear(), wear("skirt", BLUE, "top")), (wear("skirt", BLUE, "top"), wear())))
        self.assertEqual(order(a), order(b))
        self.assertEqual(sorted(a.inst), sorted(b.inst))
        for name in a.inst:
            np.testing.assert_allclose(cloth(a, name), cloth(b, name), atol=1e-6)
        k = [order(a).index(p) for p in ("head", "wear", "wear_neck", "top", "wear_sleeve")]
        self.assertEqual(k, sorted(k))
        self.assertNotIn("top_sleeve", {p["id"] for p in a.spec["parts"]})                              # (a skirt is no limb)

    def test_what_goes_on_over_a_sweater_is_a_little_wider(self):
        def first_round(*garments):
            spec = presets.expand(clothed("dog", "classic", *garments), keep=())
            return int(next(p for p in spec["parts"] if p["id"] == "top")["rounds"][0].split()[1])
        for kind in ("pinafore", "vest"):
            alone, over_it = first_round(wear(kind, BLUE, "top")), first_round(wear(), wear(kind, BLUE, "top"))
            self.assertGreaterEqual(over_it, alone + 4, kind)

    def test_an_arm_hangs_outside_of_two_garments(self):
        out = []
        for garments in ((wear(),), (wear(), wear("pinafore", BLUE, "top"))):
            toy = Toy(clothed("bear", "chibi", *garments))
            left, right = (toy.inst[f"arm_{s}"].R[:, 2] for s in "LR")
            np.testing.assert_allclose(left, right * [-1, 1, 1], atol=1e-6)
            out.append(abs(float(left[0])))
        self.assertGreater(out[1], out[0] + 0.1)

    def test_straps_run_over_the_sweater_to_both_buttons(self):
        toy = Toy(clothed("bear", "classic", wear(), wear("pinafore", BLUE, "top")))
        meshes = toy.build(ku=2, kv=2)
        straps, buttons = ([m for m in meshes if (m.get("face_item") or {}).get("id") == name] for name in ("top_strap", "top_button"))
        self.assertEqual(len(straps), 2)
        self.assertEqual({float(np.sign(m["V"][:, 0].mean())) for m in buttons}, {-1.0, 1.0})

        def high(mesh, name):
            tree, P, N, _ = toy.inst[name].kd()
            X = mesh["V"] - [0, toy.ground_shift, 0]
            dist, i = tree.query(X)
            return ((X - P[i]) * N[i]).sum(1)[dist < 6.0]
        for m in straps:
            for name in ("wear", "wear_neck"):
                h = high(m, name)
                if len(h) > 40:
                    self.assertGreater(float(np.percentile(h, 60)), 1.0, name)
        for side in (-1.0, 1.0):
            self.assertGreater(max(float(high(m, "top_bodice").max(initial=0.0)) for m in buttons if side * m["V"][:, 0].mean() > 0), 1.5)

    def test_the_strings_of_a_hood_go_under_a_scarf(self):
        toy = Toy(clothed("bunny", "classic", wear("hoodie"), wear("scarf", BLUE, "top")))
        tree, P, N, _ = toy.inst["top"].kd()
        strings = [m["V"] - [0, toy.ground_shift, 0] for m in toy.build(ku=2, kv=2)
                   if (m.get("face_item") or {}).get("id") == "wear_string"]
        self.assertEqual(len(strings), 2)
        for X in strings:
            _, i = tree.query(X)
            high = ((X - P[i]) * N[i]).sum(1)
            under = np.linalg.norm(X - P[i] - high[:, None] * N[i], axis=1) < 2.0
            self.assertLess(float(np.percentile(high[under], 95)), -0.8)

    def test_a_pattern_of_two_garments_is_read_back(self):
        """(the arms, turned out over the clothes already, were turned out once more)"""
        spec = clothed("dog", "classic", wear("pinafore", "denim", "top"), wear(colour="wine"))
        spec["colours"].update(wine=RED, denim=BLUE)
        with tempfile.TemporaryDirectory() as folder:
            write_patterns(Toy(spec), folder)
            text = (Path(folder) / "PATTERN_EN.md").read_text(encoding="utf8")
        res, _, _ = compare(spec, to_spec(text, name=spec["name"])[0])
        self.assertTrue(res["counts_ok"] and res["colours_ok"], res["pieces"])
        self.assertLess(res["max_mm"], 2.0, res["pieces"])


class SkirtTests(unittest.TestCase):
    def test_on_a_toy_in_one_piece_it_hangs_under_the_face(self):
        """(it was worn over the eyes)"""
        for species, style in (("cat", "mochi"), ("bear", "food"), ("ghost", "spooky"), ("monster", "ugly"), ("frog", "mochi")):
            for kind in ("skirt", "pinafore"):
                with self.subTest(toy=f"{species} {style}", kind=kind):
                    toy = Toy(clothed(species, style, wear(kind)))
                    toy.build(ku=2, kv=2)
                    X = cloth(toy, "wear")
                    low = min([float(at[1]) - 0.5 * size for at, size in eyes(toy)] + [float(q[1]) for q in mouth(toy)])
                    self.assertLess(float(X[:, 1].max()), low)
                    self.assertGreater(float(X[:, 1].min()), table(toy, "wear"))
                    self.assertNotIn("wear_bodice", toy.inst)
                    self.assertEqual(flags(toy, "starter"), [])

    def test_round_a_slice_it_widens_as_it_was_worked(self):
        """(its rounds ran down to the middle of the slice's base, its hem was drawn out from there in long stitches)"""
        toy = Toy(clothed("frog", "food", wear("skirt")))
        skirt = toy.inst["wear"]
        turn = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        rows = np.array([skirt.base(np.full(48, t), turn) for t in np.arange(0.0, skirt.p.N + 0.5)])
        tall = np.linalg.norm(np.diff(rows, axis=0), axis=2)
        self.assertLess(float(tall[:-1].max()), 1.6 * toy.spec["yarn"]["round_mm"])

    def test_a_short_body_has_a_short_one(self):
        for species, style in (("koala", "micro"), ("bear", "pocket"), ("bear", "chibi"), ("bunny", "classic")):
            with self.subTest(style=style):
                toy = Toy(clothed(species, style, wear("skirt")))
                toy.build(ku=2, kv=2)
                # (a micro's hem lies on the table)
                self.assertGreater(float(cloth(toy, "wear")[:, 1].min()), table(toy, "wear") - 1.0)
                self.assertEqual(flags(toy, "starter"), [])

    def test_feet_and_a_tail_come_out_through_it(self):
        """(whichever of their stitches lay outside of it were wrapped in a torn ball)"""
        toy = Toy(clothed("dog", "classic", wear("skirt")))
        skirt = toy.inst["wear"]
        turn = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        rows = np.array([skirt.base(np.full(72, t), turn) for t in np.arange(0.5, skirt.p.N)])
        across = np.linalg.norm(rows - np.roll(rows, 1, axis=1), axis=2)
        self.assertLess(float((across / across.mean(1, keepdims=True)).max()), 1.6)
        for name in ("leg_L", "leg_R", "tail"):
            self.assertGreater(float((over(toy, name, "wear", 3.0) > 1.0).mean()), 0.3, name)

    def test_a_held_heart_lies_over_it(self):
        toy = Toy(clothed("bear", "pocket", wear("skirt")))
        self.assertEqual(next(e for e in toy.spec["assembly"] if e["part"] == "wear")["under"], ["heart"])
        self.assertLess(order(toy).index("wear"), order(toy).index("heart"))
        self.assertEqual(presets._held(presets.expand(clothed("dino", "mochi"), keep=()), "body"), [])        # (its spikes)

    def test_an_animal_on_four_legs_wears_it_round_its_middle(self):
        from .test_presets_garments import LOAF, _with
        toy = Toy(_with(LOAF, [wear("skirt", "red")], [{"part": "wear", "on": "body"}]))
        toy.build(ku=2, kv=2)
        self.assertEqual([f for f in toy.flags if "wear" in f], [])
        X, body = cloth(toy, "wear"), cloth(toy, "body")
        self.assertLess(float(X[:, 2].max()), float(body[:, 2].max()) - 20.0)
        self.assertGreater(float(X[:, 2].min()), float(body[:, 2].min()))
        self.assertGreater(float(X[:, 1].min()), table(toy, "wear"))
        for species, style in (("cat", "loaf"), ("bunny", "sleepy")):
            with self.subTest(style=style), self.assertRaisesRegex(ValueError, "needs a waist"):
                Toy(clothed(species, style, wear("skirt")))


class NeckTests(unittest.TestCase):
    def test_a_toy_that_hugs_a_heart_has_its_bandana_behind_it(self):
        toy = Toy(clothed("bunny", "pocket", wear("bandana")))
        band = next(e for e in toy.spec["assembly"] if e["part"] == "wear")
        self.assertEqual(band["under"], ["heart", "arm"])
        for part in ("wear", "wear_bib"):
            self.assertLess(order(toy).index(part), order(toy).index("heart"))
        self.assertEqual(flags(toy, "starter"), [])

    def test_its_scarf_hangs_down_the_back(self):
        toy = Toy(clothed("bear", "pocket", wear("scarf")))
        self.assertLess(float(cloth(toy, "wear_tail")[:, 2].max()), 0.0)
        ring = toy.inst["wear"].base(np.full(72, 1.0), np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False))
        self.assertLess(float(np.ptp(ring[:, 1])), 6.0)                                                  # (it was pinched into a V)
        self.assertEqual(flags(toy, "starter"), [])

    def test_a_cactus_wears_a_scarf_over_the_rim_of_its_pot(self):
        """(there was no piece to tie it round, and no toy)"""
        toy = Toy(clothed("cactus", "friends", wear("scarf")))
        toy.build(ku=2, kv=2)
        self.assertGreater(float(cloth(toy, "wear")[:, 1].min()), float(cloth(toy, "pot")[:, 1].max()) - 10.0)
        self.assertEqual(flags(toy, "starter"), [])

    def test_arms_hang_over_a_bandana(self):
        """(they drew the corners of its triangle out over the shoulders)"""
        for species, style in (("bear", "jumbo"), ("dog", "classic")):
            with self.subTest(style=style):
                toy = Toy(clothed(species, style, wear("bandana")))
                bib = toy.inst["wear_bib"]
                self.assertLess(float(toy.inst["body"].signed_distance(cloth(toy, "wear_bib"))[0].max()),
                                2.5 * float(toy.spec["yarn"]["stitch_mm"]))
                self.assertEqual(bib.hang, "wear")

    def test_a_neckband_goes_over_the_shoulders_in_one_curve(self):
        """(moved off an arm stitch by stitch it had a step before and behind each shoulder)"""
        for species, style, kind in (("bear", "chibi", "scarf"), ("bear", "jumbo", "bandana"), ("bunny", "classic", "scarf")):
            with self.subTest(style=style, kind=kind):
                band = Toy(clothed(species, style, wear(kind))).inst["wear"]
                T, A = np.meshgrid(np.linspace(0.3, band.p.N - 0.3, 7), np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False), indexing="ij")
                P = band.base(T, A)
                bent = np.linalg.norm(np.roll(P, -2, axis=1) + np.roll(P, 2, axis=1) - 2.0 * P, axis=2)
                self.assertLess(float(bent.max()), 5.0)


if __name__ == "__main__":
    unittest.main()
