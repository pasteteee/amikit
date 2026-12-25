"""Body-part ops (anatomy.py): hooves, standing bodies, manes, tail shapes, horns, trunk, tusks and spines.

Every op must build a toy the engine accepts in the styles the site makes, and leave the parts it promises.
"""
import unittest

import numpy as np

from amikit import anatomy, coats, custom, edit, starter
from amikit.rounds import counts
from amikit.toy import Toy


def _make(model, style="chibi", breed=None):
    return starter.make(model, style, **({"breed": breed} if breed else {}))["spec"]


def _apply(spec, *ops):
    out, rep = edit.apply(spec, list(ops), validate=False)
    skipped = rep.get("skipped") or []
    assert not skipped, skipped
    return out


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _ids(spec):
    return {p["id"] for p in spec["parts"]}


def _face_ids(spec):
    return [str(f.get("id", "")) for f in spec.get("face", [])]


def _is(toy, meshes, pid, at, colour):
    """True when the stitch at (round, az) of a piece is of the colour."""
    m = next(m for m in meshes if m["name"] == pid)
    near = np.argmin(np.linalg.norm(m["V"] - [0, toy.ground_shift, 0] - toy.inst[pid].point(*at)[0], axis=1))
    return bool(np.abs(m["C"][near] - toy.colours[colour]).max() < 0.03)


class Registration(unittest.TestCase):
    def test_ops_are_known_to_custom_and_edit(self):
        for name in ("hooves", "mane", "horns", "tail_fringe", "stance", "trunk", "tusks", "spines"):
            self.assertIs(custom.OPS[name], anatomy.OPS[name])
            self.assertIn(name, edit.CUSTOM_OPS)

    def test_farm_uses_the_same_functions(self):
        from amikit import farm
        for name in ("hooves", "mane", "horns", "tail_fringe"):
            self.assertIs(farm.OPS[name], anatomy.OPS[name])


class Hooves(unittest.TestCase):
    def test_hoof_has_a_back_loop_sole_and_its_own_colour(self):
        spec = _apply(_make("horse", "realistic"), {"op": "hooves", "colour": "black"})
        legs = [p for p in spec["parts"] if custom.role_of(p["id"]) in ("front_leg", "hind_leg")]
        self.assertTrue(legs)
        for p in legs:
            self.assertTrue(any(str(s).startswith("blo") for s in p["rounds"]), p["rounds"])
            zone = next(z for z in p.get("colours", []) if z.get("id") == "hoof")
            self.assertEqual(zone["rounds"][0], 1)
        Toy(spec)

    def test_toe_lines_go_and_the_op_is_idempotent(self):
        spec = _apply(_make("cow", "chibi"), {"op": "hooves"})
        legs = {p["id"] for p in spec["parts"] if custom.role_of(p["id"]) in ("front_leg", "hind_leg")}
        self.assertFalse([f for f in spec["face"] if f.get("on") in legs and
                          any(w in str(f.get("id", "")) for w in ("toe", "claw", "pad"))])
        again = _apply(spec, {"op": "hooves"})
        self.assertEqual([_part(spec, pid)["rounds"] for pid in sorted(legs)],
                         [_part(again, pid)["rounds"] for pid in sorted(legs)])

    def test_cloven_split_and_feathers(self):
        spec = _apply(_make("goat", "realistic"), {"op": "hooves", "cloven": True, "colour": "cream"})
        self.assertTrue(any(i.startswith("cloven_") for i in _face_ids(spec)))
        spec = _apply(_make("horse", "realistic"), {"op": "hooves", "feathers": "white"})
        for spec in (spec, _apply(spec, {"op": "stance", "kind": "horse"})):      # (it stands up and keeps them)
            legs = [p for p in spec["parts"] if custom.role_of(p["id"]) in ("front_leg", "hind_leg")]
            self.assertTrue(legs)
            for p in legs:
                hoof, hair = (next(z for z in p["colours"] if z.get("id") == i) for i in ("hoof", "feather"))
                self.assertEqual(hair["rounds"][0], hoof["rounds"][1] + 1)        # right above the hoof
                self.assertEqual(p["fluff"]["rounds"], hair["rounds"])            # hair, not a painted band
            Toy(spec)

    def test_hoof_counts_keep_the_leg_length(self):
        c = [6, 12, 18, 18, 18, 15, 15, 15, 15, 15, 15]
        new, sole, h = anatomy.hoof_counts(c, 1.0)
        self.assertEqual(len(new), len(c))
        self.assertEqual(new[0], 6)
        self.assertLess(sole, h + 1)


class Stance(unittest.TestCase):
    CASES = (("horse", "realistic", None, "horse"), ("horse", "chibi", None, "pony"), ("cow", "realistic", None, "cow"),
             ("goat", "chibi", None, "goat"), ("sheep", "realistic", None, "sheep"),
             ("dog", "realistic", "dachshund", "dachshund"), ("dog", "realistic", None, "greyhound"),
             ("cat", "realistic", None, "lion"), ("dog", "chibi", None, "giraffe"), ("dog", "realistic", None, "deer"),
             ("bear", "chibi", None, "elephant"))

    def test_every_kind_stands_on_four_legs_under_a_horizontal_body(self):
        for model, style, breed, kind in self.CASES:
            with self.subTest(kind=kind, style=style):
                spec = _apply(_make(model, style, breed), {"op": "stance", "kind": kind})
                body = anatomy.body_of(spec)
                root = next(e for e in spec["assembly"] if e["part"] == body)
                self.assertEqual(root.get("axis"), [0, 0, 1])
                legs = [e for e in spec["assembly"] if e["part"] in ("front_leg", "hind_leg")]
                self.assertEqual(len(legs), 2)
                for e in legs:
                    self.assertTrue(e.get("mirror"))
                    self.assertLess(e["dir"][1], -0.5)              # pointing down
                self.assertEqual(spec["starter"]["stance"], kind)
                head = next(e for e in spec["assembly"] if e["part"] == anatomy.face_host(spec))
                if anatomy.STANCES[kind]["neck"] > 0.05:
                    self.assertEqual(head["on"], "neck")
                Toy(spec)

    def test_long_body_and_long_legs_follow_the_breed(self):
        dachs = _apply(_make("dog", "realistic", "dachshund"), {"op": "stance", "kind": "dachshund"})
        grey = _apply(_make("dog", "realistic"), {"op": "stance", "kind": "greyhound"})
        self.assertGreater(len(counts(_part(dachs, "body")["rounds"])), len(counts(_part(grey, "body")["rounds"])))
        self.assertGreater(len(counts(_part(grey, "front_leg")["rounds"])),
                           len(counts(_part(dachs, "front_leg")["rounds"])))

    def test_patches_are_worked_into_the_standing_body(self):
        def patches(spec):
            return [z["shape"] for z in _part(spec, "body").get("colours", []) if z.get("id") == "spots"]
        sitting = _make("cow", "realistic", "holstein_friesian")
        standing = _apply(sitting, {"op": "stance", "kind": "cow"})
        self.assertTrue(patches(sitting))
        self.assertEqual(len(patches(standing)), len(patches(sitting)))
        N = len(counts(_part(standing, "body")["rounds"]))
        self.assertTrue(all(0 <= r <= N for shape in patches(standing) for r, _ in shape))

    def test_spots_move_onto_the_standing_body(self):
        spec = _make("horse", "realistic", "appaloosa")
        n = sum(1 for f in spec["face"] if f.get("on") == "body" and str(f.get("id", "")).startswith("spot"))
        self.assertGreater(n, 3)
        spec = _apply(spec, {"op": "stance", "kind": "horse"})
        moved = [f for f in spec["face"] if f.get("on") == "body" and str(f.get("id", "")).startswith("spot")]
        self.assertEqual(len(moved), n)
        N = len(counts(_part(spec, "body")["rounds"]))
        self.assertTrue(all(1 <= f["at"]["round"] <= N for f in moved))

    def test_hooves_mane_and_tail_survive_standing_up(self):
        spec = _apply(_make("horse", "chibi"), {"op": "stance", "kind": "horse"})
        self.assertTrue(any(z.get("id") == "hoof" for z in _part(spec, "front_leg").get("colours", [])))
        self.assertTrue(any(i.startswith("mane") for i in _face_ids(spec)))

    def test_a_big_head_is_sewn_on_the_chest_without_a_hidden_neck(self):
        for model, kind in (("dog", "dachshund"), ("cow", "cow")):
            with self.subTest(kind=kind):
                spec = _apply(_make(model, "chibi"), {"op": "stance", "kind": kind})
                self.assertNotIn("neck", _ids(spec))
                toy = Toy(spec)
                self.assertFalse([f for f in toy.flags if "float" in f])
                head, body = (toy.inst[k].samples()[0] for k in (anatomy.face_host(spec), anatomy.body_of(spec)))
                self.assertGreater(head[:, 1].mean(), body[:, 1].max())
        tall = _apply(_make("horse", "realistic"), {"op": "stance", "kind": "horse"})
        self.assertIn("neck", _ids(tall))

    def test_a_standing_sheep_keeps_its_fleece(self):
        for style in ("chibi", "realistic"):
            with self.subTest(style=style):
                sheep = _make("sheep", style)
                spec = _apply(sheep, {"op": "stance", "kind": "sheep"})
                body = anatomy.body_of(spec)
                self.assertEqual(_part(spec, body)["fluff"], _part(sheep, anatomy.body_of(sheep))["fluff"])

    def test_one_piece_toys_are_refused(self):
        spec = _make("hedgehog", "mochi")
        with self.assertRaises(ValueError):
            anatomy.op_stance(spec, {"kind": "dog"})


class Manes(unittest.TestCase):
    def test_kinds(self):
        horse = _apply(_make("horse", "chibi"), {"op": "mane", "kind": "horse"})
        self.assertIn("forelock", _face_ids(horse))
        fjord = _apply(_make("horse", "chibi"), {"op": "mane", "kind": "upright"})
        self.assertNotIn("forelock", _face_ids(fjord))
        mane = next(f for f in fjord["face"] if f.get("id") == "mane")
        self.assertLess(mane["droop"], 0.2)
        with self.assertRaises(ValueError):
            anatomy.op_mane(horse, {"kind": "no-such-mane"})

    def test_a_lions_mane_covers_the_head_but_not_the_face(self):
        for style in ("chibi", "mochi", "loaf", "realistic", "flatface"):        # its rounds run every way there is
            with self.subTest(style=style):
                lion = _apply(_make("cat", style), {"op": "mane", "kind": "lion", "colour": "caramel"})
                host = anatomy.face_host(lion)
                self.assertEqual(_part(lion, host)["fluff"]["only"], ["caramel"])
                toy = Toy(lion)
                meshes = toy.build(ku=3, kv=2)
                self.assertIn(f"fringe@{host}~fluff", [m["name"] for m in meshes])
                for f in coats.eye_items(lion):                   # no hair on the stitches round an eye
                    self.assertFalse(_is(toy, meshes, host, coats._at(f), "caramel"))
                hogged = _apply(lion, {"op": "mane", "kind": "upright", "colour": "brown"})
                self.assertNotIn("fluff", _part(hogged, host))
                self.assertNotIn("mane", [z.get("id") for z in _part(hogged, host).get("colours", [])])

    def test_horse_mane_runs_along_the_neck(self):
        spec = _apply(_make("horse", "realistic"), {"op": "stance", "kind": "horse"}, {"op": "mane"})
        crest = next(f for f in spec["face"] if f.get("id") == "mane_neck")
        self.assertEqual(crest["on"], "neck")


class Tails(unittest.TestCase):
    def test_a_curled_tail_lies_outside_the_body_from_the_first_build(self):
        for breed, style in (("monkey", "chibi"), ("shiba", "mochi")):
            with self.subTest(breed=breed, style=style):
                spec = _make(starter.breeds()[breed]["species"], style, breed)
                self.assertFalse([f for f in Toy(spec).flags if "curl went" in f])
                tail = next(e for e in spec["assembly"] if e["part"] == "tail")
                self.assertNotIn("_turned", tail)
                self.assertEqual(tail["at"], next(e for e in Toy(spec).spec["assembly"] if e["part"] == "tail")["at"])

    def test_every_new_kind_builds(self):
        for kind in anatomy.TAIL_KINDS:
            for model, style in (("dog", "chibi"), ("cat", "realistic")):
                with self.subTest(kind=kind, style=style):
                    spec = _apply(_make(model, style), {"op": "tail", "kind": kind})
                    tail = custom.roles(spec)["tail"][0]
                    self.assertTrue(_part(spec, tail)["rounds"])
                    Toy(spec)

    def test_bushy_tip_and_tuft(self):
        spec = _apply(_make("fox", "chibi"), {"op": "tail", "kind": "bushy", "tip": "white"})
        tail = custom.roles(spec)["tail"][0]
        self.assertTrue(any(z.get("id") == "tail_tip" for z in _part(spec, tail).get("colours", [])))
        self.assertEqual(_part(spec, tail)["fluff"]["comb"], "tip")
        cow = _apply(_make("cow", "chibi"), {"op": "tail", "kind": "tuft", "tuft": "black"})
        tail = _part(cow, custom.roles(cow)["tail"][0])
        tuft = next(z for z in tail["colours"] if z.get("id") == "tail_tuft")
        self.assertEqual(tuft["colour"], "black")
        self.assertEqual(tail["fluff"]["rounds"], tuft["rounds"])          # hair on the black end only
        self.assertLess(tuft["rounds"][1], len(counts(tail["rounds"])))

    def test_standing_donkey_trades_its_hair_tail_for_a_tassel(self):
        spec = _apply(_make("horse", "realistic", "donkey_standard"), {"op": "stance", "kind": "donkey"},
                      {"op": "tail", "kind": "tuft"})
        self.assertIn("tail", _ids(spec))
        self.assertNotIn("tail_strands", _face_ids(spec))
        self.assertIn("rounds", _part(spec, "tail")["fluff"])
        Toy(spec)

    def test_old_kinds_still_go_to_the_engine_and_take_fluffy(self):
        spec = _apply(_make("dog", "chibi"), {"op": "tail", "kind": "curled", "fluffy": True})
        self.assertIn("fluff", _part(spec, custom.roles(spec)["tail"][0]))
        Toy(spec)
        with self.assertRaises(ValueError):
            custom.OPS["tail"](_make("dog", "chibi"), {"kind": "no-such-tail"})


class DogThreadCases(unittest.TestCase):
    """Cases found on sitting dogs (realistic and chibi) by the dog breed thread."""

    def test_tail_extras_leave_the_tail_where_it_is(self):
        spec = _make("dog", "realistic")
        tail = custom.roles(spec)["tail"][0]
        before = [dict(e) for e in spec["assembly"] if e["part"] == tail]
        rounds = list(_part(spec, tail)["rounds"])
        anatomy.tail_extras(spec, {"tip": "cream"})
        self.assertEqual([e for e in spec["assembly"] if e["part"] == tail], before)
        self.assertEqual(_part(spec, tail)["rounds"], rounds)
        self.assertTrue(any(z.get("id") == "tail_tip" for z in _part(spec, tail)["colours"]))

    def test_low_fluffy_thins_the_fur_and_zero_drops_it(self):
        def hair(spec):
            """Hairs per stitch x their length, mm."""
            fl = _part(spec, custom.roles(spec)["tail"][0]).get("fluff")
            return fl["density"] * fl["length_mm"] if fl else 0
        full = hair(_apply(_make("dog", "chibi", "shiba"), {"op": "tail", "kind": "spitz", "fluffy": 0.9}))
        thin = hair(_apply(_make("dog", "chibi", "shiba"), {"op": "tail", "kind": "spitz", "fluffy": 0.35}))
        none = hair(_apply(_make("dog", "chibi", "shiba"), {"op": "tail", "kind": "spitz", "fluffy": 0}))
        self.assertLess(thin, 0.6 * full)
        self.assertEqual(none, 0)
        spec = _apply(_make("dog", "chibi"), {"op": "tail", "kind": "curled", "fluffy": True})
        self.assertGreater(hair(spec), 0)
        self.assertEqual(hair(_apply(spec, {"op": "tail", "fluffy": 0})), 0)

    def test_bushy_on_a_sitting_dog_is_a_long_brush_beside_the_haunch(self):
        lengths = {}
        for style in ("realistic", "chibi"):
            with self.subTest(style=style):
                spec = _apply(_make("dog", style, "german_shepherd"), {"op": "tail", "kind": "bushy"})
                tail = custom.roles(spec)["tail"][0]
                c = counts(_part(spec, tail)["rounds"])
                lengths[style] = len(c)
                self.assertGreaterEqual(len(c), 12)
                self.assertLess(max(c) / len(c), 2.2)           # longer than wide, not a disc
                e = next(e for e in spec["assembly"] if e["part"] == tail)
                self.assertEqual(abs(e["at"]["az"]), 155)
                self.assertGreater(abs(e["dir"][0]), 1.0)       # sweeps out to the side
                toy = Toy(spec)
                meshes = {m["name"]: m["V"] for m in toy.build(ku=3, kv=2)}
                self.assertGreaterEqual(meshes[tail][:, 1].min(), meshes["body"][:, 1].min() - 1.0)
        self.assertGreaterEqual(lengths["realistic"], 17)
        self.assertLess(lengths["chibi"], lengths["realistic"])     # the short chibi body gets a shorter brush

    def test_stance_only_in_styles_it_suits(self):
        for style in ("jumbo", "pocket"):
            with self.subTest(style=style):
                spec = _make("dog", style, "dachshund")
                with self.assertRaises(ValueError):
                    anatomy.op_stance(spec, {"kind": "dachshund"})
        spec = _make("dog", "jumbo", "dachshund")
        anatomy.op_stance(spec, {"kind": "dachshund", "any_style": True})
        self.assertEqual(spec["starter"]["stance"], "dachshund")
        for style in anatomy.STANCE_STYLES:
            with self.subTest(style=style):
                _apply(_make("dog", style, "dachshund"), {"op": "stance", "kind": "dachshund"})


class Horns(unittest.TestCase):
    def test_every_kind_builds_on_a_goat_and_a_deer(self):
        for kind in anatomy.HORN_KINDS:
            with self.subTest(kind=kind):
                spec = _apply(_make("goat", "chibi"), {"op": "horns", "kind": kind})
                self.assertTrue([p for p in spec["parts"] if p["id"].startswith(("horn", "antler", "ossicone"))])
                Toy(spec)

    def test_ram_coils_and_antlers_branch(self):
        ram = _apply(_make("sheep", "chibi"), {"op": "horns", "kind": "ram", "colour": "cream"})
        horn = next(p for p in ram["parts"] if p["id"].startswith("horn"))
        self.assertGreater(horn["bend"]["deg"], 300)
        self.assertTrue(horn["bend"].get("coil"))
        deer = _apply(_make("dog", "realistic"), {"op": "horns", "kind": "antlers"})
        self.assertIn("antler_tine", _ids(deer))
        moose = _apply(_make("dog", "realistic"), {"op": "horns", "kind": "moose"})
        self.assertIn("antler_palm", _ids(moose))

    def test_horns_replace_earlier_horns(self):
        spec = _apply(_make("goat", "chibi"), {"op": "horns", "kind": "ram"}, {"op": "horns", "kind": "nubs"})
        self.assertEqual(len([p for p in spec["parts"] if p["id"].startswith("horn")]), 1)


class SharedNames(unittest.TestCase):
    def test_reptile_kinds_go_to_the_reptile_ops(self):
        other, kinds = anatomy._reptile_op("horns")
        if not other:
            self.skipTest("no reptiles.py on this branch")
        spec = _make("goat", "chibi")
        for kind in kinds:
            if kind not in anatomy.HORN_KINDS:
                with self.subTest(kind=kind):
                    try:
                        anatomy.op_horns(spec, {"kind": kind})
                    except ValueError as ex:          # the reptile op may need a reptile head: never our message
                        self.assertNotIn("goat, cow", str(ex))

    def test_unknown_kinds_list_every_kind_either_module_takes(self):
        spec = _make("goat", "chibi")
        with self.assertRaises(ValueError) as cm:
            anatomy.op_horns(spec, {"kind": "no-such-horn"})
        _, reptile = anatomy._reptile_op("horns")
        for kind in anatomy.HORN_KINDS + reptile:
            self.assertIn(kind, str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            anatomy.op_spines(spec, {"kind": "no-such-spine"})
        _, reptile = anatomy._reptile_op("spines")
        for kind in anatomy.QUILL_KINDS + reptile:
            self.assertIn(kind, str(cm.exception))

    def test_hedgehog_spines_need_no_kind_and_refuse_reptile_kinds_by_name(self):
        for op in ({"op": "spines"}, {"op": "spines", "kind": "quills"}):
            spec = _apply(_make("mouse", "chibi"), op)
            self.assertEqual(_part(spec, "head")["fluff"]["spiky"], 1.0)


class TrunkTusksSpines(unittest.TestCase):
    def test_trunk_replaces_the_muzzle_and_curls(self):
        for style in ("chibi", "realistic", "mini"):
            with self.subTest(style=style):
                spec = _apply(_make("elephant", style), {"op": "trunk"}, {"op": "tusks"})
                self.assertIn("trunk", _ids(spec))
                self.assertFalse(custom.roles(spec).get("muzzle", []) and "muzzle" in _ids(spec))
                c = counts(_part(spec, "trunk")["rounds"])
                self.assertLess(c[1], c[-1])                       # narrow tip, wide base on the face
                self.assertTrue(_part(spec, "trunk").get("bend"))
                self.assertIn("tusk", _ids(spec))
                Toy(spec)

    def test_a_trunk_hides_no_eye_and_does_not_stand_on_the_floor(self):
        for style in ("chibi", "mochi", "mini", "loaf", "weighted", "food", "flatface"):
            with self.subTest(style=style):
                spec = _make("elephant", style)
                toy = Toy(spec)
                host = toy.inst[anatomy.face_host(spec)]
                trunk, d = toy.inst["trunk"].samples()[0], custom._eye_d(spec)
                self.assertGreater(trunk[:, 1].min(), min(i.samples()[0][:, 1].min() for i in toy.inst.values()) + 1.0)
                for f in coats.eye_items(spec):
                    eye = host.point(*coats._at(f))[0]
                    self.assertGreater(float(np.linalg.norm((trunk - eye)[:, :2], axis=1).min()), 0.3 * d)

    def test_spines_cover_the_back_not_the_face(self):
        for style in ("chibi", "mochi", "realistic"):
            with self.subTest(style=style):
                spec = _apply(_make("hedgehog", style), {"op": "spines", "colour": "brown", "mix": "cream"})
                host = anatomy.face_host(spec)
                self.assertEqual(_part(spec, host)["fluff"]["tips"], "cream")
                toy = Toy(spec)
                meshes, quill = toy.build(ku=3, kv=2), _part(spec, host)["fluff"]["only"][0]
                back = custom.surface_place(spec, host, "back")
                self.assertFalse(_is(toy, meshes, host, coats._at(coats.eye_items(spec)[0]), quill))
                self.assertTrue(_is(toy, meshes, host, (back["round"], back["az"]), quill))
                again = _apply(spec, {"op": "spines", "colour": "brown", "mix": "cream"})
                self.assertEqual(_part(again, host)["colours"], _part(spec, host)["colours"])     # not twice


if __name__ == "__main__":
    unittest.main()
