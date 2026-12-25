"""Creatures without fur and what they are made with (amikit/creatures.py): a frog, an axolotl, an octopus or a ghost where a
style has no class for them and another animal stands in; the unicorn and its curls; their colours by word; their costumes.

    python -m unittest amikit.test_creatures        (from the folder that holds amikit/)
"""
import copy
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import birds, coats, colourways, creatures, custom, fish, reptiles, starter
from .birds import face_host
from .facemap import Face
from .pattern_text import write_patterns
from .reverse import to_spec
from .rounds import counts
from .roundtrip import compare
from .test_custom import stitches
from .toy import Toy

BAD = ("at round", "cannot be crocheted", "covers the face", "floats", "parallel", "buried", "presses", "not defined")


def _make(text, style, **more):
    return starter.make(text, style, **more)["spec"]


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def _entry(spec, pid):
    return next((e for e in spec["assembly"] if e["part"] == pid), None)


def _item(spec, fid):
    return next((f for f in spec["face"] if f.get("id") == fid), None)


def _built(spec, ku=3, kv=2):
    toy = Toy(copy.deepcopy(spec))
    return toy, toy.build(ku=ku, kv=kv)


def _points(meshes, name):
    return np.concatenate([m["V"] for m in meshes if re.fullmatch(name, m["name"])])


def _where(toy, item):
    """The places of the points of a line, a satin mark or an eye on its piece, in mm."""
    inst = toy.inst.get(item["on"]) or toy.inst[item["on"] + "_L"]
    at = item["points"] if "points" in item else [[item["at"]["round"], item["at"].get("az", 0.0)]]
    return np.array([inst.point(r, az)[0] for r, az in at])


def _texts(spec):
    """What the pattern says in English and in Russian."""
    with tempfile.TemporaryDirectory() as d:
        write_patterns(Toy(copy.deepcopy(spec)), Path(d))
        return [(Path(d) / f"PATTERN_{lang}.md").read_text(encoding="utf8") for lang in ("EN", "RU")]


class EveryStyle(unittest.TestCase):
    def test_a_recipe_is_worked_whole_and_sits_on_the_toy(self):
        """Each of these animals in two styles; every style of an animal has its turn."""
        styles = [s for s, native in starter.matrix().items() if "cat" in native or "bear" in native or s == "blind"]
        for i, animal in enumerate(creatures.PLAIN):
            for style in (styles[(i + 11 * k) % len(styles)] for k in range(2)):
                with self.subTest(animal=animal, style=style):
                    res = starter.make(animal, style)
                    self.assertEqual(res["skipped"], [])
                    if res["substitute"]:
                        toy, _ = _built(res["spec"], 2, 2)
                        self.assertEqual([f for f in toy.flags if any(b in f for b in BAD)], [])

    def test_an_animal_a_style_draws_is_that_drawing(self):
        for animal, style in (("frog", "chibi"), ("axolotl", "mini"), ("penguin", "chibi")):
            res = starter.make(animal, style)
            self.assertEqual((res["species"], res["substitute"], res["applied"]), (animal, False, []))

    def test_a_recipe_worked_twice_leaves_what_it_left_once(self):
        """What an op makes takes the place of the same made before: an owner's op comes on top of the recipe's."""
        def pieces(spec):
            return sorted([p["id"] for p in spec["parts"]] + [f"{e.get('name', e['part'])} on {e.get('on')}" for e in spec["assembly"]]
                          + [f"{f.get('id')} on {f.get('on')}" for f in spec["face"]])
        for animal, style in (("frog", "classic"), ("octopus", "mochi"), ("dragon", "inobject"), ("unicorn", "chibi"),
                              ("penguin", "classic")):
            with self.subTest(animal=animal, style=style):
                once = _make(animal, style)
                twice = copy.deepcopy(once)
                for op in creatures.PLAIN[animal]:
                    if op.get("kind") != "none":                           # (what is taken off once is not there any more)
                        custom.apply_op(twice, copy.deepcopy(op))
                self.assertEqual(pieces(twice), pieces(once))

    def test_a_place_a_style_does_not_have_is_no_news(self):
        """(the recipe asks for a belly and for no tail on every toy, an owner asks for the one toy that is before them)"""
        self.assertEqual(starter.make("chick", "lovey")["skipped"], [])
        asked = {"op": "marking", "kind": "belly", "colour": "white"}
        self.assertEqual([s["op"] for s in starter.make("owl", "flatface", ops=[asked])["skipped"]], [asked])

    def test_an_op_names_the_keys_it_takes(self):
        spec = _make("cat", "chibi")
        for name in creatures.OPS:
            with self.subTest(op=name), self.assertRaisesRegex(ValueError, f"{name} takes .*colour"):
                custom.apply_op(copy.deepcopy(spec), {"op": name, "kind": "big"})


class Faces(unittest.TestCase):
    def test_a_smile_is_the_same_on_both_sides_and_under_the_eyes(self):
        for style in ("chibi", "loaf", "flatface", "weighted"):
            with self.subTest(style=style):
                spec = _make("dino" if style != "chibi" else "turtle", style)
                mouth = _item(spec, "mouth")
                left, right = mouth["points"][3:], mouth["points"][1::-1]
                for (r, az), (q, bz) in zip(left, right):
                    self.assertAlmostEqual(r, q, places=2)
                    self.assertAlmostEqual(az, -bz, places=2)
                toy, _ = _built(spec, 2, 2)
                eye, line = _where(toy, coats.eye_items(spec)[0]), _where(toy, mouth)
                self.assertLess(line[:, 1].max(), eye[:, 1].mean())
                self.assertLess(line[2, 1], line[0, 1])                 # (it curves up at its ends)
                self.assertFalse([f for f in spec["face"] if f.get("type") == "safety_nose" or f.get("id") in ("nose", "smile")])
                self.assertNotIn("muzzle", custom.roles(spec))

    def test_a_little_fang(self):
        for animal in ("bat", "monster"):
            spec = _make(animal, "chibi")
            tooth = _item(spec, "tooth")
            self.assertEqual((tooth["shape"], tooth["colour"]), ("triangle", "white"))
        self.assertIsNone(_item(_make("ghost", "classic"), "tooth"))

    def test_the_eyes_of_a_frog_are_on_top_of_its_head(self):
        for text, style, closed in (("frog", "clothes", False), ("frog", "sleepy", True), ("frog", "loaf", False)):
            with self.subTest(style=style):
                spec = _make(text, style)
                eyes = coats.eye_items(spec)
                self.assertEqual([(e["on"], bool(e.get("mirror"))) for e in eyes], [("bump", True)])
                self.assertEqual(eyes[0]["type"] == "stitch", closed)
                toy, meshes = _built(spec, 2, 2)
                head, bump = _points(meshes, face_host(spec)), _points(meshes, "bump_L")
                self.assertGreater(bump[:, 1].max(), head[:, 1].max())
                self.assertGreater(bump[:, 0].mean(), 0.25 * head[:, 0].max())
                self.assertFalse(custom.roles(spec).get("ear"))

    def test_a_smile_brings_the_eyes_of_a_frog_down_to_its_head(self):
        spec = _make("frog", "chibi")
        self.assertEqual(coats.eye_items(spec)[0]["on"], "bump")
        custom.apply_op(spec, {"op": "smile"})
        self.assertIsNone(_part(spec, "bump"))
        self.assertEqual(coats.eye_items(spec)[0]["on"], face_host(spec))

    def test_the_wreath_of_a_frog_is_clear_of_its_eyes(self):
        spec = _make("frog", "clothes")
        toy = Toy(copy.deepcopy(spec))
        flowers = [toy.inst[e.get("name", e["part"])] for e in spec["assembly"] if e.get("applique") and e["on"] == face_host(spec)]
        self.assertTrue(flowers)
        for flower in flowers:
            for side in "LR":
                bump = toy.inst[f"bump_{side}"]
                foot = 0.5 * (bump.point(bump.p.N, 0)[0] + bump.point(bump.p.N, 180)[0])
                self.assertGreater(np.linalg.norm(np.mean(flower.box(), axis=0) - foot), bump.p.max_radius())

    def test_the_gills_are_on_the_sides_of_the_head(self):
        """(a jumbo or a pocket toy is taller than its head: they were at the sides of the middle of it, by the paws)"""
        for style in ("classic", "loaf", "jumbo", "pocket", "clothes"):
            with self.subTest(style=style):
                spec = _make("axolotl", style)
                toy, meshes = _built(spec, 2, 2)
                eye = _where(toy, coats.eye_items(spec)[0]).mean(0)
                seats = np.array([toy.inst[f"gill{i}"].point(toy.inst[f"gill{i}"].p.N, 0)[0] for i in range(3)])
                self.assertGreater(seats[:, 0].mean(), eye[0])
                self.assertGreater(seats[:, 1].mean(), eye[1])
                self.assertNotIn("ear", custom.roles(spec))

    def test_a_penguins_face_is_white_round_its_eyes(self):
        for style in ("classic", "loaf", "realistic"):
            with self.subTest(style=style):
                spec = _make("penguin", style)
                toy = Toy(copy.deepcopy(spec))
                host, face = toy.inst[face_host(spec)], Face(spec)
                rows = toy.chart(host)

                def dye(x, y):
                    r, az = face.places([(x * face.u, y * face.u)])[0]
                    row = rows[int(np.clip(round(r), 1, len(rows))) - 1]
                    return row[int(((az - host.az_of_theta(0.0)) % 360.0) / 360.0 * len(row)) % len(row)]
                coat = host.p.colour
                self.assertTrue(all(dye(x, y) != coat for x, y in ((-1.0, 0.45), (1.0, 0.45), (0.0, 0.6))))
                self.assertGreater(stitches(toy, host.p.id, coat)[:, 1].max(), _where(toy, coats.eye_items(spec)[0])[:, 1].max() + 10.0)
                self.assertFalse([f for f in spec["face"] if "brow" in str(f.get("id", ""))])


class Bodies(unittest.TestCase):
    def test_an_octopus_is_a_head_on_eight_arms(self):
        for style in ("chibi", "loaf", "classic"):
            with self.subTest(style=style):
                spec = _make("octopus", style)
                toy, meshes = _built(spec, 2, 2)
                arms = [_points(meshes, f"t{i}{side}").mean(0) for i in range(1, 5) for side in ("", "_R")]
                self.assertEqual(len(arms), creatures.ARMS)
                turns = np.sort(np.degrees(np.arctan2(*np.array(arms)[:, [0, 2]].T)))
                self.assertLess(np.ptp(np.diff(turns)), 30.0)                       # (evenly round it)
                self.assertFalse({"ear", "front_leg", "hind_leg", "tail", "muzzle"} & set(custom.roles(spec)))
                self.assertEqual(_part(spec, "tentacle")["colours"][0]["az"], [115, 245])

    def test_the_arms_of_an_octopus_in_a_cup_hang_over_its_rim(self):
        spec = _make("octopus", "inobject")
        toy, meshes = _built(spec, 2, 2)
        cup = _points(meshes, "cup")
        for i in range(1, 5):
            tip = toy.inst[f"t{i}"].point(1, 0)[0]
            self.assertGreater(np.hypot(tip[0], tip[2]), 0.9 * np.hypot(cup[:, 0], cup[:, 2]).max())
            self.assertGreater(tip[1], cup[:, 1].min())

    def test_the_underside_of_an_arm_is_told_from_its_top(self):
        spec = _make("pink octopus", "chibi")
        arm = _part(spec, "tentacle")
        self.assertFalse(creatures._alike(spec, arm["colour"], arm["colours"][0]["colour"]))

    def test_a_ghost(self):
        spec = _make("ghost", "classic")
        body = _part(spec, "body")
        self.assertIn("shells", body["rounds"][-1])                                    # (a scalloped hem)
        self.assertEqual({p["id"] for p in spec["parts"]}, {"body", "arm"})

    def test_a_ghost_keeps_its_cup_its_costume_and_its_heart(self):
        for style, kept in (("inobject", "cup"), ("costume", "fin"), ("pocket", "heart")):
            with self.subTest(style=style):
                spec = _make("ghost", style)
                self.assertIn(kept, {p["id"] for p in spec["parts"]})
                self.assertNotIn("ear", custom.roles(spec))
                self.assertTrue(_item(spec, "mouth"))

    def test_the_wings_of_a_bird_in_a_cup_lean_out_over_its_rim(self):
        spec = _make("duck", "inobject")
        toy, meshes = _built(spec, 2, 2)
        cup, wing = _points(meshes, "cup"), _points(meshes, "wing_L")
        rim = cup[:, 1].max()
        self.assertGreater(wing[:, 1].max(), rim - 2.0)
        self.assertLess(wing[:, 1].min(), rim - 4.0)
        outside = np.hypot(wing[:, 0], wing[:, 2]).max() - np.hypot(cup[:, 0], cup[:, 2]).max()
        self.assertGreater(outside, 4.0)

    def test_a_dinos_tail_lies_on_the_table_and_is_seen_from_the_front(self):
        for style in ("classic", "chibi", "jellycat"):
            with self.subTest(style=style):
                spec = _make("dragon", style)
                toy, meshes = _built(spec, 2, 2)
                tail, body = _points(meshes, "tail"), _points(meshes, "body")
                self.assertGreater(tail[:, 0].max(), body[:, 0].max() + 4.0)
                self.assertLess(tail[:, 1].min(), 8.0)

    def test_a_dragon_has_a_snout_horns_wide_apart_and_wings_on_its_back(self):
        for style in ("classic", "loaf", "mochi", "flatface"):
            with self.subTest(style=style):
                spec = _make("dragon", style)
                toy, meshes = _built(spec, 2, 2)
                eye = _where(toy, coats.eye_items(spec)[0]).mean(0)
                horn = _points(meshes, "horn_L")
                self.assertGreater(horn[:, 1].min(), eye[1])
                self.assertGreater(horn[:, 0].mean(), 0.6 * eye[0])
                self.assertIn("muzzle", custom.roles(spec))
                head = _points(meshes, face_host(spec))
                self.assertLess(_points(meshes, "wing.*")[:, 2].mean(), head[:, 2].mean())

    def test_spikes_stand_apart(self):
        """(so close that they grew together they were a tuft of hair)"""
        for style in ("classic", "weighted", "jellycat", "chibi"):
            with self.subTest(style=style):
                spec = _make("dino", style)
                toy = Toy(copy.deepcopy(spec))
                for host in {e["on"] for e in spec["assembly"] if e["part"] == "spike"}:
                    seats = [toy.inst[e["name"]] for e in spec["assembly"] if e["part"] == "spike" and e["on"] == host]
                    wide = 2 * seats[0].p.max_radius()
                    at = np.array([i.point(i.p.N, 0)[0] * 0.5 + i.point(i.p.N, 180)[0] * 0.5 for i in seats])
                    for a, b in zip(at, at[1:]):
                        self.assertGreater(np.linalg.norm(a - b), 1.05 * wide)


class Curls(unittest.TestCase):
    def _worn(self, meshes, spec):
        """The curls of the head in the order they are sewn on: the forelock, then the mane."""
        return [m["V"] for m in meshes if m["name"].startswith("fringe@" + face_host(spec))]

    def test_a_unicorn(self):
        for style in ("chibi", "loaf", "mini", "classic"):
            with self.subTest(style=style):
                spec = _make("unicorn", style)
                self.assertNotIn("muzzle", custom.roles(spec))
                self.assertFalse([f for f in spec["face"] if "nostril" in str(f.get("id", ""))])
                self.assertTrue(_item(spec, "mouth"))
                self.assertTrue(all(_item(spec, fid)["ringlet"] > 4 for fid in ("forelock", "mane")))
                toy, meshes = _built(spec)
                horn = toy.inst["horn"]
                tip, foot = horn.point(1, 0)[0], horn.point(horn.p.N, 0)[0]
                self.assertGreater(tip[1], foot[1])
                self.assertGreater(np.linalg.norm(tip - foot), 1.5 * 2 * horn.p.max_radius())      # (slender)
                self.assertLess(abs(tip[0]), 0.2 * toy.inst[face_host(spec)].p.max_radius())

    def test_its_hooves_are_the_pink_of_its_ears(self):
        spec = _make("unicorn", "chibi")
        ear = _part(spec, "ear")
        hoof = [z["colour"] for pid in custom.roles(spec)["hind_leg"] for z in _part(spec, pid)["colours"]][0]
        lining = {z["colour"] for z in ear.get("colours", [])} | {p["colour"] for p in spec["parts"] if "inner" in p["id"]}
        self.assertIn(hoof, lining)

    def test_the_curls_lie_on_the_head_to_the_left_and_leave_the_eye_free(self):
        for style in ("chibi", "loaf", "mochi", "classic"):
            with self.subTest(style=style):
                spec = _make("unicorn", style)
                toy, meshes = _built(spec)
                eye = _where(toy, coats.eye_items(spec)[0]).mean(0)
                curls = np.concatenate(self._worn(meshes, spec))
                self.assertGreater(curls[:, 0].mean(), 0.0)
                depth = toy.inst[face_host(spec)].signed_distance(curls)[0]
                self.assertGreater(depth.min(), -0.6 * _item(spec, "mane")["ringlet"])
                near = np.linalg.norm(curls - eye, axis=1).min()
                self.assertGreater(near, 0.5 * custom._eye_d(spec))

    def test_a_slice_of_toast_has_no_forelock(self):
        spec = _make("unicorn", "food")
        self.assertIsNone(_item(spec, "forelock"))
        self.assertTrue(_item(spec, "mane"))
        spec = _make("unicorn", "chibi")
        custom.apply_op(spec, {"op": "mane", "kind": "curls", "colour": "pink", "forelock": False})
        self.assertIsNone(_item(spec, "forelock"))

    def test_curls_dyed_again_are_still_curls(self):
        spec = _make("unicorn", "chibi")
        custom.apply_op(spec, {"op": "mane", "colour": "purple"})
        custom.apply_op(spec, {"op": "tail_fringe", "colours": ["purple", "lemon"]})
        self.assertEqual((_item(spec, "mane")["colours"], bool(_item(spec, "mane").get("ringlet"))), (["purple"], True))
        self.assertEqual(_item(spec, "tail_strands")["colours"], ["purple", "lemon"])
        self.assertTrue(_item(spec, "tail_strands")["ringlet"])

    def test_a_unicorn_made_a_horse_has_hair(self):
        spec = _make("unicorn", "chibi")
        custom.apply_op(spec, {"op": "animal", "kind": "horse"})
        self.assertFalse([f for f in spec["face"] if f.get("ringlet")])
        self.assertIsNone(_part(spec, "horn"))
        self.assertIn("muzzle", custom.roles(spec))

    def test_an_unknown_kind_of_tail_or_mane_is_refused(self):
        spec = _make("unicorn", "chibi")
        for op, said in (({"op": "tail_fringe", "kind": "bun"}, "strands, curls"), ({"op": "mane", "kind": "bun"}, "lion, curls")):
            with self.assertRaisesRegex(ValueError, said):
                custom.apply_op(copy.deepcopy(spec), op)

    def test_how_a_curl_is_made_is_written_and_read_back(self):
        spec = _make("unicorn", "chibi")
        en, ru = _texts(spec)
        self.assertRegex(en, r"\*\*Curls\*\* \(on the head\): make \d+ \(in turn in .+\)\. One curl: ch \d+")
        self.assertRegex(ru, r"\*\*Локоны\*\* \(.+\): .*\d+")
        back, log = to_spec(en, name=spec.get("name"))
        curls = [f for f in back["face"] if f.get("ringlet")]
        self.assertEqual(len(curls), 3)
        self.assertEqual({f["fall"] for f in curls}, {"left", "back"})
        res, _, _ = compare(spec, back)
        self.assertTrue(res["counts_ok"] and res["colours_ok"], res["pieces"])
        self.assertLess(res["max_mm"], 1.0)


class ByWord(unittest.TestCase):
    def test_every_colour_has_its_word_in_both_languages(self):
        for hue, (_, _, russian) in colourways.SKINS.items():
            with self.subTest(hue=hue):
                self.assertEqual(colourways.words(f"a {hue} dragon", True), (hue,))
                self.assertEqual(colourways.words(f"{russian.split()[0]} дракон", True), (hue,))

    def test_a_creature_is_asked_for_in_a_colour(self):
        for text, hue in (("peach unicorn", "peach"), ("красный дракон", "red"), ("mint axolotl", "mint"), ("lemon frog", "lemon"),
                          ("салатовая черепаха", "lime")):
            with self.subTest(text=text):
                res = starter.make(text, "chibi")
                self.assertEqual(res["coat"], hue)
                want = colourways.SKINS[hue][0]
                spec = res["spec"]
                main = _part(spec, face_host(spec)).get("colour", "main")
                got = spec["colours"].get(main) or custom.PALETTE[main][0]
                self.assertLess(np.linalg.norm(custom._lab(got) - custom._lab(want)), 7.0)

    def test_all_of_it_is_dyed(self):
        """(the bumps of a frog, the loop of a keychain, the tuft of a chick stayed in the old colour)"""
        for text, style, pids in (("pink frog", "chibi", ("bump",)), ("blue frog", "mini", ("bump", "loop")),
                                  ("pink chick", "weighted", ("tuft",))):
            spec = _make(text, style)
            coat = _part(spec, face_host(spec)).get("colour", "main")
            for pid in pids:
                if _part(spec, pid):
                    self.assertEqual(_part(spec, pid).get("colour", "main"), coat, (text, style, pid))

    def test_a_yarn_is_called_by_a_colour(self):
        """(the hooves of a unicorn were worked "with flower1", a shade that only waited in the list)"""
        spec = _make("unicorn", "family")
        for hexed in ("#f6c3cf", "#f3b9cb", "#a9dcc3"):
            name = custom.colour_name(spec, hexed)
            self.assertIn(re.sub(r"\d+$", "", name), {*custom.PALETTE, *spec["colours"]})
            self.assertNotRegex(name, r"^flower|^accent")

    def test_a_belly_and_the_gills_keep_their_own_colour(self):
        plain, blue = (_make(text, "classic") for text in ("axolotl", "blue axolotl"))
        dye = [s["colours"].get(_part(s, "gill")["colour"]) for s in (plain, blue)]
        self.assertEqual(dye[0], dye[1])


class Costumes(unittest.TestCase):
    def test_a_costume_of_each_of_them(self):
        for animal in starter.costumes():
            with self.subTest(animal=animal):
                spec = _make("cat", "costume", options={"costume": animal})
                toy, _ = _built(spec, 2, 2)
                self.assertEqual([f for f in toy.flags if any(b in f for b in BAD)], [])

    def test_a_kitten_wears_an_animal_that_is_not_drawn_as_a_wearer(self):
        res = starter.make("dragon", "costume")
        self.assertEqual((res["species"], res["substitute"]), ("cat", True))
        self.assertIn("in a dragon costume", res["spec"]["title"])
        self.assertEqual(starter.make("mint dragon", "costume")["spec"]["title"], "Cat in a mint dragon costume")

    def test_the_kitten_is_told_from_its_suit(self):
        for animal in starter.costumes():
            spec = _make("cat", "costume", options={"costume": animal})
            self.assertGreater(colourways.apart(spec["colours"]["main"], spec["colours"]["costume"]), 30, animal)

    def test_a_face_shows_in_its_hood(self):
        """A crocodile wore the suit of a frog in its own green."""
        for animal, suit in (("crocodile", "shark"), ("stegosaurus", "shark"), ("hippo", "frog"), ("triceratops", "frog")):
            with self.subTest(animal=animal):
                spec = _make(animal, "costume")
                self.assertEqual(spec["title"], f"{animal.title()} in a {suit} costume")
                self.assertIn(" в костюме ", spec["title_ru"])
                face = next(o["colour"] for o in creatures.PLAIN[animal] if o.get("target") == "all")
                self.assertGreater(colourways.apart(face, spec["colours"]["costume"]), 35.0)
        self.assertIn("in a frog costume", _make("crocodile", "costume", options={"costume": "frog"})["title"])       # (asked for)

    def test_a_snout_leaves_the_hood_its_eyes(self):
        for animal in ("hippo", "rhino", "triceratops"):
            spec = _make(animal, "costume")
            bump = _part(spec, "bump")
            self.assertEqual(bump and bump["colour"], "costume", animal)
            self.assertTrue([f for f in spec["face"] if str(f.get("on")).startswith("bump")], animal)


class Reference(unittest.TestCase):
    def test_the_editor_is_told_of_every_animal_op_and_its_kinds(self):
        """It reads `custom.__doc__`: it had these ops by name only and had to guess their kinds."""
        for module in (birds, fish, reptiles, creatures):
            for op in module.OPS:
                self.assertIn(f'"op": "{op}"', custom.__doc__)
            for kind in {k for name, kinds in vars(module).items() if name.endswith("_KINDS") for k in kinds}:
                self.assertRegex(custom.__doc__, rf"\b{kind}\b")


class Horns(unittest.TestCase):
    def test_thick_yarn_does_not_widen_a_horn(self):
        """A horn is so many stitches round whatever the yarn: counted in mm, one in thick yarn was twice as wide."""
        for kind in ("goat", "cow", "ram", "unicorn"):
            with self.subTest(kind=kind):
                fine = _make("cat", "chibi")
                thick = copy.deepcopy(fine)
                thick["yarn"] = {**thick["yarn"], "stitch_mm": 8.0, "round_mm": 7.0}
                for spec in (fine, thick):
                    custom.apply_op(spec, {"op": "horns", "kind": kind})
                a, b = (max(counts(_part(s, "horn")["rounds"])) for s in (fine, thick))
                self.assertLessEqual(abs(a - b), 2)


if __name__ == "__main__":
    unittest.main()
