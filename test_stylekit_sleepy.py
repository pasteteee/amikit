"""Style 22 sleepy: closed eyes, a wrapped tail, and the fox keeps its wrap after the bushy-tail preset."""
import copy
import unittest

from amikit import craft, rounds, starter, stylekit


def test_sleepy_has_closed_eyes_and_a_wrapped_tail():
    for sp in stylekit.species("sleepy"):
        s = stylekit.build("sleepy", sp)
        assert not any(f["type"] == "safety_eye" for f in s["face"])
        assert sum(1 for f in s["face"] if str(f.get("id", "")).startswith("sleep_eye")) == 2
    assert_wrapped(stylekit.build("sleepy", "cat"))


def assert_wrapped(spec):
    """The tail lies along the toy's side: its tip is beside the body, not in it, and further to the front than its seam."""
    from amikit.toy import Toy
    toy = Toy(spec)
    tail, body = toy.inst["tail"], toy.inst["body"]
    tip, seam = tail.point(1.0, 0.0)[0], tail.point(tail.p.N - 0.5, 0.0)[0]
    assert 0.0 < float(body.signed_distance(tip[None])[0][0]) < 20.0
    assert tip[0] > 0.8 * float(body.samples(per_round=1, per_stitch=0.5)[0][:, 0].max())
    assert tip[2] > seam[2] + 10.0


def test_fox_bushy_tail_stays_wrapped():
    assert_wrapped(starter.make("fox", "sleepy", breed="red_fox")["spec"])


def test_fox_gets_no_octopus():
    assert starter.resolve_species("fox", "reversible") == (None, False)


def test_sprawl_has_four_stretched_legs_and_no_tucked_paws():
    for sp in stylekit.species("sprawl"):
        s = stylekit.build("sprawl", sp)
        ids = [p["id"] for p in s["parts"]]
        assert "paw" not in ids and "front_leg" in ids and "hind_leg" in ids
        legs = [a for a in s["assembly"] if a["part"].endswith("_leg")]
        assert all(a["mirror"] for a in legs)
        assert {a["part"]: a["dir"][2] > 0 for a in legs} == {"front_leg": True, "hind_leg": False}


def test_lovey_is_a_head_on_a_flat_blanket_without_safety_eyes():
    for sp in stylekit.species("lovey"):
        s = stylekit.build("lovey", sp)
        ids = [p["id"] for p in s["parts"]]
        assert ids[0] == "blanket" and "head" in ids and "body" not in ids
        assert s["assembly"][0]["part"] == "blanket"
        assert not any(f["type"] == "safety_eye" for f in s["face"])


def test_jointed_limbs_are_closed_with_a_button_each():
    from amikit import craft
    for sp in stylekit.species("jointed"):
        s = stylekit.build("jointed", sp)
        limbs = [p for p in s["parts"] if p["id"] in ("arm", "leg")]
        assert limbs and all(p["end"] == "closed" for p in limbs)
        buttons = [a for a in s["assembly"] if a["part"].endswith("_joint_button")]
        assert len(buttons) == len(limbs) and all(a["mirror"] for a in buttons)
        assert "button" not in {n for g in craft.check(s, sp)["yarn_groups"] for n in g}


def test_fluffy_is_brushed_chibi():
    s = stylekit.build("fluffy", "cat")
    head = next(p for p in s["parts"] if p["id"] == "head")
    assert head.get("fluff")


class HeroSpecies(unittest.TestCase):
    """Animals with their own features: a sloth is not a koala, a hedgehog is not a mouse."""

    HEROES = {"sloth": None, "hedgehog": None, "axolotl": "gill", "highland cow": "horn", "strawberry cow": "leaf",
              "capybara": "muzzle", "panda": "eye_patch"}

    def test_native_and_clean(self):
        from amikit import starter
        from amikit.toy import Toy
        for model, piece in self.HEROES.items():
            for style in ("chibi", "mini", "mochi"):
                r = starter.make(model, style)
                self.assertFalse(r["substitute"], (model, style))
                self.assertEqual(r["applied"], [], (model, style))
                ids = {p["id"] for p in r["spec"]["parts"]}
                if piece:
                    self.assertIn(piece, ids, (model, style))
            toy = Toy(starter.make(model, "chibi")["spec"])
            self.assertTrue(toy.build(ku=3, kv=2))
            self.assertEqual([f for f in toy.flags if "undefined" in f], [], model)

    def test_sloth_stripes_are_on_both_sides(self):
        from amikit import stylegen
        head = next(p for p in stylegen.make("chibi", "sloth")["parts"] if p["id"] == "head")
        az = [z["shape"][0][1] for z in head["colours"] if z.get("colour") == "dark"]
        self.assertEqual(len(az), 2)
        self.assertLess(min(az), 0)
        self.assertGreater(max(az), 0)


class Charm(unittest.TestCase):
    """Every style's last touch: an open smile, a bow under the chin; and a fox is a fox in every style."""

    def test_soften(self):
        spec = stylekit.build("classic", "cat")
        mouth = next(f for f in spec["face"] if f.get("id") == "mouth")
        self.assertGreaterEqual(max(abs(p[1]) for p in mouth["points"]), 12)
        bow = next(p for p in spec["parts"] if p["id"] == "bow")
        self.assertEqual((bow["preset"], bow["where"]), ("bow", "neck"))
        import copy
        from amikit.stylekit.charm import soften
        self.assertEqual(soften(copy.deepcopy(spec)), spec)          # twice changes nothing

    def test_a_head_is_sewn_on_level(self):
        """Only the filling leans it (Toy.settled), by a few degrees: leaned twice, it looks about to fall off."""
        for style, species in (("classic", "cat"), ("jellycat", "bunny"), ("jumbo", "bear"), ("longleg", "duck"), ("chibi", "bear")):
            with self.subTest(toy=f"{species} {style}"):
                spec = starter.make(species, style)["spec"]
                self.assertEqual(next(a for a in spec["assembly"] if a["part"] == "head")["dir"][0], 0)

    def test_brows_are_relaxed_arcs(self):
        """Highest between their ends, and the outer end hangs lower: one that stands up at the nose looks worried."""
        from amikit.stylekit.charm import brow
        yarn = {"stitch_mm": 4.0, "round_mm": 3.6}
        eye = {"on": "head", "size_mm": 10, "at": {"round": 12.0, "az": 30}}
        for down in (1, -1):                                                         # a head worked from the crown, from the chin
            inner, top, outer = brow([48] * 24, yarn, eye, "dark", down)["points"]
            self.assertLess(down * top[0], down * inner[0])
            self.assertLess(down * inner[0], down * outer[0])
            self.assertLess(down * outer[0], down * eye["at"]["round"])              # over the eye
            self.assertTrue(inner[1] < top[1] < outer[1])

    def test_plain_fox_is_a_fox(self):
        r = starter.make("fox", "classic")
        self.assertEqual(r["breed"], "red_fox")
        self.assertTrue(any(z.get("id") == "fox_face" for p in r["spec"]["parts"] for z in p.get("colours", [])))
        self.assertFalse(starter.make("fox", "loaf")["substitute"])

    def test_cup_handle_is_not_a_paw(self):
        spec = starter.make("fox", "inobject")["spec"]
        handle = next(p for p in spec["parts"] if p["id"] == "handle")
        self.assertFalse(any(z.get("id") == "socks" for z in handle.get("colours", [])))


class FriendsStyle(unittest.TestCase):
    """Mushroom, jellyfish, snail: few pieces, a smile, and only the mushroom's sewn spots exceed a dozen pieces."""

    def test_builds(self):
        from amikit.toy import Toy
        for sp in stylekit.species("friends"):
            spec = stylekit.build("friends", sp)
            self.assertTrue(any(str(f.get("id")).startswith("mouth") for f in spec["face"]), sp)
            self.assertLessEqual(len(spec["assembly"]), 14, sp)
            toy = Toy(spec)
            self.assertTrue(toy.build(ku=3, kv=2))
            self.assertEqual([f for f in toy.flags if "unknown" in f or "undefined" in f or "floats" in f], [], sp)
        self.assertEqual(starter.resolve_species("mushroom", "friends"), ("mushroom", False))


class ToyInAHouse(unittest.TestCase):
    def test_every_animal_in_every_container(self):
        from amikit.toy import Toy
        for box in ("teacup", "egg", "basket", "pot"):
            for sp in stylekit.species("inobject"):
                with self.subTest(box=box, sp=sp):
                    spec, _ = craft.simplify(stylekit.build("inobject", sp, container=box), sp)
                    toy = Toy(spec)
                    self.assertTrue(toy.build(ku=3, kv=2))
                    self.assertEqual([f for f in toy.flags if not f.startswith("ground:")], [])
                    parts = {p["id"]: p for p in spec["parts"]}
                    house = parts[{"teacup": "cup"}.get(box, box)]          # (a cup of the animal's own yarn has stripes in others)
                    self.assertTrue({house["colour"], *(z["colour"] for z in house.get("colours", []))} - {parts["body"]["colour"]})

    def test_dumplings_smile_over_the_steamer(self):
        from amikit.toy import Toy
        spec, log = craft.simplify(stylekit.build("friends", "dumplings"), "dumplings")
        self.assertEqual(log, [])
        toy = Toy(spec)
        self.assertTrue(toy.build(ku=3, kv=2))
        self.assertEqual(toy.flags, [])


class FingerPuppets(unittest.TestCase):
    def test_round_head_arms_and_an_open_finger_tube(self):
        from amikit.toy import Toy
        for sp in stylekit.species("puppet"):
            with self.subTest(sp=sp):
                toy = Toy(craft.simplify(stylekit.build("puppet", sp), sp)[0])
                self.assertTrue(toy.build(ku=3, kv=2))
                self.assertEqual(toy.flags, [])
                parts = {p["id"]: p for p in toy.spec["parts"]}
                self.assertIn("arm", parts)
                self.assertEqual((parts["tube"]["end"], parts["tube"]["stuff"]), ("open", "none"))


class SnacksStyle(unittest.TestCase):
    def test_every_food_builds_clean_and_simple(self):
        from amikit.toy import Toy
        for sp in stylekit.species("snacks"):
            with self.subTest(sp=sp):
                spec, log = craft.simplify(stylekit.build("snacks", sp), sp)
                self.assertEqual(log, [])                       # every colour drawn is a yarn the maker buys
                toy = Toy(spec)
                self.assertTrue(toy.build(ku=3, kv=2))
                self.assertEqual(toy.flags, [])
                self.assertLessEqual(len(spec["parts"]), 4)
                self.assertTrue(any(f.get("id") == "mouth" for f in spec["face"]))


class PlaySets(unittest.TestCase):
    def test_every_toy_builds_clean(self):
        from amikit.toy import Toy
        for sp in stylekit.species("playset"):
            with self.subTest(sp=sp):
                spec, _ = craft.simplify(stylekit.build("playset", sp), sp)
                toy = Toy(spec)
                self.assertTrue(toy.build(ku=3, kv=2))
                self.assertEqual([f for f in toy.flags if not f.startswith("ground:")], [])

    def test_nesting_dolls_get_smaller(self):
        widths = [max(rounds.counts(stylekit.build("playset", "matryoshka", size=z)["parts"][0]["rounds"]))
                  for z in "LMS"]
        self.assertEqual(widths, [48, 36, 24])
        with self.assertRaises(ValueError):
            stylekit.build("playset", "matryoshka", size="XL")


class OrnamentsStyle(unittest.TestCase):
    def test_every_ornament_hangs_and_keeps_its_colours(self):
        from amikit.toy import Toy
        for sp in stylekit.species("ornaments"):
            with self.subTest(sp=sp):
                spec, log = craft.simplify(stylekit.build("ornaments", sp), sp)
                self.assertEqual(log, [])
                toy = Toy(spec)
                self.assertTrue(toy.build(ku=3, kv=2))
                self.assertEqual([f for f in toy.flags if not f.startswith("ground:")], [])
                self.assertIn("loop", {p["id"] for p in spec["parts"]})
                plain = stylekit.build("ornaments", sp, loop=False)
                self.assertNotIn("loop", {p["id"] for p in plain["parts"]})


class HomeAndMicro(unittest.TestCase):
    def test_every_thing_builds_clean(self):
        from amikit.toy import Toy
        for style in ("home", "micro"):
            for sp in stylekit.species(style):
                with self.subTest(style=style, sp=sp):
                    toy = Toy(craft.simplify(stylekit.build(style, sp), sp)[0])
                    self.assertTrue(toy.build(ku=3, kv=2))
                    self.assertEqual([f for f in toy.flags if not f.startswith("ground:") and "soft piece" not in f], [])
                    if style == "micro":
                        self.assertLessEqual(len(toy.spec["parts"]), 7)


class FlatFaceStyle(unittest.TestCase):
    def test_every_back_and_face(self):
        from amikit.toy import Toy
        from amikit.stylekit.s28_flatface import KINDS, RIM
        for sp in stylekit.species("flatface"):
            toy = Toy(stylekit.build("flatface", sp))
            self.assertTrue(toy.build(ku=3, kv=2))
            self.assertEqual(toy.flags, [], sp)
            self.assertLessEqual(len(toy.spec["parts"]), 5, sp)
        table = copy.deepcopy(RIM)
        for sp in stylekit.species("flatface"):                 # the cushion is the same face, larger, its ears too
            toy = Toy(stylekit.build("flatface", sp, back="pillow"))
            self.assertTrue(toy.build(ku=3, kv=2))
            self.assertEqual([f for f in toy.flags if "soft piece" not in f], [], sp)       # (a pig's ears lie on it)
            wide = [max(rounds.counts(p["rounds"])) for spec in (stylekit.build("flatface", sp), toy.spec) for p in spec["parts"]
                    if p["id"] in ("ear", "bump")]
            if wide:
                self.assertGreater(wide[1], 1.25 * wide[0], sp)
        self.assertEqual(RIM, table)                            # (one animal's cushion does not change the next one's)
        for back in KINDS:
            ids = {p["id"] for p in stylekit.build("flatface", "cat", back=back)["parts"]}
            self.assertEqual("loop" in ids, back in ("charm", "hanger"))
            self.assertEqual("strip" in ids, back == "bookmark")
        with self.assertRaises(ValueError):
            stylekit.build("flatface", "cat", back="glue")
