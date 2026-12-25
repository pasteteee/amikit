"""Tests of the pet customisation ops (amikit/custom.py), the patch / inner / side colour zones and the colour
zones' alignment with the face.

    ../.venv/Scripts/python -m unittest amikit.test_custom      (from amigurumi-lab/)
"""
import json
import unittest
from pathlib import Path

import numpy as np

from . import edit, custom
from .piece import LEAN
from .toy import Toy

HERE = Path(__file__).resolve().parent
DOG = json.loads((HERE / "toys" / "pets" / "dog.json").read_text(encoding="utf-8"))
CAT = json.loads((HERE / "toys" / "pets" / "cat.json").read_text(encoding="utf-8"))


def stitches(toy, name, colour):
    """World centres of the stitches of instance `name` in `colour` (where the mesh draws them)."""
    inst = toy.inst[name]
    out = []
    for i, row in enumerate(toy.chart(inst), 1):
        n = len(row)
        k = np.array([j for j, c in enumerate(row) if c == colour])
        if len(k):
            th = 2 * np.pi * (k + 0.5 - LEAN * (i - 0.5)) / n
            out.append(inst.base(np.full(len(k), i - 0.5), th))
    return np.concatenate(out) if out else np.zeros((0, 3))


class TestZonesFollowTheFace(unittest.TestCase):
    def test_symmetric_zone_is_centred(self):
        # a blaze written symmetric about az 0 must be centred on the face (x ~ 0) in every round, also high up
        # where the spiral drift of the stitch columns is largest
        s, _ = edit.apply(DOG, [{"op": "marking", "kind": "blaze", "colour": "white", "amount": 0.3, "method": "yarn"}],
                          validate=False)
        toy = Toy(s)
        P = stitches(toy, "head", "white")
        self.assertGreater(len(P), 10)
        self.assertLess(abs(float(P[:, 0].mean())), 1.0)

    def test_side_zone_only_on_one_copy(self):
        s = json.loads(json.dumps(DOG))
        ear = next(p for p in s["parts"] if p["id"] == "ear")
        ear["colours"] = [{"rounds": [1, 4], "colour": "black", "side": "R"}]
        toy = Toy(s)
        self.assertFalse(any("black" in r for r in toy.chart(toy.inst["ear_L"])))
        self.assertTrue(any("black" in r for r in toy.chart(toy.inst["ear_R"])))


class TestRoles(unittest.TestCase):
    def test_ear_is_a_word_of_the_id(self):
        # a pocket toy's heart, a farm beard and a pear used to count as ears ("h-EAR-t")
        for pid in ("ear", "ear2", "ear_L", "left_ear", "ears", "earL"):
            self.assertEqual(custom.role_of(pid), "ear", pid)
        for pid in ("heart", "heart_lobe", "beard", "pear", "earring"):
            self.assertNotEqual(custom.role_of(pid), "ear", pid)
        self.assertEqual(custom.role_of("inner_ear"), "inner_ear")

    def test_what_a_toy_wears_is_no_part_of_the_animal(self):
        # (a coat worked in brown turned its crown, its headphones and its wings brown)
        for pid in ("headphones", "head_top", "headband", "wings", "wing_charm", "scarf_tail", "glasses"):
            self.assertIsNone(custom.role_of(pid), pid)
        self.assertEqual((custom.role_of("wing"), custom.role_of("wing_L"), custom.role_of("head")), ("wing", "wing", "head"))
        s = json.loads(json.dumps(CAT))
        worn = {"crown": {"preset": "head_top", "kind": "crown", "colour": "gold"}, "my_ears": {
            "preset": "headphones", "colour": "gold"}, "second_head": {"preset": "hat", "kind": "cap", "colour": "gold"}}
        s["colours"]["gold"] = "#d8a531"
        for pid, part in worn.items():
            s["parts"].append({"id": pid, **part})
            s["assembly"].append({"part": pid, "on": "head"})
        self.assertFalse(set(worn) & {q for ids in custom.roles(s).values() for q in ids})
        for target in ("all", "coat"):
            r, _ = edit.apply(s, [{"op": "colour", "target": target, "colour": "#7a5a3c"}], validate=False)
            self.assertEqual({p["id"]: p["colour"] for p in r["parts"] if p["id"] in worn}, dict.fromkeys(worn, "gold"))
            self.assertNotEqual(next(p for p in r["parts"] if p["id"] == "head")["colour"],
                                next(p for p in s["parts"] if p["id"] == "head")["colour"])


class TestInnerEar(unittest.TestCase):
    def test_inner_zone_follows_the_ear_and_keeps_a_rim(self):
        toy = Toy(CAT)
        for name in ("ear_L", "ear_R"):
            ch = toy.chart(toy.inst[name])
            rows = [sum(c == "pink" for c in r) for r in ch]
            self.assertEqual(rows[0], 0)                    # the tip stays in the ear colour
            self.assertGreater(max(rows), 2)
            for r, k in zip(ch, rows):
                self.assertLess(k, len(r) / 2)              # never the whole front half: a rim is left
            self.assertGreaterEqual(rows[-1], rows[2])       # wider toward the base, like the ear

    def test_preset_inner_key(self):
        from .presets import expand
        s = {"parts": [{"id": "ear", "preset": "ear", "kind": "pointed", "inner": "pink"}], "assembly": []}
        p = expand(s)["parts"][0]
        self.assertEqual(p["colours"][0], {"inner": True, "colour": "pink"})
        self.assertNotIn("inner", p)


class TestSpots(unittest.TestCase):
    def test_spot_under_left_eye(self):
        s, rep = edit.apply(DOG, [{"op": "spot", "near": "eye_L", "place": "under", "colour": "#3a2a20"}])
        cname = next(k for k, v in s["colours"].items() if v == "#3a2a20")
        toy = Toy(s)
        pts = np.concatenate([stitches(toy, n, cname) for n in toy.inst])
        self.assertGreater(len(pts), 3)
        eye = next(f for f in s["face"] if f["type"] == "safety_eye")
        E, _ = toy.inst["head"].point(eye["at"]["round"], eye["at"]["az"])     # the toy's left eye (+X)
        c = pts.mean(0)
        self.assertGreater(c[0], 0)                       # on the toy's left
        self.assertLess(c[1], E[1])                       # below the eye
        self.assertLess(np.linalg.norm(c - E), 25)

    def test_spot_is_pruned_to_the_pieces_it_reaches(self):
        s, _ = edit.apply(DOG, [{"op": "spot", "near": "eye_R", "place": "around", "colour": "black"}],
                          validate=False)
        holders = [p["id"] for p in s["parts"] if any("patch" in z for z in p.get("colours", []))]
        self.assertIn("head", holders)
        self.assertNotIn("tail", holders)
        self.assertNotIn("_pending_prune", s)

    def test_spot_off_the_toy_fails(self):
        with self.assertRaises(edit.EditError):
            edit.apply(DOG, [{"op": "spot", "near": "eye_L", "colour": "black", "offset_mm": [400, 0]}],
                       validate=False)

    def test_spot_between_the_stitches_is_embroidered(self):
        # (it was refused: too small for a stitch of the patch to fall in it, "land on no piece")
        s, _ = edit.apply(DOG, [{"op": "spot", "near": "eye_L", "place": "under", "colour": "black",
                                 "size_mm": [2.0, 1.5]}], validate=False)
        self.assertFalse([z for p in s["parts"] for z in p.get("colours", []) if "patch" in z])
        spot = next(f for f in s["face"] if str(f.get("id", "")).startswith("spot"))
        self.assertEqual((spot["type"], spot["on"], spot["colour"]), ("satin", "head", "black"))
        self.assertEqual((spot["width_mm"], spot["height_mm"]), (2.0, 1.5))
        eye = next(f for f in s["face"] if f["type"] == "safety_eye")
        at = [Toy(s).inst["head"].point(f["at"]["round"], f["at"]["az"])[0] for f in (eye, spot)]
        self.assertTrue(0 < at[0][1] - at[1][1] < 12 and abs(at[0][0] - at[1][0]) < 3)

    def test_satin_spot(self):
        s, _ = edit.apply(DOG, [{"op": "marking", "kind": "eyebrows", "colour": "#a8642e"}], validate=False)
        sat = [f for f in s["face"] if f["type"] == "satin" and str(f.get("id", "")).startswith("spot")]
        self.assertEqual(len(sat), 2)                    # one embroidered brow over each eye
        self.assertEqual(sorted(np.sign(f["at"]["az"]) for f in sat), [-1.0, 1.0])

    def test_pattern_lists_the_spot(self):
        s, _ = edit.apply(DOG, [{"op": "spot", "on": "body", "where": "back", "colour": "black",
                                 "size_mm": [24, 20]}])
        toy = Toy(s)
        ch = toy.chart(toy.inst["body"])
        self.assertTrue(any("black" in r for r in ch))


class TestOps(unittest.TestCase):
    def test_colour_all_and_coat(self):
        s, _ = edit.apply(DOG, [{"op": "colour", "target": "all", "colour": "#f2efe9"},
                                {"op": "colour", "target": "ears", "colour": "black"}], validate=False)
        cols = {p["id"]: p.get("colour") for p in s["parts"]}
        self.assertEqual(cols["ear"], "black")
        self.assertEqual(cols["head"], cols["body"])
        self.assertIn(cols["head"], s["colours"])
        self.assertIn(cols["head"], s.get("colour_names_ru", {}).keys() | {"white"})

    def test_hex_colour_reused_and_named(self):
        s, _ = edit.apply(DOG, [{"op": "colour", "target": "tail", "colour": "#c9a06b"}], validate=False)
        # nearly the coat's own fawn: the same yarn, no new colour
        self.assertEqual(next(p for p in s["parts"] if p["id"] == "tail")["colour"], "fawn")

    def test_markings_build(self):
        ops = [{"op": "colour", "target": "all", "colour": "#2b2726"},
               {"op": "marking", "kind": "tan_points", "colour": "#a8642e"},
               {"op": "marking", "kind": "socks", "colour": "#a8642e", "amount": 0.3},
               {"op": "marking", "kind": "chest", "colour": "white"},
               {"op": "marking", "kind": "tail_tip", "colour": "white"},
               {"op": "marking", "kind": "collar", "colour": "red"},
               {"op": "eyes", "colour": "amber"}, {"op": "nose", "colour": "pink"}]
        s, rep = edit.apply(DOG, ops)
        self.assertIsInstance(rep["flags"], list)

    def test_ear_kinds(self):
        for kind in ("pointed", "round", "long", "folded"):
            s, _ = edit.apply(DOG, [{"op": "ears", "kind": kind, "inner": "pink"}])
            self.assertEqual(custom.ear_kind(s, "ear"), kind)
            ear = next(p for p in s["parts"] if p["id"] == "ear")
            self.assertTrue(any(z.get("inner") for z in ear.get("colours", [])))
        s, _ = edit.apply(DOG, [{"op": "ears", "kind": "floppy", "size": 1.0}], validate=False)
        self.assertEqual(next(p for p in s["parts"] if p["id"] == "ear")["rounds"],
                         next(p for p in DOG["parts"] if p["id"] == "ear")["rounds"])   # already floppy: kept

    def test_tail_and_shape(self):
        from .rounds import counts
        s, _ = edit.apply(DOG, [{"op": "tail", "kind": "curled"}, {"op": "shape", "target": "legs", "length": 0.7}])
        leg0 = len(counts(next(p for p in DOG["parts"] if p["id"] == "front_leg")["rounds"]))
        leg1 = len(counts(next(p for p in s["parts"] if p["id"] == "front_leg")["rounds"]))
        self.assertLess(leg1, leg0)
        self.assertGreater(abs(next(p for p in s["parts"] if p["id"] == "tail")["bend"]["deg"]), 150)

    def test_marks_on_toys_that_lie(self):
        from . import coats, starter
        from .rounds import counts

        def marked(animal, style, **op):
            spec = edit.apply(starter.make(animal, style)["spec"], [op], validate=False)[0]
            return spec, next(p for p in spec["parts"] if p["id"] == "body")

        # stripes go over the back, which is on top, and stop behind the head; a cushion that is all face has none
        spec, body = marked("dog", "loaf", op="marking", kind="stripes", colour="#8a5a34")
        rounds = [z for z in body["colours"] if z.get("id") == "stripes"]
        self.assertTrue(rounds)
        for z in rounds:
            self.assertEqual(z["az"], [-110, 110])
        for animal in ("dog", "cat"):
            body = marked(animal, "flatface", op="marking", kind="stripes", colour="#8a5a34")[1]
            self.assertFalse([z for z in body.get("colours", []) if z.get("id") == "stripes"], animal)
        # the colour of the head ends a little behind the eyes (it went over the whole loaf)
        for animal, style in (("dog", "loaf"), ("cat", "sprawl")):
            spec, body = marked(animal, style, op="colour", target="head", colour="#8a5a34")
            head = next(z for z in body["colours"] if z.get("id") == "head")["rounds"]
            eye = coats.eye_items(spec)[0]["at"]["round"]
            self.assertEqual(head[1], len(counts(body["rounds"])))
            self.assertTrue(3 <= eye - head[0] <= 7, (head, eye))

    def test_a_collar_is_the_rounds_at_the_neck(self):
        """(it was a cord laid round the end of the body, half in the head)"""
        from . import starter
        from .rounds import counts
        for style, at_end in (("chibi", True), ("classic", True), ("inobject", False)):
            with self.subTest(style=style):
                spec = edit.apply(starter.make("cat", style)["spec"], [
                    {"op": "marking", "kind": "collar", "colour": "white"}], validate=False)[0]
                body = next(p for p in spec["parts"] if p["id"] == "body")
                first, last = next(z for z in body["colours"] if z.get("id") == "collar")["rounds"]
                self.assertEqual((first, last)[at_end], len(counts(body["rounds"])) if at_end else 1)
                self.assertEqual(last - first, 2)
        for style, why in (("sleepy", "asleep lies on its neck"), ("mochi", "in one piece has no neck")):
            with self.assertRaisesRegex(edit.EditError, why):
                edit.apply(starter.make("cat", style)["spec"], [{"op": "marking", "kind": "collar", "colour": "white"}])

    def test_hair_in_the_yarn_of_the_coat_takes_its_new_colour(self):
        """(a brown owl kept the yellow tuft of the chick it was made from)"""
        from . import starter
        spec = starter.make("chick", "weighted")["spec"]
        coat = next(p for p in spec["parts"] if p["id"] == "body")["colour"]
        self.assertEqual([f.get("colours") or [f.get("colour")] for f in spec["face"] if f["type"] == "fringe"], [[coat]])
        new = edit.apply(spec, [{"op": "colour", "target": "all", "colour": "#7a5a3c"}], validate=False)[0]
        coat = next(p for p in new["parts"] if p["id"] == "body")["colour"]
        self.assertEqual([f["colours"] for f in new["face"] if f["type"] == "fringe"], [[coat]])

    def test_a_stub_grows_into_a_plume(self):
        from . import starter
        from .rounds import counts
        long, plume = (counts(next(p for p in edit.apply(starter.make("bear", "chibi")["spec"], [
            {"op": "tail", "kind": kind, "add": True}], validate=False)[0]["parts"] if p["id"] == "tail")["rounds"])
            for kind in ("long", "plume"))
        self.assertGreater(len(plume), 12)
        self.assertGreater(max(plume), max(long) + 2)

    def test_a_curl_is_straightened_and_a_tail_round_a_sleeper_is_not(self):
        from . import starter

        def tail(s):
            return next(p for p in s["parts"] if p["id"] == "tail")
        asleep = starter.make("cat", "sleepy")["spec"]
        curled = edit.apply(DOG, [{"op": "tail", "kind": "curled"}])[0]
        tail(curled)["bend"]["over"] = 14.0                 # a wide curl, turned over most of the tail
        for kind, bend in (("up", 0), ("straight", 0), ("long", 55)):
            with self.subTest(kind=kind):
                up = edit.apply(curled, [{"op": "tail", "kind": kind}])[0]
                self.assertEqual(tail(up).get("bend", {}).get("deg", 0), bend)
                still = edit.apply(asleep, [{"op": "tail", "kind": kind}])[0]
                self.assertEqual(tail(still)["bend"]["deg"], tail(asleep)["bend"]["deg"])

    def test_a_tail_at_the_side_stays_in_sight_and_a_stub_goes_to_the_middle(self):
        from . import starter
        from .toy import Toy

        def seam(style, kind):
            spec = edit.apply(starter.make("dog", style)["spec"], [{"op": "tail", "kind": kind}], validate=False)[0]
            self.assertFalse([f for f in Toy(spec).flags if "tail" in f])
            return next(e for e in spec["assembly"] if e["part"] == "tail")
        for style in ("chibi", "loaf"):
            for kind in ("up", "long", "straight"):
                with self.subTest(style=style, kind=kind):
                    e = seam(style, kind)
                    self.assertGreater(e["dir"][0], abs(e["dir"][2]))      # out to the side more than back: the front shows it
                    self.assertLess(e["at"]["az"], 170)
        for kind in ("stub", "bob"):
            with self.subTest(kind=kind):
                self.assertEqual(seam("chibi", kind)["at"]["az"], 180)
                self.assertEqual(seam("loaf", kind)["at"], {"round": "start"})

    def test_width(self):
        from .rounds import counts
        s, _ = edit.apply(DOG, [{"op": "shape", "target": "tail", "width": 1.5}])
        a = counts(next(p for p in DOG["parts"] if p["id"] == "tail")["rounds"])
        b = counts(next(p for p in s["parts"] if p["id"] == "tail")["rounds"])
        self.assertEqual(len(a), len(b))
        self.assertGreater(max(b), max(a))

    def test_unknown_things_fail_cleanly(self):
        for op in ({"op": "marking", "kind": "zebra", "colour": "black"},
                   {"op": "colour", "target": "wings", "colour": "black"},
                   {"op": "colour", "target": "ears", "colour": "blurple"},
                   {"op": "ears", "kind": "antlers"}):
            with self.assertRaises(edit.EditError):
                edit.apply(DOG, [op], validate=False)


class TestPetLLM(unittest.TestCase):
    def test_messages_have_the_photo_and_the_ops_reference(self):
        from . import pet_llm
        photo = HERE.parent.parent / "Examples" / "_pets" / "photos" / "corgi.png"
        if not photo.exists():
            self.skipTest("no example photo")
        system, msgs = pet_llm.build_messages(DOG, photo, "пятно под левым глазом")
        self.assertIn('"op": "spot"', system[0]["text"])
        self.assertEqual(msgs[0]["content"][0]["type"], "image")
        self.assertIn("owner_notes", msgs[0]["content"][1]["text"])

    def test_fake_model_round_trip(self):
        from . import pet_llm

        class Block:
            type = "text"
            def __init__(self, t): self.text = t

        class Resp:
            stop_reason = "end_turn"
            def __init__(self, t): self.content = [Block(t)]

        answers = [json.dumps({"seen": "x", "explanation": "y", "ops_json": json.dumps(
                       [{"op": "ears", "kind": "antlers"}])}),
                   json.dumps({"seen": "corgi", "explanation": "ok", "ops_json": json.dumps(
                       [{"op": "colour", "target": "all", "colour": "#d2782f"},
                        {"op": "ears", "kind": "pointed", "inner": "#f1d9c6"}])})]

        class Msgs:
            def create(self, **kw):
                return Resp(answers.pop(0))

        class Beta:
            messages = Msgs()

        class Client:
            beta = Beta()

        photo = HERE.parent.parent / "Examples" / "_pets" / "photos" / "corgi.png"
        if not photo.exists():
            self.skipTest("no example photo")
        try:
            import anthropic  # noqa: F401
        except ImportError:
            self.skipTest("anthropic not installed")
        res = pet_llm.photo_to_ops(DOG, photo, client=Client())
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(custom.ear_kind(res["spec"], "ear"), "pointed")


if __name__ == "__main__":
    unittest.main()
