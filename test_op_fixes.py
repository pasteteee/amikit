"""Customisation op fixes found while generating breeds (ears, cord tails, noses, a clean coat)."""
import unittest

from amikit import custom, edit, presets, starter
from amikit.rounds import counts


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


class TestEarSizes(unittest.TestCase):
    def test_scale_part_reaches_the_width_in_whole_steps(self):
        # a 5-stitch ring growing by 3 reaches 8, 11, 14 - never 12: x0.8 made a 16-round horn
        spec = starter.make("fox", "mini")["spec"]
        ear = _part(spec, "ear")
        for key in ("preset", "kind", "max", "inner"):
            ear.pop(key, None)
        ear["rounds"] = ["mr 5", "8", "11", "14", "even 1"]
        old = counts(ear["rounds"])
        for f in (0.8, 1.2):
            new, _ = edit.apply(spec, [{"op": "scale_part", "part": "ear", "factor": f}], validate=False)
            c = counts(_part(new, "ear")["rounds"])
            self.assertLessEqual(len(c), round(len(old) * f) + 2, c)
            self.assertEqual(max(c) < max(old), f < 1)

    def test_size_resizes_a_preset_ear(self):
        r = starter.make("fox", "chibi", ops=[{"op": "ears", "kind": "pointed", "size": 0.8}])
        self.assertFalse(r["skipped"], r["skipped"])
        base = presets.expand(starter.make("fox", "chibi")["spec"])
        self.assertLess(max(counts(_part(presets.expand(r["spec"]), "ear")["rounds"])),
                        max(counts(_part(base, "ear")["rounds"])))

    def test_round_ear_shrinks_on_a_small_toy(self):
        r = starter.make("cat", "mini", ops=[{"op": "ears", "kind": "round", "size": 0.5}])
        self.assertLessEqual(max(counts(_part(r["spec"], "ear")["rounds"])), 12)

    def test_length_under_three_is_a_factor(self):
        spec = starter.make("dog", "chibi")["spec"]
        runs = []
        for L in (0.8, 1.3):
            r = starter.make("dog", "chibi", ops=[{"op": "ears", "kind": "floppy", "length": L}])
            steps = _part(r["spec"], "ear")["rounds"]
            runs.append(max(int(s.split()[1]) for s in steps if s.startswith("even ")))
            self.assertGreater(len(counts(steps)), 6)
        self.assertLess(runs[0], runs[1])
        cat = starter.make("cat", "chibi", ops=[{"op": "ears", "kind": "floppy", "length": 1.2}])
        self.assertGreater(len(counts(_part(cat["spec"], "ear")["rounds"])), 6)
        self.assertIsNotNone(spec)


class TestTailsNosesCoat(unittest.TestCase):
    def test_cord_tail_takes_tail_ops(self):
        for kind, curl in (("curled", 540), ("straight", 0)):
            r = starter.make("pig", "chibi", ops=[{"op": "tail", "kind": kind, "length": 1.4}])
            self.assertFalse(r["skipped"], r["skipped"])
            cord = _part(r["spec"], "tail")["cord"]
            self.assertGreater(cord["length_mm"], 30)
            self.assertEqual(cord["curl_deg"] >= 540, curl >= 540)

    def test_nostrils_are_the_nose(self):
        for m in ("pig", "cow"):
            r = starter.make(m, "chibi", ops=[{"op": "nose", "colour": "brown", "size": 1.2}])
            self.assertFalse(r["skipped"], r["skipped"])
            n = [f for f in r["spec"]["face"] if str(f.get("id", "")).startswith("nostril")]
            self.assertTrue(n and all(f["colour"] == "brown" for f in n))

    def test_clean_coat_keeps_embroidered_features(self):
        for m, s in (("bear", "classic"), ("pig", "chibi"), ("cow", "chibi")):
            base = starter.make(m, s)["spec"]
            r = starter.make(m, s, ops=[{"op": "spot", "near": "eye_L", "place": "under", "colour": "black",
                                         "method": "satin"},
                                        {"op": "colour", "target": "all", "colour": "grey"}])
            face = r["spec"]["face"]
            self.assertFalse([f for f in face if str(f.get("id", "")).startswith("spot")])
            # (a preset's own coat spots go with the coat too - a farm cow starts spotted)
            kept = [f for f in base["face"] if not str(f.get("id", "")).startswith("spot")]
            self.assertEqual(sorted(f.get("type") for f in face), sorted(f.get("type") for f in kept))

    def test_clean_coat_keeps_the_ear_lining(self):
        # a pig mini's ear lining is a zone on the ear, not an inner_ear piece: `colour all` (the Large White
        # preset's first op) used to drop it with the markings
        s = starter.make("pig", "mini", breed=None)["spec"]
        ear = next(p for p in s["parts"] if custom.role_of(p["id"]) == "ear")
        ear.setdefault("colours", []).append({"inner": True, "colour": "main", "from": 2, "width": 0.5})
        ear["colours"].append({"rounds": [1, 2], "colour": "main", "id": "marking_tip"})
        custom.apply_op(s, {"op": "colour", "target": "all", "colour": "grey"})
        self.assertEqual([z.get("inner") for z in ear.get("colours", [])], [True] * len(ear.get("colours", [])))
        self.assertTrue(ear.get("colours"))


if __name__ == "__main__":
    unittest.main()
