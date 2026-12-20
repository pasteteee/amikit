"""Lop ears written without a seat (ears kind floppy on a rabbit, a preset lop ear with no `at`) are sewn high on the
crown (presets.LOP_AT), not at the head's last round, where they hung from the neck to the floor."""
import copy
import unittest

from amikit import custom, presets, starter
from amikit.rounds import counts
from amikit.toy import Toy


def _head_rounds(spec):
    return len(counts(next(p for p in spec["parts"] if p["id"] == "head")["rounds"]))


def _ear_entry(spec):
    return next(e for e in spec["assembly"] if e.get("part") == "ear")


class TestLopSeat(unittest.TestCase):
    def test_floppy_rabbit_ears_are_sewn_on_the_crown(self):
        for style in ("chibi", "classic", "realistic"):
            with self.subTest(style=style):
                s = starter.make("bunny", style)["spec"]
                s.pop("starter", None)
                custom.op_ears(s, {"kind": "floppy"})
                out = presets.expand(s)
                e = _ear_entry(out)
                self.assertEqual(e["at"]["az"], presets.LOP_AT[1])
                self.assertLessEqual(e["at"]["round"], 0.3 * _head_rounds(out))
                toy = Toy(out)
                meshes = toy.build(ku=3, kv=2)
                eye = next(f for f in out["face"] if f.get("type") in ("safety_eye", "eye") and "at" in f)
                eye_y = custom._world(out, eye["on"], eye["at"])[1]
                ears = [m for m in meshes if m["name"].split("@")[0].startswith("ear")]
                self.assertTrue(ears)
                # the seam is above the eyes and the ear ends well clear of the floor
                self.assertGreater(max(float(m["V"][:, 1].max()) for m in ears), eye_y)
                floor = min(float(m["V"][:, 1].min()) for m in meshes)
                self.assertGreater(min(float(m["V"][:, 1].min()) for m in ears), floor + 0.1 * (eye_y - floor))

    def test_a_written_seat_is_kept(self):
        s = starter.make("bunny", "classic")["spec"]
        s.pop("starter", None)
        custom.op_ears(s, {"kind": "floppy"})
        _ear_entry(s)["at"] = {"round": 3.0, "az": 30}
        out = presets.expand(copy.deepcopy(s))
        self.assertEqual(_ear_entry(out)["at"], {"round": 3.0, "az": 30})


if __name__ == "__main__":
    unittest.main()
