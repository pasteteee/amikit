"""amikit.friendly: brows above the eyes (the toy's up, whichever end a piece starts from), cheeks below, brown
iris on black safety eyes; nothing doubled; the spec still builds."""
import json
import unittest
from pathlib import Path

import numpy as np

from .friendly import friendly_face
from .toy import Toy

HERE = Path(__file__).parent


class FriendlyFaceTests(unittest.TestCase):
    def _spec(self):
        return json.loads((HERE / "toys" / "fox.json").read_text(encoding="utf-8"))

    def test_adds_brows_blush_iris_once(self):
        s = friendly_face(self._spec())
        kinds = [(f["type"], f.get("role")) for f in s["face"]]
        self.assertEqual(kinds.count(("stitch", "brow")), 1)
        self.assertEqual(sum(1 for k, _ in kinds if k == "blush"), 1)
        eye = [f for f in s["face"] if f["type"] == "safety_eye"][0]
        self.assertEqual(eye["iris"], "eye_brown")
        again = friendly_face(s)
        self.assertEqual(len(again["face"]), len(s["face"]))

    def test_brows_above_and_cheeks_below_the_eye(self):
        s = friendly_face(self._spec())
        toy = Toy(s)
        inst = toy.inst["head"]
        eye = [f for f in s["face"] if f["type"] == "safety_eye"][0]
        brow = [f for f in s["face"] if f.get("role") == "brow"][0]
        cheek = [f for f in s["face"] if f["type"] == "blush"][0]
        y_eye = np.asarray(inst.point(eye["at"]["round"], eye["at"]["az"])[0])[1]
        r, a = brow["points"][2]
        y_brow = np.asarray(inst.point(r, a)[0])[1]
        y_cheek = np.asarray(inst.point(cheek["at"]["round"], cheek["at"]["az"])[0])[1]
        self.assertGreater(y_brow, y_eye)
        self.assertLess(y_cheek, y_eye)
        # middle of the brow arc is its highest point: relaxed, not worried
        ys = [np.asarray(inst.point(r_, a_)[0])[1] for r_, a_ in brow["points"]]
        self.assertEqual(int(np.argmax(ys)), 2)
        Toy(s).build(ku=3, kv=2)

    def test_off_switch(self):
        s = friendly_face(self._spec(), brows=False, blush=False, iris=False)
        self.assertEqual(len(s["face"]), len(self._spec()["face"]))


if __name__ == "__main__":
    unittest.main()
