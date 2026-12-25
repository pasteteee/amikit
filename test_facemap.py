"""The face as a flat sheet (facemap.Face): the same drawing lands on the same place of any construction."""
import unittest

import numpy as np

from amikit import coats, facemap, starter
from amikit.toy import Toy

# worked from the crown, from the base (one piece), lying nose first, from the middle of the face, very big stitches
STYLES = ("chibi", "mochi", "loaf", "flatface", "weighted")


class FaceSheet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faces = {}
        for style in STYLES:
            spec = starter.make("cat", style)["spec"]
            face = facemap.Face(spec)
            cls.faces[style] = face, next(i for i in Toy(spec).inst.values() if i.p.id == face.host)

    def _world(self, style, x, y):
        face, inst = self.faces[style]
        r, az = face.places([(x * face.u, y * face.u)])[0]
        return np.asarray(inst.point(r, az)[0])

    def test_one_unit_to_the_side_is_the_eye(self):
        for style, (face, inst) in self.faces.items():
            with self.subTest(style=style):
                _, r, az = coats._on_face(face.spec, coats.eye_items(face.spec)[0])
                for side in (1.0, -1.0):
                    eye = np.asarray(inst.point(r, side * az)[0])
                    self.assertLess(np.linalg.norm(self._world(style, side, 0.0) - eye), 0.3 * face.u)

    def test_left_is_the_toys_left_and_y_runs_down(self):
        for style in self.faces:
            with self.subTest(style=style):
                self.assertGreater(self._world(style, 0.8, 0.0)[0], 0.0)
                self.assertLess(self._world(style, -0.8, 0.0)[0], 0.0)
                self.assertGreater(self._world(style, 0.0, -0.6)[1], self._world(style, 0.0, 0.6)[1])
                self.assertAlmostEqual(self._world(style, 0.0, 0.5)[0], 0.0, delta=2.5)

    def test_a_place_in_space_is_found_on_the_sheet(self):
        """(looked for on every fourth line of a grid, then on the lines round the best of those)"""
        for style, (face, _) in self.faces.items():
            for x, y in ((0.9, -0.8), (-1.3, -1.5), (0.3, 0.5), (1.6, -0.2)):
                with self.subTest(style=style, at=(x, y)):
                    P = self._world(style, x, y)
                    found = face._walk(*(np.array([v]) for v in face._where(P)))[0]
                    self.assertLess(np.linalg.norm(found - P), 2.6)

    def test_the_nose_is_between_the_eyes_and_the_mouth(self):
        for style, (face, _) in self.faces.items():
            with self.subTest(style=style):
                self.assertGreater(face.nose, 0.0)
                self.assertGreater(face.mouth, face.nose)
                self.assertGreater(face.d, 1.0)

    def test_an_area_is_even_and_covers_what_it_goes_round(self):
        for style in STYLES:
            with self.subTest(style=style):
                spec = starter.make("cat", style)["spec"]
                face = facemap.Face(spec)
                spec["colours"]["mark"] = "#123456"
                face.paint("mark", "mark", [(0.0, -0.7), (1.6, -0.6), (1.6, 0.6), (0.0, 0.7)])
                face.done()
                toy = Toy(spec)
                inst = next(i for i in toy.inst.values() if i.p.id == face.host)
                mesh = next(m for m in toy.build(ku=4, kv=3) if m["name"] == inst.name)
                painted = np.abs(mesh["CB"] - toy.colours["mark"]).max(axis=1) < 0.03       # (under the blush)
                V = mesh["V"] - [0, toy.ground_shift, 0]
                share = float(np.mean(V[painted][:, 0] > 0.0))
                self.assertAlmostEqual(share, 0.5, delta=0.12)
                for x, y, inside in ((1.3, 0.2, True), (-1.3, 0.2, True), (1.3, -1.1, False), (2.1, 0.2, False)):
                    r, az = face.places([(x * face.u, y * face.u)])[0]
                    near = np.argmin(np.linalg.norm(V - inst.point(r, az)[0], axis=1))
                    self.assertEqual(bool(painted[near]), inside, (x, y))

    def test_drawn_again_it_replaces_itself(self):
        spec = starter.make("cat", "chibi")["spec"]
        for _ in range(2):
            face = facemap.Face(spec)
            face.paint("mark", "white", [(0.3, 0.0), (0.9, 0.0), (0.6, 0.5)])
            face.done()
        self.assertEqual(sum(z.get("id") == "mark" for z in face.part["colours"]), 2)       # (a pair, once)

    def test_a_fixed_chart_is_left_alone(self):
        spec = starter.make("cat", "chibi")["spec"]
        host = coats.face_frame(spec)[0]
        part = next(p for p in spec["parts"] if p["id"] == host)
        part["colours"] = [{"runs": {"3": [["white", 6]]}}]
        with self.assertRaises(ValueError):
            facemap.Face(spec)


if __name__ == "__main__":
    unittest.main()
