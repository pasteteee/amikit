"""v6 living eyes: a deep black bead with one crisp catchlight, as the concept pictures show safety eyes.

    python -m pytest amikit/test_eyes.py -q
"""
import copy
import unittest

import numpy as np

from . import toy as toy_mod
from .toy import Toy, hex_rgb

SPEC = {
    "name": "eyes", "yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9},
    "colours": {"main": "#d9822f", "iris": "#855233"},
    "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 12"], "colour": "main",
               "end": "closed", "stuff": "firm"}],
    "assembly": [{"part": "head", "axis": [0, 1, 0]}],
    "face": [{"id": "eye", "type": "safety_eye", "on": "head", "at": {"round": 11, "az": 26}, "size_mm": 13,
              "mirror": True, "highlight": True, "iris": "iris"}],
}


def _eyes(spec):
    return [p for p in Toy(copy.deepcopy(spec)).build(ku=2, kv=2) if p["name"].startswith("eye@")]


class LivingEyes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eyes = _eyes(SPEC)

    def test_one_round_catchlight_at_the_same_spot_in_both_eyes(self):
        self.assertEqual(len(self.eyes), 2)
        offs = []
        for p in self.eyes:
            n_d = p["EYE"]["n_dome"]
            glint = p["V"][n_d:]
            self.assertEqual(len(glint), len(toy_mod.sphere(20, 12)["V"]), "exactly one catchlight per eye")
            dome = p["V"][:n_d][p["EYE"]["rho"] <= 1.0]
            c, r = dome.mean(0), np.ptp(dome[:, 1]) / 2
            g = glint.mean(0)
            offs.append(((g - c)[:2] / r))
            ext = np.ptp(glint, axis=0)
            self.assertLess(abs(ext[0] - ext[1]) / max(ext[:2]), 0.25, "the catchlight is a round dot, not an oval")
        # both catchlights up and to the SAME side (not mirrored toward the nose), within a tenth of the radius
        self.assertGreater(offs[0][1], 0.2)
        self.assertGreater(offs[1][1], 0.2)
        self.assertLess(float(np.abs(offs[0] - offs[1]).max()), 0.12, f"catchlights differ: {offs}")

    def test_measured_catchlights_where_the_concept_shows_them(self):
        """`glint_at` (the concept's catchlights, eye radii, for the viewer-left eye) replaces the default dot:
        two spots, the big one up and toward the face's middle; `glint_mirror` puts the right eye's toward the
        middle too."""
        spec = copy.deepcopy(SPEC)
        spec["face"][0].update({"glint_at": [[0.3, 0.35, 0.22], [-0.35, -0.3, 0.08]], "glint_mirror": True})
        eyes = _eyes(spec)
        self.assertEqual(len(eyes), 2)
        xs = []
        for p in eyes:
            n_d = p["EYE"]["n_dome"]
            dome = p["V"][:n_d][p["EYE"]["rho"] <= 1.0]
            c, r = dome.mean(0), np.ptp(dome[:, 1]) / 2
            glints = p["V"][n_d:]
            self.assertEqual(len(glints) % 2, 0)                         # two spots of the same mesh
            half = len(glints) // 2
            big, small = glints[:half], glints[half:]
            self.assertGreater(np.ptp(big[:, 0]), 1.8 * np.ptp(small[:, 0]))
            gb = (big.mean(0) - c)[:2] / r
            self.assertGreater(gb[1], 0.2)
            xs.append((float(c[0]), float(gb[0])))
        (cl, gl_), (cr, gr) = sorted(xs)
        self.assertGreater(gl_, 0.1)                 # the viewer-left eye: toward the middle (+x)
        self.assertLess(gr, -0.1)                    # the viewer-right eye: mirrored, toward the middle (-x)

    def test_glint_spots_stay_on_the_lens(self):
        self.assertAlmostEqual(toy_mod.glint_spots([[2.0, 0.0, 0.3]], True, False)[0][0], 0.65)
        self.assertEqual(toy_mod.glint_spots(None, True, True), [])
        self.assertEqual(toy_mod.glint_spots([[0.2, 0.3, 0.2]], True, True)[0][0], -0.2)
        self.assertEqual(toy_mod.glint_spots([[0.2, 0.3, 0.2]], False, True)[0][0], 0.2)

    def test_pupil_is_centred_not_pulled_to_the_nose(self):
        for p in self.eyes:
            n_d = p["EYE"]["n_dome"]
            uv = p["UV"][:n_d]
            front = p["EYE"]["rho"] <= 1.0
            centre = uv[front][np.argmin(np.hypot(*uv[front].T))]          # (the pupil's centre on the dome)
            k = int(np.nonzero(front)[0][np.argmin(np.hypot(*uv[front].T))])
            self.assertLess(p["EYE"]["rho"][k], 0.16, "the pupil's centre sits near the middle of the bead")
            self.assertLess(float(np.hypot(*centre)), 0.05)

    def test_iris_ring_is_dark_glass(self):
        iris = np.asarray(hex_rgb("#855233"), float)
        for p in self.eyes:
            n_d = p["EYE"]["n_dome"]
            col = p["C"][:n_d]
            ring = np.abs(col - np.asarray(hex_rgb("#151313"))[None]).sum(1) > 0.02
            self.assertTrue(ring.any())
            lum = col[ring] @ [0.3, 0.59, 0.11]
            self.assertLess(float(lum.max()), float(iris @ [0.3, 0.59, 0.11]) * 1.001,
                            "the ring never glows brighter than its yarn-card colour")
        self.assertGreaterEqual(toy_mod.EYE_PUPIL, 0.75)

    def test_rendered_pupil_is_deep_black_with_a_white_catchlight(self):
        try:
            from .render import Renderer
            r = Renderer(size=256, ssaa=2)
        except Exception as ex:  # noqa: BLE001 - no GL context on this machine
            self.skipTest(f"no OpenGL context: {ex}")
        t = Toy(copy.deepcopy(SPEC))
        parts = t.build(ku=2, kv=2)
        r.set_scene(parts, ao_dirs=8)
        eye = next(p for p in parts if p["name"].startswith("eye@"))
        n_d = eye["EYE"]["n_dome"]
        c = eye["V"][:n_d].mean(0)
        im = np.asarray(r.render(0.0, target=c, radius=9.0).convert("RGB")).astype(float)
        r.release()
        lum = im @ [0.3, 0.59, 0.11]
        mid = lum[118:138, 118:138]
        self.assertLess(float(np.median(mid)), 30.0, "the pupil's middle is deep black (no grey veil over the lens)")
        self.assertGreater(float(lum[60:128].max()), 245.0, "a pure white catchlight in the upper half")



class EyeWhiteAndGlints(unittest.TestCase):
    """The eye the concept shows: a white felt disc under the bead and a second catchlight, as parts of the eye."""

    def _spec(self, **kw):
        s = copy.deepcopy(SPEC)
        s["face"][0].pop("iris")
        s["face"][0].update(kw)
        return s

    def _parts(self, spec):
        return Toy(copy.deepcopy(spec)).build(ku=2, kv=2)

    def test_white_is_a_felt_disc_under_the_bead_shifted_outward_on_both_eyes(self):
        parts = self._parts(self._spec(white_mm=15.0, white_at=[1.0, -0.5]))
        eyes = [p for p in parts if p["name"].startswith("eye@")]
        whites = [p for p in parts if p["name"].startswith("felt@")]
        plain = _eyes(self._spec())
        self.assertEqual(len(whites), 2)
        for p, q, w in zip(eyes, plain, whites):
            self.assertEqual(len(p["V"]), len(q["V"]), "the bead is the same with and without the white")
            self.assertEqual(w["mat"], toy_mod.MAT["felt"])
            W = w["V"]
            dome = p["V"][:p["EYE"]["n_dome"]][p["EYE"]["rho"] <= 1.0]
            c = dome.mean(0)
            self.assertAlmostEqual(float(np.ptp(W[:, 1])), 15.0, delta=1.2)
            # shifted away from the toy's middle line (x = 0) on each side, and down
            self.assertGreater(abs(W.mean(0)[0]), abs(c[0]) + 0.3)
            self.assertLess(W.mean(0)[1], c[1])

    def test_white_is_not_tagged_as_the_eye(self):
        parts = self._parts(self._spec(white_mm=13.0, white_at=[1.2, 0.0]))
        w = [p for p in parts if p["name"].startswith("felt@")]
        self.assertEqual(len(w), 2, "a disc smaller than the bead still shows where it is shifted to")
        self.assertEqual(w[0]["face_item"]["type"], "felt")
        self.assertEqual(w[0]["face_item"]["role"], "white")

    def test_second_catchlight(self):
        one, two = _eyes(self._spec())[0], _eyes(self._spec(glints=2))[0]
        n = len(toy_mod.sphere(20, 12)["V"])
        self.assertEqual(len(two["V"]) - len(one["V"]), n)

    def test_pattern_names_the_white_and_reads_it_back(self):
        import tempfile
        from pathlib import Path
        from .pattern_text import write_patterns
        from .reverse import to_spec
        spec = self._spec(white_mm=15.0, white_at=[1.0, -0.5], glints=2)
        t = Toy(copy.deepcopy(spec))
        self.assertFalse([f for f in t.flags if "unknown key" in f], t.flags)
        with tempfile.TemporaryDirectory() as d:
            write_patterns(t, Path(d))
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        self.assertIn("white felt disc 15 mm under the eye", en)
        self.assertIn("White felt for the eye whites: 2", en)
        self.assertIn("кружок белого фетра 15 мм под глазком", ru)
        self.assertIn("Белый фетр для белков: 2 кружка", ru)
        back, _ = to_spec(en, name="eyes")
        eye = next(f for f in back["face"] if f["type"] == "safety_eye")
        self.assertEqual(eye["white_mm"], 15.0)
        self.assertEqual(eye["white_at"], [1.0, -0.5])
        self.assertEqual(eye["glints"], 2)

    def test_white_renders_white_beside_the_bead(self):
        try:
            from .render import Renderer
            r = Renderer(size=256, ssaa=2)
        except Exception as ex:  # noqa: BLE001 - no GL context on this machine
            self.skipTest(f"no OpenGL context: {ex}")
        parts = Toy(self._spec(white_mm=16.0, white_at=[0.0, 0.0])).build(ku=2, kv=2)
        r.set_scene(parts, ao_dirs=8)
        eye = next(p for p in parts if p["name"].startswith("eye@"))
        c = eye["V"][:eye["EYE"]["n_dome"]].mean(0)
        im = np.asarray(r.render(0.0, target=c, radius=12.0).convert("RGB")).astype(float)
        r.release()
        white = (im.min(axis=2) > 200) & (np.ptp(im, axis=2) < 25)
        self.assertGreater(white.mean(), 0.01, "a white edge shows round the bead")


if __name__ == "__main__":
    unittest.main()


def test_half_moon_satin_is_widest_at_its_top():
    satin_half = toy_mod.satin_half
    top, mid, low = satin_half("half_moon", 0.15), satin_half("half_moon", 0.5), satin_half("half_moon", 0.95)
    assert top > mid > low > 0.0
    assert top > 0.95
