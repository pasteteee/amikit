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
            self.assertLess(float(lum.max()), float(iris @ [0.3, 0.59, 0.11]) * 0.75,
                            "the ring never glows brighter than three quarters of its yarn-card colour")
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


if __name__ == "__main__":
    unittest.main()
