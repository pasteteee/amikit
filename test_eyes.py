"""v6 living eyes: a deep black bead with one crisp catchlight, as the concept pictures show safety eyes.

    python -m pytest amikit/test_eyes.py -q
"""
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from . import starter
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
            self.assertLess(abs(ext[0] - ext[1]) / max(ext[:2]), 0.4, "the catchlight is a soft window, not a slit")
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

    def test_its_whole_circle_shows(self):
        """The bead lies on the stitches round its socket: seen along its own axis none of them comes over it. (Sunk
        deeper, its side at the nose was cut off, and the eyes looked half shut.)"""
        parts = Toy(copy.deepcopy(SPEC)).build(ku=4, kv=3)
        head = next(p["V"] for p in parts if p["name"] == "head")
        for p in (p for p in parts if p["name"].startswith("eye@")):
            rho = p["EYE"]["rho"]
            rim = p["V"][:p["EYE"]["n_dome"]][(rho > 0.97) & (rho <= 1.0)]
            c = rim.mean(0)
            axis = np.linalg.svd(rim - c)[2][2]
            axis *= np.sign(axis @ (c - head.mean(0)))
            up = (head - c) @ axis
            out = np.linalg.norm(head - c - up[:, None] * axis, axis=1) / np.linalg.norm(rim - c, axis=1).mean()
            near = (out < 0.98) & (up > -2.0)
            dome = 0.5 * 13 * toy_mod.EYE_DOME * (1.0 - out[near] ** toy_mod.EYE_SHOULDER) ** (1.0 / toy_mod.EYE_SHOULDER)
            self.assertLess(float((up[near] - dome).max()), 0.1, "yarn over the bead")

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
        self.assertLess(float(np.median(lum[72:100, 142:172])), 30.0, "the pupil is deep black (no grey veil over the lens)")
        self.assertLess(float(np.median(lum[145:175, 110:150])), 60.0, "... and hardly lighter where it mirrors the table")
        self.assertGreater(float(lum[60:128].max()), 230.0, "a white catchlight in the upper half")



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

    def test_a_white_under_the_middle_of_the_eye_is_called_centred(self):
        import tempfile
        from pathlib import Path
        from .pattern_text import write_patterns
        from .reverse import to_spec
        with tempfile.TemporaryDirectory() as d:
            write_patterns(Toy(self._spec(white_mm=15.0)), Path(d))
            en = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
            ru = (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8")
        self.assertIn("under the eye, on its post, centred", en)
        self.assertIn("надет на ножку, ровно по центру", ru)
        self.assertNotIn("shifted 0 mm", en)
        eye = next(f for f in to_spec(en, name="eyes")[0]["face"] if f["type"] == "safety_eye")
        self.assertEqual((eye["white_mm"], eye["white_at"]), (15.0, [0.0, 0.0]))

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


def _hidden(eye, host, reach=0.45, over=0.5):
    """The share of an eye's points behind the yarn for someone who looks at it from in front: a loop near the line of sight
    (within `reach` mm) stands more than `over` mm nearer."""
    front, V = cKDTree(host[:, :2]), eye
    behind = [any(host[near, 2] > p[2] + over) for p, near in zip(V, front.query_ball_point(V[:, :2], reach))]
    return float(np.mean(behind))


class EyesOnThread(unittest.TestCase):
    """Eyes worked in thread, and beads on top of a patch of thread."""

    def test_an_embroidered_eye_on_chunky_yarn_is_whole(self):
        """The next loop of the chunky yarn stood up in front of the eye and took a bite out of it."""
        for species in ("bear", "whale"):
            parts = Toy(starter.make(species, "weighted")["spec"]).build(ku=4, kv=3)
            threads = [m for m in parts if (m.get("face_item") or {}).get("role") == "eye"]
            for side in (1, -1):
                eye = np.concatenate([m["V"] for m in threads if side * m["V"][:, 0].mean() > 0])
                host = next(m for m in parts if m["name"] == threads[0]["face_item"]["on"])
                self.assertLess(_hidden(eye, host["V"]), 0.015, (species, side))

    def test_a_bead_on_an_embroidered_patch_is_whole(self):
        """A small panda's patches are thread: they came up through its eyes."""
        parts = Toy(starter.make("panda", "micro")["spec"]).build(ku=4, kv=3)
        patches = np.concatenate([m["V"] for m in parts if m["name"].startswith("satin@")])
        beads = [m for m in parts if m["name"].startswith("eye@")]
        self.assertEqual(len(beads), 2)
        for m in beads:
            dome = m["V"][:m["EYE"]["n_dome"]]
            c, r = dome.mean(0), 0.5 * np.ptp(dome[:, 1])
            under = patches[np.linalg.norm(patches[:, :2] - c[:2], axis=1) < 0.7 * r]
            self.assertGreater(len(under), 20)
            self.assertGreater(dome[:, 2].max(), np.percentile(under[:, 2], 95) + 0.3 * r)

    def test_a_bead_sits_higher_among_fat_loops(self):
        high = {}
        for fibre in ("cotton", "plush", "teddy"):
            spec = copy.deepcopy(SPEC)
            spec["yarn"]["fibre"] = fibre
            toy = Toy(spec)
            dome = next(m for m in toy.build(ku=2, kv=2) if m["name"].startswith("eye@"))
            rim = dome["V"][:dome["EYE"]["n_dome"]][np.abs(dome["EYE"]["rho"] - 1.0) < 0.02]
            high[fibre] = float(toy.inst["head"].signed_distance(rim)[0].mean())
        self.assertGreater(high["plush"], high["cotton"] + 0.2)
        self.assertGreater(high["teddy"], high["cotton"] + 0.2)

    def test_the_edge_of_a_felt_white_lies_on_the_loops(self):
        """Loops of the yarn stood in front of the lower edge of the felt under a dark cat's eyes."""
        for style in ("classic", "mochi"):
            parts = Toy(starter.make("cat", style, breed="havana_brown")["spec"]).build(ku=4, kv=3)
            felts = [m for m in parts if m["name"].startswith("felt@")]
            self.assertEqual(len(felts), 2, style)
            for m in felts:
                host = next(q for q in parts if q["name"] == m["name"].split("@")[1])["V"]
                x, _, z = m["V"].mean(0) - host.mean(0)
                facing = np.array([[z, 0, -x], [0, np.hypot(x, z), 0], [x, 0, z]]) / np.hypot(x, z)
                self.assertLess(_hidden(m["V"] @ facing.T, host @ facing.T, 0.35, 0.1), 0.004, style)


class RightSideOut(unittest.TestCase):
    """A model viewer draws only the outside of a surface. Inside out, a highlight had a black hole in its middle and
    white felt was as dark as the inside of a cup."""

    def test_highlights_and_felt_turn_their_outside_out(self):
        spec = copy.deepcopy(SPEC)
        spec["face"][0].update(white_mm=17.0, glints=2)
        spec["face"].append({"id": "mask", "type": "felt", "on": "head", "at": {"round": 14, "az": 34},
                             "size_mm": [24, 19], "rotate": 20, "shape": "teardrop", "mirror": True, "colour": "main"})
        parts = Toy(spec).build(ku=2, kv=2)
        middle = next(p for p in parts if p["name"] == "head")["V"].mean(0)
        felts = [p for p in parts if p["name"].startswith("felt@")]
        self.assertEqual(len(felts), 4, "two eye whites and two masks")
        for p in felts:
            a, b, c = (p["V"][p["F"][:, k]] for k in range(3))
            facing = np.cross(b - a, c - a)
            out = p["V"].mean(0) - middle
            self.assertGreater(float(facing.sum(0) @ out) / np.linalg.norm(out),
                               0.5 * float(np.linalg.norm(facing, axis=1).sum()), p["name"])
        eyes = [p for p in parts if p["name"].startswith("eye@")]
        self.assertEqual(len(eyes), 2)
        dot = len(toy_mod.sphere(20, 12)["V"])
        for p in eyes:
            n = p["EYE"]["n_dome"]
            for lo, hi in ((0, n), (n, n + dot), (n + dot, n + 2 * dot)):
                F = p["F"][((p["F"] >= lo) & (p["F"] < hi)).all(1)]
                self.assertGreater(len(F), 0)
                a, b, c = (p["V"][F[:, k]] - p["V"][lo:hi].mean(0) for k in range(3))
                self.assertGreater(float(np.einsum("ij,ij->", a, np.cross(b, c))), 0.0)


if __name__ == "__main__":
    unittest.main()
