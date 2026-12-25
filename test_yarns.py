"""The kinds of yarn and what is sewn on a toy: teddy curls and fur in the picture and the GLB, buttons, wooden and
metal rings, beads, a hat whose brim runs along its edge, pompoms.

    python -m unittest amikit.test_yarns
"""
from __future__ import annotations
import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import export, reverse, soft, starter, yarns
from .pattern_text import pattern_model, render_markdown
from .toy import LOOSE, MAT, Toy, vertex_normals

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
BEAR = {
    "name": "yarns", "yarn": YARN,
    "colours": {"main": "#b98458", "light": "#f0dfc4", "dark": "#33241c", "red": "#c8423b"},
    "parts": [
        {"id": "head", "rounds": ["mr 6", "inc 6 to 36", "even 7", "dec 6 to 12"], "colour": "main", "stuff": "firm"},
        {"id": "muzzle", "rounds": ["mr 6", "inc 6 to 18", "even 1"], "colour": "light", "end": "open", "stuff": "light"},
    ],
    "assembly": [
        {"part": "head", "axis": [0, 1, 0]},
        {"part": "muzzle", "on": "head", "at": {"round": 11, "az": 0}, "attach": "end"},
    ],
    "face": [{"type": "safety_eye", "on": "head", "at": {"round": 9, "az": 34}, "size_mm": 9, "mirror": True}],
}


def bear(yarn=None, parts=(), entries=(), face=(), **own):
    """The bear's head in a yarn, with more parts, entries and face items; own = {part id: its fibre}."""
    s = copy.deepcopy(BEAR)
    if yarn:
        s["yarn"]["fibre"] = yarn
    for p in s["parts"]:
        if p["id"] in own:
            p["fibre"] = own[p["id"]]
    s["parts"] += copy.deepcopy(list(parts))
    s["assembly"] += copy.deepcopy(list(entries))
    s["face"] += copy.deepcopy(list(face))
    return s


def meshes(toy, ku=4, kv=3):
    out = {}
    for m in toy.build(ku, kv):
        out.setdefault(m["name"], []).append(m)
    return out


def there_and_back(spec):
    """(the spec read back from the English pattern, its flags, the pattern in English and in Russian)"""
    model = pattern_model(Toy(spec))
    en, ru = render_markdown(model, "en"), render_markdown(model, "ru")
    return reverse.to_spec(en)[0], en, ru


def glb(parts, **kw):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.glb"
        export.to_glb(parts, str(path), **kw)
        data = path.read_bytes()
    return json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])


class Yarns(unittest.TestCase):
    def test_a_yarn_for_the_toy_and_another_for_a_piece(self):
        toy = Toy(bear("mohair", muzzle="cotton"))
        self.assertEqual(toy.flags, [])
        ms = meshes(toy)
        self.assertEqual((ms["head"][0]["yarn"], ms["muzzle"][0]["yarn"]), ("mohair", "cotton"))
        # the yarn changes the look only: the same rounds, the same size
        plain = meshes(Toy(bear()))
        np.testing.assert_allclose(ms["head"][0]["V"], plain["head"][0]["V"])

    def test_chenille_in_the_weight_is_plush(self):
        for yarn in ({"weight": "DK chenille"}, {"fibre": "plush"}):
            s = bear(muzzle="cotton")
            s["yarn"].update(yarn)
            ms = meshes(Toy(s))
            self.assertEqual(ms["head"][0]["yarn"], "plush")
            self.assertTrue(ms["head"][0].get("chenille"))
            self.assertFalse(ms["muzzle"][0].get("chenille"))

    def test_an_unknown_yarn_is_reported(self):
        flags = Toy(bear("velcro", muzzle="tin")).flags
        self.assertEqual(sum("is not a kind of yarn" in f for f in flags), 2)

    def test_every_kind_is_written_and_read_back(self):
        for kind in yarns.KINDS:
            own = "wool" if kind == "cotton" else "cotton"
            back, en, ru = there_and_back(bear(kind, muzzle=own))
            self.assertEqual(yarns.toy_yarn(back["yarn"]), kind)
            self.assertEqual({p["id"]: p.get("fibre") for p in back["parts"]}, {"head": None, "muzzle": own})
            self.assertIn(yarns.NAMES_EN[kind], en)
            self.assertIn(yarns.NAMES_RU[kind], ru)
            self.assertIn(yarns.NAMES_EN[own], en)

    def test_teddy_is_nothing_but_curls(self):
        toy = Toy(bear("teddy", muzzle="cotton"))
        ms = meshes(toy)
        curls, head, muzzle = ms["fringe@head~fluff"][0], ms["head"][0], ms["muzzle"][0]
        self.assertTrue((curls["H"] > LOOSE).all())
        self.assertNotIn("fringe@muzzle~fluff", ms)
        eyes = [m["V"] for m in ms["eye@head"]]
        # no bare fabric anywhere but next to an eye and under the muzzle
        P, N = head["V"], head["NB"]
        free = (cKDTree(np.vstack(eyes)).query(P)[0] > 4.0) & (cKDTree(muzzle["V"]).query(P)[0] > 4.0)
        gap = cKDTree(curls["V"]).query(P[free] + 1.2 * N[free])[0]
        self.assertLess(np.percentile(gap, 99), 1.6)
        # none lies over the glass or comes through the muzzle
        for V in eyes:
            way = V.mean(axis=0) - head["V"].mean(axis=0)
            way /= np.linalg.norm(way)
            d = curls["V"] - V.mean(axis=0)
            over = (np.linalg.norm(d - np.outer(d @ way, way), axis=1) < 3.6) & (d @ way > 0)
            self.assertLess((d @ way)[over].max(initial=0.0), ((V - V.mean(axis=0)) @ way).max())
        d, i = cKDTree(muzzle["V"]).query(curls["V"])
        out = np.einsum("ij,ij->i", curls["V"] - muzzle["V"][i], muzzle["NB"][i])
        inner = (d < 3.0) & (muzzle["T"][i] < 3.0)                                    # (beside its rim they may stand)
        self.assertFalse((out[inner] > 0.3).any())

    def test_the_curls_are_bumps_in_the_glb(self):
        parts = Toy(bear("teddy", muzzle="cotton")).build(4, 3)
        light = np.linspace(0.3, 1.0, sum(len(m["V"]) for m in parts) + 7)          # (7: the floor's)
        out, ao, _ = export.light_fibres(parts, light)
        self.assertFalse(any(m["name"].endswith("~fluff") for m in out))
        self.assertEqual(len(ao), sum(len(m["V"]) for m in out) + 7)
        np.testing.assert_allclose(ao[-7:], light[-7:], rtol=1e-5)
        was, now = (next(m for m in ps if m["name"] == "head") for ps in (parts, out))
        far = np.linalg.norm(now["V"] - was["V"], axis=1)
        self.assertTrue(0.3 < far.max() < 2.5, far.max())
        np.testing.assert_array_equal(now["F"], was["F"])                            # the site reads the stitches from it
        # and the file says what each piece is made of
        nodes = {m["name"]: m.get("extras", {}) for m in glb(parts)["meshes"]}
        self.assertEqual(nodes["head"].get("yarn"), "teddy")
        self.assertNotIn("yarn", nodes["muzzle"])

    def test_a_sheep_keeps_the_colour_of_its_smooth_face(self):
        """Its wool is curls, its face is not: the dark between the curls is not on the face."""
        parts = Toy(starter.make("sheep", "mochi")["spec"]).build(4, 3)
        light = np.linspace(0.3, 1.0, sum(len(m["V"]) for m in parts))
        out, ao, _ = export.light_fibres(parts, light)
        was, now = (next(m for m in ps if m["name"] == "body") for ps in (parts, out))
        curls = next(m for m in parts if m["name"] == "fringe@body~fluff")
        near = cKDTree(curls["V"]).query(was["V"])[0]
        face, wool = near > 7.0, near < 1.0
        self.assertGreater(face.sum(), 100)
        np.testing.assert_allclose(now["C"][face], was["C"][face])
        self.assertLess((now["C"][wool] / was["C"][wool]).min(), 0.8)
        first = [sum(len(m["V"]) for m in ps[:[m["name"] for m in ps].index("body")]) for ps in (parts, out)]
        own, shown = (a[i:i + len(was["V"])][face] for a, i in zip((light, ao), first))
        np.testing.assert_allclose(shown, own, rtol=1e-5)

    def test_the_light_of_a_fur_coat_lines_up_with_its_mesh(self):
        parts = Toy(bear("fur", muzzle="cotton")).build(4, 3)
        self.assertIn("fringe@head~fluff", [m["name"] for m in parts])
        try:
            from .render import Renderer
            r = Renderer(96, 1)
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            self.skipTest(f"no OpenGL: {ex}")
        try:
            r.set_scene(parts, ao_dirs=8)
            self.assertIsNotNone(r.hairs)
            n = sum(len(m["V"]) for m in parts)
            self.assertGreater(len(r.AO), n)
            self.assertEqual(len(r.AO), len(r.ASP))
            self.assertEqual(len(glb(parts, ao=r.AO)["meshes"]), len(parts))
        finally:
            r.release()


BUTTON = {"type": "button", "id": "button", "on": "head", "at": {"round": 5, "az": 0}, "size_mm": 11, "colour": "red"}


class SewnOn(unittest.TestCase):
    def test_a_button_faces_out_and_lies_on_the_topmost_cloth(self):
        patch = {"id": "patch", "rounds": ["mr 6", "inc 6 to 18"], "colour": "light", "end": "open", "stuff": "none"}
        toy = Toy(bear(parts=[patch], entries=[{"part": "patch", "on": "head", "at": {"round": 5, "az": 0},
                                                "applique": True}], face=[BUTTON]))
        self.assertEqual(toy.flags, [])
        ms = meshes(toy)
        disc = next(m for m in ms["button@head"] if m["mat"] == MAT["button"])
        P, n, _ = toy._surface_at(toy.inst["head"], ms["head"][0], 5, 0)
        up = (disc["V"] - P) @ n
        rim = up > np.percentile(up, 80)
        self.assertGreater(np.median(vertex_normals(disc["V"], disc["F"])[rim] @ n), 0.8)
        cloth = ms["patch"][0]["V"]
        flat = cloth - P - np.outer((cloth - P) @ n, n)
        under = (cloth - P)[np.linalg.norm(flat, axis=1) < 4.0] @ n
        self.assertGreater(up.max(), under.max() + 0.5)
        self.assertLess(up.min(), under.max() + 0.5)                                  # (and does not float over it)
        self.assertAlmostEqual(np.linalg.norm(np.ptp(disc["V"] @ np.linalg.svd(n[None])[2][1:].T, axis=0)) / 2 ** 0.5,
                               11.0, delta=0.4)
        self.assertEqual(sum(m["mat"] == MAT["thread"] for m in ms["button@head"]), 4)    # (4 holes: two crossed pairs)

    def test_a_button_is_in_the_pattern(self):
        wooden = dict(BUTTON, material="wood", holes=2, rotate=20, thread="dark", colour="wood")
        back, en, ru = there_and_back(bear(face=[wooden]))
        got = next(f for f in back["face"] if f["type"] == "button")
        self.assertEqual((got["size_mm"], got["holes"], got["material"], got["rotate"]), (11, 2, "wood", 20))
        self.assertIn("wooden button", en.lower())
        self.assertIn("пуговиц", ru.lower())
        self.assertIn("small parts", en.lower())                                       # (not for a baby)

    RING = {"id": "ring", "colour": "wood", "cord": {"ring": True, "material": "wood", "across_mm": 60, "thickness_mm": 9,
                                                     "beads": [{"at": 0.4, "across_mm": 14, "colour": "red"},
                                                               {"at": 0.6, "across_mm": 14, "colour": "wood"}]}}
    HUNG = {"part": "ring", "on": "head", "at": {"round": "start"}, "dir": [0, -1, 0], "sink": 4}

    def rattle(self):
        return Toy(bear(parts=[self.RING], entries=[self.HUNG]))

    def test_a_wooden_ring_with_beads(self):
        toy = self.rattle()
        self.assertEqual(toy.flags, [])                                               # (it may stand on its ring)
        ms = meshes(toy)
        ring, beads = ms["ring"][0], ms["bead@ring"]
        self.assertEqual([ring["mat"]] + [b["mat"] for b in beads], [MAT["wood"]] * 3)
        np.testing.assert_allclose(np.ptp(ring["V"], axis=0), [60, 60, 9], atol=0.7)     # it faces the front
        mid = (ring["V"].max(0) + ring["V"].min(0)) / 2
        for b in beads:
            self.assertAlmostEqual(np.linalg.norm(b["V"].mean(0) - mid), 25.5, delta=1.0)
            self.assertAlmostEqual(np.ptp(b["V"], axis=0).max(), 14.0, delta=0.8)
        # wood does not squash, whatever sits on it, and the whole toy stands on it
        sat = {m["name"]: m for m in soft.settle(toy, toy.build(4, 3))}
        i = np.linspace(0, len(ring["V"]) - 1, 40).astype(int)
        a, b = (np.linalg.norm(V[i][:, None] - V[i][None], axis=2) for V in (ring["V"], sat["ring"]["V"]))
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertAlmostEqual(sat["ring"]["V"][:, 1].min(), 0.0, delta=0.6)
        self.assertGreater(sat["head"]["V"][:, 1].min(), 40.0)

    def test_wood_metal_and_buttons_in_the_glb(self):
        key = {"id": "key", "colour": "metal", "cord": {"ring": True, "material": "metal", "across_mm": 24, "thickness_mm": 2.4}}
        toy = Toy(bear(parts=[self.RING, key], entries=[self.HUNG, {"part": "key", "on": "head", "at": {"round": "end"},
                                                                   "dir": [0, 1, 0]}], face=[BUTTON]))
        self.assertEqual(toy.flags, [])
        doc = glb(toy.build(4, 3))
        codes = {m["name"].split("#")[0]: m["extras"]["material"] for m in doc["meshes"] if "button" not in m["name"]}
        self.assertEqual((codes["ring"], codes["bead@ring"], codes["key"], codes["head"]), (5, 5, 6, 0))
        self.assertIn(7, [m["extras"]["material"] for m in doc["meshes"] if m["name"].startswith("button@head")])
        fine = glb(toy.build(4, 3), high_quality=True)
        looks = {m["name"]: m["pbrMetallicRoughness"] for m in fine["materials"]}
        self.assertEqual(looks["Metal"]["metallicFactor"], 1)
        self.assertEqual(looks["Wood"].get("metallicFactor", 1), 0)

    def test_the_ring_and_its_beads_are_in_the_pattern(self):
        back, en, ru = there_and_back(bear(parts=[self.RING], entries=[self.HUNG]))
        got = next(p for p in back["parts"] if p["id"] == "ring")["cord"]
        self.assertEqual({k: got[k] for k in ("ring", "material", "across_mm", "thickness_mm")},
                         {"ring": True, "material": "wood", "across_mm": 60, "thickness_mm": 9})
        self.assertEqual([(b["at"], b["across_mm"]) for b in got["beads"]], [(0.4, 14), (0.6, 14)])
        self.assertIn("wooden ring", en.lower())
        self.assertIn("деревянн", ru.lower())

    def test_a_pompom_is_a_dense_ball_of_cut_yarn(self):
        ms = meshes(Toy(bear(face=[{"type": "pompom", "id": "pompom", "on": "head", "at": {"round": 1, "az": 0},
                                    "size_mm": 30, "colour": "light"}])))
        ball = ms["pompom@head"][0]
        strands, core = ball["V"][:ball["SOLID"]], ball["V"][ball["SOLID"]:]
        mid = (core.max(0) + core.min(0)) / 2
        far = np.linalg.norm(strands - mid, axis=1)
        self.assertTrue(14.0 < np.percentile(far, 99) < 17.5, np.percentile(far, 99))
        # looked at from any side its ends lie close to each other
        ends = strands[far > 12.0]
        way = np.random.default_rng(0).normal(size=(400, 3))
        way = way / np.linalg.norm(way, axis=1)[:, None]
        way = way[way @ [0, 1, 0] < 0.2]                                              # (the head's start is at its foot)
        self.assertLess(np.percentile(cKDTree(ends).query(mid + 14.0 * way)[0], 98), 2.2)


class Hats(unittest.TestCase):
    def hat(self, kind):
        return Toy(bear(parts=[{"id": "hat", "preset": "hat", "kind": kind}], entries=[{"part": "hat", "on": "head"}]))

    def test_a_peak_runs_along_the_hats_edge(self):
        for kind in ("cap", "deerstalker", "helmet"):
            toy = self.hat(kind)
            self.assertEqual(toy.flags, [], kind)
            ms = meshes(toy)
            sewn = [e for e in toy.entries if e.get("along") == "round"]
            self.assertTrue(sewn, kind)
            for e in sewn:
                m, host = ms[e["name"]][0], ms[e["on"]][0]
                seam = m["V"][m["T"] < 0.05]
                self.assertGreater(len(seam), 10)
                # sewn on straight, its corners stood a centimetre off the hat (a helmet's guard hangs from under its brim)
                self.assertLess(cKDTree(host["V"]).query(seam)[0].max(), 4.0 if kind == "helmet" else 3.6, (kind, e["name"]))

    def test_a_hat_is_read_back_whole(self):
        for kind in ("cap", "deerstalker", "helmet"):
            toy = self.hat(kind)
            back, en, _ = there_and_back(toy.spec)
            again = Toy(back)
            self.assertEqual(sum(e.get("along") == "round" for e in again.entries),
                             sum(e.get("along") == "round" for e in toy.entries), kind)
            a, b = (np.vstack([m["V"] for m in t.build(3, 3) if m["mat"] == 0]) for t in (toy, again))
            self.assertLess(cKDTree(a).query(b)[0].max(), 1.5, kind)
            self.assertLess(cKDTree(b).query(a)[0].max(), 1.5, kind)
            self.assertIn("follow the round", en)

    def test_along_can_be_turned_off(self):
        toy = self.hat("cap")
        s = copy.deepcopy(toy.spec)
        for e in s["assembly"]:
            if e.get("along"):
                e["along"] = False
        flat = Toy(s)
        self.assertFalse(any(i.along for i in flat.inst.values()))


if __name__ == "__main__":
    unittest.main()
