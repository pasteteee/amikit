"""The finished toy as it sits on the table (soft.settle): soft and a little uneven, with everything still in its place.

    python -m unittest amikit.test_soft
"""
from __future__ import annotations
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from . import soft
from .piece import brim_round
from .toy import Toy

YARN = {"weight": "DK", "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
TOY = {
    "name": "soft", "yarn": YARN,
    "colours": {"cream": "#f3e2c3", "red": "#c8423b", "black": "#222222"},
    "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 8", "dec 6 to 24"], "colour": "cream", "end": "open",
         "stuff": "firm"},
        {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"], "colour": "cream", "stuff": "firm"},
        {"id": "ear", "rounds": ["mr 6", "inc 6 to 18", "even 2"], "colour": "cream", "end": "open", "stuff": "none",
         "flatten": 0.7},
        {"id": "arm", "rounds": ["mr 6", "12", "even 12"], "colour": "cream", "end": "open", "stuff": "light"},
        {"id": "scarf", "rounds": ["ring 30", "inc 6 to 42", "even 2"], "colour": "red", "end": "open", "stuff": "none"},
    ],
    "assembly": [
        {"part": "body", "axis": [0, 1, 0]},
        {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 4},
        {"part": "ear", "on": "head", "at": {"round": 5, "az": 90}, "dir": [0.5, 1, 0], "mirror": True},
        {"part": "arm", "on": "body", "at": {"round": 14, "az": 80}, "dir": [1, -0.35, 0.2], "mirror": True},
        {"part": "scarf", "on": "body", "around": True, "at": {"round": 17}, "dir": [0, -1, 0]},
    ],
    "face": [
        {"type": "safety_eye", "on": "head", "at": {"round": 14, "az": 28}, "size_mm": 9, "mirror": True},
        {"type": "stitch", "on": "head", "colour": "black", "points": [[17, -8], [18, 0], [17, 8]]},
    ],
}
CUP = {
    "name": "cup", "yarn": YARN, "colours": {"cream": "#f3e2c3", "red": "#c8423b"},
    "parts": [
        {"id": "saucer", "rounds": ["mr 6", "inc 6 to 60"], "colour": "red", "end": "open", "stuff": "none"},
        {"id": "cup", "rounds": ["mr 6", "inc 6 to 36", "even 8"], "colour": "cream", "end": "open", "stuff": "none"},
    ],
    "assembly": [
        {"part": "saucer", "axis": [0, -1, 0]},
        {"part": "cup", "on": "saucer", "at": {"round": 1}, "attach": "start", "dir": [0, 1, 0]},
    ],
}


def _named(parts):
    out = {}
    for m in parts:
        out.setdefault(m["name"], m)
    return out


def _apart(a, b):
    """The smallest distance between two meshes, mm."""
    return float(cKDTree(b["V"]).query(a["V"][::3])[0].min())


def _turn(a, b):
    """The rotation (degrees) that carries mesh a best onto mesh b."""
    u, _, vt = np.linalg.svd((a["V"] - a["V"].mean(0)).T @ (b["V"] - b["V"].mean(0)))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return float(np.degrees(np.arccos(np.clip((np.trace(vt.T @ np.diag([1, 1, d]) @ u.T) - 1) / 2, -1, 1))))


def _lopsided(m, other):
    """How far (mm, on average) a left piece is from the mirror image of the right one."""
    return float(cKDTree(m["V"] * [-1, 1, 1]).query(other["V"])[0].mean())


class Settle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = Toy(TOY)
        cls.parts = cls.toy.build(ku=4, kv=3)
        cls.before = [m["V"].copy() for m in cls.parts]
        cls.soft = soft.settle(cls.toy, cls.parts)
        cls.A, cls.B = _named(cls.parts), _named(cls.soft)

    def test_the_exact_toy_stays_as_it_was(self):
        for m, V in zip(self.parts, self.before):
            np.testing.assert_array_equal(m["V"], V)
        for a, b in zip(self.parts, self.soft):
            self.assertEqual((a["name"], a["F"].shape), (b["name"], b["F"].shape))
            self.assertIs(a.get("CNT"), b.get("CNT"))               # the same stitches, only moved
            self.assertTrue(np.isfinite(b["V"]).all() and np.isfinite(b["N"]).all())

    def test_a_toy_always_sits_the_same_way_and_every_toy_in_its_own(self):
        again = _named(soft.settle(self.toy, self.parts))
        np.testing.assert_array_equal(again["head"]["V"], self.B["head"]["V"])
        other = Toy({**copy.deepcopy(TOY), "name": "another"})
        moved = _named(soft.settle(other, self.parts))
        self.assertGreater(float(np.abs(moved["head"]["V"] - self.B["head"]["V"]).max()), 1.0)

    def test_nothing_comes_off(self):
        for child, parent in (("head", "body"), ("ear_L", "head"), ("ear_R", "head"), ("arm_L", "body"),
                              ("arm_R", "body"), ("scarf", "body")):
            self.assertLess(_apart(self.B[child], self.B[parent]) - _apart(self.A[child], self.A[parent]), 0.5, child)
        for name in ("eye@head", "thread@head"):
            d0, d1 = (cKDTree(P["head"]["V"]).query(P[name]["V"])[0].max() for P in (self.A, self.B))
            self.assertLess(abs(d1 - d0), 0.4, name)

    def test_a_safety_eye_keeps_its_shape(self):
        a, b = self.A["eye@head"]["V"], self.B["eye@head"]["V"]
        np.testing.assert_allclose(np.linalg.norm(a - a[0], axis=1), np.linalg.norm(b - b[0], axis=1), atol=1e-6)

    def test_the_base_lies_on_the_floor(self):
        self.assertAlmostEqual(min(float(m["V"][:, 1].min()) for m in self.soft), 0.0, places=6)

        def patch(m):
            """How wide the part that touches the floor is."""
            low = m["V"][m["V"][:, 1] < 0.4]
            return float(np.ptp(low[:, 0]) + np.ptp(low[:, 2])) / 2
        self.assertGreater(patch(self.B["body"]), 1.3 * patch(self.A["body"]))

    def test_a_low_wide_body_stays_plump(self):
        toy = Toy({"name": "loaf", "yarn": YARN, "colours": {"cream": "#f3e2c3"},
                   "parts": [{"id": "body", "rounds": ["mr 6", "inc 6 to 72", "even 2", "dec 6 to 6"],
                              "colour": "cream", "stuff": "light", "flatten": 0.6}],
                   "assembly": [{"part": "body", "axis": [0, 1, 0]}]})
        parts = toy.build(ku=4, kv=3)
        a, b = (float(np.ptp(_named(P)["body"]["V"][:, 1])) for P in (parts, soft.settle(toy, parts)))
        self.assertTrue(0.88 * a < b < 1.02 * a, (a, b))                # (one ball without a head hardly sinks at all)

    def test_the_two_sides_are_not_mirror_images(self):
        self.assertLess(_lopsided(self.A["arm_L"], self.A["arm_R"]), 0.3)
        self.assertGreater(_lopsided(self.B["arm_L"], self.B["arm_R"]), 0.6)

    def test_the_head_leans_a_little(self):
        self.assertTrue(2.0 < _turn(self.A["head"], self.B["head"]) < 8.0)
        self.assertLess(_turn(self.A["body"], self.B["body"]), 2.5)

    def test_surfaces_keep_facing_out(self):
        for name in ("body", "head", "arm_L"):
            m = self.B[name]
            V, F = m["V"], m["F"]
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            a = self.A[name]
            n0 = np.cross(a["V"][F[:, 1]] - a["V"][F[:, 0]], a["V"][F[:, 2]] - a["V"][F[:, 0]])
            same = np.sign((n * m["N"][F[:, 0]]).sum(1)) == np.sign((n0 * a["N"][F[:, 0]]).sum(1))
            self.assertGreater(same.mean(), 0.995, name)
            np.testing.assert_allclose(np.linalg.norm(m["N"], axis=1), 1.0, atol=1e-6)


class Limbs(unittest.TestCase):
    def bent(self, spec):
        toy = Toy(spec)
        parts = toy.build(ku=4, kv=3)
        solid = [m for m in parts if soft._stuffed(m)]
        return sorted(n for n, _ in soft._limbs(soft._Kin(toy), parts, solid, np.random.default_rng(1)))

    def test_a_free_arm_hangs_softly_and_a_busy_one_is_left_alone(self):
        self.assertEqual(self.bent(TOY), ["arm_L", "arm_R"])
        spec = copy.deepcopy(TOY)
        spec["parts"].append({"id": "ball", "rounds": ["mr 6", "inc 6 to 24", "even 4", "dec 6 to 6"], "colour": "red",
                              "stuff": "firm"})
        spec["assembly"].append({"part": "ball", "on": "body", "at": {"round": 10, "az": 60}, "dir": [1, -0.1, 0.6]})
        toy = Toy(spec)
        held = _named(toy.build(ku=4, kv=3))
        self.assertLess(_apart(held["ball"], held["arm_L"]), soft.LIMB_CLEAR_MM)
        self.assertEqual(self.bent(spec), ["arm_R"])

    def test_a_raised_arm_stays_up(self):
        spec = copy.deepcopy(TOY)
        next(e for e in spec["assembly"] if e["part"] == "arm")["dir"] = [0.7, 1, 0.2]
        self.assertEqual(self.bent(spec), [])


HAT = {
    "name": "hat", "yarn": YARN, "colours": {"cream": "#f3e2c3", "straw": "#e8c65a"},
    "parts": [
        {"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 9", "dec 6 to 6"], "colour": "cream", "stuff": "firm"},
        {"id": "hat", "rounds": ["mr 6", "inc 6 to 42", "even 4", "flo 42", "inc 9 to 78"], "colour": "straw",
         "end": "open", "stuff": "none"},
        {"id": "paw", "rounds": ["mr 6", "inc 6 to 18", "even 14"], "colour": "cream", "end": "open", "stuff": "firm"},
    ],
    "assembly": [
        {"part": "head", "axis": [0, -1, 0]},
        {"part": "hat", "on": "head", "at": {"round": 1}, "wear": True, "dir": [0, -1, 0], "pad": 2},
    ],
}
TUTU = {
    "name": "tutu", "yarn": YARN, "colours": {"cream": "#f3e2c3", "pink": "#f0a8b8"},
    "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 14", "dec 6 to 24"], "colour": "cream", "end": "open",
         "stuff": "firm"},
        {"id": "tutu", "rounds": ["ring 48", "60", "72", "84"], "colour": "pink", "end": "open", "stuff": "none"},
        {"id": "tutu_under", "rounds": ["ring 48", "60", "72"], "colour": "pink", "end": "open", "stuff": "none"},
    ],
    "assembly": [
        {"part": "body", "axis": [0, 1, 0]},
        {"part": "tutu", "on": "body", "at": {"round": 14}, "around": True},
        {"part": "tutu_under", "on": "body", "at": {"round": 13}, "around": True},
    ],
}


class LooseEdges(unittest.TestCase):
    def edges(self, spec):
        toy = Toy(spec)
        parts = toy.build(ku=4, kv=3)
        return toy, _named(parts), dict(soft._loose_edges(toy, soft._Kin(toy), parts))

    def shift(self, toy, name, wave, t):
        """How far round t of a piece goes along its axis, in 72 directions (the first is its front)."""
        th, inst = np.linspace(0.0, 2 * np.pi, 72, endpoint=False), toy.inst[name]
        P = inst.base(np.full(72, float(t)), th) + [0.0, toy.ground_shift, 0.0]
        return (wave(P) - P) @ inst.R[:, 2]

    def test_a_brim_hangs_and_waves_and_the_crown_stays(self):
        toy, _, edges = self.edges(HAT)
        hat = toy.inst["hat"]
        k = brim_round(hat.p.counts, [r.loop for r in hat.p.rounds])
        width = float(hat.p.r_t(hat.p.M) - hat.p.r_t(k))
        d = self.shift(toy, "hat", edges["hat"], hat.p.M) / width
        self.assertGreater(d.mean(), 0.08, "it hangs")
        self.assertLess(d[[0, 1, 2, -1, -2]].mean(), d[18:55].mean(), "... less over the face")
        self.assertGreater(np.ptp(d), 0.2, "it waves")
        self.assertLess(np.ptp(d), 0.8, "... a little")
        for t in range(1, k):
            self.assertLess(float(np.abs(self.shift(toy, "hat", edges["hat"], t)).max()), 0.1, f"round {t}")

    def test_it_rests_on_what_is_under_it(self):
        toy, _, edges = self.edges(HAT)
        hat = toy.inst["hat"]
        free = self.shift(toy, "hat", edges["hat"], hat.p.M)
        lowest = int(np.argmax(free))
        # a paw held out just under the place where it hangs lowest
        a = np.radians(5.0 * lowest)
        out = hat.R @ [np.cos(a), np.sin(a), 0.0]
        spec = copy.deepcopy(HAT)
        spec["assembly"].append({"part": "paw", "on": "head", "at": {"round": 13, "az": float(hat.az_of_theta(a))},
                                 "dir": [float(out[0]), 0.25, float(out[2])]})
        toy, parts, edges = self.edges(spec)
        hat = toy.inst["hat"]
        before = _apart(parts["paw"], parts["hat"])
        self.assertTrue(soft.EDGE_CLEAR_MM < before < free.max(), f"{before:.1f} mm under it")
        after = _apart(parts["paw"], dict(parts["hat"], V=edges["hat"](parts["hat"]["V"])))
        self.assertGreater(after, soft.EDGE_CLEAR_MM - 0.4)
        held = free - self.shift(toy, "hat", edges["hat"], hat.p.M)
        self.assertGreater(held[lowest], 1.0)
        self.assertLess(float(np.abs(np.roll(held, 36 - lowest)[:20]).max()), 0.05, "it hangs elsewhere as it did")

    def test_the_layers_of_a_tutu_move_as_one(self):
        toy, _, edges = self.edges(TUTU)
        self.assertEqual(set(edges), {"tutu", "tutu_under"})
        tutu = toy.inst["tutu"]
        a, b = (self.shift(toy, "tutu", edges[n], tutu.p.M) for n in ("tutu", "tutu_under"))
        self.assertLess(float(np.abs(a - b).max()), 1e-6)
        self.assertGreater(int((np.diff(np.sign(np.diff(np.append(a, a[:2])))) < 0).sum()), 4, "frills")

    def test_tableware_stays_flat(self):
        spec = copy.deepcopy(TUTU)
        spec["parts"] = [dict(p, id="saucer") if p["id"] == "tutu" else p for p in spec["parts"] if p["id"] != "tutu_under"]
        spec["assembly"] = [dict(e, part="saucer") if e["part"] == "tutu" else e for e in spec["assembly"]
                            if e["part"] != "tutu_under"]
        self.assertEqual(self.edges(spec)[2], {})


class Things(unittest.TestCase):
    def test_a_saucer_keeps_its_thickness_and_the_cup_stands_on_it(self):
        toy = Toy(CUP)
        parts = toy.build(ku=4, kv=3)
        A, B = _named(parts), _named(soft.settle(toy, parts))
        for name in ("saucer", "cup"):
            a, b = (float(np.ptp(P[name]["V"][:, 1])) for P in (A, B))
            self.assertLess(abs(a - b), 0.12 * a + 0.5, name)
        self.assertLess(abs(_apart(B["cup"], B["saucer"]) - _apart(A["cup"], A["saucer"])), 0.4)
        self.assertGreater(float(B["cup"]["V"][:, 1].min()), 0.5)


if __name__ == "__main__":
    unittest.main()
