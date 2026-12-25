"""Patches: flat pieces sewn on all round (a flower, a heart, a badge, a patch round an eye) - their shapes, how they lie
on the toy and on each other, and how their tall stitches are drawn.

    python -m unittest amikit.test_patches
"""
from __future__ import annotations
import copy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from .motif import MotifDef
from .piece import PieceDef
from .render import PLAIN_TALL, Renderer
from .toy import PATCH_EDGE_MM, PATCH_HEM_MM, PATCH_PUFF_MM, Toy

YARN = {"weight": "DK", "hook_mm": 3.0, "stitch_mm": 4.4, "round_mm": 4.0, "thickness_mm": 1.9}
FLOWER = {"id": "flower", "colour": "red", "motif": {"kind": "lobed", "lobes": 5}}
MIDDLE = {"id": "middle", "colour": "blue", "rounds": ["mr 6"], "end": "open", "stuff": "none"}


def ball(parts, entries):
    """A ball with patches sewn on."""
    return copy.deepcopy({
        "name": "ball", "yarn": YARN, "colours": {"main": "#e8c9a0", "red": "#d8434e", "blue": "#4b7fc4"},
        "parts": [{"id": "ball", "colour": "main", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"],
                   "end": "closed"}, *parts],
        "assembly": [{"part": "ball"}, *[{"on": "ball", "applique": True, **e} for e in entries]], "face": []})


def flower_ball():
    return ball([FLOWER, MIDDLE], [{"part": "flower", "at": {"round": 12, "az": 0}, "lift": 0.8},
                                   {"part": "middle", "on": "flower", "at": {"round": "start"}}])


def outline(motif):
    p = MotifDef("x", {"motif": motif}, YARN)
    return p, p.outline(400) - p.centre


def crossings(P):
    """How often a closed line crosses itself."""
    a, b = P, np.roll(P, -1, axis=0)

    def side(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    A, B, C, D = a[:, None], b[:, None], a[None], b[None]
    hit = (side(A, B, C) * side(A, B, D) < 0) & (side(C, D, A) * side(C, D, B) < 0)
    return int(np.triu(hit, 2).sum())


class ShapeTests(unittest.TestCase):
    def test_no_edge_folds_back_on_itself(self):
        for m in (*({"kind": "lobed", "lobes": n, "tall": s} for n in (3, 4, 5, 6) for s in ("dc", "tr")),
                  {"kind": "lobed", "lobes": 5, "rounds": 2}, *({"kind": "heart", "rounds": n} for n in (1, 2, 3)),
                  {"kind": "star"}, {"kind": "star", "points": 6}):
            p, P = outline(m)
            self.assertEqual(crossings(P), 0, m)
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))
            self.assertGreater(area, 0.0, m)

    def test_petals_are_round(self):
        """A petal is widest near its middle and drawn in at its foot; it used to be a blade, widest at its end."""
        _, P = outline({"kind": "lobed", "lobes": 5, "tall": "tr"})
        r, a = np.hypot(*P.T), np.arctan2(P[:, 1], P[:, 0])
        top = a[np.argmax(r)]
        one = P[np.abs((a - top + np.pi) % (2 * np.pi) - np.pi) < np.pi / 5]
        along = one @ [np.cos(top), np.sin(top)] / r.max()
        across = np.abs(one @ [-np.sin(top), np.cos(top)]) / r.max()

        def wide(lo, hi):
            return across[(along >= lo) & (along < hi)].max()
        self.assertLess(wide(0.94, 1.01), 0.75 * wide(0.55, 0.85))
        self.assertLess(across[along < 0.35].max(), 0.75 * wide(0.55, 0.85))

    def test_a_heart_is_a_heart(self):
        """Two lobes with a notch between them, one point opposite; as wide as it is long."""
        _, P = outline({"kind": "heart"})
        long, wide = np.ptp(P, axis=0)
        self.assertAlmostEqual(wide / long, 1.0, delta=0.15)
        mid = np.abs(P[:, 1]) < 0.06 * wide
        up = 1.0 if P[mid][:, 0].max() < -P[mid][:, 0].min() else -1.0       # (which way the lobes are)
        x = P[:, 0] * up
        notch = x[mid].max()
        for s in (1, -1):
            lobe = x[(s * P[:, 1] > 0.15 * wide) & (s * P[:, 1] < 0.35 * wide)].max()
            self.assertGreater(lobe - notch, 0.10 * long)
        self.assertLess(np.abs(P[np.argmin(x), 1]), 0.05 * wide)

    def test_a_star_has_plump_points(self):
        """The points of a star are round at their ends and wide where they stand on its middle."""
        for n in (5, 6):
            p, P = outline({"kind": "star", "points": n})
            r = np.hypot(*P.T)
            out = r > 0.8 * r.max()
            self.assertEqual(int((out & ~np.roll(out, 1)).sum()), n)
            tip = P[np.argmax(r)] / r.max()
            along, across = P @ tip, np.abs(P @ [-tip[1], tip[0]])
            end = across[(along > r.max() - 0.42 * p.h) & (along > 0)].max()
            self.assertGreater(end, 0.25 * p.h)


class LieTests(unittest.TestCase):
    def test_sewn_down_along_the_edge_and_puffed_up_in_the_middle(self):
        for part in (FLOWER, {"id": "flower", "colour": "red", "motif": {"kind": "circle", "rounds": 3}},
                     {"id": "flower", "colour": "red", "rounds": ["mr 6", "inc 6 to 18"], "end": "open", "stuff": "none"}):
            toy = Toy(ball([part], [{"part": "flower", "at": {"round": 12, "az": 0}, "lift": 0.8}]))
            patch, body = toy.inst["flower"], toy.inst["ball"]
            t, th = np.meshgrid(np.linspace(0.1, patch.p.M, 12), np.linspace(0, 2 * np.pi, 90, endpoint=False), indexing="ij")
            high = body.signed_distance(patch.base(t, th).reshape(-1, 3))[0].reshape(t.shape)
            edge = patch.from_edge(t, th)
            self.assertAlmostEqual(float(np.abs(edge[-1]).max()), 0.0, delta=0.15)
            np.testing.assert_allclose(high[-1], -PATCH_EDGE_MM, atol=0.25)
            np.testing.assert_allclose(high[edge > PATCH_HEM_MM], 0.8 + PATCH_PUFF_MM, atol=0.3)
            self.assertTrue((high[(edge > 1.2) & (edge < 2.0)] < 0.8 + PATCH_PUFF_MM).all())

    def test_a_flowers_middle_lies_on_the_flower(self):
        """The petals came up through a flower's middle, which was sewn on the wrong way round."""
        toy = Toy(flower_ball())
        body, flower, middle = (toy.inst[k] for k in ("ball", "flower", "middle"))
        self.assertIs(middle.app[0], body)
        self.assertEqual(middle.over, [flower])
        t, th = np.meshgrid(np.linspace(0.1, 1.0, 8), np.linspace(0, 2 * np.pi, 60, endpoint=False), indexing="ij")
        P, inside = middle.base(t, th).reshape(-1, 3), (middle.from_edge(t, th) > 1.0).ravel()
        high, _, N = body.signed_distance(P)
        self.assertGreater((high - flower.top(P, N))[inside].min(), 0.4)
        self.assertGreater(np.einsum("ij,ij->i", middle.samples()[1], body.signed_distance(middle.samples()[0])[2]).min(), 0.0)
        self.assertGreater(float(middle.R[:, 2] @ body.signed_distance(middle.origin[None])[2][0]), 0.98)

    def test_the_one_lifted_higher_is_on_top(self):
        cheek = {"id": "cheek", "colour": "red", "motif": {"kind": "circle", "rounds": 2}}
        mask = {"id": "mask", "colour": "blue", "motif": {"kind": "circle", "rounds": 4}}
        low, up = ({"part": "mask", "at": {"round": 12, "az": 0}, "lift": 0.6},
                   {"part": "cheek", "at": {"round": 12, "az": 24}, "lift": 1.2})
        for entries in ((low, up), (up, low)):
            toy = Toy(ball([cheek, mask], entries))
            self.assertEqual((toy.inst["cheek"].over, toy.inst["mask"].over), ([toy.inst["mask"]], []))
        # of two alike the later one; two that only touch have nothing to do with each other
        toy = Toy(ball([cheek, mask], ({**low, "lift": 0.8}, {**up, "lift": 0.8})))
        self.assertEqual(toy.inst["cheek"].over, [toy.inst["mask"]])
        toy = Toy(ball([cheek, mask], (low, {**up, "at": {"round": 12, "az": 100}})))
        self.assertEqual((toy.inst["cheek"].over, toy.inst["mask"].over), ([], []))

    def test_nothing_comes_up_through_a_patch(self):
        """Seen from outside no stitch of the ball or of the flower shows inside the edge of what is sewn over it."""
        meshes = {m["name"]: m for m in Toy(flower_ball()).build(6, 5)}
        toy = Toy(flower_ball())
        body = toy.inst["ball"]
        for low, high in (("ball", "flower"), ("flower", "middle"), ("ball", "middle")):
            top = toy.inst[high]
            V = meshes[low]["V"]
            near = V[np.linalg.norm(V - top.origin, axis=1) < 14]
            up, _, N = body.signed_distance(near)
            points, beside = top._over_points(near, N, 1)
            t, th = np.meshgrid(np.linspace(0.05, top.p.M, 30), np.linspace(0, 2 * np.pi, 120, endpoint=False), indexing="ij")
            S, E = top.base(t, th).reshape(-1, 3), top.from_edge(t, th).ravel()
            i = np.linalg.norm(S[None] - near[:, None], axis=-1).argmin(axis=1)
            under = (beside[:, 0] < 0.4) & (E[i] > 1.2)
            self.assertGreater(int(under.sum()), 5, (low, high))
            self.assertGreater(points[under, 0].min(), 0.0, (low, high))

    def test_the_fabric_stays_under_its_tall_stitches(self):
        """Between the posts of a blaze on bulky yarn the loops of the head came through (a fifth of what it covers)."""
        from . import starter
        toy = Toy(starter.make("dog", "jumbo", breed="rough_collie")["spec"])
        parts = {p["name"]: p for p in toy.build(3, 2)}
        blaze, host = parts["blaze"], parts["head"]["V"]
        k = np.array([[i, j, 5 - i - j] for i in range(6) for j in range(6 - i)]) / 5.0
        skin = np.einsum("kj,tjd->tkd", k, blaze["V"][blaze["F"]]).reshape(-1, 3)
        loops = host[np.all((host > skin.min(0)) & (host < skin.max(0)), axis=1)]
        out = loops - 0.5 * (host.min(0) + host.max(0))
        out /= np.linalg.norm(out, axis=1)[:, None]
        tree, over = cKDTree(skin), []
        for q, n, near in zip(loops, out, tree.query_ball_point(loops, 3.0)):
            d = skin[near] - q
            h = d @ n
            line = np.linalg.norm(d - h[:, None] * n, axis=1) < 0.4           # (the patch right over or under the loop)
            if line.any():
                over.append(h[line].max())
        self.assertGreater(len(over), 60)
        self.assertLess(np.mean(np.array(over) < -0.05), 0.12)

    def test_a_shade_lies_along_its_edge(self):
        """On the fabric beside the patch, not in the yarn's own colour (what a recolouring starts from)."""
        meshes = {m["name"]: m for m in Toy(flower_ball()).build(6, 5)}
        plain = {m["name"]: m for m in Toy(ball([], [])).build(6, 5)}["ball"]
        host = meshes["ball"]
        dark = host["C"].mean(1) / plain["C"].mean(1)
        self.assertLess(dark.min(), 0.9)
        np.testing.assert_allclose(host["C0"], plain.get("C0", plain["C"]), atol=1e-6)
        far = np.linalg.norm(host["V"] - Toy(flower_ball()).inst["flower"].origin, axis=1) > 25
        np.testing.assert_allclose(dark[far], 1.0, atol=0.02)

    def test_thick_is_a_number_or_true(self):
        badge = {"id": "badge", "colour": "red", "motif": {"kind": "circle", "rounds": 2}}
        a, b, c = (Toy(ball([badge], [{"part": "badge", "at": {"round": 9, "az": 0}, "drape": True, "thick": v}])).build(3, 3)
                   for v in (True, 1.0, False))
        a, b, c = ([m for m in q if m["name"] == "badge"][0]["V"] for q in (a, b, c))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(len(a), len(c))


class PaintedTests(unittest.TestCase):
    """A patch of another colour worked into the rounds: the stitches it takes."""
    PATCH = {"on": "body", "at": {"round": 13, "az": 180}, "size_mm": [44, 34], "exact": True}

    def rows(self, *names):
        """Its stitches in every round of the body ("#"), with the head and the pieces `names` on it."""
        parts = {"tail": {"id": "tail", "colour": "main", "rounds": ["mr 6", "12", "even 3"], "end": "open"},
                 "collar": {"id": "collar", "colour": "red", "rounds": ["ring 36", "42", "56"], "end": "open",
                            "stuff": "none"}}
        entries = {"tail": {"part": "tail", "on": "body", "at": {"round": 13, "az": 180}, "dir": [0, 0.25, -1]},
                   "collar": {"part": "collar", "on": "body", "at": {"round": "end"}, "around": True}}
        toy = Toy(copy.deepcopy({
            "name": "wolf", "yarn": YARN, "colours": {"main": "#8a8784", "red": "#d8434e", "blue": "#45403d"}, "face": [],
            "parts": [{"id": "body", "colour": "main", "end": "open",
                       "rounds": ["mr 6", "inc 6 to 42", "blo 42", "even 5", "36", "even 1"],
                       "colours": [{"patch": self.PATCH, "colour": "blue"}]},
                      {"id": "head", "colour": "main", "rounds": ["mr 6", "inc 6 to 60", "even 4", "dec 6 to 6"]},
                      *[parts[n] for n in names]],
            "assembly": [{"part": "body", "axis": [0, 1, 0]},
                         {"part": "head", "on": "body", "at": {"round": "end"}, "dir": [0, 1, 0], "sink": 14,
                          "sink_dir": "axis"}, *[entries[n] for n in names]]}))
        body = toy.inst["body"]
        out = []
        for i, n in enumerate(body.p.counts, 1):
            m = toy._patch_mask(body, i, n, 2 * np.pi * (np.arange(n) + 0.5) / n, self.PATCH)
            out.append("".join(".#"[int(q)] for q in m))
        return out

    def test_a_collar_hides_only_what_it_lies_on(self):
        """The body behind a collar that stands out from the neck, 20 mm below it, lost its patch."""
        plain, collar = self.rows(), self.rows("collar")
        self.assertGreater(sum(r.count("#") for r in plain), 40)
        self.assertEqual(plain[:11], collar[:11])

    def test_no_hole_where_a_piece_is_sewn_on_it(self):
        """Two stitches back to the main colour under a tail are two more colour changes, for nobody to see."""
        rows = self.rows("tail", "collar")
        for i, r in enumerate(rows, 1):
            self.assertLessEqual((r + r[0]).count(".#"), 1, f"round {i}: {r}")
        self.assertEqual(rows[11], self.rows()[11])


class PostTests(unittest.TestCase):
    def test_which_rounds_stand_on_posts(self):
        """Double crochets of a motif, the shells of an edging, ribbing; single crochet and popcorns do not."""
        def motif(**m):
            return MotifDef("x", {"motif": m}, YARN).tall_rounds()
        self.assertEqual(motif(kind="heart"), [0])
        self.assertEqual(motif(kind="lobed", lobes=5, rounds=2), [0])
        self.assertEqual(motif(kind="circle", rounds=4), [])
        self.assertEqual(motif(kind="circle", rounds=4, edging={"kind": "shell", "k": 5, "every": 4}), [4])
        cup = PieceDef("x", {"rounds": ["mr 6", "inc 6 to 24", "even 1", "popcorn every 4", "rib 24 x2", "shells 5 every 4"],
                             "end": "open"}, YARN)
        self.assertEqual([cup.rounds[i].loop for i in cup.tall_rounds()], ["rib", "rib", "shell"])

    def test_the_model_file_names_them(self):
        """The site's viewer draws the posts too: it reads from the file which rounds have them (a file from before has no
        list) and how many of them a popcorn shows."""
        from .test_yarns import glb
        spec = flower_ball()
        spec["parts"][0]["rounds"] = ["mr 6", "inc 6 to 36", "popcorns every 3", "even 2", "popcorns every 6", "even 1",
                                      "dec 6 to 6"]
        toy = Toy(spec)
        loops = [r.loop for r in toy.defs["ball"].rounds]
        first, second = (i for i, loop in enumerate(loops) if loop == "popcorn")
        meshes = {m["name"]: m.get("extras", {}) for m in glb(toy.build(4, 3))["meshes"]}
        self.assertEqual(meshes["flower"]["tall"], [0])
        for name in ("ball", "middle"):
            self.assertEqual(meshes[name]["tall"], [])
        self.assertEqual(meshes["ball"]["popcorn"], [[first, 3], [second, 2]])
        self.assertNotIn("popcorn", meshes["middle"])

    def test_a_stretched_plain_stitch_is_no_tall_one(self):
        """The rounds of a wide brim are stretched to twice their height: they are drawn as plain stitches, not on posts."""
        spec = ball([], [])
        spec["parts"][0].update(rounds=["mr 6", "inc 6 to 24", "even 2", "48", "96", "shells 5 every 4"], end="open")
        toy = Toy(spec)
        r = Renderer(size=64, ssaa=1)
        r.set_scene(toy.build(4, 3), ao_dirs=4)
        shell = np.isin(np.floor(r.CNT[:, 0] + 0.01), toy.defs["ball"].tall_rounds())
        self.assertTrue(shell.any())
        self.assertGreater(r.TALL[shell].max(), 1.7)
        self.assertLessEqual(r.TALL[~shell].max(), PLAIN_TALL + 1e-6)


if __name__ == "__main__":
    unittest.main()
