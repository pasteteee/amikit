"""Stitch-to-stitch continuity checks, including changes of row length."""

import unittest
from collections import Counter

import numpy as np

from .fabric import binding, drape_scarf
from .model import frames


def edge_counts(faces):
    return Counter(
        tuple(sorted((a, b))) for tri in faces for a, b in zip(tri, np.roll(tri, 1))
    )


class FabricTests(unittest.TestCase):
    def test_shaped_body_has_no_free_edges(self):
        rings = []
        for level, n in enumerate((6, 12, 16, 14, 8, 6)):
            a = 2 * np.pi * np.arange(n) / n
            rings.append(np.column_stack([np.cos(a), np.full(n, level), np.sin(a)]))
        frame = frames(rings, False, 0.5)
        yarn = np.ones((sum(map(len, rings)), 3))
        v, n, c, f = binding(frame, yarn, 0.5, closed=True)
        self.assertEqual(set(edge_counts(f).values()), {2})
        self.assertTrue(np.isfinite([v, n, c]).all())
        *_, open_faces = binding(frame, yarn, 0.5)
        self.assertEqual(list(edge_counts(open_faces).values()).count(1), 6)

    def test_turning_chain_does_not_make_a_slit(self):
        rows = [
            np.array([[i, j, 0.0] for i in range(n)])
            for j, n in enumerate((9, 8, 8, 8))
        ]
        rows[1] = rows[1][::-1]
        rows[3] = rows[3][::-1]
        v, _, _, f = binding(frames(rows, True, 1), np.ones((33, 3)), 1, strip=True)
        edges = edge_counts(f)
        self.assertEqual(list(edges.values()).count(1), 8 + 7 + 2 * 3)
        self.assertTrue(max(np.linalg.norm(v[a] - v[b]) for a, b in edges) < 2.3)

    def test_worn_scarf_follows_body_and_clears_shoulders(self):
        phi = 2 * np.pi * np.arange(48) / 48
        ring = np.c_[4 * np.sin(phi), np.zeros(48), 4 * np.cos(phi)]
        body = [ring + [0, i * 0.45, 0] for i in range(10)]
        scarf = [np.zeros((n, 3)) for n in (74, 73, 73, 73, 73)]
        pairs = [
            [["Scarf", 2, s + 14], ["Body", 3, 1 + (s + 16) % 48]] for s in range(50)
        ]
        plan = {"joins": [{"preview": True, "pairs": pairs}], "embroidery": []}
        rows = {"Body": body, "Scarf": scarf, "Arm L": [np.array([[0.0, 1.6, 4.4]])]}
        woven = drape_scarf(plan, rows, 0.5, 0.45)
        self.assertEqual(list(map(len, woven)), list(map(len, scarf)))
        belt = woven[1][13:63]
        self.assertGreater(belt[:, 2].max(), 4.65)
        self.assertGreater(np.linalg.norm(belt[:, [0, 2]], axis=1).min(), 4.39)
        self.assertTrue(np.isfinite(np.vstack(woven)).all())
        self.assertGreater(np.mean(belt[:, 1]), woven[1][0, 1])
        self.assertIs(drape_scarf(plan, {"Scarf": scarf}, 0.5, 0.45), scarf)

    def test_neckline_sits_between_the_chest_and_the_seed(self):
        from .collar import measure

        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.c_[4 * np.sin(a), np.zeros(48), 4 * np.cos(a)]
        body = [ring + [0, j * 0.45, 0] for j in range(14)]
        strip = [np.zeros((n, 3)) for n in (72, 71, 71, 71)]
        # The labelled sample is lower under the chin. No sharp step at
        # the join where the contour crosses zero radians.
        cloth = ring * 1.05 + [0, 3.0, 0]
        cloth[:, 1] -= 0.45 * np.cos(a)
        pairs = [[["Scarf", 2, s + 13], ["Body", 7, 1 + s % 48]] for s in range(50)]
        plan = {
            "joins": [{"preview": True, "pairs": pairs}],
            "gauge": [0.5, 0.45],
            "collar": measure(np.repeat(cloth, 8, axis=0), 1, 3.45, 2.55, 1.35),
        }
        rows = {"Body": body, "Scarf": strip, "Seed": [np.array([[0, 2.6, 5.05]])]}
        woven = drape_scarf(plan, rows, 0.5, 0.45, formed=True)
        self.assertEqual([len(row) for row in woven], [72, 71, 71, 71])
        belt = woven[1][12:62]
        front = belt[belt[:, 2].argmax()]
        back = belt[belt[:, 2].argmin()]
        self.assertGreater(back[1] - front[1], 0.65)
        self.assertGreater(front[2], body[5][:, 2].max() + 0.22)
        self.assertLess(front[2], rows["Seed"][0][0, 2] - 0.22)
        self.assertLess(np.max(np.linalg.norm(np.diff(belt, axis=0), axis=1)), 0.68)
        self.assertTrue(np.isfinite(np.vstack(woven)).all())
