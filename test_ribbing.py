"""Ribbing (fpdc, bpdc): a hat's cuff, a neckband, the end of a scarf. Its posts stand out of the fabric and sink into it
by turns, in the mesh just where the shader draws them, and a cuff that is turned up shows its other side.

Run from the folder that contains amikit/:  python -m unittest amikit.test_ribbing
"""
import unittest

import numpy as np

from .piece import RIB_CODE
from .toy import Toy

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
TUBE = {"name": "band", "yarn": YARN, "colours": {"main": "#d9b48c"},
        "parts": [{"id": "band", "rounds": ["ring 36", "even 2", "rib 36 x3", "even 2"], "colour": "main", "end": "open",
                   "stuff": "none"}],
        "assembly": [{"part": "band", "axis": [0, 1, 0]}]}
HAT = {"name": "hat", "yarn": YARN, "colours": {"main": "#e8a020"},
       "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 9", "dec 6 to 12"], "colour": "main", "end": "closed",
                  "stuff": "firm"},
                 {"id": "hat", "preset": "beanie", "max": 54, "cuff": 2, "colour": "main"}],
       "assembly": [{"part": "head", "axis": [0, 1, 0]},
                    {"part": "hat", "on": "head", "at": {"round": 1, "az": 0}}]}


def _mesh(toy, name, ku=8, kv=4):
    return next(m for m in toy.build(ku=ku, kv=kv) if m["name"] == name)


class RibbingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.band, cls.hat = Toy(TUBE), Toy(HAT)
        cls.tube, cls.cuffed = _mesh(cls.band, "band"), _mesh(cls.hat, "hat")
        cls.fold = int(cls.hat.inst["hat"].fold_from)

    @staticmethod
    def ribs(toy, name):
        return [i for i, r in enumerate(toy.inst[name].p.rounds) if r.loop == "rib"]

    def _stands_out(self, m, rows):
        """How far the fabric of these rounds stands out at each place (0..2) over a front and a back post, as the
        shader counts them; in stitch reliefs."""
        here = np.isin(m["ROW"], rows)
        return np.mod(m["UV"][here, 0], 2.0), m["H"][here]

    def test_a_post_stands_where_it_is_drawn(self):
        """The stitches of a round are drawn a little askew (LEAN): the columns of the mesh lay beside their posts."""
        first, middle, last = self.ribs(self.band, "band")
        for row in (first, middle, last):
            at, high = self._stands_out(self.tube, [row])
            front, back = (np.abs(at - c) < 0.13 for c in (0.5, 1.5))
            self.assertGreater(high[front].mean() - high[back].mean(), 1.3)
            if row == middle:                              # (the others grow out of the plain rounds beside them)
                self.assertGreater(high[front].min(), high[~front].max())
                self.assertLess(high[back].max(), high[~back].min())

    def test_the_shader_is_told(self):
        """Which rounds are ribbing, which side of them shows, and which of a round's neighbours are."""
        for toy, m, fold in ((self.band, self.tube, 99), (self.hat, self.cuffed, self.fold)):
            loops = [r.loop for r in toy.inst[m["name"]].p.rounds]
            for i, loop in enumerate(loops):
                index, below, n, above = m["CNT"][m["ROW"] == i][0]
                self.assertEqual(round(index % 1 * 16), (RIB_CODE + (i >= fold)) * (loop == "rib"))
                self.assertEqual(n % 1, 0)
                self.assertEqual(below % 1, 0.5 * (i > 0 and loops[i - 1] == "rib"))
                if loop != "rib" and fold < 99 and i + 1 == 2 * fold - len(loops):
                    self.assertEqual(above, -2)            # (what lies under the cuff does not stick out from there)
                else:
                    self.assertEqual(above % 1, 0.5 * (i + 1 < len(loops) and loops[i + 1] == "rib"))
            self.assertEqual(m["TALL"], self.ribs(toy, m["name"]))

    def test_a_turned_up_cuff_shows_its_other_side(self):
        """Its front posts are back posts there, and it is lit from outside right from the fold on (a dark stripe with a
        hard edge ran along the bottom of every hat)."""
        m, ribs = self.cuffed, self.ribs(self.hat, "hat")
        self.assertGreater(ribs[-1], self.fold)
        at, high = self._stands_out(m, [ribs[-1]])
        self.assertLess(high[np.abs(at - 0.5) < 0.13].mean() + 1.5, high[np.abs(at - 1.5) < 0.13].mean())
        axis = self.hat.inst["hat"].samples()[0].mean(0)
        for rows, name in (([self.fold - 1], "the wall"), ([self.fold], "the fold"), (ribs[-1:], "the cuff")):
            here = np.isin(m["ROW"], rows) & (np.abs(m["T"] - self.fold) > 0.4)
            out = (m["V"] - axis)[here] * [1.0, 0.0, 1.0]
            for normal in ("N", "NB"):
                self.assertGreater(float(np.percentile(np.einsum("ij,ij->i", m[normal][here], out), 5)), 0.0, (name, normal))

    def test_the_wall_lies_flat_under_its_cuff(self):
        """Its own posts came out through the hollows of the cuff, as bright blobs."""
        p, m = self.hat.inst["hat"].p, self.cuffed
        plain = {**HAT, "parts": [HAT["parts"][0], {**HAT["parts"][1], "cuff": 0}]}
        free = _mesh(Toy(plain), "hat")

        def relief(q, row):
            return float(np.ptp(np.linalg.norm(q["ROFF"][q["ROW"] == row], axis=1)))
        covered = 2 * self.fold - p.M                      # (the cuff's edge lies over the wall there)
        self.assertLess(relief(m, self.fold - 1), 0.75 * relief(free, 6))
        self.assertGreater(covered, 7)
        self.assertAlmostEqual(relief(m, 6), relief(free, 6), delta=0.1)

    def test_the_model_file_names_it(self):
        """The site's viewer draws the same posts: it reads which of the rounds on posts are ribbing, and where a cuff is
        folded."""
        from .test_yarns import glb
        for toy, name in ((self.band, "band"), (self.hat, "hat")):
            extras = {q["name"]: q.get("extras", {}) for q in glb(toy.build(4, 3))["meshes"]}
            self.assertEqual(extras[name]["rib"], self.ribs(toy, name))
            self.assertEqual(extras[name]["tall"], self.ribs(toy, name))
            self.assertNotIn("popcorn", extras[name])
            self.assertEqual(extras[name].get("fold"), {"band": None, "hat": self.fold}[name])


if __name__ == "__main__":
    unittest.main()
