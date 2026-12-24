"""Sewn seams as in a photo: the two-stage seam shading (Toy._seam_shading) and the seam pinch (Toy._seam_pinch).

    python -m unittest amikit.test_seams
"""
from __future__ import annotations
import unittest

import numpy as np
from scipy.spatial import cKDTree

from .toy import Toy, DEFAULT_YARN


def _spec():
    return {"name": "t", "title": "test", "yarn": dict(DEFAULT_YARN), "colours": {"main": "#a08060"},
            "parts": [
                {"id": "head", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"], "colour": "main"},
                {"id": "horn", "rounds": ["mr 6", "inc 6 to 12", "even 3"], "colour": "main", "end": "open",
                 "stuff": "firm"}],
            "assembly": [{"part": "head"},
                         {"part": "horn", "on": "head", "at": {"round": 4, "az": 0}}],
            "face": []}


class SeamTests(unittest.TestCase):
    def _build(self, **attrs):
        toy = Toy(_spec())
        for k, v in attrs.items():
            setattr(toy, k, v)
        return {m["name"]: m for m in toy.build(ku=3, kv=3)}

    def test_seam_line_and_halo(self):
        """Beside the horn the head is darkened to the seam line's depth; a few mm out only the halo is left; the
        far side of the head keeps its colour. Nothing is darker than line + halo together."""
        base = self._build(SEAM_LINE=(0.0, 1.6), SEAM_HALO=(0.0, 4.5))["head"]["C"]
        head = self._build()["head"]
        f = (head["C"] / base).mean(axis=1)
        k1, k2 = Toy.SEAM_LINE[0], Toy.SEAM_HALO[0]
        self.assertLess(f.min(), 1.0 - k1, "no deep seam line beside the sewn-on piece")
        self.assertGreaterEqual(f.min(), (1 - k1) * (1 - k2) - 1e-6)
        self.assertGreater((f > 0.999).mean(), 0.5, "the seam shading spread over the whole piece")
        self.assertGreater(((f > 1 - k2 - 0.02) & (f < 0.97)).sum(), 10, "no soft halo round the seam")

    def test_seam_pinch_depth(self):
        """The head's fabric gives way along the horn's seam by SEAM_PINCH (0.35..0.70 mm), nowhere else."""
        flat = self._build(SEAM_PINCH=(0.0, 0.0))["head"]["V"]
        head = self._build()["head"]["V"]
        d = np.linalg.norm(head - flat, axis=1)
        lo, hi = Toy.SEAM_PINCH
        self.assertGreater(d.max(), 0.8 * lo, "the seam did not press the parent in")
        self.assertLessEqual(d.max(), hi + 1e-6)
        self.assertGreater((d < 1e-9).mean(), 0.5, "the pinch moved the whole piece")

    def test_the_rounds_beside_a_seam_stay_joined(self):
        """Every round is a strip of its own that laps over the next one. Pressed in along the slopes of their loops instead
        of along the fabric, two rounds went different ways, and a thin dark slit opened beside the seam."""
        flat, head = self._build(SEAM_PINCH=(0.0, 0.0))["head"], self._build()["head"]
        moved, row, apart = head["V"] - flat["V"], np.asarray(flat["ROW"]), []
        for r in np.unique(row)[:-1]:
            a, b = np.flatnonzero(row == r), np.flatnonzero(row == r + 1)
            d, j = cKDTree(flat["V"][b]).query(flat["V"][a], distance_upper_bound=0.6)
            lap = np.isfinite(d)
            apart.extend(np.linalg.norm(moved[a[lap]] - moved[b[j[lap]]], axis=1))
        self.assertGreater(len(apart), 100)
        self.assertLess(max(apart), 0.25)

    def test_seams_stay_soft_and_wing_ribs_cast_no_dirt(self):
        """Seams stay natural and soft (never >30% black rings) and wing ribs never darken the wing membrane."""
        k1, k2 = Toy.SEAM_LINE[0], Toy.SEAM_HALO[0]
        self.assertLessEqual(1.0 - (1.0 - k1) * (1.0 - k2), 0.30, "seam shading too harsh (charcoal ring)")
        from .stand import dragon
        t = Toy(dragon())
        parts = t.build(ku=3, kv=2)
        wing = next(m for m in parts if m["name"] == "wing_L")
        # away from the body seam, the pink membrane keeps its full colour even right next to the ribs
        ratio = (wing["C"] / np.maximum(wing.get("C0", wing["C"]), 1e-6)).mean(axis=1)
        self.assertGreater(float(np.median(ratio)), 0.98, "wing ribs darkened the wing membrane")


if __name__ == "__main__":
    unittest.main()
