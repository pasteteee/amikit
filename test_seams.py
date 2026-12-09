"""Sewn seams as in a photo: the two-stage seam shading (Toy._seam_shading) and the seam pinch (Toy._seam_pinch).

    python -m unittest amikit.test_seams
"""
from __future__ import annotations
import unittest

import numpy as np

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


def _arm_spec(stuff="light"):
    return {"name": "a", "title": "arm", "yarn": dict(DEFAULT_YARN), "colours": {"main": "#a08060"},
            "parts": [
                {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 8", "dec 6 to 24", "even 2"],
                 "colour": "main", "end": "open"},
                {"id": "arm", "rounds": ["mr 6", "12", "even 4", "10", "even 4"], "colour": "main", "end": "open",
                 "stuff": stuff}],
            "assembly": [{"part": "body", "axis": [0, 1, 0]},
                         {"part": "arm", "on": "body", "at": {"round": 13, "az": 80}, "dir": [0.25, -1, 0.3],
                          "mirror": True, "seam": "flat"}],
            "face": []}


class FlatArmSeamTests(unittest.TestCase):
    def test_arm_is_pressed_onto_the_body_not_into_a_wedge(self):
        """An arm sewn flat at the side of a body: its opening is pressed onto the wall that lies on the body, so the
        rounds just under the seam keep the arm's full round (no wedge pinched to the arm's axis) and the wall
        against the body stays straight."""
        toy = Toy(_arm_spec())
        toy.build(ku=2, kv=2)
        for nm in ("arm_L", "arm_R"):
            inst = toy.inst[nm]
            self.assertIn("squash_side", inst.lp, f"{nm}: flat seam on the side of the body is pressed both ways")
            lp = dict(inst.lp)
            p = inst.p
            th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            ph = lp["squash_phi"]

            def ext(t, **kw):
                L = p.local_points(np.full_like(th, t), th, **dict(lp, **kw))
                x = L[:, 0] * np.cos(ph) + L[:, 1] * np.sin(ph)      # across the seam (the press direction)
                return x.min(), x.max()
            r = float(p.r_t(p.N - 1.0))
            lo0, hi0 = ext(p.N - 1.0, squash=0.0)
            lo1, hi1 = ext(p.N - 1.0)
            lo_c, hi_c = ext(p.N - 1.0, squash_side=0.0)
            kept_lo = lp["squash_side"] < 0
            # the wall on the body does not move; a round below the seam the arm is still most of its width
            self.assertAlmostEqual(lo1 if kept_lo else hi1, lo0 if kept_lo else hi0, delta=0.03 * r)
            self.assertGreater(hi1 - lo1, 0.7 * (hi0 - lo0))
            self.assertGreater(hi1 - lo1, (hi_c - lo_c) + 0.1 * r, "no fuller than the centred slit")

    def test_unstuffed_flap_keeps_the_centred_slit(self):
        toy = Toy(_arm_spec(stuff="none"))
        toy.build(ku=2, kv=2)
        self.assertNotIn("squash_side", toy.inst["arm_L"].lp)
