"""Neighbouring rounds meet edge to edge, whatever stitches they are worked in: nothing shows through between them.

Run from the folder that contains amikit/:  python -m unittest amikit.test_rounds_meet
"""
import unittest

import numpy as np

from .toy import Toy

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
KU = KV = 4


def _edges(toy, name):
    """[(the upper edge of a round, the lower edge of the next one, the fabric's normal there)] of a built piece."""
    p = toy.inst[name].p
    m = next(q for q in toy.build(ku=KU, kv=KV) if q["name"] == name)
    bands, at = [], 0
    for b in range(1, p.N + 1 + p.closed):
        n = p.counts[min(b, p.N) - 1] * KU + 1
        cut = slice(at, at + n * (KV + 1))
        bands.append([m[k][cut].reshape(n, KV + 1, 3) for k in ("V", "NB")])
        at = cut.stop
    # both at the same angles, though their stitch counts differ
    turn = np.linspace(0.0, 1.0, 241)

    def along(X):
        return np.stack([np.interp(turn, np.linspace(0.0, 1.0, len(X)), X[:, k]) for k in range(3)], 1)
    return [(along(X[:, -1]), along(Y[:, 0]), along(N[:, -1])) for (X, N), (Y, _) in zip(bands, bands[1:])]


class RoundsMeet(unittest.TestCase):
    def _parted_mm(self, toy, name):
        """How far apart the edges of two rounds are along the normal: a slit one looks into."""
        return [float(np.percentile(np.abs(np.einsum("ij,ij->i", a - b, n)), 95)) for a, b, n in _edges(toy, name)]

    def test_a_ribbed_cuff_grows_out_of_the_hat(self):
        toy = Toy({
            "name": "hat", "yarn": YARN, "colours": {"main": "#e8a020"},
            "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 9", "dec 6 to 12"], "colour": "main",
                       "end": "closed", "stuff": "firm"},
                      {"id": "hat", "preset": "beanie", "max": 54, "cuff": 2, "colour": "main"}],
            "assembly": [{"part": "head", "axis": [0, 1, 0]},
                         {"part": "hat", "on": "head", "at": {"round": 1, "az": 0}}]})
        loops = [r.loop for r in toy.inst["hat"].p.rounds]
        first = loops.index("rib")
        self.assertGreater(first, 3)
        parted = self._parted_mm(toy, "hat")
        self.assertLess(parted[first - 1], 0.25)
        # (the back posts still sink in between the front posts further down)
        a, b, n = _edges(toy, "hat")[first]
        self.assertGreater(float(np.ptp(np.einsum("ij,ij->i", a - a.mean(0), n))), 0.3)

    def test_a_popcorn_is_one_ball_over_rounds_of_different_counts(self):
        toy = Toy({
            "name": "mat", "yarn": YARN, "colours": {"main": "#b5651d"},
            "parts": [{"id": "mat", "rounds": ["mr 6", "12", "18", "popcorns every 2", "36", "even 1"], "colour": "main",
                       "end": "open", "stuff": "none"}],
            "assembly": [{"part": "mat", "axis": [0, 1, 0]}]})
        self.assertLess(max(self._parted_mm(toy, "mat")), 0.5)

    def test_the_side_of_a_hoof_stands_on_the_rim_of_its_sole(self):
        """Where the fabric turns at once the stitches of both rounds bulge the same way: each in its own, they parted by a slit."""
        for rounds in (["mr 6", "12", "13", "blo 13", "even 1", "11", "10"], ["mr 6", "12", "18", "blo 18", "even 1", "15", "12"]):
            with self.subTest(rounds=rounds):
                toy = Toy({
                    "name": "hoof", "yarn": YARN, "colours": {"main": "#5a4636"},
                    "parts": [{"id": "leg", "rounds": rounds, "colour": "main", "end": "open", "stuff": "medium"}],
                    "assembly": [{"part": "leg", "axis": [0, 1, 0]}]})
                a, b, _ = _edges(toy, "leg")[rounds.index(next(r for r in rounds if r.startswith("blo"))) - 1]
                self.assertLess(float(np.percentile(np.linalg.norm(a - b, axis=1), 95)), 0.15)


if __name__ == "__main__":
    unittest.main()
