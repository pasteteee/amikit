import numpy as np

from amikit.outline import variants, features
from amikit.piece import PieceDef
from amikit.test_shapemath import Y


def test_variants_keep_length_start_and_widest():
    old = [6, 12, 18, 24, 30, 36, 42, 48, 48, 54, 54, 60, 60, 66, 66, 72, 72, 72, 72, 72,
           66, 60, 54, 48, 42, 36, 30, 24, 18, 12, 6]
    vs = variants(old)
    assert len(vs) >= 8
    for kc, kt, v in vs:
        assert len(v) == len(old) and v[0] == 6 and max(v) == 72
        for a, b in zip(v, v[1:]):
            assert b <= a * 2 + 1e-9 and b >= a / 2.0 - 1e-9


def test_features_see_a_triangle():
    yy, xx = np.mgrid[0:200, 0:200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 < 80 ** 2
    tri = (yy > 20) & (yy < 180) & (np.abs(xx - 100) < (yy - 20) * 0.6)   # apex up, broad base
    assert features(tri)["tri"] > features(disc)["tri"] + 0.05


def test_section_keeps_round_length():
    d = {"rounds": ["mr 6", "inc 6 to 36", "even 4", "dec 6 to 6"], "colour": "main",
         "section": [[5, 0.1, -0.15, 0.05], [8, 0.1, -0.15, 0.05]]}
    p = PieceDef("head", d, Y)
    t = 6.5; th = np.linspace(0, 2 * np.pi, 721)
    pts = p.local_points(np.full_like(th, t), th)
    L = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum()
    assert abs(L - 2 * np.pi * float(p.r_t(t))) / L < 0.01
    assert np.ptp(pts[:, 1]) > np.ptp(pts[:, 0])          # a2 < 0: wider (y) than deep (x)
