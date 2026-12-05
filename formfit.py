"""A measured shape -> crochet rounds + real techniques, and how far the written piece is from the shape.

The outline reconstruction (`amikit.shapefit/1`) measures every piece of a toy as slices along an axis: half-width
side to side (rx), half-depth front to back (ry), the slice centre's drift (cx, cy) and bends of the centre line.
This module turns one such target into a normal part spec that a crocheter can make:

- stitch counts from each slice's perimeter / stitch width, rounds spaced by the surface (meridian) arc / round
  height, a magic ring at a pole, a chain ring at an open start, a chain oval when the slices are oval;
- the techniques the engine already models and writes into the pattern: stuffing level, `flatten` (a pressed,
  unstuffed or flat piece), `bend` / `bend.then` (a bent centre line) and `coil` (a spiral tail);
- the counts are corrected against the engine's own stuffed profile (profile.solve: stuffing bulges a run of equal
  rounds), so the piece *as the pattern makes it* matches the measured radii, not the raw perimeters.

The 3D model is always the engine's piece built from the written rounds; the target is only what it is fitted to.
`deviation()` compares the two surfaces after a rigid alignment and reports the max / 95th percentile / mean
distance in mm; a part more than one stitch off is flagged ("this shape needs another piece or another technique").

    python -m amikit.formfit target.json [--yarn DK] [--out fit.json]      # one target -> part + report

Target (one part; the keys of a shapefit/1 part):
    {"profile": [[s_mm, rx, ry, cx, cy], ...],   # cx, cy optional (centre drift toward left / front)
     "bends": [[s_mm, deg, toward_az], ...],      # optional: the centre line turns by deg toward az after s
     "spine": [[x, y, z], ...],                   # optional instead of cx/cy/bends: the centre line itself
                                                  #   (local frame: x = front, y = left, z = along the axis)
     "stuff": "firm"|"medium"|"light"|"none",     # optional (default firm when both ends close, else none)
     "thickness_mm": 4,                           # optional: a flat piece (ear, fin, collar)
     "end": "closed"|"open"}                      # optional: whether the end (s max) is closed
Local frame of a piece (piece.py): +z from the start to the end, x = the front reference (az 0), y = left (az +90).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from .piece import PieceDef
from .rounds import expand, RoundError

DEFAULT_YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
NTH = 96            # samples round a slice
NS = 241            # stations along a target


def ellipse_perimeter(a, b):
    """Ramanujan's second approximation (exact for circles, < 0.04 % off for any ellipse)."""
    a = np.maximum(np.asarray(a, float), 0.0); b = np.maximum(np.asarray(b, float), 0.0)
    s = a + b
    hh = np.where(s > 1e-12, ((a - b) / np.maximum(s, 1e-12)) ** 2, 0.0)
    return np.pi * s * (1 + 3 * hh / (10 + np.sqrt(4 - 3 * hh)))


# ---------------------------------------------------------------------------------------------------------------
# target surface


def _rmf(P):
    """Tangents and rotation-minimising frames (double reflection) along a polyline; the first normal is local x
    (the front reference) made square to the first tangent."""
    d = np.gradient(P, axis=0)
    T = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    n0 = np.array([1.0, 0, 0]) - T[0][0] * T[0]
    if np.linalg.norm(n0) < 1e-6:
        n0 = np.array([0, 1.0, 0]) - T[0][1] * T[0]
    N = [n0 / np.linalg.norm(n0)]
    for i in range(len(P) - 1):
        v1 = P[i + 1] - P[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            N.append(N[-1]); continue
        nL = N[-1] - (2 / c1) * (v1 @ N[-1]) * v1
        tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        n = nL - (2 / c2) * (v2 @ nL) * v2 if c2 > 1e-18 else nL
        n = n - (n @ T[i + 1]) * T[i + 1]
        N.append(n / max(np.linalg.norm(n), 1e-12))
    N = np.array(N)
    B = np.cross(T, N)
    return T, N, B


class Target:
    """A measured piece: slices (half-width w along local y, half-depth d along local x) round a centre line."""

    def __init__(self, form):
        prof = np.array(form["profile"], float)
        prof = prof[np.argsort(prof[:, 0])]
        if prof.shape[1] < 5:
            prof = np.hstack([prof, np.zeros((len(prof), 5 - prof.shape[1]))])
        s, w, d, cx, cy = prof.T
        self.s0, self.s1 = float(s[0]), float(s[-1])
        L = self.s1 - self.s0
        self.form = form
        self.thickness = form.get("thickness_mm")
        u = np.linspace(0.0, 1.0, NS)
        su = self.s0 + u * L
        # measured slices are noisy (a traced outline, 1-2 mm apart): smooth them over ~ half a round so the surface
        # arc (which sets the number of rounds) is not inflated by jitter; the ends keep their values (poles)
        sig = float(form.get("smooth_mm", 2.0))
        if sig > 0 and len(s) > 4:
            def sm(v):
                v = np.asarray(v, float)
                K = np.exp(-0.5 * ((s[:, None] - s[None, :]) / sig) ** 2)
                out = (K @ v) / K.sum(1)
                out[0], out[-1] = v[0], v[-1]
                return out
            w, d, cx, cy = sm(w), sm(d), sm(cx), sm(cy)
        ip = (lambda v: PchipInterpolator(s, v)(su)) if len(s) > 2 else (lambda v: np.interp(su, s, v))
        self.w = np.maximum(ip(w), 0.0)
        self.d = np.maximum(ip(d), 0.0)
        if self.thickness:
            self.d = np.minimum(self.d, float(self.thickness) / 2) if np.all(self.d > 0) else self.d
        self.closed_start = bool(form.get("closed_start", w[0] + d[0] < 0.6))
        self.closed_end = form.get("end", "closed" if w[-1] + d[-1] < 0.6 else "open") == "closed"
        if form.get("spine"):
            P = np.array(form["spine"], float)
            seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            C = np.stack([np.interp(u * seg[-1], seg, P[:, k]) for k in range(3)], axis=1)
        else:
            # straight axis + centre drift (cx toward left = local y, cy toward front = local x) + bends
            C = np.stack([ip(cy), ip(cx), su - self.s0], axis=1)
            for sb, deg, az in sorted(form.get("bends", []) or []):
                a = math.radians(float(az))
                axis_dir = np.array([math.cos(a), math.sin(a), 0.0])        # the way the centre line turns
                k = np.searchsorted(su, sb)
                if k >= NS - 1:
                    continue
                piv = C[k].copy()
                # turn smoothly over ~2 rounds so the bend has a radius (crochet cannot fold sharply)
                span = max(4.0, 0.08 * L)
                for j in range(k, NS):
                    f = min(1.0, (su[j] - sb) / span)
                    ang = math.radians(float(deg)) * f
                    v = C[j] - piv
                    # rotate v in the plane (z, axis_dir) by ang
                    vz = v[2]; vd = v @ axis_dir
                    rest = v - vz * np.array([0, 0, 1.0]) - vd * axis_dir
                    C[j] = piv + rest + (vz * math.cos(ang) - vd * math.sin(ang)) * np.array([0, 0, 1.0]) \
                        + (vz * math.sin(ang) + vd * math.cos(ang)) * axis_dir
        self.C = C
        self.T, self.N, self.B = _rmf(C)
        if not form.get("spine") and not form.get("bends"):
            # measured slices lie square to the frame's axis, their centres drifting (shapefit): a leg whose slices
            # drift sideways is a slanted solid with level slices (a foot), not a tilted tube
            self.N = np.tile([1.0, 0.0, 0.0], (NS, 1))
            self.B = np.tile([0.0, 1.0, 0.0], (NS, 1))
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        self.sl = seg                                          # arc along the centre line per station
        self.P = ellipse_perimeter(self.w, self.d)
        self.R = self.P / (2 * np.pi)
        pts = self.surface()
        dm = np.linalg.norm(np.diff(pts, axis=0), axis=2).mean(axis=1)
        self.S = np.concatenate([[0.0], np.cumsum(dm)])       # mean meridian arc (along the surface)
        self.stuff = form.get("stuff") or ("firm" if (self.closed_end and not self.thickness) else "none")

    def surface(self, nth=NTH):
        th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
        x = self.d[:, None] * np.cos(th)[None]
        y = self.w[:, None] * np.sin(th)[None]
        return self.C[:, None, :] + x[..., None] * self.N[:, None, :] + y[..., None] * self.B[:, None, :]

    def dense(self, nth=NTH):
        return self.surface(nth).reshape(-1, 3)

    def at_arc(self, A, arr):
        return np.interp(A, self.S, arr)

    def aspect(self):
        """Median slice aspect over the middle of the piece: (long half-axis / short, long axis 'side'|'front')."""
        k0, k1 = int(0.2 * NS), int(0.8 * NS)
        w, d = self.w[k0:k1], self.d[k0:k1]
        ok = (w > 0.5) & (d > 0.5)
        if not ok.any():
            return 1.0, "side"
        q = float(np.median(np.maximum(w[ok], d[ok]) / np.minimum(w[ok], d[ok])))
        return q, ("side" if np.median(w[ok]) >= np.median(d[ok]) else "front")


# ---------------------------------------------------------------------------------------------------------------
# rounds from the target


def _march(T: Target, h, closed_end, h_scale=1.0):
    """Meridian arcs of the round boundaries: boundary 0 = the start, then one round height apart along the surface;
    a closed end ends at its pole (the gathered closing hole, ~0.9 x the last radius away)."""
    hh = h * h_scale
    Send = float(T.S[-1])
    R = lambda A: float(T.at_arc(A, T.R))
    out = [0.0]
    if T.closed_start:
        x = 0.6 * hh
        for _ in range(30):                     # the magic ring's stitches run radially: seg = max(r1, 0.6 h)
            x = max(R(x), 0.6 * hh)
        out.append(min(x, Send))
    while True:
        x = out[-1]
        rem = Send - x
        if closed_end:
            if rem <= 0.9 * R(x) + 0.5 * hh or rem <= hh * 0.6:
                if out[-1] < Send - 1e-6:
                    out.append(Send)
                break
        elif rem < 0.5 * hh:
            out[-1] = Send if len(out) > 2 else out[-1]
            break
        out.append(x + hh)
    return np.array(out)


def _legal(counts, start_kind):
    """Clamp a count sequence to what can be crocheted: +100 % / -50 % per round, a ring of 3-12 at a pole."""
    c = [int(max(3, round(x))) for x in counts]
    if start_kind == "mr":
        # a magic ring of 6 is what designers start a ball with (5 on a thin tube, up to 8 on a wide flat start)
        c[0] = int(np.clip(max(c[0], 6) if len(c) > 1 and c[1] >= 9 else c[0], 4, 8))
    for i in range(1, len(c)):
        c[i] = int(np.clip(c[i], (c[i - 1] + 1) // 2, 2 * c[i - 1]))
        c[i] = max(c[i], 3)
    return c


def steps_from_counts(counts, start="mr", chain=None, blo=()):
    """Counts -> spec steps a person reads easily: 'mr 6', 'inc 6 to 36', 'even 4', 'dec 6 to 12', bare numbers;
    rounds in `blo` (1-based) are worked in back loops only ('blo N': a fold line - a flat top or sole's edge)."""
    blo = set(blo)
    if blo:
        steps = steps_from_counts(counts, start, chain)[:1]
        i, n = 1, len(counts)
        while i < n:
            if i + 1 in blo:
                steps.append(f"blo {counts[i]}")
                i += 1
                continue
            j = i
            while j < n and j + 1 not in blo:
                j += 1
            sub = steps_from_counts([counts[i - 1]] + list(counts[i:j]), "mr")[1:]
            steps += sub
            i = j
        return steps
    if start == "ch":
        steps = [f"ch {chain}"]
    elif start == "ring":
        steps = [f"ring {counts[0]}"]
    else:
        steps = [f"mr {counts[0]}"]
    i, n = 1, len(counts)
    while i < n:
        prev = counts[i - 1]
        c = counts[i]
        if c == prev:
            j = i
            while j < n and counts[j] == prev:
                j += 1
            steps.append(f"even {j - i}")
            i = j
            continue
        dlt = c - prev
        j = i + 1
        while j < n and counts[j] - counts[j - 1] == dlt:
            j += 1
        if j - i >= 2:
            steps.append(f"{'inc' if dlt > 0 else 'dec'} {abs(dlt)} to {counts[j - 1]}")
            i = j
        else:
            steps.append(str(c))
            i += 1
    return steps


def _folds(T: Target, bounds, max_round):
    """Rounds whose bottom edge is a sharp turn of the measured meridian (a flat top or a flat sole meeting the
    side): worked in back loops only, so the fabric folds there instead of doming."""
    z = np.array([float(np.interp(A, T.S, T.sl)) for A in bounds])
    r = np.array([float(T.at_arc(A, T.R)) for A in bounds])
    out = []
    # a turn spread over two rounds counts too (a flat-bottomed head's rounded edge)
    for i in range(2, len(bounds) - 2):
        v1 = np.array([r[i] - r[i - 2], z[i] - z[i - 2]]); v2 = np.array([r[i + 2] - r[i], z[i + 2] - z[i]])
        if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
            continue
        c = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > 62 and r[i] > 0.5 * T.R.max() and 2 <= i + 1 <= max_round:
            if not any(abs(i + 1 - o) <= 2 for o in out):
                out.append(i + 1)
    for i in range(1, len(bounds) - 1):
        v1 = np.array([r[i] - r[i - 1], z[i] - z[i - 1]]); v2 = np.array([r[i + 1] - r[i], z[i + 1] - z[i]])
        if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
            continue
        c = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > 38 and r[i] > 2.5 * T.R.max() / 10:
            if 2 <= i + 1 <= max_round and not any(abs(i + 1 - o) <= 2 for o in out):
                out.append(i + 1)
    return sorted(out)


def _part_from(T: Target, counts, start, chain, oval_axis, closed, stuff, flatten, blo=()):
    steps = steps_from_counts(counts, start, chain, blo)
    part = {"rounds": steps, "end": "closed" if closed else "open", "stuff": stuff}
    if start == "ch" and oval_axis == "front":
        part["oval_axis"] = "front"
    if flatten > 0.02:
        part["flatten"] = round(float(flatten), 2)
    return part


def _counts_for(T: Target, bounds, w, start, chain_len):
    """Stitches of each round = the slice perimeter at its top boundary / stitch width."""
    P = np.array([T.at_arc(A, T.P) for A in bounds])
    if start == "mr":
        top = P[1:]
    else:
        top = P[1:] if len(P) > 1 else P
    if start == "ring":
        top = np.concatenate([[P[0]], P[1:]])
    if T.closed_end:
        top = top[:-1]                          # the last boundary is the closing pole, not a round
    n = top / w
    if start == "ch":
        n = np.maximum(n, 2 * chain_len)
    return n


def fit(form, yarn=None, iters=10, verbose=False):
    """Fit one target. Returns (part spec, report dict)."""
    yarn = dict(DEFAULT_YARN, **(yarn or {}))
    w, h = float(yarn["stitch_mm"]), float(yarn["round_mm"])
    T = Target(form)
    closed = T.closed_end
    q, long_axis = T.aspect()
    stuff = T.stuff
    flat = bool(T.thickness) or (stuff in ("none", "light") and q > 1.6)
    # oval sections: a chain-oval start for stuffed pieces, pressing (flatten) for unstuffed / flat ones
    start = "mr" if T.closed_start else "ring"
    chain = None
    flatten = 0.0
    oval_axis = "side"
    if flat:
        qq = 1.0 / q                           # short / long half-axis
        flatten = float(np.clip((1 - qq) / (1 + 0.571 * qq), 0.0, 0.92))
    elif q > 1.06 and T.closed_start:
        # a chain-oval start: its straight part (chain - 2 stitches) is the difference of the long and short
        # half-axes x 2 (a stadium of the same width and depth); worth it from 2 straight stitches on
        k0, k1 = int(0.2 * NS), int(0.8 * NS)
        a = np.maximum(T.w, T.d)[k0:k1]; b = np.minimum(T.w, T.d)[k0:k1]
        Lo = float(np.median(2 * (a - b)))
        if Lo >= 1.5 * w:
            chain = max(3, int(round(Lo / w)) + 2)
            start = "ch"
            oval_axis = long_axis
    # flatten presses along local x (front): a piece wider front-to-back is pressed side to side instead
    roll = 90 if (flat and long_axis == "front") else 0

    L_t = float(np.linalg.norm(T.C[-1] - T.C[0])) if not T.form.get("spine") else float(T.sl[-1])

    def build(hs, g):
        bounds = _march(T, h, closed, hs)
        raw = _counts_for(T, bounds, w, start, chain or 0)
        if len(raw) < 1:
            raw = np.array([6.0])
        if g is None or len(g) != len(raw):
            g = np.ones(len(raw))
        n_want = raw * g
        if start == "ch":
            n_want = np.maximum(n_want, 2 * chain)        # a chain oval's rounds never go below its first round
            n_want[0] = 2 * chain
        counts = _legal(n_want, "mr" if start == "mr" else start)
        blo = _folds(T, bounds, len(counts)) if stuff != "none" else []
        part = _part_from(T, counts, start, chain, oval_axis, closed, stuff, flatten, blo)
        try:
            pdef = PieceDef("fit", part, yarn)
        except RoundError as ex:                    # (should not happen: counts are legal)
            raise RuntimeError(f"formfit: illegal rounds {part['rounds']}: {ex}")
        rep = deviation(T, pdef, roll=roll)
        # the silhouette counts: in the measured frame (pole on the measured start, no alignment) a piece that is
        # too long or too short is off by the difference at its end; the widest radius is scored too
        L_b = float(pdef.zb.max() - pdef.zb.min())
        Rb_max = float(pdef.rb.max() + pdef.oval / np.pi)
        rep["len_mm"] = [round(L_b, 1), round(L_t, 1)]
        score = rep["p95_mm"] + 0.5 * rep["mean_mm"] + 0.25 * abs(L_b - L_t) + 0.25 * abs(Rb_max - float(T.R.max()))
        s_b = [round(float(T.at_arc(A, np.linspace(T.s0, T.s1, NS))), 2) for A in bounds]
        if T.closed_end:
            s_b = s_b[:len(counts) + 1] + [round(T.s1, 2)]
        rep["s_bounds"] = s_b[:pdef.M + 1]
        return score, part, rep, pdef, g, counts

    def regain(g, pdef, counts):
        # built boundary radius vs the measured radius at the same fraction of the length along the axis (what a
        # silhouette shows), damped
        zb = pdef.zb - pdef.zb[0]
        frac = zb / max(float(zb[-1]), 1e-9)
        Rt = np.interp(frac, T.sl / max(T.sl[-1], 1e-9), T.R)
        Rb = pdef.rb + (pdef.oval / np.pi if pdef.oval > 0 else 0.0)
        idx = np.arange(1, 1 + len(counts))
        ratio = np.where(Rb[idx] > 0.8, Rt[idx] / np.maximum(Rb[idx], 0.8), 1.0)
        gg = g * np.clip(ratio, 0.75, 1.3) ** 0.7
        return gg[:len(g)] if len(gg) >= len(g) else np.concatenate([gg, g[len(gg):]])

    best = None
    # round spacing: stuffing domes flat ends and rounds off a boxy outline, so the same meridian makes a longer
    # piece; search the spacing (coarse, then fine) and correct the counts at each spacing a few times
    def run(hs, n_in):
        nonlocal best
        g = None
        for _ in range(n_in):
            sc, part, rep, pdef, g, counts = build(hs, g)
            if verbose:
                print(round(hs, 3), part["rounds"], rep["len_mm"], rep["p95_mm"], rep["mean_mm"], round(sc, 2))
            if best is None or sc < best[0]:
                best = (sc, part, rep, pdef, hs, g.copy())
            g = regain(g, pdef, counts)
    for hs in np.linspace(0.7, 1.35, max(4, iters)):
        run(float(hs), 3)
    hs0 = best[4]
    for m in (0.94, 0.97, 1.03, 1.06):
        run(hs0 * m, 4)
    _, part, rep, pdef = best[:4]
    # a bent centre line -> bend / bend.then / coil, in rounds of the fitted piece
    bend = fit_bend(T, pdef)
    if bend:
        # (the bend's direction as the engine applies it: try the measured side and the opposite one)
        tries = []
        for flip in (0.0, 180.0):
            b = json.loads(json.dumps(bend))
            b["toward_az"] = round(((b["toward_az"] + flip + 180) % 360) - 180, 1)
            part["bend"] = b
            tries.append((deviation(T, PieceDef("fit", part, yarn), roll=roll, bend=b), b))
        rep_b, b = min(tries, key=lambda x: x[0]["p95_mm"])
        if rep_b["p95_mm"] + 0.5 * rep_b["mean_mm"] < rep["p95_mm"] + 0.5 * rep["mean_mm"] - 0.3:
            part["bend"], rep = b, dict(rep_b, s_bounds=rep["s_bounds"], len_mm=rep["len_mm"])  # (its own tilt)
        else:
            part.pop("bend")
    if roll:
        part["_roll"] = roll
    rep["flag"] = rep["max_mm"] > w * 1.0 and rep["p95_mm"] > 0.75 * w
    rep["stitch_mm"] = w
    rep["rounds"] = len(pdef.counts)
    rep["target_aspect"] = round(q, 2)
    return part, rep


# ---------------------------------------------------------------------------------------------------------------
# bends


def fit_bend(T: Target, pdef: PieceDef, min_deg=12.0):
    """The centre line's turns -> the engine's bend (one), bend.then (a chain) or coil (a spiral past ~300°).
    Rounds are found from the fraction of the length (the stuffed piece's rounds keep their order)."""
    # tangents smoothed over about a round's height: the measured centre line wobbles by a millimetre from slice to
    # slice, and summed absolute turns of that noise read as a bend that is not there
    k = max(1, int(round(pdef.h / max(float(T.sl[-1]), 1e-6) * NS)))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    Tn = np.stack([np.convolve(np.pad(T.T[:, j], k, mode="edge"), ker, mode="valid") for j in range(3)], 1)
    Tn = Tn / np.linalg.norm(Tn, axis=1, keepdims=True)
    ang = np.arccos(np.clip(np.sum(Tn[1:] * Tn[:-1], axis=1), -1, 1))
    total = float(np.degrees(ang.sum()))
    if total < min_deg:
        return None
    ds = np.diff(T.sl)
    kappa = ang / np.maximum(ds, 1e-9)
    thr = max(np.radians(min_deg) / max(T.sl[-1], 1e-6) * 0.6, 0.6 * float(np.median(kappa[kappa > 0])) if
              (kappa > 0).any() else 0)
    on = kappa > thr
    # connected segments
    segs = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    # merge segments closer than one round
    L = T.sl[-1]
    gap = 1.2 * pdef.h / max(L, 1e-6) * NS
    merged = []
    for s_ in segs:
        if merged and s_[0] - merged[-1][1] < gap:
            merged[-1][1] = s_[1]
        else:
            merged.append(s_)
    merged = [m for m in merged if np.degrees(ang[m[0]:m[1]].sum()) >= min_deg * 0.5]
    if not merged:
        return None
    nR = pdef.N

    def rnd(k):                                 # station index -> round parameter (1-based middle)
        return float(np.clip(k / (NS - 1) * nR + 0.5, 1, nR))

    def turn(k0, k1):
        a, b = Tn[k0], Tn[min(k1, NS - 1)]
        deg = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
        v = b - (b @ a) * a
        ph = float(np.degrees(np.arctan2(v @ T.B[k0], v @ T.N[k0]))) if np.linalg.norm(v) > 1e-9 else 0.0
        return deg, ph

    if total > 300 and len(merged) <= 2:
        # a spiral winds toward the free end: the start of a piece sewn by its opening (a tail), else the end
        k0, k1 = merged[0][0], merged[-1][1]
        kk = kappa[k0:k1]
        m = max(len(kk) // 5, 1)
        k_start, k_end = kk[:m].mean() + 1e-9, kk[-m:].mean() + 1e-9
        free_start = not pdef.closed
        q = float(np.clip(k_start / k_end if free_start else k_end / k_start, 1.0, 8.0))
        _, ph = turn(k0, k0 + 3)
        return {"deg": round(total), "at": round(rnd(k1 if free_start else k0), 1), "over": 2, "coil": round(q, 1),
                "toward_az": round(ph, 1)}
    chain = []
    for k0, k1 in merged[:4]:
        deg, ph = turn(max(k0 - 1, 0), k1)
        chain.append({"deg": round(deg, 1), "at": round(rnd((k0 + k1) / 2), 1),
                      "over": round(max(1.0, (k1 - k0) / (NS - 1) * nR), 1), "toward_az": round(ph, 1)})
    b = dict(chain[0])
    if len(chain) > 1:
        b["then"] = [{"deg": c["deg"], "at": c["at"], "over": c["over"],
                      "twist": round(((c["toward_az"] - chain[0]["toward_az"] + 180) % 360) - 180, 1)} for c in chain[1:]]
    return b


# ---------------------------------------------------------------------------------------------------------------
# deviation


def _kabsch(A, B):
    """Rotation R and translation t minimising |R A + t - B| (rows are points)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def piece_points(pdef: PieceDef, roll=0.0, bend=None, ku=3):
    """The built piece's local surface, sampled round by round (bend toward its fitted direction; an open piece is
    sewn by its opening, so its free start is the part that bends, as toy.py places it)."""
    t = np.linspace(0.0, pdef.M, max(ku * pdef.M, 8) + 1)
    th = np.linspace(0, 2 * np.pi, NTH, endpoint=False)
    TT, HH = np.meshgrid(t, th, indexing="ij")
    kw = {}
    if bend:
        kw["bend_phi"] = math.radians(float(bend.get("toward_az", 0.0)))
        kw["bend_free_start"] = not pdef.closed
    P = pdef.local_points(TT, HH + math.radians(roll), **kw)
    return P.reshape(-1, 3)


def _rot_to(a, b):
    """The smallest rotation taking direction a to direction b."""
    a = np.asarray(a, float) / max(np.linalg.norm(a), 1e-12); b = np.asarray(b, float) / max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def deviation(T: Target, pdef: PieceDef, roll=0.0, bend=None, icp=0):
    """Surface distance between the target and the built piece after a rigid alignment (ICP from the axes'
    starts): max, 95th percentile and mean of the symmetric nearest-surface distance, in mm."""
    A = piece_points(pdef, roll, bend)
    B = T.dense()
    tb = cKDTree(B)
    if not icp:
        # in the measured frame, no alignment: the magic ring's pole on the measured start, the piece along the
        # measured axis, as shapefit_build places it (a wrong bend direction or a tilt counts in full)
        kw = {}
        if bend:
            kw["bend_phi"] = math.radians(float(bend.get("toward_az", 0.0)))
            kw["bend_free_start"] = not pdef.closed
        # the piece's axis is the measured centre line's chord (start centre -> end centre): a leg whose slices
        # drift sideways along the outline's axis is a straight leg standing at that slant
        # (or along the frame's axis, or the measured solid's own long axis through the start: whichever fits; a
        # round head's chord follows the neck's cut, not the head)
        a0 = pdef.anchor(0.0, **kw)
        ab = pdef.anchor(float(pdef.M), **kw) - a0
        cands = [np.eye(3), _rot_to(ab, T.C[-1] - T.C[0]), _rot_to(ab, B.mean(0) - T.C[0]) @ _rot_to(
            A.mean(0) - a0, ab) if np.linalg.norm(A.mean(0) - a0) > 1e-6 else np.eye(3)]
        best = None
        for Rt in cands:
            X = (A - a0) @ Rt.T + T.C[0]
            d1, _ = tb.query(X)
            d2, _ = cKDTree(X).query(B)
            dd = np.concatenate([d1, d2])
            if best is None or dd.mean() + 0.3 * np.percentile(dd, 95) < best[0]:
                best = (dd.mean() + 0.3 * np.percentile(dd, 95), dd, Rt)
        _, d, Rt = best
        return {"max_mm": round(float(d.max()), 2), "p95_mm": round(float(np.percentile(d, 95)), 2),
                "mean_mm": round(float(d.mean()), 2), "tilt": [[round(float(x), 5) for x in r] for r in Rt]}
    A0 = A

    def rot_to(a, b):
        a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
        v = np.cross(a, b); c = float(a @ b)
        if np.linalg.norm(v) < 1e-9:
            return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + K + K @ K * (1 / (1 + c))

    # start from the identity and from the rotations that line up the start or the end segments (a piece bent
    # near its seam is turned as a whole relative to the measured one: ICP alone does not cross a big angle)
    nA = max(len(A0) // 6, 1)
    ca = A0[:nA].mean(0), A0[-nA:].mean(0)
    cb = T.C[:NS // 6].mean(0), T.C[-NS // 6:].mean(0)
    mid_a, mid_b = A0[len(A0) // 2 - nA // 2: len(A0) // 2 + nA // 2].mean(0), T.C[NS // 2]
    inits = [np.eye(3), rot_to(mid_a - ca[0], mid_b - cb[0]), rot_to(ca[1] - mid_a, cb[1] - mid_b)]
    best = None
    for R in inits:
        tvec = B.mean(0) - (A0 @ R.T).mean(0)
        for _ in range(icp):
            X = A0 @ R.T + tvec
            _, j = tb.query(X)
            R, tvec = _kabsch(A0, B[j])
        X = A0 @ R.T + tvec
        d1, _ = tb.query(X)
        d2, _ = cKDTree(X).query(B)
        d = np.concatenate([d1, d2])
        if best is None or d.mean() < best.mean():
            best = d
    d = best
    return {"max_mm": round(float(d.max()), 2), "p95_mm": round(float(np.percentile(d, 95)), 2),
            "mean_mm": round(float(d.mean()), 2)}


# ---------------------------------------------------------------------------------------------------------------
# spec hook: a part with "form" and "rounds": "auto"

_CACHE: dict = {}
_VERSION = "formfit-14"            # bump when fit() changes, so cached fits are redone


def round_of_s(s_b, s):
    """Position along a fitted piece in mm from its start -> its round (r = the middle of round r)."""
    s_b = np.asarray(s_b, float)
    t = float(np.interp(float(s), s_b, np.arange(len(s_b), dtype=float)))
    return round(t + 0.5, 2)


def _s_to_rounds(spec, pid, s_b):
    """Coordinates written along a measured piece in mm (`s_mm`) -> rounds of its fitted pattern:
    part colour zones `{"s_mm": [a, b]}` (a band) / ellipse `"center_s": [s, az]` / shape `"shape_s"` / patch
    `"at": {"s_mm": s, "az": a}`; face items on the piece `"at": {"s_mm": s, "az": a}` / `"points_s"`; assembly
    entries on it `"at": {"s_mm": s, "az": a}`."""
    R = lambda s: round_of_s(s_b, s)

    def at_fix(at):
        if isinstance(at, dict) and "s_mm" in at:
            at["round"] = R(at.pop("s_mm"))

    for p in spec["parts"]:
        if p.get("id") != pid:
            continue
        for z in p.get("colours", []) or []:
            if "s_mm" in z:
                a, b = z.pop("s_mm")
                z["rounds"] = [max(1, int(math.floor(R(a) + 0.5))), max(1, int(math.floor(R(b))))]
            if "ellipse" in z and "center_s" in z["ellipse"]:
                s_, az = z["ellipse"].pop("center_s")
                z["ellipse"]["center"] = [R(s_), az]
                if "radii_s" in z["ellipse"]:
                    rs, ra = z["ellipse"].pop("radii_s")
                    z["ellipse"]["radii"] = [round(R(s_ + rs) - R(s_), 2), ra]
            if "shape_s" in z:
                z["shape"] = [[R(s_), az] for s_, az in z.pop("shape_s")]
            if "patch" in z and isinstance(z["patch"].get("at"), dict) and z["patch"].get("on") in (None, pid):
                at_fix(z["patch"]["at"])
    for f in spec.get("face", []):
        if f.get("on") == pid:
            at_fix(f.get("at"))
            if "points_s" in f:
                f["points"] = [[R(s_), az] for s_, az in f.pop("points_s")]
    for e in spec.get("assembly", []):
        if e.get("on") == pid:
            at_fix(e.get("at"))
    for p in spec["parts"]:                         # patches of other parts that name this one
        for z in p.get("colours", []) or []:
            if "patch" in z and z["patch"].get("on") == pid:
                at_fix(z["patch"].get("at"))


def frame_az_sign(axis, front=None):
    """+1 when az (toward the toy's left) runs the same way as the frame's own angle (toward axis x front) on a
    piece whose start -> end axis is `axis`, else -1 (toy.Instance.set_frame's rule)."""
    from .toy import Instance
    inst = Instance(None, "_")
    inst.set_frame(np.asarray(axis, float), None if front is None else np.asarray(front, float))
    return float(inst.az_sign)


def _entry_az_sign(spec, pid):
    for e in spec.get("assembly", []):
        if e.get("part") != pid:
            continue
        if "on" not in e:
            return frame_az_sign(e.get("axis", [0, 1, 0]), e.get("front"))
        if "dir" not in e:
            return 1.0
        d = np.asarray(e["dir"], float)
        part = next((q for q in spec["parts"] if q.get("id") == pid), {})
        attach = "start" if e.get("wear") else e.get("attach", "end")
        return frame_az_sign(-d if attach == "end" else d, e.get("front"))
    return 1.0


def expand_forms(spec):
    """Parts that carry a measured `form` and `"rounds": "auto"` get their rounds and techniques fitted (the form
    is kept only as a record; the geometry is the written rounds'). Returns (spec, reports); a spec without such
    parts is returned as it is."""
    parts = spec.get("parts", [])
    if not any(isinstance(p, dict) and p.get("form") and p.get("rounds") == "auto" for p in parts):
        return spec, {}
    import copy
    spec = copy.deepcopy(spec)
    yarn = dict(DEFAULT_YARN, **spec.get("yarn", {}))
    reports = {}
    for p in spec["parts"]:
        if not (p.get("form") and p.get("rounds") == "auto"):
            continue
        key = json.dumps([p["form"], yarn, p.get("stuff"), p.get("end")], sort_keys=True)
        if key not in _CACHE:
            import hashlib
            import os
            from pathlib import Path
            cdir = Path(os.environ.get("AMIKIT_FORM_CACHE", "/tmp/amikit_formfit"))
            cf = cdir / (hashlib.sha1((key + _VERSION).encode()).hexdigest() + ".json")
            if cf.exists():
                _CACHE[key] = tuple(json.loads(cf.read_text()))
            else:
                form = dict(p["form"])
                for k in ("stuff", "end"):
                    if k in p and k not in form:
                        form[k] = p[k]
                _CACHE[key] = fit(form, yarn)
                try:
                    cdir.mkdir(parents=True, exist_ok=True)
                    cf.write_text(json.dumps(_CACHE[key]))
                except OSError:
                    pass
        fitted, rep = _CACHE[key]
        fitted = json.loads(json.dumps(fitted))
        roll = fitted.pop("_roll", 0)
        for k, v in fitted.items():
            if k == "rounds" or k not in p:
                p[k] = v
        p["form_fit"] = {k: rep[k] for k in ("max_mm", "p95_mm", "mean_mm")}
        p.pop("form")
        _s_to_rounds(spec, p["id"], rep["s_bounds"])
        if fitted.get("bend") and "toward_az" in fitted["bend"]:
            # fitted in the piece's own frame (angle from its front reference toward axis x front); the spec's az
            # runs toward the toy's left, which is the other way round on a piece whose frame is left-handed there
            sg = _entry_az_sign(spec, p["id"])
            fitted["bend"]["toward_az"] = round(((fitted["bend"]["toward_az"] * sg) + 180) % 360 - 180, 1)
            p["bend"] = fitted["bend"]
        if roll:
            for e in spec.get("assembly", []):
                if e.get("part") == p["id"] and "roll" not in e:
                    e["roll"] = roll
        if rep.get("tilt") is not None:
            # placed as measured: the piece stands along the measured centre line's chord, which the fit lined up
            # in the piece's frame (x front, y axis x front, z axis)
            Rt = np.asarray(rep["tilt"], float)
            for e in spec.get("assembly", []):
                if e.get("part") == p["id"] and e.get("start_mm") is not None and e.get("dir") is not None:
                    z = -np.asarray(e["dir"], float); z /= np.linalg.norm(z)
                    x = np.asarray(e.get("front", [0, 0, 1]), float); x = x - (x @ z) * z; x /= np.linalg.norm(x)
                    R0 = np.stack([x, np.cross(z, x), z], 1)
                    R1 = R0 @ Rt
                    e["dir"] = [round(-float(v), 4) for v in R1[:, 2]]
                    e["front"] = [round(float(v), 4) for v in R1[:, 0]]
        reports[p["id"]] = rep
    return spec, reports


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.formfit")
    ap.add_argument("target")
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    form = json.load(open(a.target))
    part, rep = fit(form, form.get("yarn"), verbose=a.v)
    print(json.dumps({"part": part, "report": rep}, indent=1))
    if a.out:
        json.dump({"part": part, "report": rep}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
