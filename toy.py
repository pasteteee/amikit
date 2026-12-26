"""Toy spec (JSON) -> placed pieces -> one scene of meshes with stitch relief, face details and colour charts.

World frame: X = the toy's left (viewer's right in a front view), Y = up, Z = front (toward the viewer).
Azimuth `az` on a piece: degrees around the piece from its front reference; +90 is toward the toy's left (+X).
A round position `round: r` means the middle of round r; `12.5` is between rounds 12 and 13.
See SPEC.md for the full format.
"""
from __future__ import annotations
import copy
import hashlib
import json
import re
import threading
import zlib
from collections import OrderedDict
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from . import yarns
from .piece import LOOP_MM, PieceDef, brim_round, pointed, stitch_height, LEAN, RIB_CODE, RIB_DEEP, _smoothstep
from .rounds import op_cp

DEFAULT_YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
BAND_WIDTH, BAND_STEP, BAND_AGAINST = 0.3, 1.1, 2.0   # the light band up a flat ear (`_steady_band`): what a stitch too many or too
                              # few costs (squared), a stitch its edge moves by, a round where it goes to the side or widens or
                              # narrows without the ear
TASSEL_STRANDS = (5, 11)      # how many strands of a tassel are inside, how many outside
MAT = {"yarn": 0, "plastic": 1, "thread": 2, "felt": 3, "wood": 5, "metal": 6, "button": 7}      # (4: the floor)
WOOD, METAL = "#dcb586", "#b4b8bf"          # beech and steel, when the palette has no colour of that name
WORLD_X = np.array([1.0, 0, 0]); WORLD_Y = np.array([0, 1.0, 0]); WORLD_Z = np.array([0, 0, 1.0])


def _norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def hex_rgb(c):
    if isinstance(c, (list, tuple)):
        a = np.array(c, float)
        return a / 255.0 if a.max() > 1.0 else a
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def _az_in(az, rng):
    lo, hi = rng
    if hi - lo >= 360:
        return np.ones(np.shape(az), bool)
    az = (az + 180) % 360 - 180
    lo = (lo + 180) % 360 - 180; hi = (hi + 180) % 360 - 180
    return (az >= lo) & (az <= hi) if lo <= hi else (az >= lo) | (az <= hi)


def _in_polygon(rnd, az, poly):
    """Stitch centres (round number, az array) inside a polygon of [round, az] points.

    Vertices are taken literally (no wrapping): a shape across the back seam is written with az beyond 180
    (e.g. 150..210). Each stitch is tested at az, az-360 and az+360."""
    poly = np.asarray(poly, float)
    y = float(rnd)
    az = np.asarray(az, float)
    out = np.zeros(np.shape(az), bool)
    n = len(poly)
    for shift in (-360.0, 0.0, 360.0):
        x = az + shift
        inside = np.zeros(np.shape(x), bool)
        for k in range(n):
            y1, x1 = poly[k]; y2, x2 = poly[(k + 1) % n]
            if (y1 > y) != (y2 > y):
                xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                inside ^= x < xc
        out |= inside
    return out


def _surface_project(parent, X):
    """Nearest points on a piece's surface (weighted over 8 samples: smooth) and the normals there."""
    tree, SP, SN, _ = parent.kd()
    dist, idx = tree.query(X, k=8)
    wgt = 1.0 / np.maximum(dist, 1e-3) ** 2
    wgt /= wgt.sum(1, keepdims=True)
    Nw = _norm(np.einsum("ij,ijk->ik", wgt, SN[idx]))
    Pw = np.einsum("ij,ijk->ik", wgt, SP[idx])
    sdv = np.einsum("ij,ij->i", X - Pw, Nw)
    return X - sdv[:, None] * Nw, Nw


def _surface_grid(parent, P, ex, ey, xs, ys, step=0.8):
    """A rectangle of fabric laid on a curved piece without stretching: from P walk along the surface in direction
    ex to each distance xs (signed, mm), then from each of those points along the surface in the transported
    direction ey to each distance ys. Returns points (len(xs), len(ys), 3) and normals."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)

    def walk(Q0, N0, T0, dists):
        """Walk every start point (k, 3) along its tangent T0 to each of the sorted signed `dists`."""
        k = len(Q0)
        outQ = np.zeros((k, len(dists), 3)); outN = np.zeros((k, len(dists), 3))
        outT = np.zeros((k, len(dists), 3))
        for sgn in (1.0, -1.0):
            idx = [i for i, d in enumerate(dists) if (d > 0 if sgn > 0 else d <= 0)]
            idx.sort(key=lambda i: abs(dists[i]))
            Q, N, T = Q0.copy(), N0.copy(), T0 * sgn
            gone = 0.0
            for i in idx:
                target = abs(dists[i])
                while gone < target - 1e-9:
                    h = min(step, target - gone)
                    Qn, Nn = _surface_project(parent, Q + T * h)
                    flip_edge = np.einsum("ij,ij->i", N, Nn) < 0.05
                    if np.any(flip_edge):
                        Qn = np.where(flip_edge[:, None], Q, Qn)
                        Nn = np.where(flip_edge[:, None], N, Nn)
                    Q, N = Qn, Nn
                    T = _norm(T - np.einsum("ij,ij->i", T, N)[:, None] * N)
                    gone += h
                outQ[:, i] = Q; outN[:, i] = N; outT[:, i] = T * sgn
        return outQ, outN, outT

    Q0, N0 = _surface_project(parent, np.asarray(P, float)[None])
    T0 = _norm((ex - (ex @ N0[0]) * N0[0])[None])
    Qx, Nx, Tx = walk(Q0, N0, T0, xs)                       # (1, len(xs), 3)
    Qx, Nx, Tx = Qx[0], Nx[0], Tx[0]
    # the rows' direction at each column: square to the strip's length on the surface, on ey's side
    Uy = _norm(np.cross(Nx, Tx))
    flip = np.sign(np.einsum("ij,j->i", Uy, ey)); flip[flip == 0] = 1.0
    Uy = Uy * flip[:, None]
    Q, N, _ = walk(Qx, Nx, Uy, ys)                           # (len(xs), len(ys), 3)
    return Q, N


def is_soft(p):
    """A soft fabric flap that lies on other pieces rather than holding them off: unstuffed, or a pressed ear with a
    thin layer of stuffing (a plump spoon / flattened ear). Open pieces only."""
    if getattr(p, "closed", True) or getattr(p, "motif", None) is not None:
        return False
    if p.stuff == "none":
        return True
    # (a lightly stuffed flattened limb - a wing, a flipper - is not: it keeps its own shape, as it always did; the
    # rule depends on the construction only, so a piece rebuilt from the written pattern behaves the same)
    return p.stuff == "light" and getattr(p, "spoon", 0) > 0


def inside_depth(p):
    """How deep (mm) a point can lie in a piece: its widest radius, or the fabric of a flat one, which has no inside. (What
    lay up to half its width behind it counted as in it: a saucer was folded up in front of the cup by the neck frill of the
    dinosaur in it, 50 mm above.)"""
    return float(p.max_radius() if getattr(p, "motif", None) is None else p.thick)


def seam_pinch_rounds(p, e):
    """Over how many rounds a flat seam presses the opening flat. A stuffed limb (arm, leg, tail) is stuffed up
    to just below the seam, so it flattens gradually over ~2.4 rounds (a soft rounded shoulder, not a box with a
    flared lid); an unstuffed piece (wing, ear) is pressed right at the edge (1.3 rounds)."""
    if "pinch_rounds" in e:
        return float(e["pinch_rounds"])
    return 2.4 if getattr(p, "stuff", "none") != "none" else 1.3


def _inner_rows(inst, z):
    """The stitches of every round that form the inside of an ear (zone {"inner": true}), so the inner colour has the
    ear's own outline (a triangle in a pointed ear, a long drop in a bunny ear, a disc in a round ear) with a rim
    of the ear's colour all round - designers work the front part of each round in the inner colour. -> a mask per round.
    - dish ears: the front face is the rounds up to the first widest round; the inner disc is those rounds minus
      `margin_rounds` (default 1) next to the fold.
    - spoon ears (pointed / long / floppy presets): the hollow of the pressed cone - the front wall between the
      two side folds - all of it (`width` default 1), `margin_st` (default 1) stitches short of each fold: the
      sunk-in inside framed by the rim; at least two stitches of a wall of three, one of a wall of two.
      Even rounds take the same stitches ("5 sc in white, 2 sc in pink, 5 sc in white" round after round).
    - flattened or plain ears (no hollow): about `width` (default 0.62) of the stitches on the front (|az| < 90), never the
      `margin_st` ones next to each fold, in a steady band that widens and narrows as the ear does (`_steady_band`) and is
      round where it begins, and where it ends if that is above the seam (`rounds`).
    `from` (default 3: the tip stays in the ear colour) is the first round that may take the inner colour."""
    p = inst.p
    out, flat = [np.zeros(n, bool) for n in p.counts], []
    first, last = z.get("rounds", [1, p.N])
    for i in range(max(1, int(first), int(z.get("from", 3 if not getattr(p, "dish", 0) else 1))), min(p.N, int(last)) + 1):
        n = p.counts[i - 1]
        if getattr(p, "dish", 0) > 0:
            out[i - 1][:] = i <= max(1, int(round(p.dish_tw)) - int(z.get("margin_rounds", 1)))      # (a tiny ear: its ring)
            continue
        spoon = getattr(p, "spoon", 0) > 0
        at = _even_run_middle(p.counts, i) if spoon else i
        az = (np.asarray(inst.az_of_theta(2 * np.pi * (np.arange(n) + 0.5 - LEAN * (at - 0.5)) / n), float) + 180) % 360 - 180
        if spoon:
            # a spoon ear has a real hollow: its front wall between the two side folds. The inner colour fills the
            # whole hollow (`width` 1 by default) and stops `margin_st` stitches short of each fold, so it reads as
            # the sunk-in inside of the ear framed by the rim
            W, g, _ = p.spoon_dims_from_r(float(p.r_t(i - 0.5)))
            Ls = max(2 * (float(W) - float(g) / 2), 0.0)
            wall = n * Ls / max(2 * Ls + np.pi * float(g), 1e-6)                    # stitches from fold to fold
            k = int(round(wall * float(z.get("width", 1.0)) - 2 * float(z.get("margin_st", 1))))
            if "margin_st" not in z and "width" not in z:
                k = max(k, min(2, int(wall) - 1))
            out[i - 1] = _nearest(np.abs(az), k)
            continue
        off = np.where(np.abs(az) <= 90.0 - float(z.get("margin_st", 1)) * 360.0 / n, az * n / 360.0, np.nan)
        if not np.isnan(off).all():
            flat.append((i - 1, off, float(z.get("width", 0.62)) * max(n / 2 - 1.0, 1.0)))
    for (row, *_), mask in zip(flat, _steady_band([band[1:] for band in flat])):
        out[row] = mask
    for row, off, _ in flat[:1] + (flat[-1:] if len(flat) > 5 and flat[-1][0] < p.N - 1 else []):
        light = np.nonzero(out[row])[0]
        if len(light) > 2:                                                          # (round: its outer two stitches stay dark)
            out[row][light[[np.argmin(off[light]), np.argmax(off[light])]]] = False
    return out


def _even_run_middle(counts, i, longest=12):
    """The middle of the even rounds round i is one of (of a piece of them no more than `longest` rounds long: over more
    than that the stitch columns lean a whole stitch to the side)."""
    a = b = i
    while a > 1 and counts[a - 2] == counts[i - 1]:
        a -= 1
    while b < len(counts) and counts[b] == counts[i - 1]:
        b += 1
    piece = (b - a + 1) / np.ceil((b - a + 1) / longest)
    return a + (int((i - a) / piece) + 0.5) * piece - 0.5


def _nearest(off, k):
    """The k stitches of a round nearest to its middle (`off` = how far from it each one is)."""
    m = np.zeros(len(off), bool)
    m[np.argsort(np.round(off, 6), kind="stable")[:max(k, 0)]] = True
    return m


def _steady_band(rows):
    """The light band up the front of a flat ear, some stitches side by side in every round. rows: for every round how far to
    the side of the middle each stitch is (in stitches, nan = never light) and how many should be light. -> a mask per round.
    The stitch columns lean to one side (LEAN): a band of the same stitches all the way leaves the middle, and one of the
    middle stitches of every round goes a step to the side, or is a stitch wider and narrower again, every few rounds. So the
    band is chosen for the whole ear: near the middle, about as wide as asked, with as few steps as it takes. It gets wider
    only where the ear does and narrower only where the ear does, one edge at a time."""
    ways, cost = [], None
    for off, want in rows:
        row = np.argsort(np.where(np.isnan(off), np.inf, off), kind="stable")[:int(np.sum(~np.isnan(off)))]
        x = off[row]
        runs = np.array([(s, s + w) for w in range(1, len(x) + 1) if abs(w - want) < 1.5 or w == len(x) < want
                         for s in range(len(x) - w + 1)])
        edge, wide = np.stack([x[runs[:, 0]] - 0.5, x[runs[:, 1] - 1] + 0.5], axis=1), runs[:, 1] - runs[:, 0]
        now, back = edge.mean(axis=1) ** 2 + BAND_WIDTH * (wide - want) ** 2, None
        if ways:
            was, before, n = ways[-1][3:]
            move, grows = edge[:, None] - was, np.sign(wide[:, None] - before)                      # (of its two edges, stitches)
            aside = (move > 0.5).all(axis=-1) | (move < -0.5).all(axis=-1)
            against = aside | (grows != 0) & (grows != np.sign(len(off) - n))
            total = cost + BAND_STEP * np.abs(move).sum(axis=-1) + BAND_AGAINST * against
            back = np.argmin(total.round(6), axis=1)
            now = now + total[np.arange(len(runs)), back]
        cost = now
        ways.append((row, runs, back, edge, wide, len(off)))
    masks, at = [], int(np.argmin(cost.round(6))) if ways else 0
    for row, runs, back, _, _, n in reversed(ways):
        masks.append(np.zeros(n, bool))
        masks[-1][row[runs[at, 0]:runs[at, 1]]] = True
        at = int(back[at]) if back is not None else 0
    return masks[::-1]


def stripe_mask(st, i, az, N):
    """Stitches of round i in a `stripes` zone ({"every": E, "width": W, "rounds": [r0, r1], "az": [a0, a1],
    "phase": 0}): rounds r0 + phase + k*E ... + W - 1 inside [r0, r1] (tabby back stripes, leg bands, a striped
    sweater), all round or only between a0 and a1 (a dorsal stripe that stops at the flanks)."""
    az = np.asarray(az, float)
    r0, r1 = st.get("rounds", [1, N])
    every = max(1, int(st.get("every", 2)))
    width = int(np.clip(int(st.get("width", 1)), 1, every))
    k = i - int(r0) - int(st.get("phase", 0))
    if not (float(r0) <= i <= float(r1)) or k < 0 or k % every >= width:
        return np.zeros(len(az), bool)
    if "az" in st:
        return _az_in(az, st["az"])
    return np.ones(len(az), bool)


def spot_mask(spots, i, az):
    """Stitches of round i in a `spots` zone: a list of [round, az, r_round, r_az] ellipses (hip / leg / back
    spots of a coat), as many as are listed, each the same as an `ellipse` zone."""
    az = np.asarray(az, float)
    m = np.zeros(len(az), bool)
    for s in spots or []:
        rc, ac, rr, ar = (float(v) for v in s[:4])
        da = (az - ac + 180) % 360 - 180
        m |= ((i - rc) / max(rr, 1e-3)) ** 2 + (da / max(ar, 1e-3)) ** 2 <= 1.0
    return m


def _copy_parts(parts):
    """Meshes that can be edited without touching the originals (arrays copied; pieces and k-d trees shared)."""
    out = []
    for m in parts:
        c = {}
        for k, v in m.items():
            c[k] = v.copy() if isinstance(v, np.ndarray) else (copy.deepcopy(v) if isinstance(v, dict) else v)
        out.append(c)
    return out


def _workers(n):
    """cKDTree.query threads: big batches (a draped piece's whole grid, an applique's mesh) are split over the
    cores - the nearest neighbours are the same, only found sooner."""
    return -1 if n >= 4096 else 1


FLAT_FLOAT_MM = 3.0             # a flat piece's edge further than this off its parent floats (flagged)
FLAT_CORNER = 0.7               # its corners are round, by this share of a stitch's width
FLAT_UNDER_MM = 0.6             # ... its edge rolls in under it by this much
FLAT_END = 0.15                 # ... and its drawn stitches end this share of a stitch before the gap to the next
HUG_MAX_DEG = 20.0              # a hanging ear leaves its seam at most this far off the head's surface (no arch)
HUG_MIN_DEG = 6.0               # ... and at least this far: sewn high on the head, a stock "out and down" direction
                                # points INTO the skull, and the ear was laid out inside the head (a stub)
CREASE_RELAX_MM = 2.0           # an ear that gives way this soon is folded over at its seam (a pug's, a pig's): it stands off
                                # the head as it is sewn on, and folds from there
BOW_LIE_AZ = 15.0               # a preset bow sewn further than this from the front/back centre lies on the slope
BOW_FRONT_AZ = 52.0             # a lying bow written further round the head's side than this comes to this az
BOW_TEMPLE_UP = 0.8             # a bow written near the crown but to one side goes down to where the surface faces
BOW_TEMPLE_MAX = 0.35           # up no more than this (at most this share of the head's rounds down): the temple
BOW_WRAP_MM = 0.48              # the yarn wound tightly round a bow's knot: strand radius, ...
BOW_TURNS = 5                   # ... and its turns side by side
BOW_DRAWN = 0.5                 # ... they draw the middle of a puffy bow in by this share of its height, and less and less
BOW_DRAWN_OVER = 1.1            # ... of the rounds beside it (over so many)
WORN_HUG_FROM = 0.45            # a worn hat's rounds below this share of its length pull in to the head (the cuff
WORN_HUG_MM = 9.0               # fully), by at most this much
EYE_LOOK_N = 0.42              # the gaze of an eye on a cheek: this much the surface normal, the rest straight ahead
EYE_SHIFT = 0.10               # ... and how far the pupil's centre moves toward it (of the tangential gaze, in radii):
                               # a hint only - pupils pulled toward the nose read cross-eyed and vacant, a bead's pupil is centred
EYE_DOME = 0.45                # a safety eye's dome: this deep (of its radius), a cabochon and not a half ball
EYE_SHOULDER = 2.35            # ... with a superellipse profile of this power (2 = an ellipsoid)
EYE_PROUD = 0.13               # ... its rim this much (of its radius) out of its socket: the bead lies on the stitches, and from
                               # in front all of its circle shows. Sunk deeper, the cheek cut off a tenth of it beside the nose
# where the tops of the loops are, among the heights of the fabric's nearest points (a percentile: many of them lie in the
# furrows round each stitch): under an embroidered line, under a satin patch; on a piece without its loops (facemap.Face)
CROWNS, LOOPS, BARE = 88, 80, 70
SATIN_SAG = 14.0               # mm: the radius of the ball that rests on the same loops as the threads of a satin patch
TAUT_MM = 1.6                  # ... on a curved surface: the ground under the loops is their mean this far around
SATIN_FLAT_MM = 7.5            # a satin patch wider or higher than this goes with the curve of the surface
EYE_BESIDE = 0.5               # an embroidered eye pulls the loops flat this many stitches round it
# an embroidered nose: its thread as a share of its width (mm, from .. to), points along one, how far its threads close in
# towards the bottom, and how much of the width the thread across a triangle's top takes
NOSE_THREAD, NOSE_THREAD_MM, NOSE_STEPS = 0.085, (0.45, 1.1), 16
NOSE_FAN = {"rounded_triangle": 0.45, "heart": 0.5, "soft_oval": 0.10}
NOSE_BAR = {"rounded_triangle": 0.84}
EYE_PUPIL = 0.78               # the black pupil's share of a coloured eye's diameter (a thin warm ring round it)
EYE_RING = (0.80, 0.20)         # the iris ring's brightness under the dark lens: at its top, and added at its bottom
EYE_RING_SAT = 1.10            # ... and its chroma against the card colour's (glass deepens a colour as it darkens it)
EYE_GLINT = (-0.27, 0.35, 0.235)  # the catchlight: right, up (of the picture's radius) and its radius (of the eye's)
EYE_GLINT_OVAL = (1.35, -0.35)  # ... it is a window in the glass: how much taller than wide, and its lean (radians)
EYE_GLINT_2 = (0.30, -0.34, 0.075)  # the second, small catchlight of an eye with `glints: 2` (opposite the first)
OVER_LOOPS = {"plush": 0.20, "teddy": 0.18}    # among such stitches a bead sits so many stitch widths higher, a thread nearly so
EYE_WHITE = "#fbf8f1"          # the felt of an eye white (`white_mm`): a disc under the bead that shows round its edge
EYE_WHITE_LIFT = 0.06          # ... the felt lies this far (of the eye's radius) above the bead's rim, so the whole bead shows on it,
EYE_WHITE_CUP = 0.10           # ... and its edge this much higher still (the socket is a shallow cup)
EYE_WHITE_OVER = 0.3           # ... where the yarn stands higher the felt lies on its loops, this far over them (mm)
BLUSH_COLOUR = "#f59d93"       # a blush without a colour of its own: warm peach pink
BLUSH_FALL, BLUSH_POW = 1.35, 2.3     # it thins out as exp(-FALL u^POW), u = the distance over half of its size
BLUSH_BODY = 0.50              # how much of it covers the yarn; the rest dyes the yarn's own colour
BLUSH_COOL, BLUSH_MORE = 0.90, 0.30     # the same on a green or blue yarn (pink dye alone turns those brown), and how
#                                much more of the powder it takes there until the cheek reads pink
BLUSH_ON_MASK = 0.25           # how much of it shows on a dark marking of a lighter piece: on a raccoon's mask it was a red bruise
MUZZLE_SMILE_AZ = 85.0   # deg round a forward muzzle's axis (0 = top): thread above this rings the nose
# the coat a yarn has of itself, as the part key `fluff` says it: a teddy yarn's curls, a fur yarn's long pile
# long hair in locks (toy._locks): how far apart they grow (a share of the hair's length, at least, at most, in strands of
# yarn), how many points a hair has, how far over the fabric they lie (strands), how far a lock waves (a share of its
# length) and how often, how many mm it stays off an eye and how many times as far in front of it, how dark it is between
# two of them
LOCK = {"GAP": 0.28, "LEAST": 1.8, "MOST": 3.6, "STEPS": 8, "OVER": 0.8, "WAVE": 0.05, "TURNS": 1.2, "CLEAR": 2.0, "AHEAD": 6, "DARK": 0.30}
YARN_COAT = {"teddy": {"amount": 1.0, "curl": 1.0}, "fur": {"amount": 1.0, "droop": 0.55}}
# a curl of teddy yarn: RING its radius (in yarn thicknesses), one every GAP radii, TURNS of a strand THICK radii thick
# through NODES points, RISEing out of its plane, its middle OUT of the fabric; DARK .. LIGHT from its foot to its top
CURL = {"RING": 0.45, "GAP": 1.28, "TURNS": 1.1, "NODES": 9, "THICK": 0.52, "RISE": 0.5, "OUT": 0.80, "CLEAR": 2.3,
        "ROUND": 0.45, "DARK": 0.92, "LIGHT": 1.05}
POMPOM_LIFT = 1.06              # a pompom's strands are drawn this much lighter (they shade each other)
# a pompom: cut ENDS per (size / yarn)^2, about so many FIBRES in all, UNEVEN = how unevenly it is trimmed, a fibre
# shows from ROOT of the radius out, SPLAY = how far the plies spring apart at the cut (in strand radii), THICK = a
# fibre's radius (in yarn thicknesses), CORE = the packed ball under them
POMPOM = {"ENDS": 3.2, "FIBRES": 15000, "UNEVEN": 0.03, "ROOT": 0.6, "SPLAY": 1.6, "LEAN": 0.55, "THICK": 0.10,
          "CORE": 0.80}
WORN_FOLD_MM = 1.0              # a folded cuff's outer layer lies this many fabric thicknesses off the inner one
WORN_RIB_MM = 0.14              # ribbing with no cuff over it stands this share of a stitch further off the head: its
                                # hollows are as deep as the fabric is thick, and the head came through them
WESTERN_WORDS = ("cowboy", "cowgirl", "sheriff", "stetson", "ковбой", "шериф", "стетсон")   # whose hat is `western`
# a pointed hat by its name; the roof of a house, a steel helmet and a carton's top are pointed and worn as well
SOFT_HAT_WORDS = ("hat", "hats", "cap", "nightcap", "hood", "beanie")
SOFT_HAT_STEMS = ("шляп", "шапк", "шапоч", "колпа", "капюшон")
TIP_WIDTHS = 0.45               # ... whose tip flops over if it stands this many of its widths over the head
DRAPE_TUCK_MM = 2.0             # a cloth's rows past the end of the piece it lies on go in under the next one: from there
                                # over this length they follow that one's push less and less
CAPE_HEM_UP = 0.8               # a cape's hem hangs down to where the back turns in under the toy: there the back still
                                # rises this much (mm up for each mm along it)
WORN_LEAN_DEG = (8.0, 14.0)     # a worn piece seated on the crown's pole (round "start") whose `dir` leans this
                                # far off its seat's normal turns about the parent's middle (from the first:
                                # partly; from the second: fully)
WORKED_DOWN = 0.2               # a piece that ends this share of its length below its start was worked from its top down
BAND_ROUNDS = 4                 # an `around` ring of at most this many rounds is a band:
YARN_TURN = 2.1                # the plies of a loose strand turn this many radians per radius of its length
FELT_THICK_MM = 0.8             # a felt shape glued on another one lies this much higher
# a patch (a piece sewn on flat) is sewn down along its edge and puffs up in the middle:
PATCH_RIM = 0.7                 # it lies this share of its `lift` high beside the edge ...
PATCH_PUFF_MM = 0.5             # ... and this much higher than its `lift` ...
PATCH_HEM_MM = 3.4              # ... this far in from it
PATCH_TURN_MM = 0.9             # the edge itself turns down over this width ...
PATCH_EDGE_MM = 0.35            # ... to this far under the surface it is sewn to,
PATCH_BULGE = 0.06              # and each of its loops stands out this share of a stitch's width
PATCH_UNDER_MM = 0.3            # a band laid over a patch stands this far clear of it,
PATCH_UNDER_REL = 0.38          # ... if it is no little thing: at least this much of the band's own radius
PATCH_LIFT, PATCH_LIFT_AT = 0.6, 4.0     # a piece sewn on flat lies this high over the fabric (mm) of stitches this wide (mm)
PATCH_GAP = 0.25                # ... and the gaps between its stitches end this far over it (mm)
CLOTH_SLOPE = 0.5               # sewn on over a garment's edge, it comes down from the cloth to the toy this steeply
ON_CLOTH_MM = 0.6               # a backpack over a sweater lies this far off its stitches
UNDER_CLOTH = 3.0               # a strap covered by a scarf lies this far (mm) under its stitches
COMES_OUT = 0.05                # a foot comes out through a skirt if this share of it lies over the cloth
FRILL_WIDER = 1.25              # cloth that hangs from a ring and ends this much wider than it is a frill or a skirt
LINE_ON_PATCH = 0.6             # an embroidered line with this share of it on a patch is worked over that patch
ORNAMENTS = ("crescent", "heart", "leaf", "lobed", "star")      # ... unless it is one of these: a flower is sewn on last
PATCH_OVER_FROM = 0.03          # a patch lies on another one if this share of either does (two sewn edge to edge do not)
HANG_OVER_COS = 0.75            # a piece of the head pointing down at least this steeply hangs over a collar
BAND_ROUND = 0.85               # a piece is round to it when it is this much as thick one way as the other
BAND_SLIDE_STEP = 6.0           # ... it slides along its piece from under another one, this many mm a pass at most
LAY_PASSES = 30                 # a ring of fabric laid round a piece settles on what is under it in this many passes
RIB_UNDER_MM = 1.0              # ribbing lies this much farther off it than plain fabric (mm, in the usual yarn)
FALL_SLANT = 0.12           # cloth that hangs from a ring tilted more than this (the sine) hangs from it as it is tilted
SHELL_ROLL_MM = 3.6             # a draped skirt's shell edging rolls outward on itself: the roll's radius at a shell
SHELL_ROLL_TURN = 1.35          # ... turned this many half turns (a plump bobble at each shell)
BOW_LIE_UP = 0.6                # ... or one seated where the surface faces up more than this (near the crown)
BIB_FACE_MM = 4.0               # a bandana bib this close to an eye or the nose covers the face (flagged)
DRAPE_REST_MM = 4.0             # a snug lop ear touching the cheek this deep is left as draped
COLLAR_FLOAT_MM = 4.0           # a neckband this far off its piece all round is a hoop in the air (flagged)
HANG_MAX_DEG = 35.0             # a hanging ear's seam-to-tip line this far from straight down sticks out (flagged)
FLAP_MAX_DEG = 60.0             # ... of a flap about as long as it is wide, folded over by its seam (a puppy's, a pig's)
SKIRT_LEG_VISIBLE = 0.40        # a skirt leaving less than this share of a standing leg below its hem swallows it
SKIRT_HEM_FLOOR = 0.18          # ... or whose hem hangs lower than this share of the toy's height off the floor
LAY_MAX_DEG = 50.0              # a laid tie end runs at most this far from straight down the surface
LAY_LEVEL = 0.35                # a surface this close to level (|tangent part of gravity|) has no "down the surface"
HOLD_MM = 11.0                  # a blanket's middle is held over a round of this radius (what is sewn on it there)
PRESS_FROM = 1.5                # an arm presses the blanket down from this far from the middle of its seam (seam radii)
HANG_LIFT_MM = 1.7              # a triangle hung from a neckband lies this far off the pieces under it
HANG_EASE_MM = 9.0              # ... and comes down from the band's edge to that within this length
STICKS_OUT = {"ear", "ears", "tail", "wing", "wings"}      # what never carries a toy (words of a part's id) ...
ARM_HANGS, ARM_TURN = 0.6, 0.35         # an arm that points down so much is turned out over two garments by this angle at the most
TABLE_TOUCH, TABLE_TURN = 0.6, 1.2      # ... may dip this far into the table (mm), and is turned up to this angle at the most
MAT_LOW = 0.3                   # an unstuffed piece this low for its width that a toy lies on is its blanket
HANG_TURN_MM = 3.0              # ... and this far above the table it starts to turn: a long tip lies in front of the toy
BELOW_TUCK_MM = 1.5             # a bib's top edge goes this far under the band above it (edge to edge, no gap)
BELOW_TUCK_FRAC = 0.85          # ... and at least this share of the band's width at the centre line (the band curves)
NECK_MAX_ROUNDS = 4             # a ring of at most this many rounds round a piece's neck end is a neckband
NECK_LOW_FRAC = 0.55            # ... its ring from this share of the piece's rounds toward its seam is "the neck"
NECK_DEEP = 4.0                 # ... or on another round, so many at most from the one that piece is sewn on by
NECK_TOUCH = 1.0                # ... where the head goes into the other piece: so close (in rounds) to its stitches
NECK_BRIDGE = 0.8               # a neckband's rounds stand this far out to the widest one (it bridges the crease)
NECK_BRIDGE_OWN = 0.3           # ... a band lying on the piece's own shoulders under the head
NECK_UNDER_FACE = 1.0           # ... and passes so far (mm) under the face of a head that ends right at its neck
NECK_FIT_ST = 2                 # a neckband's ring is refitted when it is off the neck's own round by more stitches


SPOT_KEYS = ("middle", "corner", "edge")        # `at` on a flat motif in words; which way (to the front, to the left):
SPOTS = {"front_left": (1, 1), "front_right": (1, -1), "back_left": (-1, 1), "back_right": (-1, -1),
         "front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}


class Instance:
    """A piece placed in the world (mirrored pairs are two instances of one PieceDef)."""

    def __init__(self, pdef: PieceDef, name: str, mirror: bool = False):
        self.p = pdef
        self.name = name
        self.mirror = mirror
        self.origin = np.zeros(3)
        self.R = np.eye(3)            # columns e1, e2, e3
        self.az_sign = 1.0
        self.corrections = []         # (t_from, span, theta_grid, vectors)
        self.placed = False
        self.flags = []
        self.app = None               # (parent, lift, pad): sewn flat onto the parent (applique)
        self.lp = {}                  # per-instance local_points options (bend direction / free end)
        self.pair_sign = None         # for the right copy of a pair: the left copy's az sign
        self.along = None             # a flat piece bent along a round of its parent (_Along) or fallen (cloth.py)
        self.lies = False             # a flat motif lying on the table, right side up
        self.board = False            # a flat motif kept flat by card inside it, sewn on by its middle
        self.over = []                # patches this one is sewn on top of
        self.dips = None              # a cup's wall lifted out of its parent (Toy._lift_dips), a grid as `push` is
        self.seat = None              # "curve" | "mid": how the rim of an open end was sewn (Toy._seat)

    # frame -----------------------------------------------------------------------------------------------
    def set_frame(self, e3, ref=None):
        e3 = _norm(e3)
        if ref is None:
            # front reference: the toy's front, blended smoothly into "up" as the axis turns toward the front or
            # back (a muzzle, a leg pointing forward), so a small change of direction never flips az 0
            w = float(np.clip((abs(e3 @ WORLD_Z) - 0.6) / 0.35, 0.0, 1.0))
            w = w * w * (3 - 2 * w)
            ref = (1 - w) * WORLD_Z + w * WORLD_Y
        ref = _norm(ref)
        e1 = ref - (ref @ e3) * e3
        # a reference (nearly) along the axis says nothing: fall back to up, then the toy's front, then its side
        # (an applique centred on a top pole used to get a frame from rounding noise)
        for fb in (WORLD_Y, WORLD_Z, WORLD_X):
            if np.linalg.norm(e1) >= 1e-3:
                break
            e1 = fb - (fb @ e3) * e3
        e1 = _norm(e1)
        e2 = np.cross(e3, e1)
        self.R = np.stack([e1, e2, e3], axis=1)
        side = e2 @ WORLD_X
        if abs(side) < 0.3:
            side = -(e2 @ WORLD_Y) if abs(e2 @ WORLD_Y) > 0.3 else 1.0
        self.az_sign = 1.0 if side >= 0 else -1.0
        if self.mirror and self.pair_sign is not None:
            # the right-hand copy of a pair mirrors its left copy exactly: same az -> mirror-image point
            self.az_sign = -self.pair_sign
        elif self.mirror:
            self.az_sign = -self.az_sign

    def theta(self, az_deg):
        return self.az_sign * np.radians(az_deg)

    def az_of_theta(self, th):
        return np.degrees(th) * self.az_sign

    def to_world(self, local):
        return local @ self.R.T + self.origin if self.along is None else self.along(local)

    def t_of_round(self, rnd):
        if rnd == "end":
            return float(self.p.M)
        if rnd == "start":
            return 0.0
        return float(rnd) - 0.5

    # surface ---------------------------------------------------------------------------------------------
    def base(self, t, th, with_corr=True):
        t = np.asarray(t, float); th = np.asarray(th, float)
        if self.app is not None:
            parent, lift, pad = self.app
            motif = getattr(self.p, "motif", None) is not None
            if motif:
                x, y = self.p.flat_points_m(t, th, mirror=self.mirror)
            else:
                x, y = self.p.flat_points(t, th)
            if getattr(self, "drape", None) is not None:
                return self._draped(x, y, t, th, lift, pad)
            shp = x.shape + (3,)
            if self.along is None:
                Xf = (self.origin + x[..., None] * self.R[:, 0] + y[..., None] * self.R[:, 1]).reshape(-1, 3)
                for _ in range(2):
                    sd, Q, NQ = parent.signed_distance(Xf)
                    Xf = Xf - sd[:, None] * NQ
            # sewn down along its edge a patch puffs up in the middle (each petal of a flower by itself) and turns its
            # edge down to the fabric. Laid on at one height it had no thickness: a sticker
            d = self._from_edge(x, y)
            if pad:
                # a padded applique (a stuffed thigh, a puffy cheek): a dome over the parent
                if motif:
                    sn = self.p.pad_sn(t, th)
                else:
                    sn = np.clip(self.p._arc(np.clip(t, 0, self.p.M)) / max(float(self.p._arc(self.p.M)), 1e-6), 0, 1)
                lift_v = lift + pad * (1 - sn.reshape(-1) ** 2) ** 0.6
            else:
                puff = 1.0 - (1.0 - np.minimum(d / PATCH_HEM_MM, 1.0)) ** 2
                lift_v = lift + PATCH_PUFF_MM - (max(lift, 0.0) * (1.0 - PATCH_RIM) + PATCH_PUFF_MM) * (1.0 - puff)
            turn = np.sqrt(1.0 - (1.0 - np.minimum(d / PATCH_TURN_MM, 1.0)) ** 2)
            lift_v = (lift_v + PATCH_EDGE_MM) * turn - PATCH_EDGE_MM
            if self.along is not None:                       # (sewn on a blanket: it has fallen with it)
                return self.to_world(np.stack([x, y, lift_v.reshape(x.shape)], -1))
            if self.over:
                lift_v = lift_v + np.max([o.top(Xf, NQ) for o in self.over], axis=0)
            P = (Xf + NQ * lift_v[:, None]).reshape(shp)
            return P if getattr(self, "push", None) is None else P + self._push(t, th, self.push)
        if getattr(self.p, "sculpt", None):
            P = self.to_world(self.p.local_points(t, th, sculpt_sign=self.az_sign, **self.lp))
        else:
            P = self.to_world(self.p.local_points(t, th, **self.lp))
        if getattr(self, "cup", 0.0):
            rr = (self.p.r_t(t) / max(float(self.p.rb.max()), 1e-6)) ** 2
            P = P + rr[..., None] * self.cup * self.edge_face
        if with_corr and self.corrections:
            P = P + self._corr(t, th)
        if with_corr and getattr(self, "push", None) is not None:
            P = P + self._push(t, th, self.push, getattr(self, "push_open", False))
        if with_corr and self.dips is not None:
            P = P + self._push(t, th, self.dips)
        return P

    def from_edge(self, t, th):
        """How far in from its edge the points (t, th) of a flat piece are, mm."""
        x, y = self.p.flat_points(t, th) if getattr(self.p, "motif", None) is None else \
            self.p.flat_points_m(t, th, mirror=self.mirror)
        return self._from_edge(x, y).reshape(np.shape(x))

    def _from_edge(self, x, y):
        if not hasattr(self, "_edge"):
            if getattr(self.p, "motif", None) is not None:
                rim = (self.p.outline(480) - self.p.centre) * ([1.0, -1.0] if self.mirror else [1.0, 1.0])
            else:
                rim = np.stack(self.p.flat_points(np.full(480, float(self.p.M)), np.arange(480) * np.pi / 240), -1)
            self._edge = cKDTree(rim), rim, np.roll(rim, -1, axis=0) - rim
        tree, rim, way = self._edge
        X = np.stack([np.ravel(x), np.ravel(y)], -1)
        d, i = tree.query(X, workers=_workers(len(X)))
        for k in (i, i - 1):                                 # (the two pieces of the edge that meet at its nearest point)
            q = X - rim[k]
            s = np.clip(np.einsum("ij,ij->i", q, way[k]) / np.maximum((way[k] ** 2).sum(-1), 1e-12), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(q - s[:, None] * way[k], axis=1))
        return d

    @staticmethod
    def _push(t, th, grid, split=False):
        """Offsets of a piece laid over its parent (a collar resting on the shoulders, its ruffles), bilinear on a
        (t, theta) grid."""
        tg, ng, vec = grid
        ti = np.clip(np.asarray(t, float) / tg[-1] * (len(tg) - 1), 0, len(tg) - 1.0001)
        t0 = np.floor(ti).astype(int); ft = (ti - t0)[..., None]
        if split:
            # a split piece (turned rows, a C): theta 0 and 2*pi are the two edges of the gap, not one seam - the
            # grid includes both ends and is never interpolated across the gap
            ai = np.clip(np.asarray(th, float), 0, 2 * np.pi) / (2 * np.pi) * (ng - 1)
            ai = np.clip(ai, 0, ng - 1.0001)
            a0 = np.floor(ai).astype(int); fa = (ai - a0)[..., None]; a1 = a0 + 1
        else:
            ai = np.mod(np.asarray(th, float), 2 * np.pi) / (2 * np.pi) * ng
            a0 = np.floor(ai).astype(int) % ng; fa = (ai - np.floor(ai))[..., None]; a1 = (a0 + 1) % ng
        v = (vec[t0, a0] * (1 - fa) + vec[t0, a1] * fa) * (1 - ft) + (vec[t0 + 1, a0] * (1 - fa) + vec[t0 + 1, a1] * fa) * ft
        return v

    def _draped(self, x, y, t, th, lift, pad):
        """A big flat piece laid over the parent like cloth (a kerchief): its up-coordinate x is walked along the
        parent's length through the anchor, then its across-coordinate y along the parent's round reached there,
        so every row keeps its length on the curved surface (opt-in: entry key `drape`)."""
        parent = self.app[0]
        d = self.drape
        shp = np.shape(x)
        x = np.reshape(x, -1).astype(float); y = np.reshape(y, -1).astype(float)
        if "off" in d:
            y = y + d["off"][0]; x = x + d["off"][1]
        if "geo" in d:
            xg, yg, QG, NG = d["geo"]
            xi = np.clip((x - xg[0]) / max(float(xg[-1] - xg[0]), 1e-6) * (len(xg) - 1), 0.0, len(xg) - 1.0001)
            yi = np.clip((y - yg[0]) / max(float(yg[-1] - yg[0]), 1e-6) * (len(yg) - 1), 0.0, len(yg) - 1.0001)
            i0 = np.floor(xi).astype(int); fx = (xi - i0)[:, None]
            j0 = np.floor(yi).astype(int); fy = (yi - j0)[:, None]
            P = ((QG[i0, j0] * (1 - fy) + QG[i0, j0 + 1] * fy) * (1 - fx)
                 + (QG[i0 + 1, j0] * (1 - fy) + QG[i0 + 1, j0 + 1] * fy) * fx)
            N = _norm(((NG[i0, j0] * (1 - fy) + NG[i0, j0 + 1] * fy) * (1 - fx)
                       + (NG[i0 + 1, j0] * (1 - fy) + NG[i0 + 1, j0 + 1] * fy) * fx))
        else:
            tp = np.interp(x * d["xsign"], d["arc_t"], d["tg"])
            ri = np.clip(np.interp(tp, d["tg"], np.arange(len(d["tg"]), dtype=float)), 0, len(d["tg"]) - 1.001)
            r0 = np.floor(ri).astype(int); f = ri - r0
            th_p = np.empty_like(x)
            for k in np.unique(r0):
                m = r0 == k
                a0 = np.interp(y[m] * d["ysign"], d["arc_y"][k], d["thg"])
                a1 = np.interp(y[m] * d["ysign"], d["arc_y"][k + 1], d["thg"])
                th_p[m] = a0 * (1 - f[m]) + a1 * f[m]
            P = parent.base(tp, th_p)
            N = parent.base_normal(tp, th_p)
        lift_v = lift
        if pad:
            sn = self.p.pad_sn(t, th) if getattr(self.p, "motif", None) is not None else 0.0
            lift_v = lift + pad * (1 - np.reshape(sn, -1) ** 2) ** 0.6
        P = P + N * np.reshape(lift_v, (-1, 1))
        past = self._drape_past(x)
        if getattr(self, "drape_push", None) is not None:
            P = P + self._drape_push_eval(t, th) * np.clip(1.0 - past / DRAPE_TUCK_MM, 0.0, 1.0)[:, None]
        if past.any():
            # what is longer than the piece it lies on goes in under the one sewn on there (a cape's top at the neck):
            # left on its last round, those rows lay on one another and came through each other in shreds
            m = past > 0
            ring = 2 * np.pi * np.arange(24) / 24
            ends = np.stack([parent.base(np.full(24, q), ring).mean(0) for q in (d["tg"][0], d["tg"][-1])])
            C = ends[(x[m] * d["xsign"] > d["arc_t"][-1]).astype(int)]
            u = C - P[m]
            far = np.maximum(np.linalg.norm(u, axis=1), 1e-6)
            P[m] += u * (np.minimum(past[m], 0.8 * far) / far)[:, None]
        return P.reshape(shp + (3,))

    def _drape_past(self, x):
        """How far past the end of the piece it is laid over a draped cloth's points are (mm, 0: they lie on it), by
        their up-coordinate `x`."""
        d = self.drape
        if "geo" in d:
            return np.zeros(len(x))
        return np.maximum(np.maximum(x * d["xsign"] - d["arc_t"][-1], d["arc_t"][0] - x * d["xsign"]), 0.0)

    def _drape_push_eval(self, t, th):
        """Smooth multi-piece collision clearance offset on a draped cloth (head/arms clearance)."""
        tg, ng, vec = self.drape_push
        tf = np.reshape(np.asarray(t, float), -1)
        thf = np.reshape(np.asarray(th, float), -1)
        ti = np.clip(tf / max(float(tg[-1]), 1e-6) * (len(tg) - 1), 0.0, len(tg) - 1.0001)
        t0 = np.floor(ti).astype(int); ft = (ti - t0)[:, None]
        ai = np.mod(thf, 2 * np.pi) / (2 * np.pi) * ng
        a0 = np.floor(ai).astype(int) % ng; fa = (ai - np.floor(ai))[:, None]; a1 = (a0 + 1) % ng
        return ((vec[t0, a0] * (1 - fa) + vec[t0, a1] * fa) * (1 - ft)
                + (vec[t0 + 1, a0] * (1 - fa) + vec[t0 + 1, a1] * fa) * ft)

    def _setup_drape(self, parent, t0, th0):
        """Tables for _draped: arc length along the parent's length at the anchor's angle (by t), and along each
        round (by theta, one row per t). Near a piece's pole (e.g., the front chest of a horizontal quadruped body)
        or on a horizontal parent, uses pole-free geodesic surface walks (_surface_grid) so a triangular bandana or
        cloth drapes cleanly without collapsing around the magic-ring pole."""
        M = parent.p.M
        parent_closed = getattr(parent.p, "closed", True)
        near_pole = (
            (t0 < 0.22 * M)
            or (parent_closed and t0 > 0.78 * M)
            or (parent_closed and abs(float(parent.R[:, 2] @ WORLD_Y)) < 0.5)
        )
        if near_pole:
            # sample motif's flat extent to size the geodesic walk grid accurately
            if getattr(self.p, "motif", None) is not None:
                ts_ = np.linspace(0.0, float(self.p.M), 16)
                ths_ = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
                Tm, THm = np.meshgrid(ts_, ths_, indexing="ij")
                fx, fy = self.p.flat_points_m(Tm, THm, mirror=self.mirror)
                span = max(float(np.abs(fx).max()), float(np.abs(fy).max()), 15.0) + 12.0
            else:
                span = max(float(self.p._arc(self.p.M)), 15.0) + 12.0
            xg = np.linspace(-span, span, 41)
            yg = np.linspace(-span, span, 41)
            QG, NG = _surface_grid(parent, self.origin, self.R[:, 0], self.R[:, 1], xg, yg, step=1.4)
            self.drape = {"geo": (xg, yg, QG, NG)}
            return
        tg = np.linspace(0.02, M - 0.02, 160)
        P = parent.base(tg, np.full_like(tg, th0))
        arc_t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        arc_t = arc_t - np.interp(t0, tg, arc_t)
        dt = (parent.base(np.array([t0 + 0.05]), np.array([th0]), False)
              - parent.base(np.array([t0 - 0.05]), np.array([th0]), False))[0]
        xsign = 1.0 if dt @ self.R[:, 0] >= 0 else -1.0
        thg = th0 + np.linspace(-np.pi, np.pi, 721)
        T, TH = np.meshgrid(tg, thg, indexing="ij")
        Q = parent.base(T, TH)
        arc_y = np.concatenate([np.zeros((len(tg), 1)), np.cumsum(np.linalg.norm(np.diff(Q, axis=1), axis=2), axis=1)], 1)
        arc_y = arc_y - arc_y[:, 360:361]
        dth = parent.base(np.array([t0]), np.array([th0 + 0.01]))[0] - parent.base(np.array([t0]), np.array([th0 - 0.01]))[0]
        ysign = 1.0 if dth @ self.R[:, 1] >= 0 else -1.0
        self.drape = {"tg": tg, "arc_t": arc_t, "xsign": xsign, "thg": thg, "arc_y": arc_y, "ysign": ysign}

    def _corr(self, t, th):
        out = np.zeros(np.shape(t) + (3,))
        for t0, span, grid, vec in self.corrections:
            w = _smoothstep((t - t0) / span)
            if not np.any(w > 0):
                continue
            x = np.mod(th, 2 * np.pi)
            idx = x / (2 * np.pi) * len(grid)
            i0 = np.floor(idx).astype(int) % len(grid); i1 = (i0 + 1) % len(grid)
            f = (idx - np.floor(idx))[..., None]
            v = vec[i0] * (1 - f) + vec[i1] * f
            out += w[..., None] * v
        return out

    def base_normal(self, t, th, with_corr=True):
        eps_t, eps_a = 0.02, 0.01
        tt = np.clip(t, eps_t, self.p.M - eps_t)
        Pt = self.base(tt + eps_t, th, with_corr) - self.base(tt - eps_t, th, with_corr)
        Pa = self.base(tt, th + eps_a, with_corr) - self.base(tt, th - eps_a, with_corr)
        n = np.cross(Pa, Pt)
        if self.app is not None or self.lies:
            n = -n                     # a flat piece's start faces away from the parent: flip to outward
        return _norm(n)

    def point(self, rnd, az):
        """World point and outward normal at (round, az)."""
        t = self.t_of_round(rnd)
        if rnd in ("end", "start"):
            P = self.to_world(self.p.anchor(t, **self.lp)[None])[0]
            n = self.R[:, 2] * (1 if rnd == "end" else -1)
            if rnd == "end" and not self.p.closed:
                return P, n
            # closed pole: the surface point itself
            P = self.base(np.array([t]), np.array([0.0]))[0]
            if self.app is not None:
                # (a piece sewn on flat: both its poles face away from its parent. A flower's middle was sewn to the
                # flower's back and its stitches stood inward, so the petals came up through it)
                n = _norm(self.base_normal(np.full(8, abs(t - 0.3)), np.arange(8) * np.pi / 4).mean(0))
            return P, n
        th = self.theta(az)
        P = self.base(np.array([t]), np.array([th]))[0]
        n = self.base_normal(np.array([t]), np.array([th]))[0]
        return P, n

    def samples(self, per_round=3, per_stitch=1.5, t_range=None):
        """Dense base samples with normals, for distance queries."""
        M = self.p.M
        ts = np.linspace(0.02, M - 0.02, max(8, int(M * per_round)))
        if t_range is not None:
            ts = ts[(ts >= t_range[0]) & (ts <= t_range[1])]
        nmax = max(self.p.counts)
        ths = np.linspace(0, 2 * np.pi, max(16, int(nmax * per_stitch)), endpoint=False)
        T, TH = np.meshgrid(ts, ths, indexing="ij")
        P = self.base(T, TH).reshape(-1, 3)
        N = self.base_normal(T, TH).reshape(-1, 3)
        Tt = T.reshape(-1)
        if getattr(self.p, "opening", None) is not None:
            keep = ~self.p.in_opening(T, TH).reshape(-1)       # the unworked front window of a hood is not fabric
            P, N, Tt = P[keep], N[keep], Tt[keep]
        return P, N, Tt

    def kd(self):
        if not hasattr(self, "_kd"):
            P, N, T = self.samples()
            self._kd = (cKDTree(P), P, N, T)
        return self._kd

    def box(self):
        """The two corners of the box round this piece."""
        if not hasattr(self, "_box"):
            P = self.kd()[1]
            self._box = P.min(axis=0), P.max(axis=0)
        return self._box

    def signed_distance(self, X):
        tree, P, N, _ = self.kd()
        d, i = tree.query(X, workers=_workers(len(X)))
        return np.einsum("ij,ij->i", X - P[i], N[i]), P[i], N[i]

    def in_reach(self, X, far):
        """The indices of the points that can lie within `far` mm of this piece: those in the box round it, so much wider.
        (The nearest stitch of the others need not be looked for: a sweater has 15,000 points, a dragon thirty spikes.)"""
        lo, hi = self.box()
        return np.flatnonzero(np.all((X > lo - far) & (X < hi + far), axis=1))

    def past_rim(self, X):
        """True for the points nearest to this piece's open end where the sign of `signed_distance` says nothing: they
        lie beyond the rim, or the last round is folded against the piece it is sewn to and its normals are turned in.
        (A hem 15 mm beside a slipper read as 12 mm deep in it and was pulled into a dent.)"""
        if self.p.closed or getattr(self.p, "opening", None) is not None:
            return np.zeros(len(X), bool)
        tree, P, _, T = self.kd()
        i = tree.query(X, workers=_workers(len(X)))[1]
        ring = int((T == T[-1]).sum())
        along = P[i] - P[np.maximum(i - ring, 0)]                  # (the way the fabric runs at the rim)
        beyond = (i >= len(P) - ring) & (np.einsum("ij,ij->i", X - P[i], along) > 0)
        return beyond | self._folded_in()[i]

    def _folded_in(self):
        """Which samples of this piece are in its last round, or in the edge before it, where it is folded against the piece
        it is sewn to: their normals are turned in. (The chin of a chibi read as 20 mm deep in the neck under it.)"""
        if not hasattr(self, "_folded"):
            _, P, N, T = self.kd()
            self._folded = np.zeros(len(P), bool)
            if not self.p.closed and getattr(self.p, "opening", None) is None:
                R = P.reshape(-1, int((T == T[-1]).sum()), 3)
                out = (R - R.mean(axis=1, keepdims=True)).reshape(-1, 3)
                self._folded = (np.einsum("ij,ij->i", N, out) <= 0) & (T > self.p.M - 1.5)
        return self._folded

    def past_end(self, X):
        """True for the points beyond the plane of this piece's open end (never for a closed one)."""
        if self.p.closed:
            return np.zeros(len(X), bool)
        before, end = (self.to_world(self.p.anchor(f * float(self.p.M), **self.lp)[None])[0] for f in (0.6, 1.0))
        return (X - end) @ (end - before) > 0

    def top(self, X, N):
        """How high a patch sewn over this one lies on it at the points X of the piece both are sewn to (normals N). It
        lies on the highest points round about (it does not go down between two petals) and comes down beside this one."""
        up, beside = self._over_points(X, N, 24)
        return ((1.0 - _smooth01((beside - 1.0) / 1.4)) * np.maximum(up, 0.0)).max(axis=1)

    def covers(self, X, N):
        """Which points X of the piece this patch is sewn to (normals N) lie under it."""
        return self._over_points(X, N, 1)[1][:, 0] < 0.5

    def _over_points(self, X, N, k):
        """The k points of this patch nearest to each point X: how high they are over it, how far beside it."""
        if not hasattr(self, "_top"):
            # (the posts of a treble are 10 mm long: three samples a round left holes in it)
            P = self.samples(per_round=8, per_stitch=3)[0]
            self._top = cKDTree(P), P
        return _points_over(*self._top, X, N, k)

    def penetration(self, X):
        """Depth of points inside this piece (<= 0 inside, +inf where the point is clearly outside or the
        nearest-surface test is unreliable: far away, or not behind the surface along its normal)."""
        tree, P, N, T = self.kd()
        d, i = tree.query(X, workers=_workers(len(X)))
        v = X - P[i]
        sd = np.einsum("ij,ij->i", v, N[i])
        behind = sd < -0.6 * np.maximum(d, 1e-9)
        near = (d < 1.1 * self.p.max_radius()) & ~self._folded_in()[i]
        worn = getattr(self, "worn", None)
        if worn is not None:
            # (what is below a hat's edge is not in it, neither under its brim nor past the fold of its cuff: the arms of
            # a cat in a cowboy hat were "50 mm inside the hat" and turned away from it)
            brim = brim_round(self.p.counts, [r.loop for r in self.p.rounds])
            edge = (P[T <= (self.p.M if brim is None else brim)] @ worn["axis"]).max()
            near &= (X @ worn["axis"] < edge) | (d < 2.0 * self.p.thick)
        return np.where(behind & near, sd, np.inf)

    def on_ground(self):
        """Points of this patch on the piece it is sewn to, and that piece's normals there."""
        _, Q, N = self.app[0].signed_distance(self.samples()[0])
        return Q, N

    def invalidate(self):
        for k in ("_kd", "_box", "_top", "_folded"):
            if hasattr(self, k):
                delattr(self, k)


def _round_line(parent, t, th0):
    """The line along a round of a piece from the middle of a seam both ways: 361 places on the fabric and its normals there."""
    th = th0 + np.linspace(-np.pi, np.pi, 361)
    return parent.base(np.full_like(th, t), th), parent.base_normal(np.full_like(th, t), th)


def _over_line(parent, P, nP, side):
    """The line over a piece from side to side through a place on it (its normal `nP` there): over a head from cheek to cheek.
    It is where the plane of `side` and the normal cuts the piece."""
    side = _norm(side - (side @ nP) * nP)
    reach = 2.2 * float(np.linalg.norm(np.ptp(parent.samples()[0], axis=0)))
    down = np.linspace(0.02, 1.0, 200) * reach
    inside = parent.signed_distance(P - down[:, None] * nP)[0] < 0
    through = float(down[np.nonzero(inside)[0].max()]) if inside.any() else 0.5 * reach
    C = P - 0.5 * through * nP
    a = np.linspace(-np.pi, np.pi, 361)
    rays = np.cos(a)[:, None] * nP + np.sin(a)[:, None] * side
    lo, hi = np.zeros(361), np.full(361, reach)
    for _ in range(16):                                        # (where each ray from the middle leaves the piece)
        mid = 0.5 * (lo + hi)
        out = parent.signed_distance(C + mid[:, None] * rays)[0] > 0
        lo, hi = np.where(out, lo, mid), np.where(out, mid, hi)
    B = C + (0.5 * (lo + hi))[:, None] * rays
    return B, parent.signed_distance(B)[2]


class _Along:
    """Where a flat piece goes whose edge is sewn stitch to stitch along a line on its parent: a round (a cap's peak, a helmet's
    neck guard, a turned-up brim) or the way over it from side to side (a dinosaur's neck frill). `line`: 361 places and normals,
    the middle of the seam in the middle. Its edge bends with that line instead of standing straight across it with its corners in
    the air, so hat and brim are one. Local x = out of the seam, y = along it.

    Every row keeps its own length: a peak that stands out from the head turns through a smaller angle row by row.
    `droop` (degrees): how much further the ends of the edge turn down onto the parent than its middle; `curl`: how
    much further the free edge turns than the seam."""

    def __init__(self, line, out, side, size, droop=0.0, curl=0.0, sink=0.0, over=False):
        self.length, half = size
        self.droop, self.curl, self.sink = np.radians(droop), np.radians(curl), sink
        B, N = line
        if float((B[181] - B[179]) @ side) < 0:
            B, N = B[::-1], N[::-1]
        ker = np.hanning(17)[1:-1] / np.hanning(17).sum()          # (the parent's stitches are not in the seam's line)

        def smooth(X):
            return np.stack([np.convolve(np.pad(X[:-1, c], 7, mode="wrap"), ker, mode="valid") for c in range(3)], 1)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
        self.s = s - s[180]
        T = _norm(smooth(np.gradient(B, self.s, axis=0)))
        T = np.vstack([T, T[:1]])
        N = np.vstack([smooth(N), np.zeros((1, 3))])
        N[-1] = N[0]
        N = _norm(N - np.einsum("ij,ij->i", N, T)[:, None] * T)
        self.B, self.N, self.A = B, N, np.cross(T, N)
        # how fast the round turns, and which way is out of its curve: rows further out span a smaller angle
        if over:                                                   # (it lies in one plane with its normals: straight up from it)
            a, b = np.searchsorted(self.s, [-max(half, 6.0), max(half, 6.0)])
            self.k = float(np.arccos(np.clip(T[a] @ T[min(b, 360)], -1.0, 1.0)) / (self.s[min(b, 360)] - self.s[a]))
            self.hub = np.tile([1.0, 0.0], (361, 1))
        else:
            turn = np.gradient(T, self.s, axis=0)
            self.k = float(np.linalg.norm(turn[np.abs(self.s) <= max(half, 6.0)], axis=1).mean())
            self.hub = np.stack([np.einsum("ij,ij->i", -turn, N), np.einsum("ij,ij->i", -turn, self.A)], 1)
            self.hub /= np.maximum(np.linalg.norm(self.hub, axis=1, keepdims=True), 1e-9)
        self.half = max(half, 1e-6)
        out = out - (out @ T[180]) * T[180]
        self.a0 = float(np.arctan2(out @ self.A[180], out @ self.N[180]))

    def _angle(self, s):
        return self.a0 + np.sign(self.a0) * self.droop * _smooth01(np.abs(s) / self.half) ** 1.5

    def __call__(self, local):
        L = np.asarray(local, float)
        x, y, z = L[..., 0], L[..., 1], L[..., 2]

        def at(tab, s):
            return np.stack([np.interp(s, self.s, tab[:, c]) for c in range(tab.shape[1])], -1)
        s = y
        for _ in range(4):
            a = self._angle(s) + 0.5 * np.sign(self.a0) * self.curl * x / self.length
            h = at(self.hub, s)
            grow = np.maximum(1.0 + self.k * x * (np.cos(a) * h[..., 0] + np.sin(a) * h[..., 1]), 0.35)
            s = y / grow
        a = self._angle(s)
        c = np.sign(self.a0) * self.curl / self.length
        if abs(c) > 1e-9:
            n_, a_ = (np.sin(a + c * x) - np.sin(a)) / c, (np.cos(a) - np.cos(a + c * x)) / c
        else:
            n_, a_ = x * np.cos(a), x * np.sin(a)
        N, A = _norm(at(self.N, s)), _norm(at(self.A, s))
        e = a + c * x
        back = np.sin(e)[..., None] * N - np.cos(e)[..., None] * A         # (local z: away from the piece's face)
        return at(self.B, s) + (n_ - self.sink)[..., None] * N + a_[..., None] * A + z[..., None] * back


class _Palette(dict):
    """The toy's colours by key; a colour written as its hex ("#c98495") instead of a key is that colour (it was
    drawn as the missing-colour magenta: two neon buttons on a pinafore)."""

    def get(self, key, default=None):
        if key in self:
            return self[key]
        if isinstance(key, str) and len(key) == 7 and key.startswith("#"):
            try:
                return hex_rgb(key)
            except ValueError:
                pass
        if key in self.STUFF:
            return hex_rgb(self.STUFF[key])
        return default

    STUFF = {"wood": WOOD, "metal": METAL}


def default_seat(pdef):
    """How an open rim is seated on its parent when the entry has no `seat`: 'curve' for a rim that flares (a skirt
    of widening rounds after straight ones, or two last rounds that widen faster than the ones before: a soft
    muzzle's base), else 'mid'. Read from the rounds themselves, so
    the written pattern alone gives the same seat; an entry's own `seat` that differs is said in the pattern."""
    cs = pdef.counts
    flared = (len(cs) >= 4 and cs[-1] > cs[-2] and (cs[-2] == cs[-3] or cs[-3] == cs[-4])
              and cs[-1] <= 1.3 * cs[-3] and pdef.stuff != "none")
    if not flared and len(cs) >= 4 and pdef.stuff != "none":
        # (a soft cone muzzle: its body widens a little every round, its last two rounds faster)
        d1, d2, d3 = cs[-1] - cs[-2], cs[-2] - cs[-3], cs[-3] - cs[-4]
        flared = d1 > 0 and d2 > 0 and d3 >= 0 and d1 + d2 > 2 * d3 and cs[-1] <= 1.45 * cs[-3]
    return "curve" if flared else "mid"


class Toy:
    def __init__(self, spec: dict):
        from .presets import expand as expand_presets
        spec = expand_presets(spec, keep=(), strict=True)    # opt-in construction presets -> plain keys (no-op without them)
        self.nosew_kept = []
        if spec.get("construction") == "nosew":
            # no-sew: ears, limbs and tails are crocheted into the parent's rounds (amikit/nosew.py)
            from .nosew import convert
            spec = convert(spec)
            self.nosew_kept = spec.pop("_nosew_kept", [])
        self.spec = copy.deepcopy(spec)
        self.yarn = {**DEFAULT_YARN, **spec.get("yarn", {})}
        self.colours = _Palette({k: hex_rgb(v) for k, v in spec.get("colours", {}).items()})
        self.colours.setdefault("black", hex_rgb("#151313"))
        self.colours.setdefault("white", hex_rgb("#f4f1ea"))
        self.flags = []
        self.defs = {}
        self.cords = {}              # parts that are chain cords (no rounds): id -> definition
        self.cord_meshes = []
        self.flats = {}              # parts worked flat in turned rows: id -> definition
        self.flat_meshes = []
        worn = {e.get("part") for e in spec.get("assembly", []) if e.get("wear")}
        for p in spec["parts"]:
            western = p["id"] in worn and "brim" not in p and any(
                w in f"{p['id']} {p.get('name_en', '')} {p.get('name_ru', '')}".lower() for w in WESTERN_WORDS)
            if western:
                p = dict(p, brim="western")       # (a cowboy's hat with a flat lid and a flat brim is a boater)
            if "cord" in p:
                self.cords[p["id"]] = p
                continue
            if "flat" in p:
                self.flats[p["id"]] = p
                continue
            if "motif" in p:
                # a shaped flat piece (triangle, leaf, hexagon, ...): its rows are its geometry (amikit/motif.py)
                from .motif import MotifDef
                self.defs[p["id"]] = MotifDef(p["id"], p, self.yarn)
                self.flags.extend(self.defs[p["id"]].flags)
                continue
            self.defs[p["id"]] = PieceDef(p["id"], dict(p, _worn=True) if p["id"] in worn else p, self.yarn)
            self.flags.extend(f"part {p['id']}: {m}" for m in self.defs[p["id"]].opening_errors)
            if p.get("brim") == "western" and self.defs[p["id"]].western is None and not western:
                self.flags.append(f"part {p['id']}: brim \"western\" needs a brim worked from a front-loop (flo) round")
            if not self.defs[p["id"]].solve_info["converged"]:
                self.flags.append(f"{p['id']}: stuffing solve did not fully converge")
        self.inst: dict[str, Instance] = {}
        self.entries = []            # resolved assembly entries (after mirroring)
        self.extras = []             # face/detail meshes
        self.tints = []              # soft blush etc.
        self.dimples = []
        self._assemble()
        self._unbury_bent()
        self._off_the_table()
        if any(e.get("holds") for e in self.entries):
            from .held import take_hold
            take_hold(self)
        self._redrape_hanging()
        self._wrap_around_solids()
        if self._join_below():
            # the garments laid round the toy lie on the moved piece as a rebuild from the pattern would lay them
            self._wrap_around_solids()
        self._lift_over_cloth()
        self._rest_soft_pieces()
        self._press_blankets()
        self._clear_draped()
        self._rehang()
        self._check_keys()
        self._flags0 = list(self.flags)

    # a few recent toys (and their built meshes), for callers that build the same spec several times ------------
    _LRU: "OrderedDict[str, tuple]" = OrderedDict()
    _LRU_MAX = 3
    _LRU_LOCK = threading.Lock()

    @classmethod
    def cached(cls, spec: dict) -> "Toy":
        """Toy(spec), remembered by the spec's content: the designer loop looks at, judges, measures and packages
        the same spec several times and every Toy() re-places every piece. The result is a private view: its own
        `flags` and `spec`, so callers may extend those; the placed pieces are shared and are not to be changed.
        Its build() is remembered too."""
        key = hashlib.md5(json.dumps(spec, sort_keys=True, default=repr).encode("utf8")).hexdigest()
        with cls._LRU_LOCK:
            hit = cls._LRU.get(key)
            if hit is not None:
                cls._LRU.move_to_end(key)
        if hit is None:
            hit = (cls(spec), {})
            with cls._LRU_LOCK:
                cls._LRU[key] = hit
                while len(cls._LRU) > cls._LRU_MAX:
                    cls._LRU.popitem(last=False)
        proto, builds = hit
        t = copy.copy(proto)
        t.flags = list(proto._flags0)
        t.spec = copy.deepcopy(proto.spec)
        t._builds = builds
        return t

    def build(self, ku=6, kv=5, relief=1.0, *, chenille=None):
        """Meshes are cached by (ku, kv, relief, chenille) on a toy from Toy.cached() and
        handed out as copies (a caller may edit the arrays); the flags and eye dimples a build adds are replayed."""
        builds = getattr(self, "_builds", None)
        if builds is None:
            return self._build(ku, kv, relief, chenille)
        key = (ku, kv, relief, chenille)
        hit = builds.get(key)
        if hit is None:
            n0 = len(self.flags)
            parts = self._build(ku, kv, relief, chenille)
            builds[key] = (parts, self.flags[n0:], list(self.dimples), self.ground_shift)
            return _copy_parts(parts)
        parts, flags, dimples, shift = hit
        self.flags.extend(flags)
        self.dimples = list(dimples)
        self.ground_shift = shift
        return _copy_parts(parts)

    def settled(self, ku=6, kv=5, relief=1.0, *, chenille=None):
        """The meshes of build() as the finished toy sits on a table: soft, leaning a little, its weight on the floor
        (soft.settle). For pictures and GLBs; what measures the toy uses build()."""
        from .soft import settle
        return settle(self, self.build(ku, kv, relief, chenille=chenille))

    KNOWN = {
        "toy": {"name", "title", "title_ru", "yarn", "colours", "colour_names_ru", "parts", "assembly", "face", "notes", "craft", "version",
                "subject", "construction", "faceless"},
        "part": {"id", "rounds", "colour", "colours", "end", "stuff", "flatten", "squash", "bend", "oval_axis",
                 "cord", "flat", "pinch", "notes", "name_ru", "name_en", "spoon", "dish", "cup", "curl", "sculpt",
                 "motif", "split", "opening", "layer", "group", "ribs", "fold", "brim", "soft", "fluff", "fibre",
                 "cleft", "loop_mm", "seam_front", "gusset"},
        "entry": {"part", "on", "at", "attach", "dir", "dir_mode", "sink", "mirror", "name", "name_r", "applique",
                  "pad", "lift", "roll", "front", "avoid", "contact", "max_turn", "conform", "conform_span",
                  "conform_parent", "axis", "pos", "face", "cup", "toward", "bend_toward", "notes", "seam", "seam_line",
                  "pinch", "pinch_rounds", "avoid_toward", "offset_mm", "along", "inset", "seat", "drape",
                  "drape_over", "thick", "drop_mm",
                  "around", "anchor", "shift", "fall", "sink_dir", "rim_arc", "wear", "loft", "join", "join_fit", "lay",
                  "hoop", "to", "across", "across_round", "below", "beside", "hug", "lie", "neck", "hang",
                  "under", "droop", "curl", "stiff", "holds"},
        "face": {"id", "type", "on", "at", "mirror", "size_mm", "aspect", "sink", "sculpt_mm", "iris", "pupil",
                 "white_mm", "white_at", "glints",
                 "colour", "shape", "highlight", "offset_mm", "lift_mm", "role",
                 "colours", "count", "length_mm", "droop", "curl", "spread", "seed", "doubled", "edge", "link_mm",
                 "brushed", "ringlet", "fall",
                 "points", "thickness_mm", "width_mm", "height_mm", "width_st", "height_rounds", "strands",
                 "strength", "rotate", "notes", "layer", "group", "name_en", "name_ru",
                 "holes", "material", "thread"},
    }

    def _check_keys(self):
        """Flag keys the engine does not read (a typo or a key on the wrong object silently does nothing), and
        colour names that are not defined."""
        names = set(self.colours)
        used = []
        for p in self.spec.get("parts", []):
            used.append((p.get("colour"), f"part {p.get('id')}"))
            for z in p.get("colours", []):
                if "runs" in z:
                    used += [(c, f"part {p.get('id')} R{z.get('round')}") for c, _ in z["runs"]]
                    continue
                if "colour" not in z:
                    self.flags.append(f"part {p.get('id')}: a colour zone without 'colour' (ignored)")
                used.append((z.get("colour"), f"part {p.get('id')} zone"))
        for f in self.spec.get("face", []):
            used.append((f.get("colour"), f"face item {f.get('id', f.get('type'))}"))
            for c in (f.get("colours", []) or []) + [f.get("thread")]:
                used.append((c, f"face item {f.get('id', f.get('type'))}"))
        for p in self.spec.get("parts", []):
            for b in (p.get("cord") or {}).get("beads") or []:
                used.append((b.get("colour"), f"a bead of part {p.get('id')}"))
        for c, where in used:
            if c is not None and c not in names and c not in _Palette.STUFF and not str(c).startswith("#"):
                self.flags.append(f"colour {c!r} used by {where} is not defined in colours")
        for where, kind in [("the toy", self.spec.get("yarn", {}).get("fibre"))] \
                + [(f"part {p.get('id')}", p.get("fibre")) for p in self.spec.get("parts", [])]:
            if kind is not None and str(kind).casefold() not in yarns.KINDS:
                self.flags.append(f"fibre {kind!r} of {where} is not a kind of yarn ({', '.join(yarns.KINDS)})")
        def chk(obj, kind, label):
            extra = set(obj) - self.KNOWN[kind]
            if extra:
                # keys that belong one level down: say where they go
                from .motif import MOTIF_KEYS
                hint = ""
                if kind in ("entry", "part") and extra & set(MOTIF_KEYS):
                    hint = f"; {sorted(extra & set(MOTIF_KEYS))} belong inside the part's \"motif\""
                self.flags.append(f"unknown key(s) {sorted(extra)} on {label} (ignored){hint}")
        chk(self.spec, "toy", "the toy")
        for p in self.spec.get("parts", []):
            chk(p, "part", f"part {p.get('id')}")
        for e in self.spec.get("assembly", []):
            chk(e, "entry", f"assembly entry {e.get('name', e.get('part'))}")
        for f in self.spec.get("face", []):
            chk(f, "face", f"face item {f.get('id', f.get('type'))}")

    # assembly --------------------------------------------------------------------------------------------
    def _side(self, on, side):
        """Instance name of a parent entry `on` for a child on the left ('L') / right ('R') / single (None)."""
        if on in self.pairs:
            return self.pairs[on][0 if side != "R" else 1]
        if on in self.inst:
            return on
        if on + "_L" in self.inst:
            return on + ("_R" if side == "R" else "_L")
        raise KeyError(f"parent {on!r} is not placed yet")

    def _assemble(self):
        self.pairs = {}                # entry name (or part id) of a mirrored entry -> (left, right) instance names
        for e in self.spec.get("assembly", []):
            if e.get("mirror"):
                a = dict(e); b = copy.deepcopy(e)
                a["name"] = e.get("name", e["part"] + "_L")
                b["name"] = e.get("name_r", (e["name"] + "_R") if e.get("name") else e["part"] + "_R")
                if b["name"] in self.inst or b["name"] == a["name"]:
                    raise ValueError(f"assembly: instance name {b['name']!r} is used twice; give the entry a unique name")
                b["at"] = dict(e.get("at", {}))
                on_pair = bool(e.get("on")) and (e["on"] in self.pairs or e["on"] + "_L" in self.inst)
                if "az" in b["at"] and not on_pair:
                    b["at"]["az"] = -b["at"]["az"]
                for k in ("dir", "front", "seam_line", "bend_toward", "toward", "face", "avoid_toward", "sink_dir"):
                    if k in b and isinstance(b[k], list):
                        b[k] = [-b[k][0], b[k][1], b[k][2]]
                b["_mirror"] = True
                if "roll" in b:
                    b["roll"] = -b["roll"]
                # a mirrored child of a mirrored parent goes on the matching side
                if on_pair:
                    a["on"] = self._side(e["on"], "L"); b["on"] = self._side(e["on"], "R")
                self._place(a)
                b["_pair_left"] = a["name"]
                self._place(b)
                if e.get("avoid"):
                    self._symmetric_avoid(a, b)
                key = e.get("name", e["part"])
                self.pairs[key] = (a["name"], b["name"])
                if e["part"] != key:
                    self.pairs.setdefault(e["part"], (a["name"], b["name"]))
            else:
                e = dict(e); e.setdefault("name", e["part"])
                if e["name"] in self.inst:
                    raise ValueError(f"assembly: instance name {e['name']!r} is used twice; give the entry a unique name")
                self._place(e)

    def _symmetric_avoid(self, a, b):
        """The pattern describes the left copy of a pair and says "sew the other as its mirror image", so both copies
        must end up mirror images even when `avoid` swung them by different amounts (something sits closer to one
        of them). The copy that turned less is placed again as the mirror image of the one that turned more (both
        then clear what they had to clear)."""
        ia, ib = self.inst.get(a["name"]), self.inst.get(b["name"])
        if ia is None or ib is None:
            return
        ta, tb = getattr(ia, "avoid_turn", 0.0), getattr(ib, "avoid_turn", 0.0)
        if abs(ta - tb) < 0.25:
            return
        src, dst, e_dst = (ia, ib, b) if ta >= tb else (ib, ia, a)
        d = np.array(src.avoid_dir, float); d[0] = -d[0]
        e2 = dict(e_dst, dir=[float(x) for x in d], avoid=False)
        e2.pop("dir_mode", None)
        self.entries = [x for x in self.entries if x is not e_dst]
        order = list(self.inst)
        del self.inst[e_dst["name"]]
        self._place(e2)
        placed = dict(self.inst)                              # (the left one stays the first of the pair)
        self.inst.clear()
        self.inst.update((n, placed[n]) for n in order + [n for n in placed if n not in order])
        # the replaced entry keeps its own dict for the writer (same name, avoid now resolved)
        e_dst.clear(); e_dst.update(e2)
        self.flags.append(f"{dst.name}: placed as the mirror image of {src.name} (avoid turned them "
                          f"{max(ta, tb):.0f} vs {min(ta, tb):.0f} deg; a pair is sewn symmetrically)")

    def _place(self, e):
        if "on" in e and any((e.get("at") or {}).get(k) for k in SPOT_KEYS):
            e["at"] = self._spot_at(e)
        if e["part"] in self.flats:
            self.entries.append(e)
            self._place_flat(e)
            return
        if e["part"] in self.cords:
            self.entries.append(e)
            self._place_cord(e)
            return
        pdef = self.defs[e["part"]]
        inst = Instance(pdef, e["name"], mirror=e.get("_mirror", False))
        if e.get("_pair_left") in self.inst:
            inst.pair_sign = self.inst[e["_pair_left"]].az_sign
        self.entries.append(e)
        if "on" not in e:
            inst.set_frame(e.get("axis", [0, 1, 0]), e.get("front"))
            inst.origin = np.array(e.get("pos", [0, 0, 0]), float)
            if e.get("drape"):
                self._let_fall(inst, e)
            inst.placed = True
            self.inst[inst.name] = inst
            return
        try:
            parent = self.inst[self._side(e["on"], None)]
        except KeyError as ex:
            raise KeyError(f"{e['name']}: {ex}") from ex
        at = e.get("at", {"round": "end"})
        if e.get("anchor") in ("eyes", "eye"):
            # centred between the eyes on this parent (a face mask), or on the eye of its own side (a patch around
            # one eye, mirrored pairs): it follows the eyes when they move
            at = self._eyes_at(e, parent, one=e["anchor"] == "eye")
            e["_at"] = at
        if e.get("hoop"):
            self._place_hoop(inst, parent, e)
            return
        if e.get("around"):
            self._place_around(inst, parent, e)
            return
        rq = at.get("round", "end")
        if e.get("along") == "round" and rq == "end":
            rq = parent.p.N                   # the edge itself: "end" of an open piece is the middle of its opening
            at = e["at"] = dict(at, round=rq)
        if isinstance(rq, (int, float)) and not (0.5 <= float(rq) <= parent.p.N + 0.5):
            # a round the parent does not have: the point would collapse onto its pole (inside the piece)
            self.flags.append(f"{e['name']}: at round {rq} but {parent.name} has rounds 1-{parent.p.N} "
                              f"(placed at the nearest end)")
            at = dict(at, round=min(max(float(rq), 1.0), float(parent.p.N)))
            e["at"] = at                      # the pattern states the round actually used
        if e.get("join") == "crochet":
            at = self._join(e, inst, parent, at)
        if e.get("drape") and e.get("applique") and pdef.motif is not None and pdef.kind == "half_circle":
            at = self._hang_cape(e, pdef, parent, at)
        P, nP = parent.point(at.get("round", "end"), at.get("az", 0.0))
        if e.get("applique"):
            # a flat piece sewn on all round: lies on the parent's surface, centred at the point
            ground = parent
            while ground.app is not None and ground.along is None and getattr(ground, "drape", None) is None:
                # a flower's middle lies on the flower, but it follows what the flower is sewn to: between two petals
                # there is no flower, and on the side of one it would lie askew
                inst.over.append(ground)
                ground = ground.app[0]
            if ground is not parent:
                nP = ground.signed_distance(P[None])[2][0]
            elif e.get("drape") and at.get("round") not in ("end", "start"):
                # (a cloth lies the way the whole body goes: a head sunk in the body bends its last rounds outward,
                # they face down, and a cape sewn there came out upside down)
                n_ = parent.base_normal(np.array([parent.t_of_round(at.get("round"))]),
                                        np.array([parent.theta(at.get("az", 0.0))]), with_corr=False)[0]
                nP = n_ if float(n_ @ nP) < 0.7 else nP
            ref = e.get("front")
            if parent.lies:
                nP = WORLD_Y                      # (sewn on while the blanket lies flat, upright for who sits before it)
                ref = -WORLD_Z if ref is None else ref
            elif ref is None:
                ref = WORLD_Z if abs(float(nP @ WORLD_Y)) > 0.85 else WORLD_Y
            if e.get("along") == "parent" and at.get("round") not in ("end", "start"):
                # its long axis (the chain of an oval piece) runs along the parent's rounds-direction: an inner ear
                # follows the ear even when the ear leans
                tp = parent.t_of_round(at.get("round"))
                thp = parent.theta(at.get("az", 0.0))
                m = parent.base(np.array([tp + 0.3]), np.array([thp]))[0] - parent.base(np.array([tp - 0.3]), np.array([thp]))[0]
                m = m - (m @ nP) * nP
                if np.linalg.norm(m) > 1e-6:
                    ref = np.cross(_norm(m), nP)
            inst.set_frame(nP, ref)
            if e.get("roll"):
                a = np.radians(e["roll"]); c, s_ = np.cos(a), np.sin(a)
                e1, e2, e3v = inst.R[:, 0], inst.R[:, 1], inst.R[:, 2]
                inst.R = np.stack([c * e1 + s_ * e2, -s_ * e1 + c * e2, e3v], axis=1)
            if e.get("stiff") and pdef.motif is not None:
                self._place_board(inst, P, e)
                return
            off = e.get("offset_mm")
            if off and (e.get("anchor") or e.get("drape")):
                # (new keys) the offset is walked onto the surface: the piece is centred on that surface point,
                # so the written position (round, stitches from the line) is the whole placement
                Q = P + float(off[0]) * inst.R[:, 1] * (1.0 if not inst.mirror else -1.0) + float(off[1]) * inst.R[:, 0]
                at = self._locate_on(parent, Q)
                # snapped to what a pattern states: half rounds, tenths of a stitch from the centre line
                r_ = min(max(round(2 * at["round"]) / 2, 1.0), float(parent.p.N))
                n_ = parent.p.counts[min(max(int(r_), 1), parent.p.N) - 1]
                a_ = at["az"]
                k_ = round((abs(a_) if abs(a_) <= 120 else 180 - abs(a_)) / 360 * n_, 1) * 360 / n_
                a_ = (k_ if abs(a_) <= 120 else 180 - k_) * (1 if a_ >= 0 else -1)
                at = {"round": r_, "az": round(a_, 4)}
                e["_at"] = at
                P, nP = parent.point(at["round"], at["az"])
                inst.set_frame(nP, ref)
                if e.get("roll"):
                    a = np.radians(e["roll"]); c, s_ = np.cos(a), np.sin(a)
                    e1, e2, e3v = inst.R[:, 0], inst.R[:, 1], inst.R[:, 2]
                    inst.R = np.stack([c * e1 + s_ * e2, -s_ * e1 + c * e2, e3v], axis=1)
                off = None
            if off:
                P = P + float(off[0]) * inst.R[:, 1] * (1.0 if not inst.mirror else -1.0) + float(off[1]) * inst.R[:, 0]
            inst.origin = P
            if parent.lies and parent.along is not None and not e.get("drape"):
                from . import cloth
                r_ = parent.t_of_round(at.get("round", "end"))
                spot = parent.p.local_points(np.array([r_]), np.array([parent.theta(at.get("az", 0.0))]))[0]
                shift = inst.R[:, 1] * float(off[0]) * (-1 if inst.mirror else 1) + inst.R[:, 0] * float(off[1]) if off else 0 * P
                inst.along = cloth.Sewn(parent.along, spot + shift @ parent.R, parent.R.T @ inst.R)
                inst.origin = inst.along(np.zeros(3))
            inset = float(e.get("inset", 0.0))
            inst.inset = inset                       # sewn in flush: the parent's fabric under it gives way
            # (it lies on the loops of the fabric under it: on those of a thick yarn that much higher)
            thick = max(1.0, ground.p.w / PATCH_LIFT_AT)
            inst.app = (ground, float(e.get("lift", PATCH_LIFT * thick)) - inset, float(e.get("pad", 0.0)))
            if e.get("drape") and e.get("hang") and self.inst.get(e["hang"]) is not None \
                    and getattr(inst.p, "motif", None) is not None:
                # a bandana's triangle: its top edge sewn stitch to stitch along the neckband's lower front edge,
                # the rest lying on whatever is under it (chest, belly, the tops of the legs)
                inst.hang = e["hang"]
                inst.drape_over = False
                inst.drape_thick = float(e.get("thick") or 0.0)
                inst.placed = True
                self.inst[inst.name] = inst
                self._hang_grid(inst)
                return
            if e.get("drape"):
                # laid over the parent's curve like cloth (a kerchief, a big leaf over the back)
                r_ = at.get("round", "end")
                t0 = parent.t_of_round(r_) if r_ not in ("end", "start") else (parent.p.M - 0.3 if r_ == "end" else 0.3)
                th0 = parent.theta(at.get("az", 0.0))
                inst._setup_drape(parent, t0, th0)
                if off:
                    inst.drape["off"] = [float(off[0]) * (1.0 if not inst.mirror else -1.0), float(off[1])]
                inst.drape_over = bool(e.get("drape_over", False))
                inst.drape_thick = float(e.get("thick") or 0.0)
            elif inst.along is None:
                self._lay_over(inst)
            inst.placed = True
            self.inst[inst.name] = inst
            return
        if e.get("wear"):
            self._place_worn(inst, parent, P, nP, e)
            return
        if e.get("across"):
            self._place_across(inst, parent, P, nP, e)
            return
        attach = e.get("attach", "end")
        d = _norm(e.get("dir", nP))
        if e.get("dir_mode", "world") == "normal":
            d = nP
        if pdef.bend and pdef.bend.get("drape") and attach == "end" and e.get(
                "hug", float(pdef.bend.get("relax_mm", 14.0)) > CREASE_RELAX_MM):
            d = self._hug_dir(d, nP)
            e["dir"] = [round(float(v), 4) for v in d]     # the pattern states the direction used
        e["_nP"] = nP
        if attach == "edge":
            if self._lays_flat(e, pdef, parent):
                self._place_laid(inst, parent, P, nP, d, e)
                return
            self._place_edge(inst, parent, P, nP, d, e)
            return
        self._frame(inst, d, e)
        self._seat(inst, parent, P, nP, e)
        if parent.lies and parent.along is not None and attach == "end":
            d = self._over_table(inst, parent, P, nP, d, e)
        if inst.p.bend and inst.p.bend.get("drape") and attach == "end":
            inst.drape_seat = (P, d, parent, e, len(self.inst))
            self._drape(inst, P, d)
            inst.corrections = []
            inst.invalidate()
            if not pdef.closed and e.get("conform", True):
                self._conform(inst, parent, float(pdef.M), float(e.get("conform_span", 1.8)), e.get("rim_arc"))
        inst.placed = True
        if e.get("avoid"):
            self._avoid(inst, parent, P, nP, d, e)
        # an open parent rim sewn to this child (body neck onto a head): the parent's rim follows the child
        if at.get("round") == "end" and not parent.p.closed and e.get("conform_parent", True):
            self._conform(parent, inst, float(parent.p.N), e.get("conform_span", 1.6))
            parent.invalidate()
        self.inst[inst.name] = inst

    def _hang_cape(self, e, pdef, parent, at):
        """Where the middle of a half circle draped near the open end of a piece goes (a cape on a back): it hangs by
        its straight edge. Specs put its middle at the neck, so half of the cape was past the last round, inside the
        head, where nobody can sew it. It slides down until that edge is at the last round or its hem is where the back
        turns in under the toy; the pattern states the round used."""
        r_ = at.get("round", "end")
        if not isinstance(r_, (int, float)) or parent.p.closed or e.get("roll") or e.get("offset_mm"):
            return at
        ts = np.linspace(0.02, parent.p.M - 0.02, 160)
        P = parent.base(ts, np.full_like(ts, parent.theta(at.get("az", 0.0))))
        ds = np.linalg.norm(np.diff(P, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        arc -= np.interp(parent.t_of_round(r_), ts, arc)
        x = pdef.outline()[:, 0] - pdef.centre[0]
        over = float(x.max() - arc[-1])
        rises = np.nonzero(np.diff(P[:, 1]) >= CAPE_HEM_UP * np.maximum(ds, 1e-9))[0]
        if over <= pdef.h or not len(rises):
            return at                             # (up to a row of it goes in under the head)
        down = min(over - 1.0, float(x.min() - arc[rises[0]]))
        r = float(np.ceil(2.0 * (np.interp(-down, arc, ts) + 0.5) - 1e-6)) / 2.0
        if r >= float(r_):
            return at
        e["at"] = dict(at, round=int(r) if r == int(r) else r)
        return e["at"]

    def _join(self, e, inst, parent, at):
        """`join: "crochet"` (no-sew): the piece's flattened opening is worked into a round of the parent - k
        stitches of that round go through both layers of its edge (amikit/nosew.py). The placement snaps to the
        stitches that hold it: `at` = the middle of the joined run in the join round, the seam a fully pinched flat
        seam along that round, and the piece hinges about it (its axis square to the round there)."""
        from .nosew import plan_near, join_round, structural, run_stitches
        pdef = inst.p
        part = next((p for p in self.spec["parts"] if p["id"] == e["part"]), {})
        ppart = next((p for p in self.spec["parts"] if p["id"] == parent.p.id), None)
        mirrored = set()
        for a, b in self.pairs.values():
            mirrored |= {a, b}
        why = structural(dict(e, on=parent.name), part, ppart, mirrored)
        if why is None and (parent.mirror or parent.name in mirrored):
            why = "the parent is one of a mirrored pair"
        if why is None and parent.p.N < 2:
            why = "the parent has one round"
        if why is not None:
            self.flags.append(f"{e['name']}: cannot be crocheted in ({why}); sewn")
            e["join"] = "sew"
            return at
        j = join_round(parent, at.get("round", "end"))
        if not hasattr(self, "_join_taken"):
            self._join_taken = {}                # parent name -> {round: stitches used by joins}
        taken = self._join_taken.setdefault(parent.name, {})
        old = e.get("_join")
        if old:                                  # placed again (a pair made symmetric): free its own stitches
            for r_, ss in run_stitches(old).items():
                taken.get(r_, set()).difference_update(ss)
        az_t = float(at.get("az", 0.0))
        reach = 1
        left = next((x for x in self.entries if x.get("name") == e.get("_pair_left")), None)
        if left is not None and left.get("join") == "sew":
            # the left copy could not be crocheted in: the pair stays sewn (mirror images)
            e["join"] = "sew"
            return at
        if left is not None and (left.get("_join") or {}).get("parent") == parent.name:
            reach = 0
            # the right copy of a pair: the mirror image of the left copy's run (same round, centre at -az), so the
            # two pieces are as symmetric as whole stitches allow (the spiral drift leaves at most half a stitch)
            j = left["_join"]["round"]
            az_t = -float(left["_join"]["az"])
            li = self.inst.get(left["name"])
            if li is not None and "dir_mode" not in e:
                # its direction is the left copy's as built (hinged on its own seam), mirrored: what the written
                # pattern says ("the other is its mirror image"), so a rebuild from the pattern is the same toy
                v = -li.R[:, 2]
                e["dir"] = [float(-v[0]), float(v[1]), float(v[2])]
                f = li.R[:, 0]                   # and its front reference (the press side of the seam)
                e["front"] = [float(-f[0]), float(f[1]), float(f[2])]
                e.pop("roll", None)              # (already in the left copy's built front)
        if reach and e.get("join_fit", True) and at.get("round") not in ("end", "start"):
            j, az_t = self._join_fit(e, pdef, parent, at, j)
        jn = plan_near(parent, j, az_t, (pdef.counts[-1] + 1) // 2, taken,
                       pair=bool(e.get("mirror")) and not e.get("_mirror"), reach=reach)
        if jn is None:
            # no free run of plain stitches near that round (pieces crowded on a small round, a popcorn round)
            self.flags.append(f"{e['name']}: cannot be crocheted in near round {j} of {parent.name} "
                              f"({(pdef.counts[-1] + 1) // 2} free stitches needed); sewn")
            e["join"] = "sew"
            e.pop("_join", None)
            return at
        j = jn["round"]
        for r_, ss in run_stitches(jn).items():
            taken.setdefault(r_, set()).update(ss)
        moved = abs(float(at.get("round", j)) - j) if at.get("round") not in ("end", "start") else 0.0
        at = {"round": j, "az": jn["az"]}
        e["at"] = at
        jn["parent"] = parent.name
        jn["opening"] = int(pdef.counts[-1])
        jn["moved_rounds"] = round(moved, 2)
        if old:                                  # (how far the first placement snapped)
            jn["snap_st"] = max(jn["snap_st"], old.get("snap_st", 0.0))
            jn["moved_rounds"] = max(jn["moved_rounds"], old.get("moved_rounds", 0.0))
        # the round's direction at the join (the seam line) and the outward normal
        th = parent.theta(jn["az"]); t = float(j) - 0.5
        T = parent.base(np.array([t]), np.array([th + 0.01]))[0] - parent.base(np.array([t]), np.array([th - 0.01]))[0]
        jn["T"] = [float(x) for x in _norm(T)]
        e["_join"] = jn
        e["seam"] = "flat"
        e["seam_line"] = list(jn["T"])
        e.setdefault("pinch", 1.0)
        return at

    @staticmethod
    def _hug_dir(d, nP):
        """A hanging ear's direction out of its seam, kept close to the head: HUG_MIN_DEG..HUG_MAX_DEG off the surface
        (the fabric folds over the seam and runs down the skull from the first round, instead of leaving it
        straight out and arching back like a coat hanger). Idempotent: a direction already that close is kept, so
        a toy rebuilt from the written direction is the same."""
        d = _norm(np.asarray(d, float)); nP = _norm(np.asarray(nP, float))
        a = float(d @ nP)
        t = d - a * nP
        tl = float(np.linalg.norm(t))
        if tl < 1e-6:
            t = -WORLD_Y - float(-WORLD_Y @ nP) * nP
            tl = float(np.linalg.norm(t))
            if tl < 1e-6:
                return d
        lim = np.tan(np.radians(HUG_MAX_DEG))
        lo = np.tan(np.radians(HUG_MIN_DEG))
        if lo * tl <= a <= lim * tl:
            return d
        return _norm(t / tl + float(np.clip(a / tl, lo, lim)) * nP)

    def _place_across(self, inst, parent, P, nP, e):
        """`across: true`: a closed, lightly stuffed piece sewn on by its middle with its length lying ACROSS the
        parent's surface - a puffy bow (preset bow): its two loops run along `dir` laid into the surface (default
        the toy's side to side), its pressed flat face looks along `face` (default the toy's front), its knot (the
        narrowest round in the middle) is pressed `sink` mm into the parent, and each round of the loops follows
        the parent's curve under it, so no loop stands in the air and nothing floats. `across: 'body'`: any closed
        piece laid on by the middle of its underside, its shape kept (a baby riding on its mother's back)."""
        nP = _norm(nP)
        a = np.array(e.get("dir", WORLD_X), float)
        az = float((e.get("at") or {}).get("az", 0.0) or 0.0) if isinstance(e.get("at"), dict) else 0.0
        if e.pop("lie", False) and (abs(((az + 180.0) % 360.0) - 180.0) > BOW_LIE_AZ or nP[1] > BOW_LIE_UP):
            # a preset bow sewn off the crown (at az 55: on the upper side of the head) lies along the head's
            # slope, a little diagonal, its face turned half up - not a crest standing straight across the crown;
            # one sewn on the crown itself (round 3, az 0: the surface faces up) lies on it across the head, its
            # face turned up and to the front
            azs = ((az + 180.0) % 360.0) - 180.0
            at = e.get("at")
            if BOW_FRONT_AZ < abs(azs) < 110.0 and isinstance(at, dict) and isinstance(at.get("round"), (int, float)):
                # a bow is worn where it is seen: written on the side of the head (az 80) it stood edge-on to the
                # viewer, a quarter of the head wide; it comes round to the temple
                azs = float(np.sign(azs)) * BOW_FRONT_AZ
                az = azs
                at = e["at"] = dict(at, az=round(azs, 1))
                P, nP = parent.point(float(at["round"]), az)
                nP = _norm(nP)
            if abs(azs) > BOW_LIE_AZ and isinstance(at, dict) and isinstance(at.get("round"), (int, float))                     and abs(float(parent.R[:, 2] @ WORLD_Y)) > 0.7:
                # ... and one written almost on the crown but to one side (round 3.5, az 55) is a bow on the
                # temple: it goes down its own meridian to where the head starts to slope (the surface faces up no
                # more than BOW_TEMPLE_UP), so it sits diagonally beside the ear, not as a crest across the crown
                r = float(at["round"])
                while nP[1] > BOW_TEMPLE_UP and r < BOW_TEMPLE_MAX * parent.p.N:
                    r += 0.25
                    P, nP = parent.point(r, az)
                    nP = _norm(nP)
                if r != float(at["round"]):
                    e["at"] = dict(at, round=round(r, 2))
            a = np.cross(nP, WORLD_Z)
            if np.linalg.norm(a) > 0.2:
                # (its loops run along the surface's own level line turned down the slope: on the left temple from
                # the upper inner end to the lower outer one, on the right temple mirrored)
                a = _norm(a) * (1.0 if azs >= 0 else -1.0)
                e["face"] = [float(v) for v in _norm(0.75 * nP + 0.25 * WORLD_Z)]
            else:
                a = np.array(e.get("dir", WORLD_X), float)
        if e.get("across_round") is None:      # (held by one round, its length runs the way `dir` says)
            a = a - (a @ nP) * nP
        if np.linalg.norm(a) < 0.2:
            a = np.cross(nP, WORLD_Z)
            if np.linalg.norm(a) < 0.2:
                a = np.cross(nP, WORLD_Y)
        a = _norm(a)
        f = np.array(e.get("face", WORLD_Z), float)
        f = f - (f @ a) * a
        if np.linalg.norm(f) < 0.2:
            f = nP - (nP @ a) * a
        f = _norm(f)
        inst.set_frame(a, f)
        inst.origin = np.zeros(3)
        inst.corrections = []
        inst.push = None
        inst.invalidate()
        p = inst.p
        M = float(p.M)
        if e.get("across") == "body":
            # a whole creature worked from side to side (a baby ray, a fish on its belly): it keeps its own shape
            # and rests on the parent by the middle of its underside, pressed in `sink` mm
            # (`across_round`: by the underside of that round instead: a horse's head on its neck, muzzle forward)
            k = e.get("across_round")
            t = np.full(48, 0.5 * M if k is None else min(max(float(k), 0.0), M))
            X = inst.base(t, 2 * np.pi * np.arange(48) / 48)
            c = X.mean(axis=0)
            # (over a sweater it lies on that, not pressed in)
            cloth = float(self._cloth_top(self._clothes_before(inst.name), P[None], nP[None])[0])
            sink = float(e.get("sink", 0.12 * p.max_radius())) if cloth <= 0.0 else -cloth - ON_CLOTH_MM
            inst.origin = P - c - nP * (float(((X - c) @ nP).min()) + sink)
            inst.invalidate()
            inst.placed = True
            e["dir"] = [round(float(v), 4) for v in a]
            e["face"] = [round(float(v), 4) for v in f]
            self.inst[inst.name] = inst
            return
        tg = np.linspace(0.0, M, max(9, int(round(M * 3))) + 1)
        ng = 32
        ths = 2 * np.pi * np.arange(ng) / ng
        T, TH = np.meshgrid(tg, ths, indexing="ij")
        X = inst.base(T, TH)                                   # (nt, ng, 3), origin at zero
        C = X.mean(axis=1)
        rad = np.linalg.norm(X - C[:, None, :], axis=-1).max(axis=1)
        mid = (tg > 0.3 * M) & (tg < 0.7 * M)
        k = int(np.nonzero(mid)[0][np.argmin(rad[mid])])         # the knot: narrowest round in the middle
        inst.knot_round = int(min(max(int(np.floor(tg[k])) + 1, 1), p.N))
        inst.knot_t = float(tg[k])
        sink = float(e.get("sink", 1.2))
        low = float(((X[k] - C[k]) @ nP).min())
        inst.origin = P - C[k] - nP * (low + sink)
        Xw = X + inst.origin
        # each round's lowest point (toward the parent) rests on the parent like the knot does
        proj = np.einsum("tgc,c->tg", Xw - P, nP)
        jlow = np.argmin(proj, axis=1)
        lowp = Xw[np.arange(len(tg)), jlow]
        sd = parent.signed_distance(lowp)[0]
        off = -(sd + sink)
        ker = np.array([0.2, 0.6, 0.2])
        for _ in range(2):
            off = np.convolve(np.pad(off, 1, mode="edge"), ker, mode="valid")
        off = off - off[k]                                     # the knot stays where it is sewn
        vec = np.repeat((off[:, None] * nP[None, :])[:, None, :], ng, axis=1)
        # (wound with yarn, a flat middle is a round bundle: it loses its height, not its depth)
        tall = np.cross(nP, a)
        drawn = BOW_DRAWN * np.exp(-(((tg - tg[k]) / BOW_DRAWN_OVER) ** 2))
        vec = vec - (drawn[:, None] * ((X - C[:, None, :]) @ tall))[..., None] * tall
        inst.push = (tg, ng, vec)
        inst.push_open = False
        inst.invalidate()
        inst.placed = True
        e["dir"] = [round(float(v), 4) for v in a]
        e["face"] = [round(float(v), 4) for v in f]
        self.inst[inst.name] = inst

    def _join_below(self):
        """A draped piece with `below` (a bandana's triangle bib): moved along its parent so its top edge tucks
        BELOW_TUCK_MM under the lower edge of the named band (the bandana's neckband) - one garment, edge to edge,
        wherever the band ended up (on an upright body's neck or round a quadruped's head). The entry states the
        position used, so the written pattern and the 3D model agree. True when a piece moved."""
        moved_any = False
        for e in list(self.entries):
            # a knot's tie end with `beside` (a quadruped's bandana): sewn where the named neckband's edge meets
            # the piece the end is on, `beside.az` degrees round the neck from its top - wherever the neck is
            bs = e.get("beside")
            band = self.inst.get(bs.get("band")) if isinstance(bs, dict) else None
            inst = self.inst.get(e.get("name"))
            parent = self.inst.get(e.get("on"))
            nk = getattr(band, "neck", None)
            if band is None or inst is None or parent is None or nk is None:
                continue
            ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            r0, r1 = band.base(np.zeros_like(ths), ths), band.base(np.full_like(ths, float(band.p.M)), ths)
            band_e = next((x for x in self.entries if x.get("name") == band.name), {})
            if band_e.get("on") == parent.name:
                # upright toy (band and knot on the same piece): ALWAYS use the lower rim so `drop` moves down the back,
                # never upward onto the head/nape
                rim, oth = (r1, r0) if r1[:, 1].mean() <= r0[:, 1].mean() else (r0, r1)
            else:
                if np.abs(parent.signed_distance(r0)[0]).mean() <= np.abs(parent.signed_distance(r1)[0]).mean():
                    rim, oth = r0, r1
                else:
                    rim, oth = r1, r0
            n, C = nk["n"], nk["C"]
            # (the nape: behind an upright neck, also where the head leans to one side; on top of one that lies)
            nape = -WORLD_Z if abs(n @ WORLD_Y) > 0.7 else WORLD_Y
            up = _norm(nape - (nape @ n) * n)
            side = _norm(np.cross(up, n))
            side = side if side @ WORLD_X >= 0 else -side
            a = np.radians(float(bs.get("az", 40.0)))
            want = np.cos(a) * up + np.sin(a) * side
            rel = rim - C
            rel = rel - (rel @ n)[:, None] * n      # (round the neck: where the band goes up over an arm it is no nearer)
            rel = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
            jx = int(np.argmax(rel @ want))
            X = rim[jx][None]
            if bs.get("drop"):
                # ... and `drop` mm further from the band, across its width away from the head
                drop_v = _norm(rim[jx] - oth[jx])
                if drop_v[1] <= 0.35:
                    X = X + float(bs["drop"]) * drop_v[None]
            for _ in range(2):
                sd_, _, N_ = parent.signed_distance(X)
                X = X - sd_[:, None] * N_
            at = self._locate_on(parent, X[0])
            if isinstance(at.get("round"), (int, float)):
                at["round"] = round(float(min(max(at["round"], 1.0), parent.p.N)), 2)
            if at == e.get("at"):
                continue
            e["at"] = at
            self.entries = [x for x in self.entries if x is not e]
            self.inst.pop(inst.name, None)
            self._place(e)
            moved_any = True
        for e in list(self.entries):
            band_nm = e.get("below")
            if not band_nm or not e.get("applique"):
                continue
            band = self.inst.get(band_nm)
            inst = self.inst.get(e.get("name"))
            if band is None or inst is None:
                continue
            parent = inst.app[0]
            ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            rim = band.base(np.full_like(ths, float(band.p.M)), ths)
            Rb = band.base(np.full_like(ths, 0.0), ths)
            rim = rim if rim[:, 1].mean() <= Rb[:, 1].mean() else Rb       # the band's LOWER edge
            # the point the bib hangs from: the band's lower edge at the toy's centre line, in front (a bandana's
            # triangle hangs under the chin, on an upright toy and on a quadruped alike)
            fr = rim[:, 2] - 3.0 * np.abs(rim[:, 0])
            j = int(np.argmax(fr))
            up_b = band.base(np.array([0.0 if rim is not Rb else float(band.p.M)]), np.array([ths[j]]))[0] - rim[j]
            # (tucked up to the band's middle: the band curves up round the neck while the bib's top edge is a
            # straight chain, so a 1.5 mm tuck at the centre line left a sliver of the body showing beside it)
            Tgt = rim[j] + _norm(up_b) * max(BELOW_TUCK_MM, BELOW_TUCK_FRAC * float(np.linalg.norm(up_b)))
            def foot(X):
                X = np.asarray(X, float)[None]
                for _ in range(2):
                    sd_, Q_, N_ = parent.signed_distance(X)
                    X = X - sd_[:, None] * N_
                return X[0]

            Tf = foot(Tgt)
            at0 = e.get("at") or {}
            C = parent.point(at0.get("round", "end"), at0.get("az", 0.0))[0]
            for _ in range(6):
                Pts, _, _ = inst.samples(per_round=3, per_stitch=1.0)
                top = Pts[int(np.argmin(np.linalg.norm(Pts - Tgt, axis=1)))]
                delta = Tf - foot(top)
                if np.linalg.norm(delta) < 0.6:
                    break
                # walk its centre over the surface by what its top edge is short of the band (a centre near the
                # chest's pole is fine: the drape is laid by surface walks, not along rounds)
                C = foot(C + delta)
                e["at"] = self._locate_on(parent, C)
                if isinstance(e["at"].get("round"), (int, float)):     # (past the pole: its last round)
                    e["at"]["round"] = round(float(min(max(e["at"]["round"], 1.0), parent.p.N)), 2)
                moved_any = True
                self.entries = [x for x in self.entries if x is not e]
                self.inst.pop(inst.name, None)
                self._place(e)
                inst = self.inst[e["name"]]
            nk = getattr(band, "neck", None)
            be = next((x for x in self.entries if x.get("name") == band_nm), None)
            if nk is not None and be is not None and not nk.get("shift"):
                # the bib could not climb to the band (its piece ends there - a chest's last round under the
                # chin): the band comes down the neck to it instead, by what is missing (at most half its width)
                Pts, _, _ = inst.samples(per_round=3, per_stitch=1.0)
                top = Pts[int(np.argmin(np.linalg.norm(Pts - Tgt, axis=1)))]
                miss = float(np.linalg.norm(Tf - foot(top)))
                if miss > 0.6:
                    sgn = 1.0 if parent is nk["other"] else -1.0
                    nk["shift"] = sgn * min(miss + 0.5, 0.5 * float(band.p.M) * float(band.p.h))
                    self._lay_on(band, be)
                    moved_any = True
                    rim = band.base(np.full_like(ths, float(band.p.M) if rim is not Rb else 0.0), ths)
            Pts, _, _ = inst.samples(per_round=3, per_stitch=1.0)
            rim_s = rim
            if getattr(band, "neck", None) is not None:
                # a band on a neck joint bridges the crease, so its lower edge stands off the body the bib lies
                # on: the gap a viewer sees is the one along the body's surface (the bib running in under the edge)
                rim_s = rim.copy()
                for _ in range(2):
                    sd_, _, N_ = parent.signed_distance(rim_s)
                    rim_s = rim_s - sd_[:, None] * N_
            gap = float(np.linalg.norm(rim_s[:, None, :] - Pts[None, :, :], axis=-1).min())
            if gap > 2.5:
                self.flags.append(f"{e['name']}: {gap:.0f} mm gap between it and {band_nm} above it "
                                  f"(a bandana falls apart; move it up under the band)")
            # a bib over the eyes or nose is a mask, not a bandana (a bib sewn on a quadruped's head, above its neck)
            par = inst.app[0]
            feats = []
            for f in self.spec.get("face", []):
                if f.get("type") in ("safety_eye", "eye", "nose") or f.get("role") in ("eye", "nose"):
                    if "at" in f and str(f.get("on", "")).split("_")[0] == par.name.split("_")[0]:
                        r, a = float(f["at"]["round"]), float(f["at"].get("az", 0.0))
                        feats += [(r, a)] + ([(r, -a)] if f.get("mirror") else [])
            if feats:
                F = np.array([par.point(r, a)[0] for r, a in feats])
                near = float(np.linalg.norm(F[:, None, :] - Pts[None, :, :], axis=-1).min())
                if near < BIB_FACE_MM:
                    self.flags.append(f"{e['name']}: covers the face ({near:.0f} mm from an eye/nose) - a bandana's "
                                      f"triangle hangs on the chest below the neckband; on a quadruped sew the band "
                                      f"round the head's last rounds (at round 'end') and the triangle on the body")
        return moved_any

    def _band_lower_rim(self, band, n=192):
        """(rim points, the band's width vectors there - from its upper edge to this one) of a band's LOWER edge."""
        ths = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r1 = band.base(np.full_like(ths, float(band.p.M)), ths)
        r0 = band.base(np.zeros_like(ths), ths)
        return (r1, r1 - r0) if r1[:, 1].mean() <= r0[:, 1].mean() else (r0, r0 - r1)

    def _solids_sd(self, X, solids):
        """Signed distance of points to the union of stuffed pieces, and the normal of the nearest one's surface."""
        best = np.full(len(X), np.inf)
        N = np.tile(WORLD_Z, (len(X), 1))
        for o in solids:
            sd, Q, NQ = o.signed_distance(X)
            # (the nearest-sample distance of an open piece is unreliable beyond its ends: only where the point
            # is about as far from the sample as from its tangent plane, or inside)
            ok = (np.linalg.norm(X - Q, axis=1) < np.abs(sd) * 1.7 + 3.0) & (sd > -0.9 * o.p.max_radius())
            use = ok & (sd < best)
            best[use] = sd[use]; N[use] = NQ[use]
        return best, N

    def _sewn_over(self, garment_name):
        """Names of the pieces sewn on OVER a garment (its entry's `under`: part ids, e.g. a muzzle sewn on over a
        bandana's band on a ball-shaped toy whose face reaches down to where the band goes): the garment and the
        cloth hung from it pass under them instead of being pushed out over them. So does a collar under what hangs
        down over it from another piece: a king's beard, a doll's braids, a lop ear (pushed out over a beard, the
        collar stood up over the mouth in torn frills), and what is worn under a backpack (its neckband climbed onto that)."""
        e = next((q for q in self.entries if q.get("name") == garment_name), None)
        ids = set((e or {}).get("under") or ())
        out = {o.name for o in self.inst.values() if o.p.id in ids}
        if e is None or not e.get("around"):
            return out
        after = self._names_beside(garment_name, after=True)
        out |= {q["name"] for q in self.entries if q.get("across") == "body" and q["name"] in after}
        for q in self.entries:
            o = self.inst.get(q.get("name"))
            if o is None or o.name == garment_name or q.get("on") in (None, e.get("on")) or not o.placed:
                continue
            if any(q.get(k) for k in ("around", "wear", "applique", "hoop")) or getattr(o.p, "motif", None) is not None:
                continue
            seam, tip = (o.p.M, 0.0) if q.get("attach", "end") == "end" else (0.0, o.p.M)
            v = o.to_world(o.p.anchor(tip, **o.lp)[None])[0] - o.to_world(o.p.anchor(seam, **o.lp)[None])[0]
            if float(-v @ WORLD_Y) > HANG_OVER_COS * float(np.linalg.norm(v)):
                out.add(o.name)
        return out

    def _hang_grid(self, inst):
        """Lay a triangle hung from a neckband (entry key `hang`: the band's instance): its foundation edge follows
        the band's lower front edge, stitch to stitch from the centre front, and every stitch column falls from
        there over the stuffed pieces under it, HANG_LIFT_MM off them - one piece of cloth with the band, no gap
        under the chin and no corner stretched across the neck."""
        band = self.inst.get(inst.hang)
        if band is None:
            return
        p = inst.p
        rim, wid = self._band_lower_rim(band)
        j = int(np.argmax(rim[:, 2] - 3.0 * np.abs(rim[:, 0])))        # the centre front
        n = len(rim)
        idx = (j + np.arange(-n // 2, n // 2 + 1)) % n
        R = rim[idx]; Wd = wid[idx]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
        s = s - s[n // 2]
        if R[-1, 0] < R[0, 0]:                                         # +y of the cloth toward the toy's left
            R, Wd, s = R[::-1], Wd[::-1], -s[::-1]
        ol = p.outline() - p.centre
        hw = float(np.abs(ol[:, 1]).max()) + 2.0
        x_lo, x_hi = float(ol[:, 0].min()), float(ol[:, 0].max())
        yg = np.linspace(-hw, hw, 49)
        yy = np.clip(yg, s[0], s[-1])
        S = np.stack([np.interp(yy, s, R[:, c]) for c in range(3)], -1)
        D = _norm(np.stack([np.interp(yy, s, Wd[:, c]) for c in range(3)], -1))
        solids = [o for o in self.inst.values() if o.placed and o is not inst and o is not band and o.app is None
                  and getattr(o.p, "motif", None) is None and not is_soft(o.p) and o.p.stuff != "none"
                  and getattr(o, "push", None) is None and not o.name.startswith(band.name + "_")
                  and not any(w in o.name for w in ("knot", "_tie"))]           # (nor over the band's own knot and its ends)
        # (the arms hang over it: where it climbed a thick arm its corner was drawn out in long strands)
        over = self._sewn_over(band.name) | {q["name"] for q in self.entries if "arm" in str(q["part"]).lower() and "name" in q}
        solids = [o for o in solids if o.name not in over]
        if not solids:
            solids = [inst.app[0]]

        def foot(X):
            for _ in range(3):
                sd, N = self._solids_sd(X, solids)
                X = X - np.where(np.isfinite(sd), sd, 0.0)[:, None] * N
            return X, N
        sd0, _ = self._solids_sd(S, solids)
        F, N = foot(S.copy())
        # the edge starts just under the band's own lower edge and comes down to the cloth's lift within a few rows
        extra0 = np.clip(np.where(np.isfinite(sd0), sd0, 0.0) - 0.5 * float(band.p.thick) - HANG_LIFT_MM, 0.0, 8.0)
        tdir = D - np.einsum("ij,ij->i", D, N)[:, None] * N
        g = -WORLD_Y
        step = 1.2
        xg = np.arange(x_lo - 2.0, x_hi + 2.0 + step, step)
        k0 = int(np.searchsorted(xg, x_lo))
        QG = np.zeros((len(xg), len(yg), 3)); NG = np.zeros_like(QG)
        # the table: a triangle longer than the way down to it ends lying there, it does not lift the toy
        table = min(float(o.kd()[1][:, 1].min()) for o in solids) + 0.5 * float(p.thick)
        middle = np.mean([o.kd()[1].mean(axis=0) for o in solids], axis=0)
        # the clothes it hangs over, and what is sewn on those (a hoodie and its pocket)
        under = [o for o in self._clothes_before(inst.name) if o is not band and getattr(o, "push", None) is not None]
        before = self._names_beside(inst.name)
        worn = {o.name for o in under}
        under += [o for o in self.inst.values() if o.app is not None and o.name in before and o.app[0].name in worn]
        flat = {q["name"] for q in self.entries if q["name"] in before and q.get("on") in worn}
        flat = [(cKDTree(m["V"]), m["V"]) for m in self.flat_meshes if m["name"].split("@")[-1] in flat]
        for k in range(len(xg)):
            d = max(0.0, float(xg[k] - x_lo))
            if k > k0:
                gt = g - np.einsum("j,ij->i", g, N)[:, None] * N
                tn = tdir / np.maximum(np.linalg.norm(tdir, axis=1, keepdims=True), 1e-9)
                gl = np.linalg.norm(gt, axis=1, keepdims=True)
                tn = np.where(gl > 0.25, 0.8 * tn + 0.2 * gt / np.maximum(gl, 1e-9), tn)
                tn = tn / np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-9)
                F0, N0 = F, N
                cloth = F0 + N0 * HANG_LIFT_MM
                lies = _smoothstep((HANG_TURN_MM - cloth[:, 1] + table) / HANG_TURN_MM)[:, None]
                if lies.any():
                    away = (N0 + 0.2 * _norm(F0 - middle)) * (1.0, 0.0, 1.0)
                    tn = _norm((1.0 - lies) * tn + lies * _norm(away))
                F, N = foot(F + tn * step)
                # neighbouring columns stay a stitch apart: no fan spreading on a round chest, no bunching
                for _ in range(2):
                    F[1:-1] = 0.5 * F[1:-1] + 0.25 * (F[:-2] + F[2:])
                F, N = foot(F)
                # cloth bridges a crease (chest to leg, belly to thigh) instead of diving into it: every step
                # goes on about a step's length, never back up, and the cloth's normal turns gradually
                v = F - F0
                along = np.einsum("ij,ij->i", v, tn)
                ln = np.linalg.norm(v, axis=1)
                bad = (along < 0.45 * step) | (ln > 1.5 * step)
                if bad.any():
                    F[bad] = F0[bad] + tn[bad] * step
                    N[bad] = N0[bad]
                N = _norm(0.6 * N + 0.4 * N0)
                if lies.any():
                    N = _norm((1.0 - lies) * N + lies * WORLD_Y)
                    F = (1.0 - lies) * F + lies * (cloth + tn * step - N * HANG_LIFT_MM)
                tdir = tn - np.einsum("ij,ij->i", tn, N)[:, None] * N
                for _ in range(2):
                    tdir[1:-1] = 0.5 * tdir[1:-1] + 0.25 * (tdir[:-2] + tdir[2:])
            fade = 1.0 - _smoothstep(np.array([d / HANG_EASE_MM]))[0]
            up = np.max([o.top(F, N) for o in under] + [extra0 * fade], axis=0)
            for q in flat:
                high, beside = _points_over(*q, F, N, 24)
                up = np.maximum(up, np.where(beside < 1.5, high + 0.6, 0.0).max(axis=1))
            QG[k] = F + N * up[:, None]
            NG[k] = N
        if under:
            for _ in range(2):                                  # (from one cloth down to the next in an easy slope)
                QG[1:-1] = 0.5 * QG[1:-1] + 0.25 * (QG[:-2] + QG[2:])
                QG[:, 1:-1] = 0.5 * QG[:, 1:-1] + 0.25 * (QG[:, :-2] + QG[:, 2:])
        inst.origin = QG[k0, len(yg) // 2]
        inst.drape = {"geo": (xg, yg, QG, NG)}
        inst.app = (inst.app[0], HANG_LIFT_MM, 0.0)
        inst.drape_push = None
        inst.invalidate()

    def _rehang(self):
        """Hung triangles follow their band wherever the later passes laid it."""
        for inst in self.inst.values():
            if getattr(inst, "hang", None) and inst.placed:
                self._hang_grid(inst)

    def _place_worn(self, inst, parent, P, nP, e):
        """`wear: true`: an open piece put ON its parent like a hat - a hair cap, a hood, a beanie, a helmet, a
        shell. Its magic ring is centred over `at`; it is pulled down along its own axis (`dir`: from its start
        toward its opening, default into the parent) until its inside rests on the parent with `pad` mm of
        stuffing between (default 1 mm: just the fabric). It keeps the shape its rounds make (it is not laid onto
        the parent like a soft flap); where it touches the parent it is sewn on."""
        d = _norm(e.get("dir", -nP))
        self._frame(inst, d, dict(e, attach="start"))
        pad = float(e.get("pad", 1.0))
        clear = pad + 0.5 * float(inst.p.thick)
        p = inst.p
        straight = inst
        if p.bend and not p.bend.get("drape"):
            # (a wizard's or Santa's hat: it is its tip that bends, its edge stays round the head - and it is put on
            # straight, or a tip hanging down beside the head held it up in the air)
            inst.lp["bend_free_start"] = True
            straight = Instance(PieceDef(p.id, {k: v for k, v in p.d.items() if k != "bend"}, self.yarn), inst.name)
        tg = np.linspace(0.0, p.M, int(p.M * 3) + 1)
        ng = max(48, 2 * max(p.counts))
        ths = 2 * np.pi * np.arange(ng) / ng
        T, TH = np.meshgrid(tg, ths, indexing="ij")
        keep = ~p.in_opening(T, TH).reshape(-1)
        L = float(p.zb.max() - p.zb.min()) + p.max_radius() + 2 * clear + 5.0
        aim = np.asarray(P, float)
        lean = float(np.degrees(np.arccos(np.clip(d @ _norm(-np.asarray(nP, float)), -1.0, 1.0)))) if "dir" in e else 0.0
        if lean > WORN_LEAN_DEG[0] and (e.get("at") or {}).get("round") == "start":
            # a hat worn at a lean (back on the head, to one side): its axis goes through the head's MIDDLE, so
            # it turns about the head as on a ball. (Through `at`, the crown's pole, a leaning hat stood up on
            # its front edge with the crown in the air.) A slight lean stays over its seat; between the two the
            # axis moves over smoothly.
            try:
                # (its middle: the round where it is widest AS BUILT - of several rounds of its largest count the
                # first sits well above that)
                tw = np.arange(0, int(parent.p.N) + 1)
                kw = int(tw[int(np.argmax([float(parent.p.r_t(float(q))) for q in tw]))])
                C = np.mean([parent.point(kw, a_)[0] for a_ in range(0, 360, 30)], axis=0)
                u = float(np.clip((lean - WORN_LEAN_DEG[0]) / (WORN_LEAN_DEG[1] - WORN_LEAN_DEG[0]), 0.0, 1.0))
                u = u * u * (3.0 - 2.0 * u)
                # (the point of the axis through the middle that is nearest the seat: only the axis moves)
                Cp = C + d * float((np.asarray(P, float) - C) @ d)
                aim = (1.0 - u) * np.asarray(P, float) + u * Cp
            except Exception:  # noqa: BLE001 - a parent without rounds: over `at` as before
                aim = np.asarray(P, float)
        # pull the hat down until its CROWN (upper 65%) rests on the parent — never let a tilted lower rim
        # snag on the forehead while the crown still hovers 30+ mm in the air!
        # (part key `fold`: its last rounds are turned up to the outside - a folded cuff; the hat ends at the fold)
        fold = float(min(max(int(next((q.get("fold", 0) for q in self.spec.get("parts", []) if q.get("id") == p.id), 0) or 0), 0), max(p.N // 3, 0)))
        Mv = p.M - fold
        crown_mask = (T <= max(0.65 * Mv, 2.0)).reshape(-1) & keep
        if not crown_mask.any():
            crown_mask = keep
        s_max = L + 2 * parent.p.max_radius()
        step = 1.0
        near, on_it, out_of_it, _ = parent.kd()

        def above(q):
            """`q` with this hat's axis, a long way over the parent."""
            q.R, q.lp, q.az_sign = inst.R, inst.lp, inst.az_sign
            q.origin = aim - inst.R @ straight.p.anchor(0.0, **inst.lp) - d * L
            q.invalidate()
            return q

        def rest(q):
            """How far `q` comes down from there before its crown rests on the parent: coarse steps, then halves."""
            X_crown = q.base(T, TH).reshape(-1, 3)[crown_mask]

            def look(s):
                """How far its crown stands off the parent there, and how far it is from it in any direction."""
                X = X_crown + d * s
                far, i = near.query(X, workers=_workers(len(X)))
                return float(np.einsum("ij,ij->i", X - on_it[i], out_of_it[i]).min()), float(far.min())
            s, far = 0.0, look(0.0)[1]
            while s < s_max:
                # (none of its points can reach the parent sooner: the steps up to there need no look)
                s = min(s + step * max(int((far - clear - 1.0) / step), 0), step * np.ceil(s_max / step))
                gap, far = look(s + step)
                if gap <= clear:
                    break
                s += step
            lo, hi = s, s + step
            for _ in range(12):
                mid = (lo + hi) / 2
                if look(mid)[0] > clear:
                    lo = mid
                else:
                    hi = mid
            return lo
        above(inst)
        lo = rest(above(straight))
        if lo >= s_max - step:
            self.flags.append(f"{e['name']}: worn piece never rests on {parent.name} (check dir / counts)")
        loft = e.get("loft")
        if loft is not None:
            # (`loft` mm: its crown stands so far over the head, on the stuffing under it - a round hat on a flat head
            # came to rest lower down, on its shoulders, with its edge over the eyes. It never goes deeper than it rests)
            top = straight.base(np.array([0.0]), np.array([0.0]))
            a, b = 0.0, lo
            for _ in range(24):
                mid = (a + b) / 2
                if float(parent.signed_distance(top + d * mid)[0][0]) > float(loft):
                    a = mid
                else:
                    b = mid
            lo = a
        elif p.crown:
            # (the stuffing under its crown makes that rounder and taller: it grows up from the hat's edge, which stays
            # where the empty hat has it, clear of the eyes)
            flat = above(Instance(PieceDef(p.id, {k: v for k, v in straight.p.d.items() if k != "_worn"}, self.yarn), inst.name))
            edge = [(q.origin + q.R @ q.p.anchor(float(p.crown), **q.lp)) @ d for q in (straight, flat)]
            lo = min(lo, rest(flat) + float(edge[1] - edge[0]))
        inst.origin = inst.origin + d * lo
        inst.invalidate()
        # stretchy knit walls / brim gently conform outward around the parent where pulled over a wider head
        X_all = inst.base(T, TH).reshape(-1, 3)
        sd_all, _, N_all = parent.signed_distance(X_all)
        pen = np.where(keep, np.maximum(0.0, clear - sd_all), 0.0)
        # (a hat with a ribbed cuff only: a wig, a hood or a plain cap keeps its worked shape and stands off)
        # ... and its ribbed cuff and lower walls are elastic: where they would stand off the parent (a brim round
        # a narrower head, a mushroom cap) they pull in until they hug it - the cuff lies on the head all round
        hugw = np.clip((T - WORN_HUG_FROM * Mv) / max((1 - WORN_HUG_FROM) * Mv - 1.0, 1e-6), 0.0, 1.0).reshape(-1)
        # (the ribbing itself grips: no stuffing under it, the fabric on the head - and its very edge turns in)
        ribr = np.array([float(r.loop == "rib") for r in p.rounds] + [0.0])
        ribw = ribr[np.clip(np.ceil(T - 1e-6).astype(int) - 1, 0, p.N)].reshape(-1)
        edge = np.clip((T - (Mv - 0.5)) / 0.5, 0.0, 1.0).reshape(-1) * ribw * float(fold == 0)
        clear_r = clear - ribw * (pad - 0.25) - edge * 0.35 * float(p.thick) + ribw * WORN_RIB_MM * p.w * float(fold == 0)
        pen = np.where(keep, np.maximum(0.0, clear_r - sd_all), 0.0)
        if loft is not None:
            # (its crown stands on its stuffing, down to the ribbing; one that lies on the head is pulled in as any other)
            hugw = hugw * float(np.clip(1.0 - (float(loft) - 3.0) / 3.0, 0.0, 1.0))
        slack = np.where(keep, np.clip(sd_all - clear_r, 0.0, WORN_HUG_MM), 0.0) * np.maximum(hugw, ribw) * float(ribr.any())
        if float(pen.max()) > 0.15 or float(slack.max()) > 0.15 or fold > 0:
            push = ((pen - slack)[:, None] * N_all).reshape(len(tg), ng, 3)
            # smooth circumferentially & longitudinally so knit stretches evenly without sharp ridges
            ker_t = np.array([0.15, 0.22, 0.26, 0.22, 0.15])
            ker_a = np.array([0.15, 0.22, 0.26, 0.22, 0.15])
            for c_i in range(3):
                arr = np.apply_along_axis(
                    lambda v: np.convolve(np.pad(v, 2, mode="edge"), ker_t, mode="valid"), 0, push[:, :, c_i]
                )
                arr = np.apply_along_axis(
                    lambda v: np.convolve(np.pad(v, 2, mode="wrap"), ker_a, mode="valid"), 1, arr
                )
                push[:, :, c_i] = arr
            brim = brim_round(p.counts, [r.loop for r in p.rounds]) if ribr.any() else None
            if brim is not None:
                # (a bonnet's frill goes where the ribbing goes that it grows from: it is not pulled in to the head itself)
                k_b = int(np.searchsorted(tg, float(brim) - 1e-9))
                push[k_b:] = push[k_b]
            # re-verify minimum clearance after smoothing so parent never pokes through the hat
            X_pushed = X_all + push.reshape(-1, 3)
            sd_after, _, N_after = parent.signed_distance(X_pushed)
            extra_pen = np.where(keep, np.maximum(0.0, np.minimum(clear_r, clear) - sd_after), 0.0)
            push = push + (extra_pen[:, None] * N_after).reshape(len(tg), ng, 3)
            if fold > 0:
                # the folded cuff: the rounds past the fold lie back up over the ones before it, on the outside,
                # a fabric's thickness (and a little air) proud of them; the fold itself is the hat's rounded edge
                Ppos = X_all.reshape(len(tg), ng, 3) + push
                # (off the fabric it lies on, not off the head: where the head slopes away the two layers came so close
                # that the wall showed in the hollows of the cuff)
                Nn = np.cross(np.roll(Ppos, -1, axis=1) - np.roll(Ppos, 1, axis=1), np.gradient(Ppos, axis=0))
                Nn = _norm(Nn * np.sign(np.sum(Nn * N_after.reshape(Nn.shape), axis=-1, keepdims=True)))
                ii = np.arange(len(tg), dtype=float)
                for i in np.nonzero(tg > Mv + 1e-9)[0]:
                    tm = 2 * Mv - tg[i]
                    j = float(np.interp(tm, tg, ii))
                    j0 = int(np.floor(j)); j1 = min(j0 + 1, len(tg) - 1); fr = j - j0
                    Pm = Ppos[j0] * (1 - fr) + Ppos[j1] * fr
                    Nm = _norm(Nn[j0] * (1 - fr) + Nn[j1] * fr)
                    u = min((tg[i] - Mv) / 0.7, 1.0)
                    off = WORN_FOLD_MM * float(p.thick) * np.sin(0.5 * np.pi * u)                         + 0.1 * float(p.thick) * np.clip((tg[i] - (p.M - 0.7)) / 0.7, 0.0, 1.0)
                    push[i] = Pm + Nm * off - X_all.reshape(len(tg), ng, 3)[i]
            inst.push = (tg, ng, push)
            inst.invalidate()
            inst.fold_from = float(Mv) if fold > 0 else None
        inst.worn = {"pad": pad, "parent": parent.name, "axis": d}
        inst.placed = True
        self.inst[inst.name] = inst

    def _seat(self, inst, parent, P, nP, e):
        """Put an oriented instance on its seam: anchor at P, then seat/conform an open rim or press a closed end in."""
        pdef = inst.p
        attach = e.get("attach", "end")
        t_anchor = float(pdef.M) if attach == "end" else 0.0
        inst.origin = P - inst.R @ pdef.anchor(t_anchor, **inst.lp)
        inst.corrections = []
        inst.invalidate()
        sink = e.get("sink")
        # which way the piece is pressed in: into the parent's surface (default), back along its own axis
        # (`sink_dir: "axis"` - a head on a body's sloping top sinks down into it instead of sliding back off it),
        # or a given world direction
        sd = e.get("sink_dir")
        if isinstance(sd, (list, tuple)):
            mv = _norm(np.array(sd, float))
        elif sd == "axis":
            mv = inst.R[:, 2] if attach == "end" else -inst.R[:, 2]
        else:
            mv = -nP
        inst.sink_vec = mv if sd not in (None, "normal") else None
        if attach == "end" and not pdef.closed:
            arc = e.get("rim_arc")
            # (a rim that flares - a skirt of widening rounds after straight ones, a pillow muzzle's base - is
            # sewn following the parent's curve: the skirt spreads onto it. Read from the rounds themselves, so
            # the written pattern alone gives the same seat)
            seat = e.get("seat", default_seat(pdef))
            self._seat_rim(inst, parent, nP, seat, arc=arc)
            if "seat" not in e and seat == "mid" and e["at"].get("round") != "end" \
                    and self._drowned(inst, parent, mv * (sink or 0.0)):       # (a cap on the end goes over it)
                seat = "curve"
                self._seat_rim(inst, parent, nP, seat, arc=arc)
            inst.seat = seat
            if sink:
                inst.origin = inst.origin + mv * sink
            if e.get("_join"):
                self._join_conform(inst, parent, e, e.get("conform_span", 1.6))
            elif e.get("conform", True):
                span = e.get("conform_span")
                if span is None:
                    span = self._rim_span(inst, parent, arc) if seat == "curve" else 1.6
                self._conform(inst, parent, float(pdef.N), span, arc=arc)
                if not arc:
                    self._lift_dips(inst, parent)
        else:
            if sink is None:
                sink = 0.12 * pdef.max_radius()
            inst.origin = inst.origin + mv * sink
        inst.invalidate()

    def _place_cord(self, e):
        """A chain cord (ch N, often with a sl st back along it): a thin yarn tube from the seam along `dir`,
        curling by `curl_deg` toward `toward` (default up) over its length."""
        c = self.cords[e["part"]]["cord"]
        parent = self.inst[self._side(e["on"], None)]
        at = e.get("at", {"round": "end"})
        P, nP = parent.point(at.get("round", "end"), at.get("az", 0.0))
        P = P + nP * float(e.get("lift", 0.0))      # (the rim of a pair of glasses lies on the fabric, not half in it)
        d = _norm(e.get("dir", nP))
        tw = np.array(e.get("toward", c.get("toward", [0, 1, 0])), float)
        if e.get("_mirror") and "toward" not in e:
            tw[0] = -tw[0]                          # part-level toward; an entry's own was mirrored with the entry
        tw = _norm(tw - (tw @ d) * d) if np.linalg.norm(tw - (tw @ d) * d) > 1e-6 else _norm(np.cross(d, WORLD_X))
        if c.get("ring") and c.get("material") and "toward" not in e and "toward" not in c \
                and np.linalg.norm(np.cross(WORLD_Z, d)) > 1e-6:
            tw = _norm(np.cross(WORLD_Z, d))        # (a bought ring faces the viewer)
        L = float(c.get("length_mm", 40)); curl = np.radians(float(c.get("curl_deg", 0)))
        n = max(16, int(L / 1.0))
        rad = float(c.get("thickness_mm", 2.6)) / 2
        over = None
        if e.get("to"):
            pts = self._rope_path(parent, P, nP, e, c, rad)
            n = len(pts)
        elif parent.board and not c.get("ring"):
            pts, over = self._over_board(parent, P, d, L, rad)
        elif c.get("ring"):
            # a closed ring of circumference L through the seam point: crocheted, or with `material` bought hardware,
            # listed in the materials: "metal" (or "metal": true) a keychain's split ring, "wood" a rattle's or a
            # teether's ring. `across_mm` = its outer diameter, instead of length_mm.
            r0 = float(c["across_mm"]) / 2 - rad if c.get("across_mm") else L / (2 * np.pi)
            n = max(n, 48)
            t = np.linspace(0, 2 * np.pi, n)
            C = P - nP * 0.5 + d * (r0 + rad)
            pts = C - r0 * np.cos(t)[:, None] * d + r0 * np.sin(t)[:, None] * tw
        else:
            s_ = np.linspace(0, 1, n)
            ang = curl * s_ ** 1.5                      # curls more toward the tip
            steps = (np.cos(ang)[:, None] * d + np.sin(ang)[:, None] * tw) * (L / (n - 1))
            pts = P - nP * 0.5 + np.vstack([[0, 0, 0], np.cumsum(steps[:-1], axis=0)])
        nrm = np.tile(tw, (len(pts), 1)) if over is None else over
        if e.get("to"):
            # (the rope runs in one upright plane: its normal is square to every stretch of it)
            nrm = np.tile(_norm(np.cross(pts[-1] - pts[0], WORLD_Y)), (n, 1))
        stuff = "metal" if c.get("metal") else str(c.get("material") or "yarn")
        name = e.get("name", e["part"])
        if stuff in ("metal", "wood"):
            axis = _norm(np.cross(d, tw))
            if stuff == "metal" and c.get("ring"):
                # (a split ring: two turns of wire side by side)
                rings = [ring_mesh(C + axis * k * 0.56 * rad, d, tw, r0, 0.56 * rad) for k in (-1, 1)]
                tube = {"V": np.vstack([q["V"] for q in rings]), "NB": np.vstack([q["NB"] for q in rings]),
                        "F": np.vstack([q["F"] + k * len(rings[0]["V"]) for k, q in enumerate(rings)])}
            elif c.get("ring"):
                tube = ring_mesh(C, d, tw, r0, rad)
            else:
                tube = tube_mesh(pts, nrm, rad, sides=16)
                tube["NB"] = tube["V"] - pts[0]
        else:
            tube = chain_mesh(pts, nrm, rad, float(c.get("link_mm", self.yarn["stitch_mm"] * 0.8)))
        col = self.cords[e["part"]].get("colour", "wood" if stuff == "wood" else "black")
        col = self.colours.get(col, hex_rgb(WOOD if stuff == "wood" else "#888888"))
        if stuff in ("metal", "wood"):
            tube.update(UV=np.zeros((len(tube["V"]), 2)), H=np.full(len(tube["V"]), wood_grain(col)))
        self.cord_meshes.append(dict(tube, name=name, C=np.tile(col, (len(tube["V"]), 1)),
                                     mat=MAT.get(stuff, MAT["yarn"])))
        if c.get("tassel"):
            for m in self._tassel(pts, float(c["tassel"]), rad, zlib.crc32(name.encode())):
                self.cord_meshes.append(dict(m, name=f"tassel@{name}", C=np.tile(col, (len(m["V"]), 1))))
        # beads threaded on it: `at` = the share of the cord's length from its seam
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        for bead in c.get("beads") or []:
            s_ = float(bead.get("at", 0.5)) * run[-1]
            mid, ahead = (np.array([np.interp(q, run, pts[:, k]) for k in range(3)]) for q in (s_, s_ + 0.5))
            along = ahead - mid
            if np.linalg.norm(along) < 1e-6:
                along = pts[-1] - pts[-2]
            stuff = "button" if bead.get("material") == "plastic" else "wood"
            m = bead_mesh(mid, _norm(along), float(bead.get("across_mm", 12.0)) / 2, rad)
            m["NB"] = m["NB"] + rng.uniform(-60, 60, 3)
            col = self.colours.get(bead.get("colour", "wood"), hex_rgb(WOOD))
            self.cord_meshes.append(dict(m, name=f"bead@{name}", C=np.tile(col, (len(m["V"]), 1)), mat=MAT[stuff],
                                         H=np.full(len(m["V"]), wood_grain(col))))

    def _over_board(self, board, P, d, L, rad):
        """The way of a limp cord, `L` mm long, sewn on a board (`stiff`): along `d` on it to its edge, round that and
        straight down, beside whatever hangs or stands there. -> (points, the way its outer side looks at each)."""
        face, gap = board.edge_face, self._board_gap(board.p)
        u = _norm(d - (d @ face) * face)
        rim = board.to_world(board.p.outline_local()) - P
        a, b = rim @ np.cross(face, u), rim @ u
        a1, b1 = np.roll(a, -1), np.roll(b, -1)
        cut = (a * a1 <= 0) & (np.abs(a - a1) > 1e-9)
        out = float((b + (b1 - b) * a / np.where(cut, a - a1, 1.0))[cut].max())
        # (its turn over the edge: round the board's rim, half the board and half the cord thick)
        r = 0.5 * gap + rad
        s = np.arange(0.0, L + 0.5, 0.5)
        turn = np.clip((s - out) / r, 0.0, np.pi / 2)
        drop = np.maximum(s - out - r * np.pi / 2, 0.0)
        way = (np.minimum(s, out) + r * np.sin(turn))[:, None] * u + (r * np.cos(turn) - r)[:, None] * face
        top = P + face * float((rim @ face).max() + rad)
        way = top + way - drop[:, None] * WORLD_Y
        hangs = s > out + r
        for _ in range(6 if hangs.any() else 0):
            way[hangs] = self._rest_on_toy(board, {"edge": True}, way[hangs], 2 * rad)
            way[1:-1][hangs[1:-1]] = (0.25 * way[:-2] + 0.5 * way[1:-1] + 0.25 * way[2:])[hangs[1:-1]]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
        t = np.linspace(0.0, min(L, run[-1]), max(16, int(L)))
        out = np.cos(turn)[:, None] * face + np.sin(turn)[:, None] * u
        return tuple(np.stack([np.interp(t, run, X[:, k]) for k in range(3)], 1) for X in (way, out))

    @staticmethod
    def _tassel(pts, length, rad, seed):
        """The tassel a cord ends in (cord key `tassel`: its length, mm): strands of yarn folded over the end of the cord,
        tied round under the fold, their cut ends hanging free."""
        rng = np.random.default_rng(seed)
        way = _norm(pts[-1] - pts[-3])
        down = _norm(0.35 * way - WORLD_Y)
        e1 = _norm(np.cross(down, WORLD_X if abs(down[0]) < 0.9 else WORLD_Z))
        e2 = np.cross(down, e1)
        th = 0.85 * rad
        wide = 0.16 * length + th                   # half its width at the cut ends
        s = np.linspace(0.0, 1.0, 22)
        full = np.interp(s, [0.0, 0.05, 0.13, 0.25, 0.32, 0.6, 1.0], [0.10, 0.45, 0.62, 0.40, 0.46, 0.78, 1.0])
        out = []
        for ring, k in zip((0.35, 1.0), TASSEL_STRANDS):
            for j in range(k):
                a = 2 * np.pi * (j + 0.5 * (ring < 1) + rng.uniform(-0.18, 0.18)) / k + 0.35 * s
                r = ring * wide * full * (1.0 + rng.uniform(-0.12, 0.12) * s)
                long = length * (1.0 + rng.uniform(-0.05, 0.04) * s)
                P = pts[-1] + (s * long)[:, None] * down + (r * np.cos(a))[:, None] * e1 + (r * np.sin(a))[:, None] * e2
                out.append(yarn_strand(P, np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2, 0.5 * th, sides=7))
        a = np.linspace(0.0, 2 * np.pi * 2.6, 60)   # the yarn it is tied with: two turns and a half
        N = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
        P = pts[-1] + N * (0.40 * wide + 0.75 * th) + (length * 0.25 + (a / a[-1] - 0.5) * 2.2 * th)[:, None] * down
        return out + [yarn_strand(P, N, 0.5 * th, sides=7)]

    @staticmethod
    def _rope_path(parent, P, nP, e, c, rad):
        """One cord sewn on by BOTH ends (`to`: the second point on the same piece) - a swing's rope, a bag's handle.
        From each end it runs straight up for `rise_mm`, then the two sides lean together and the middle is tied into a
        loop of `loop_mm`; how high the knot sits follows from the cord's length."""
        to = e["to"]
        P1, n1 = parent.point(to.get("round", "end"), to.get("az", 0.0))
        A, B = P - nP * 0.5, P1 - n1 * 0.5
        loop = float(c.get("loop_mm", 0.0))
        side = (float(c.get("length_mm", 40.0)) - loop) / 2
        half = float(np.linalg.norm((B - A) * [1, 0, 1])) / 2
        rise = float(np.clip(c.get("rise_mm", 0.0), 0.0, max(side - half - 1.0, 0.0)))
        lean = max(side - rise, half + 0.5)
        up = float(np.sqrt(max(lean ** 2 - half ** 2, 0.0)))
        top = (A + B) / 2 + WORLD_Y * (rise + up)
        a1, b1 = A + WORLD_Y * rise, B + WORLD_Y * rise
        way = [A, a1, top]
        if loop > 0:
            r0, across = loop / (2 * np.pi), _norm((B - A) * [1, 0, 1])
            q = np.linspace(0, 2 * np.pi, 25)[1:-1]
            way += [top + WORLD_Y * (r0 * (1 - np.cos(a)) * 1.25) - across * (r0 * np.sin(a) * 0.8) for a in q]
            way += [top.copy()]
        way += [b1, B]
        way = np.array(way)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
        t = np.linspace(0, s[-1], max(24, int(s[-1] / 1.5)))
        pts = np.stack([np.interp(t, s, way[:, k]) for k in range(3)], 1)
        # yarn turns no sharp corners: round the bends off (the sewn ends stay put)
        for _ in range(6):
            pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        return pts

    def _place_flat(self, e):
        """A piece worked flat in turned rows (ch W+1, W sc per row, R rows): a two-layer-thick rectangle.

        Placed on the parent at (round, az) facing outward, `lift` mm off the surface; `roll` turns it;
        `conform: true` lays it along the parent's curve (a scarf, a bib); the part's `pinch` 0..1 gathers its
        middle (a bow tie wrapped with yarn)."""
        pdef = self.flats[e["part"]]
        fl = pdef["flat"]
        W, R = int(fl["width_st"]), int(fl["rows"])
        w, h = float(self.yarn["stitch_mm"]), float(self.yarn["round_mm"]) * 0.95
        parent = self.inst[self._side(e["on"], None)]
        at = e.get("at", {"round": "end"})
        P, n = parent.point(at.get("round", "end"), at.get("az", 0.0))
        rq = at.get("round", "end")
        if rq in ("end", "start") or (isinstance(rq, (int, float)) and (float(rq) <= 5.0 or float(rq) >= parent.p.N - 4)):
            # near a pole the parent's own (round, az) frame turns fast and its normal comes from rounding noise:
            # take the normal of the surface itself under the point (its mean over a small patch)
            Q = P + n * 6.0
            sd_, Qs_, Ns_ = parent.signed_distance(Q[None])
            P, n = Qs_[0], _norm(Ns_[0])
        # the piece's "up": the world up laid into the tangent plane. Right on the top of a head there is none: there it
        # runs to the back (it was blended into the toy's front, against it: a bow on the brow was turned on its end)
        wy = float(np.clip((abs(n @ WORLD_Y) - 0.93) / 0.06, 0.0, 1.0))
        wy = wy * wy * (3 - 2 * wy)
        ref = (1 - wy) * WORLD_Y - wy * WORLD_Z * (1.0 if (n @ WORLD_Y) * (n @ WORLD_Z) >= 0 else -1.0)
        up = ref - (ref @ n) * n
        if np.linalg.norm(up) < 1e-3:
            up = WORLD_X - (WORLD_X @ n) * n
        up = _norm(up)
        side = np.cross(up, n)
        rot = np.radians(e.get("roll", 0.0))
        ex = np.cos(rot) * side + np.sin(rot) * up
        ey = -np.sin(rot) * side + np.cos(rot) * up
        ku, kv = 5, 4
        u = np.linspace(0, W, W * ku + 1)
        v = np.linspace(0, R, R * kv + 1)
        U, Vv = np.meshgrid(u, v, indexing="ij")
        X, Y = _soft_corners((U - W / 2) * w, (Vv - R / 2) * h, FLAT_CORNER * w)
        pinch = float(pdef.get("pinch", 0.0))
        thick = 1.1 * float(self.yarn.get("thickness_mm", 1.9))
        puff, deep = np.zeros_like(X), np.zeros_like(X)
        if pinch:
            X, Y, puff, deep = _gathered(X, Y, W * w, R * h, pinch, thick)
        rowi = np.floor(np.clip(Vv, 0, R - 1e-6))
        fu = np.mod(U, 1.0)
        fu = np.where(rowi % 2 == 1, 1 - fu, fu)            # turned rows: every other row is seen from behind
        Hh = stitch_height(fu, np.mod(Vv, 1.0))
        lift = float(e.get("lift", 1.0)) + thick
        pts = P + X[..., None] * ex + Y[..., None] * ey
        if e.get("conform"):
            # laid along the parent's curve WITHOUT stretching: every stitch keeps its distance from the centre
            # along the surface (a scarf wraps round a neck as far as its length reaches; it used to be the flat
            # rectangle pressed onto the surface, i.e. shorter than the strip the pattern writes)
            y0 = (v - R / 2) * h                                  # the rows' distances before any pinch
            x0 = X[:, 0] if pinch else (u - W / 2) * w
            Q, Nw = _surface_grid(parent, P, ex, ey, x0, y0)
            if not pinch:
                Q, Nw = _on_grid(Q, x0, y0, X, Y), _norm(_on_grid(Nw, x0, y0, X, Y))
            else:
                # a gathered middle (a bow): each column keeps its own, shorter, row distances
                Q = np.stack([np.stack([np.interp(Y[i], y0, Q[i, :, c]) for c in range(3)], -1)
                              for i in range(len(Q))])
                Nw = _norm(np.stack([np.stack([np.interp(Y[i], y0, Nw[i, :, c]) for c in range(3)], -1)
                                     for i in range(len(Nw))]))
            # walked on the parent's samples: pull every grid point back onto the surface itself (a walk over a
            # pole drifts off it), so no edge of the piece stands in the air
            Qf = Q.reshape(-1, 3)
            for _ in range(2):
                sd_, Qs_, Ns_ = parent.signed_distance(Qf)
                Qf = Qf - sd_[:, None] * Ns_
            Q = Qf.reshape(Q.shape)
            Nw = _norm(Ns_.reshape(Q.shape))
            # (over the clothes put on before it: a bib on a sweater)
            every = np.ix_(range(0, len(u), ku), range(0, len(v), kv))
            over = self._cloth_top(self._clothes_before(e.get("name", e["part"])), *(q[every].reshape(-1, 3) for q in (Q, Nw)))
            if over.max() > 0.0:
                over = _eased(over, Q[every].reshape(-1, 3), w).reshape(W + 1, R + 1)
                over = np.stack([np.interp(u, u[::ku], over[:, j]) for j in range(R + 1)], 1)
                over = np.stack([np.interp(v, v[::kv], row) for row in over])
            else:
                over = np.zeros_like(puff)
            Q = Q + Nw * over[..., None]
            base = Q + Nw * (lift + puff)[..., None]
            nn = Nw
        else:
            if pinch:
                # the loops of a bow sewn on by its knot follow the round body behind them, they stand off it a little,
                # not like a board (and never go into it)
                Q = pts.reshape(-1, 3)
                for _ in range(4):
                    Q = Q - parent.signed_distance(Q)[0][:, None] * n
                away = np.minimum(((pts.reshape(-1, 3) - Q) @ n).reshape(X.shape), 0.5 * np.abs(X))
                pts = pts - n * (away - np.clip(0.25 * away, 0.0, 1.5))[..., None]
            base = pts + n * (lift + puff)[..., None]
            nn = np.broadcast_to(n, pts.shape)
        amp = 0.18 * w
        # (its edges are the turned stitches' round sides, not a board's cut)
        ed = np.minimum(np.minimum(U, W - U) / 0.55, np.minimum(Vv, R - Vv) / 0.55)
        ed = 0.5 * thick * (1.0 - np.sqrt(np.clip(1.0 - (1.0 - np.clip(ed, 0.0, 1.0)) ** 2, 0.0, 1.0)))
        # (the furrows between its rows stay over the loops of the cloth it is sewn on)
        front = base + nn * (amp * (Hh - 0.15) - ed)[..., None]
        back = base - nn * (thick + deep + amp * (Hh - 0.45) - ed)[..., None]
        nu, nv = U.shape
        ii = np.arange(nu * nv).reshape(nu, nv)
        F = front_f = np.concatenate([np.stack([ii[:-1, :-1], ii[1:, :-1], ii[1:, 1:]], -1).reshape(-1, 3),
                                      np.stack([ii[:-1, :-1], ii[1:, 1:], ii[:-1, 1:]], -1).reshape(-1, 3)])
        Vf = front.reshape(-1, 3)
        Vb = back.reshape(-1, 3)
        # a flat piece meant to lie on its parent: its edge must not stand in the air (a bow is sewn on by its knot, its
        # loops are free)
        rim = back[len(u) // 2] if pinch else np.concatenate([back[0, :], back[-1, :], back[:, 0], back[:, -1]])
        sd_r = parent.signed_distance(rim)[0]
        gap = float(np.max(sd_r)) - lift + thick - (float(over.max()) if e.get("conform") else 0.0)
        if gap > FLAT_FLOAT_MM:
            self.flags.append(f"{e.get('name', e['part'])}: flat piece floats up to {gap:.1f} mm above {parent.name} "
                              f"at its edge (a ruler in the air); lay it with `conform: true`, move it off the pole, "
                              f"or make it a 3D piece (preset bow)")
        # close the four edges between the layers
        edge = np.concatenate([ii[:, 0], ii[-1, :], ii[::-1, -1], ii[0, ::-1]])
        m = len(Vf)
        side_f = ([[edge[k], edge[k + 1], edge[k + 1] + m] for k in range(len(edge) - 1)]
                  + [[edge[k], edge[k + 1] + m, edge[k] + m] for k in range(len(edge) - 1)])
        V = np.concatenate([Vf, Vb])
        F = np.concatenate([F, F[:, ::-1] + m, np.array(side_f)])
        col = self.colours.get(pdef.get("colour", "black"), hex_rgb("#888888"))
        H2 = np.concatenate([Hh.reshape(-1), Hh.reshape(-1)])
        name = e.get("name", e["part"])
        nb = np.asarray(nn, float).reshape(-1, 3)
        if pinch:
            # (lit as what it is: two puffed loops with pleats, not the board they were gathered from)
            own = vertex_normals(base.reshape(-1, 3), front_f)
            nb = own * np.sign(np.einsum("ij,ij->i", own, nb))[:, None]
        # (its edge is round and rolls in under it: the narrow side of a board, in the shade of the cloth beside it, was a
        # dark line round the piece)
        nf, nr = nb.copy(), -nb
        ring = np.concatenate([ii[:-1, 0], ii[-1, :-1], ii[:0:-1, -1], ii[0, :0:-1]])
        rim_at = base.reshape(-1, 3)[ring]
        out = _norm(np.cross(np.roll(rim_at, -1, 0) - np.roll(rim_at, 1, 0), nb[ring]))
        nf[ring], nr[ring] = _norm(nb[ring] + 0.7 * out), _norm(out - nb[ring])
        V[ring + m] -= FLAT_UNDER_MM * out
        ri = rowi.reshape(-1)
        cnt = np.stack([ri, np.where(ri > 0, W, -1), np.full(len(ri), W), np.where(ri < R - 1, W, -1)], -1).astype(float)
        # (it ends in the middle of its outer strands: the dark gap between two stitches or rows, drawn along its edge
        # and down its side, was a black outline)
        uv = np.stack([FLAT_END + q * (1.0 - 2.0 * FLAT_END / n) for q, n in ((U, W), (Vv, R))], -1).reshape(-1, 2)
        self.flat_meshes.append({"name": name, "V": V, "F": F, "C": np.tile(col, (len(V), 1)),
                                 "UV": np.concatenate([uv, uv]), "H": H2, "mat": MAT["yarn"],
                                 "NB": np.concatenate([nf, nr]), "AMP": np.full(len(V), amp),
                                 # (worked in turned rows: render.stitch_yarn shows every other row from its back)
                                 "CNT": np.concatenate([cnt, cnt]), "TURNED": True})
        if pinch:
            # "wrap the middle tightly several times with the same yarn": its turns side by side round the knot
            k = len(u) // 2
            mid, out_ = (front[k] + back[k]) / 2, _norm(nn[k].mean(axis=0))
            c = mid.mean(axis=0)
            along = _norm(front[k + 1].mean(axis=0) - front[k - 1].mean(axis=0))
            across = _norm(np.cross(out_, along))
            a = 0.5 * float(np.ptp(mid @ across)) + 0.6 * BOW_WRAP_MM
            # (over the pleats it holds, not through the highest of them)
            pleats = front[k - 1:k + 2].reshape(-1, 3)
            b = max(0.5 * float(np.linalg.norm((front[k] - back[k]).mean(axis=0))) + 0.8 * BOW_WRAP_MM,
                    float(((pleats - c) @ out_).max()) + 0.4 * BOW_WRAP_MM)
            th = np.linspace(-0.5 * np.pi, 1.5 * np.pi, 33)      # (their ends meet behind)
            nrm = np.cos(th)[:, None] * across + np.sin(th)[:, None] * out_
            for i in np.arange(BOW_TURNS) - 0.5 * (BOW_TURNS - 1):
                ring = c + a * np.cos(th)[:, None] * across + b * np.sin(th)[:, None] * out_ \
                    + along * (i * 1.7 * BOW_WRAP_MM)
                self.flat_meshes.append(dict(yarn_strand(ring, nrm, BOW_WRAP_MM), name=f"wrap@{name}"))
                self.flat_meshes[-1]["C"] = np.tile(col, (len(self.flat_meshes[-1]["V"]), 1))

    def _frame(self, inst, d, e):
        """Orient an instance extending along d from its seam; roll; bend direction in its own frame."""
        attach = e.get("attach", "end")
        jn = e.get("_join")
        if jn is not None:
            # crocheted in along a round: the piece can only hinge about that line, so its axis is square to it
            T = np.asarray(jn["T"], float)
            dd = d - (d @ T) * T
            if np.linalg.norm(dd) > 0.2:
                d = _norm(dd)
        inst.set_frame(-d if attach == "end" else d, e.get("front"))
        if e.get("roll"):
            a = np.radians(e["roll"])
            c, s = np.cos(a), np.sin(a)
            e1, e2, e3v = inst.R[:, 0], inst.R[:, 1], inst.R[:, 2]
            inst.R = np.stack([c * e1 + s * e2, -s * e1 + c * e2, e3v], axis=1)
        inst.lp = {}
        if inst.p.bend:
            tw = e.get("bend_toward", inst.p.bend.get("toward"))
            if tw is not None:
                tw = np.array(tw, float)
                if inst.mirror and "bend_toward" not in e:
                    tw[0] = -tw[0]                   # part-level toward; an entry's own is mirrored with the entry
                v = inst.R.T @ tw
                inst.lp["bend_phi"] = float(np.arctan2(v[1], v[0]))
            if inst.p.bend.get("drape") and (inst.p.spoon > 0 or inst.p.flatten >= 0.3):
                # a pressed ear is a strip of two fabric layers: it folds only across its width (about its weak
                # axis), never sideways in its own plane. Hanging from a seam that is not square to the fold, the
                # soft strip twists just below the seam until its width lies across the fold (piece.py), so the
                # hanging part shows its broad face to the head instead of standing off it at an angle
                # `twist` 0..1: how far it turns (over 2.5 rounds below the seam). 1 = the whole way: the ear lies
                # flat on the head (a dog's ear). 0 = not at all: the seam is pinched so the ear keeps facing where
                # its `front` says, its inside showing (a lop bunny's pink inside). Default: 0 when the inside has
                # its own colour (it is meant to be seen), else 1
                inner = any(z.get("inner") for z in inst.p.zones)
                # (it turns the shorter way; the right one of a pair as the left one did, on a tilted head too)
                left = (self.inst.get(e.get("_pair_left")) if inst.mirror else None) or inst
                near = left.lp["drape_twist"][2] if "drape_twist" in left.lp else np.cos(inst.lp.get("bend_phi", 0.0)) >= 0
                inst.lp["drape_twist"] = (2.5 * inst.p.h, float(inst.p.bend.get("twist", 0.0 if inner else 1.0)), bool(near))
            inst.lp["bend_free_start"] = attach == "end"
            if inst.p.bend.get("then") and inst.mirror:
                inst.lp["bend_mirror"] = True
        if e.get("seam") == "flat" and attach == "end":
            # the opening is pressed flat and sewn as a line (designers' default for arms, ears, tails):
            # the seam line runs along `seam_line` (world; default front-to-back for limbs hanging down or
            # sticking out sideways, side-to-side for pieces pointing up or forward)
            e3 = inst.R[:, 2]
            sl = e.get("seam_line")
            left = self.inst.get(e.get("_pair_left")) if inst.mirror and sl is None else None
            if left is not None and getattr(left, "seam_line", None) is not None:
                # "sew the other as its mirror image": on a tilted head the surface under the right copy leans
                # another way, and its own hinge line would not be the left one's mirror image
                sl = left.seam_line * np.array([-1.0, 1.0, 1.0])
            if sl is None:
                nP = e.get("_nP")
                d_out = -e3
                cand = np.cross(nP, d_out) if nP is not None else np.zeros(3)
                if np.linalg.norm(cand) > 0.35:
                    sl = _norm(cand)                 # the piece leans away from the surface: hinge across that lean
                else:
                    sl = WORLD_X                     # sticks straight out (ears on top, legs to the front)
            sl = np.array(sl, float)
            if inst.mirror and "seam_line" in e:
                pass                      # already mirrored with the entry
            sl = sl - (sl @ e3) * e3
            if np.linalg.norm(sl) < 1e-6:
                sl = inst.R[:, 1]
            inst.seam_line = _norm(sl)
            press = np.cross(e3, _norm(sl))       # squash across the seam line
            v = inst.R.T @ press
            inst.lp["squash"] = float(e.get("pinch", 0.8))
            inst.lp["squash_phi"] = float(np.arctan2(v[1], v[0]))
            inst.lp["squash_rounds"] = seam_pinch_rounds(inst.p, e)

    def _place_edge(self, inst, parent, P, nP, d, e):
        """A flat piece (two circles joined, a folded disc) sewn by a short arc of its edge, standing out along d.

        Its face looks along `face` (default: the toy's front); the edge point nearest the parent is sewn on."""
        face = _norm(e.get("face", WORLD_Z))
        if abs(float(_norm(d) @ face)) > 0.7:
            # the piece stands out almost along the way its face looks: it is seen edge-on from there
            self.flags.append(f"{e['name']}: 'face' is nearly parallel to 'dir' ({float(_norm(d) @ face):.2f}): the "
                              "piece is seen edge-on from where it should face; turn 'face' across 'dir'")
        dd = _norm(d - (d @ face) * face)
        inst.set_frame(-face, dd)                   # the magic-ring side looks along `face`; local x outward
        inst.cup = float(e.get("cup", 0.0))         # mm: the rim comes forward, a cupped ear
        M = inst.p.M
        if getattr(inst.p, "motif", None) is not None:
            # a motif is sewn by its sewn edge (foundation chain, straight side, stem): the middle of that edge is
            # its local origin; the right-hand copy of a pair is the mirror image
            if inst.mirror:
                inst.lp = {"mirror_y": True}
            rim_local = np.zeros(3)
        else:
            t_rim = inst.p.dish_rim_t() if getattr(inst.p, "dish", 0) > 0 else float(inst.p.N)  # a dish: rim middle
            rim_local = inst.p.local_points(np.array([t_rim]), np.array([np.pi]))[0]   # the edge point at -x
        inst.origin = P - inst.R @ rim_local - nP * float(e.get("sink", 0.3 * inst.p.w))
        inst.edge_face = face                       # rendered as two layers: front (with its colours) + plain back
        over = e.get("along") == "over"
        if over or self._runs_along(e, inst.p, parent):
            ol = inst.p.outline_local()
            if over:
                line = _over_line(parent, P, _norm(nP), inst.R[:, 1])
            else:
                e["along"] = "round"
                at = e.get("at", {"round": "end"})
                last = not parent.p.closed and at["round"] == parent.p.N
                line = _round_line(parent, float(parent.p.M) - 0.35 if last else parent.t_of_round(at["round"]),
                                   parent.theta(at.get("az", 0.0)))
            inst.along = _Along(line, dd, inst.R[:, 1], (float(ol[:, 0].max()), float(np.abs(ol[:, 1]).max())),
                                float(e.get("droop", 0.0)), float(e.get("curl", 0.0)),
                                float(e.get("sink", 0.3 * inst.p.w)), over)
        inst.invalidate()
        inst.placed = True
        self.inst[inst.name] = inst

    @staticmethod
    def _board_gap(p):
        """From the upper side of a motif's fabric to its underside, mm (_mesh_piece)."""
        return (2.45 if p.layers == 2 else 1.15) * float(p.thick)

    def _place_board(self, inst, P, e):
        """`stiff: true` on a flat motif: card between its two layers keeps it a flat board. It is sewn on by its middle,
        `lift` mm over the point, and does not follow what is under it (the top of a graduation cap)."""
        p, up, face = inst.p, inst.R[:, 0].copy(), inst.R[:, 2].copy()
        inst.set_frame(-face, up)                   # (as a motif on its edge stands: its right side looks along `face`)
        middle = np.append(p._to_seam(*p.centre), 0.0)
        inst.origin = P + face * (float(e.get("lift", 0.0)) + self._board_gap(p)) - inst.R @ middle
        inst.edge_face = face
        inst.board = True
        inst.invalidate()
        inst.placed = True
        self.inst[inst.name] = inst

    def _let_fall(self, inst, e):
        """`drape: true` on the piece a toy is built on: a flat motif held only by its middle, `drop_mm` over the table
        (a comforter's blanket under the head sewn on it). The rest of it falls in folds (cloth.py). It lies right side
        up; `front` turns it: [1, 0, 1] puts a corner of a square to the front."""
        from . import cloth
        p = inst.p
        if getattr(p, "motif", None) is None or abs(inst.R[1, 2]) < 0.99:
            self.flags.append(f"{e['name']}: only a flat motif lying on the table falls in folds (`drape`): it is left as it is")
            return
        inst.set_frame(WORLD_Y, e.get("front"))
        inst.lies, inst.edge_face = True, WORLD_Y
        rim = p.outline_local()[:, :2]
        lo, hi = rim.min(0), rim.max(0)
        if min(hi - lo) < 4 * cloth.GRID_MM:
            self.flags.append(f"{e['name']}: too small to fall in folds (`drape`): it stays flat")
            return
        centre = (lo + hi) / 2
        drop = max(float(e.get("drop_mm", cloth.DROP_MM)), 0.5 * float(p.thick))
        hold = min(HOLD_MM, 0.2 * float(min(hi - lo)))
        fallen = cloth.fall(rim - centre, drop, hold, float(p.thick), seed=zlib.crc32(inst.name.encode()))
        xg, yg, Q = fallen
        inst.along = cloth.Cloth(xg, yg, Q @ inst.R.T + inst.origin, centre)
        inst.fallen = rim - centre, fallen, hold
        inst.invalidate()

    def _over_table(self, inst, parent, P, nP, d, e):
        """An arm sewn on a fallen blanket (at P, seated) lies on it: pointed down through the table, it is turned up
        about its seam as far as the blanket on the table lets it (level at the most). The pattern states the direction
        used; the other of a pair gets the same one, though no fold is like another."""
        def turn(d):
            e["_lies"], e["dir"] = True, [round(float(v), 4) for v in d]
            self._frame(inst, _norm(e["dir"]), e)
            self._seat(inst, parent, P, nP, e)
            return _norm(e["dir"])

        left = next((x for x in self.entries if x.get("name") == e.get("_pair_left")), None)
        if left is not None:
            return turn(np.asarray(left["dir"], float) * [-1.0, 1.0, 1.0]) if left.get("_lies") else d
        p = inst.p
        T, TH = np.meshgrid(np.linspace(0.0, float(p.M), 4 * p.N + 1), np.arange(24) * np.pi / 12, indexing="ij")
        L = p.local_points(T, TH, **inst.lp)
        wide, away = np.hypot(L[..., 0], L[..., 1]), L[-1, :, 2].mean() - L[..., 2]
        free = away > PRESS_FROM * wide[-1].max()
        table = parent.along.low + 0.6 * float(parent.p.thick)
        if not free.any() or np.hypot(d[0], d[2]) < 1e-6:
            return d
        wide, away, level = wide[free], away[free], _norm([d[0], 0.0, d[2]])

        def low(y):
            return float((away * y - wide * np.sqrt(1.0 - y * y)).min())
        for _ in range(4):
            at = float(inst.base(T, TH)[free][:, 1].min())
            if d[1] >= 0 or at > table - 0.1:
                break
            lo, hi = float(d[1]), 0.0
            need = low(lo) + table - at
            for _ in range(24):
                lo, hi = ((lo + hi) / 2, hi) if low((lo + hi) / 2) < need else (lo, (lo + hi) / 2)
            d = turn(level * np.sqrt(1.0 - hi * hi) + WORLD_Y * hi)
        return d

    def _press_blankets(self):
        """What is sewn on a fallen blanket by its end (a comforter's arms) lies on it: a fold in its way is pressed down
        under it. Round the seam itself the blanket stays: there it comes up to meet the piece."""
        from . import cloth
        for inst in self.inst.values():
            if getattr(inst, "fallen", None) is None:
                continue
            S = []
            for e in self.entries:
                o = self.inst.get(e["name"])
                if e.get("on") != inst.name or o is None or not o.placed or o.app is not None or e.get("applique"):
                    continue
                P, _, T = o.kd()[1:]
                seam = P[T == (T.max() if e.get("attach", "end") == "end" else T.min())]
                c = seam.mean(axis=0)
                S.append(P[np.linalg.norm(P - c, axis=1) > PRESS_FROM * np.linalg.norm(seam - c, axis=1).max()])
            if not S:
                continue
            rim, fallen, hold = inst.fallen
            xg, yg, Q = cloth.press(rim, fallen, hold, float(inst.p.thick), (np.vstack(S) - inst.origin) @ inst.R)
            inst.along.lay(xg, yg, Q @ inst.R.T + inst.origin)
            for o in self.inst.values():
                if o is inst or isinstance(o.along, cloth.Sewn) and o.along.blanket is inst.along:
                    o.invalidate()

    def _spot_at(self, e):
        """A place on a flat motif named by where it lies: `at: {"middle": true}`, `at: {"corner": "front_left"}` or
        `at: {"edge": "front"}` (the middle of that side), `in_mm` from there toward the middle of the motif or `out_mm`
        from its middle toward there. -> round and az."""
        try:
            parent = self.inst[self._side(e["on"], None)]
        except KeyError as ex:
            raise KeyError(f"{e['name']}: {ex}") from ex
        p, at = parent.p, e["at"]
        if getattr(p, "motif", None) is None:
            raise ValueError(f"{e['name']}: {parent.name} is not a flat motif: give the round and az on it, not {at}")
        rim = p.outline_local()[:, :2]
        spot = (rim.min(0) + rim.max(0)) / 2
        way = at.get("corner") or at.get("edge")
        if way:
            f, left = SPOTS.get(way, (0, 0))
            if not (f or left) or abs(parent.R[1, 2]) < 0.7:
                raise ValueError(f"{e['name']}: {way!r} is no place on {parent.name}: a piece that lies on the table has "
                                 f"{', '.join(SPOTS)}")
            if e.get("mirror") or e.get("_mirror"):              # (the first of a pair is the toy's left one)
                left = abs(left) * (-1 if e.get("_mirror") else 1)
            out = (f * WORLD_Z + left * WORLD_X) @ parent.R[:, :2]
            far = (rim - spot) @ _norm(out)
            tip = rim[far >= far.max() - 0.35 * p.w]
            if at.get("corner") and np.ptp(tip, axis=0).max() > 4 * p.w:
                raise ValueError(f"{e['name']}: {parent.name} has a side there, not a corner ({way!r}): say `edge`")
            tip = (tip.min(0) + tip.max(0)) / 2
            spot = spot + _norm(tip - spot) * float(at["out_mm"]) if at.get("out_mm") else \
                tip + _norm(spot - tip) * float(at.get("in_mm", 0.0))
        e["_spot"] = {k: at[k] for k in (*SPOT_KEYS, "in_mm", "out_mm") if at.get(k)}
        T, TH = np.meshgrid(np.arange(p.N) + 0.5, (np.arange(720) + 0.5) * np.pi / 360, indexing="ij")
        L = p.local_points(T, TH)[..., :2]
        i, j = np.unravel_index(int(np.argmin(np.linalg.norm(L - spot, axis=-1))), T.shape)
        return {"round": float(i + 1), "az": round(float(parent.az_of_theta(TH[i, j])), 2)}

    BRIM_WORDS = ("brim", "visor", "peak", "kokoshnik")

    def _runs_along(self, e, pdef, parent):
        """Is this flat piece sewn along a round of its parent, its edge bending with it (entry key `along`: "round")?
        The default for what makes a hat of a cap: a motif whose id or entry name says so, sewn by its straight edge
        to a round piece. Sewn on straight, a brim stood off the cap at its corners and the head showed between them.
        `along: false` keeps the edge straight."""
        if getattr(pdef, "motif", None) is None or not isinstance((e.get("at") or {}).get("round"), (int, float)):
            return False
        if "along" in e:
            return e["along"] == "round"
        words = f"{e['part']} {e.get('name', '')}".lower()
        if pdef.kind not in ("peak", "half_circle") or not any(w in words for w in self.BRIM_WORDS):
            return False
        # (round a tight round near the crown's top it would close into a collar: a tiara stands there straight)
        wide = float(np.ptp(pdef.outline_local()[:, 0]))
        return wide < 1.8 * float(parent.p.r_t(parent.t_of_round(e["at"]["round"])))

    TIE_WORDS = ("bandana", "scarf", "ribbon", "tie", "sash", "neckerchief", "kerchief")

    def _lays_flat(self, e, pdef, parent):
        """A flat tie end (a bandana's or scarf's knot tail, a ribbon end) sewn by its edge is soft fabric: it lies on
        the body under it instead of standing out like a stick. `lay: true` asks for it; it is the default for flat
        pieces (motif or rows) whose id or entry name says tie/scarf/bandana/ribbon, sewn on a stuffed piece;
        `lay: false` keeps the old stand-out placement."""
        if "lay" in e:
            return bool(e["lay"])
        if getattr(pdef, "motif", None) is None and e["part"] not in self.flats:
            return False
        if parent.p.stuff == "none":
            return False
        key = f"{e['part']} {e.get('name', '')}".lower()
        return any(w in key for w in self.TIE_WORDS)

    def _place_laid(self, inst, parent, P, nP, d, e):
        """A flat piece sewn by its edge and laid on the parent (`lay`): its face lies against the parent's surface,
        it runs from the seam the way `dir` says, turned down the surface (fabric hangs), and is tipped along the
        chord to where its far end meets the curved surface, so it lies on the body rather than in or off it."""
        nP = _norm(nP)
        g = -WORLD_Y
        tg_g = g - (g @ nP) * nP
        td = d - (d @ nP) * nP
        if np.linalg.norm(tg_g) < LAY_LEVEL:
            t = _norm(td) if np.linalg.norm(td) > 1e-6 else _norm(tg_g + 1e-9 * WORLD_Z)  # (a level surface: no "down")
        elif np.linalg.norm(td) < 1e-6:
            t = _norm(tg_g)
        else:
            # fabric hangs: its direction on the surface is turned toward "down the surface" until it is at most
            # LAY_MAX_DEG from it (a direction already within that is kept, so the stated direction rebuilds the
            # same piece)
            t0, gg = _norm(td), _norm(tg_g)
            ang = float(np.arccos(np.clip(t0 @ gg, -1, 1)))
            lim = np.radians(LAY_MAX_DEG)
            if ang <= lim:
                t = t0
            else:
                w = t0 - (t0 @ gg) * gg
                w = _norm(w) if np.linalg.norm(w) > 1e-6 else _norm(np.cross(nP, gg))
                t = _norm(np.cos(lim) * gg + np.sin(lim) * w)
        lift = 0.5 * float(inst.p.thick) + 0.35
        e2 = dict(e, face=list(nP), sink=-lift)
        self._place_edge(inst, parent, P, nP, t, e2)
        # its length out from the seam, then the chord to the surface at that distance
        tg = np.linspace(0, inst.p.M, 12)
        X = inst.base(np.repeat(tg, 16), np.tile(2 * np.pi * np.arange(16) / 16, 12))
        L = float(np.max((X - P) @ t))
        t_surf = t
        if L > 2.0:
            Q = P + L * t
            sd, Qs, Ns = parent.signed_distance(Q[None])
            tgt = Qs[0] + _norm(Ns[0]) * lift
            c = tgt - P
            if np.linalg.norm(c) > 1e-6:
                t2 = _norm(c)
                if float(t2 @ t) > 0.6:
                    inst.placed = False
                    self.inst.pop(inst.name, None)
                    self._place_edge(inst, parent, P, nP, t2, e2)
                    t = t2
        inst.laid = True
        # the entry states the placement used (the pattern writes it): the direction it runs along the surface
        # (before the tip toward the curved surface, which follows from it), so a rebuild lays it the same
        e["dir"] = [round(float(v), 4) for v in t_surf]
        inst.laid_dir = np.array(e["dir"], float)
        e["face"] = [round(float(v), 3) for v in nP]

    def _place_hoop(self, inst, parent, e):
        """`hoop: true`: a stuffed tube bent into a closed ring (part `bend` of 360 degrees over all its rounds, both
        ends open and sewn to each other) slid over the parent - a swim ring, a lifebuoy, a wreath worn as a collar.
        The ring keeps its shape. Its plane is square to `dir` (default: the parent's axis there), its middle on the
        parent's axis at `at.round`, its seam at the back (`front` = where the side across from the seam looks)."""
        t = parent.t_of_round((e.get("at") or {}).get("round", parent.p.N / 2))
        axis = [parent.to_world(parent.p.anchor(min(max(t + s, 0.0), parent.p.M), **parent.lp)[None])[0]
                for s in (0.2, -0.2, 0.0)]
        up = _norm(e.get("dir", axis[0] - axis[1]))
        if up[1] < 0 and "dir" not in e:
            up = -up
        b = inst.p.bend or {}
        if abs(abs(float(b.get("deg", 0.0))) - 360.0) > 1.0:
            self.flags.append(f"{e['name']}: a hoop needs a tube bent 360 degrees over all its rounds")
        front = np.array(e.get("front", WORLD_Z), float)
        front = front - (front @ up) * up
        if np.linalg.norm(front) < 1e-3:
            front = WORLD_Y - (WORLD_Y @ up) * up
        front = _norm(front)
        inst.lp["bend_phi"] = 0.0
        inst.lp["bend_free_start"] = False
        inst.set_frame(np.cross(front, up), front)          # local x = seam -> middle, local y = the ring's axis
        inst.az_sign = 1.0                                  # az 90 = the hoop's top, 180 its outer side, -90 its bottom
        mid = np.mean([inst.p.anchor(q, **inst.lp) for q in np.linspace(0.0, inst.p.M, 73)[:-1]], axis=0)
        inst.origin = axis[2] + up * float(e.get("shift", 0.0)) - inst.R @ mid
        inst.invalidate()
        inst.placed = True
        inst.fall = None
        self.inst[inst.name] = inst

    def _place_around(self, inst, parent, e):
        """A piece worked outward from a chain ring around the parent (a collar, a snood, a ruffle): the ring sits
        around the parent's round `at.round` (centred on the parent's axis), the rounds grow along `dir` (default:
        down along the parent, over the shoulders); where the fabric meets the parent (or other pieces) it lies on
        them; where a round is longer than the circle it lies on, the extra length makes ruffles."""
        at = e.get("at", {"round": "end"})
        r_ = at.get("round", "end")
        M = parent.p.M
        t = M if r_ == "end" else (0.0 if r_ == "start" else parent.t_of_round(r_))
        a = parent.to_world(parent.p.anchor(min(t + 0.2, M), **parent.lp)[None])[0]
        b = parent.to_world(parent.p.anchor(max(t - 0.2, 0), **parent.lp)[None])[0]
        up = _norm(a - b)
        C = parent.to_world(parent.p.anchor(t, **parent.lp)[None])[0]
        d = _norm(e.get("dir", -up))
        if abs(float(up @ d)) < 0.55:
            self.flags.append(
                f"{e['name']}: 'around' collar dir is perpendicular to {parent.name}'s axis "
                f"(wraps across the body like a hammock instead of around the neck); on a quadruped / horizontal body, "
                f"place a neck collar on 'head' lower rounds (vertical axis) instead of '{parent.name}'"
            )
        neck = self._neck_joint(inst, parent, e)
        if neck is not None:
            # a neckband: it goes round the real neck (where the piece it is on meets the piece that one is sewn
            # on), its ring in the joint's own plane - along the neck, not a level hoop round the lower jaw
            inst = self._neck_fit(inst, e, neck)
            inst.neck = neck
            inst.set_frame(neck["n"], e.get("front"))
            if neck.get("own_side"):
                # ... its first round just under the head: moved on along the neck until it is clear of the head
                # all round (a band half inside a big overhanging head shows as a torn edge)
                ths_ = 2 * np.pi * np.arange(48) / 48
                lift_ = 0.70 * inst.p.thick + 0.35
                for _ in range(8):
                    X0 = self._neck_points(inst, np.array([0.0]), ths_, lift_)
                    if np.percentile(neck["parent"].signed_distance(X0)[0], 10) >= 0.5 * inst.p.thick:
                        break
                    neck["shift"] += 0.25 * float(inst.p.h)
            C, d = neck["C"], neck["n"]
            inst.set_frame(d, e.get("front"))
            inst.origin = C
            inst.neck = neck
            inst.placed = True
            self.inst[inst.name] = inst
            inst.fall = None
            self._lay_on(inst, e)
            return
        inst.set_frame(d, e.get("front"))
        if e.get("roll"):
            ang = np.radians(e["roll"]); c, s_ = np.cos(ang), np.sin(ang)
            e1, e2, e3v = inst.R[:, 0], inst.R[:, 1], inst.R[:, 2]
            inst.R = np.stack([c * e1 + s_ * e2, -s_ * e1 + c * e2, e3v], axis=1)
        inst.origin = C + up * float(e.get("shift", 0.0))
        inst.placed = True
        self.inst[inst.name] = inst
        # as worked (the counts make a flat collar, a cone or a tube), lying on whatever it meets; `fall: true`: the
        # fabric hangs from the ring and lies along the parent below it (a soft cape-like collar)
        inst.fall = (parent, t) if e.get("fall") else None
        self._lay_on(inst, e)

    def _neck_joint(self, inst, parent, e):
        """The neck a short ring (a bandana's or scarf's band, a collar: at most NECK_MAX_ROUNDS rounds, not flared)
        goes round when it is put on the neck end of a stuffed piece that is itself sewn on another one (a head on
        a body): the closed curve where the two surfaces meet, found on the parent's meridians (where one never
        dips into the other piece - under an overhanging chin - the curve runs on along the parent's surface).
        {"J": points, "C": centre, "n": unit normal of its plane toward the other piece, "other": that piece,
        "len": its length} or None (not a neckband, `neck: false`, or the two pieces do not meet)."""
        p = inst.p
        if e.get("neck") is False or getattr(p, "split", False) or p.N > NECK_MAX_ROUNDS or e.get("fall"):
            return None
        if getattr(p, "motif", None) is not None or p.counts[-1] >= 1.3 * p.counts[0] or is_soft(parent.p):
            return None
        pe = next((x for x in self.entries if x.get("name") == parent.name), None)
        r_ = (e.get("at") or {}).get("round", "end")
        if pe is not None and "on" not in pe and r_ in ("end", "start"):
            # the ring is on the end of the piece the head is sewn ON (an upright toy's body): the same neck, found
            # from the other side - the joint of the stuffed piece sewn on that end
            for ce in self.entries:
                if ce.get("on") != pe.get("name") or ce.get("applique") or ce.get("around") \
                        or ce.get("wear") or (ce.get("at") or {}).get("round", "end") != r_ \
                        or "az" in (ce.get("at") or {}):
                    continue
                child = self.inst.get(ce.get("name"))
                if child is None or is_soft(child.p) or child.app is not None \
                        or getattr(child.p, "motif", None) is not None:
                    continue
                nk = self._joint_curve(child, parent, ce.get("attach", "end") == "end")
                if nk is not None:
                    # ... and the ring is on THIS piece: its rounds lie on it from the joint on (round the
                    # shoulders, up against the head), not half-way up the head's underside
                    nk["shift"] = 0.5 * float(p.M) * float(p.h)
                    nk["own_side"] = True
                return nk
            return None
        if pe is None or "on" not in pe or pe.get("applique") or pe.get("around") or pe.get("wear"):
            return None
        N = float(parent.p.N)
        try:
            other = self.inst[self._side(pe["on"], None)]
        except KeyError:
            return None
        if is_soft(other.p) or other.app is not None:
            return None
        by_end = pe.get("attach", "end") == "end"
        if r_ in ("end", "start"):
            if (r_ == "end") != by_end:
                return None
        elif not isinstance(r_, (int, float)):
            return None
        nk = self._joint_curve(parent, other, by_end)
        if isinstance(r_, (int, float)) and \
                not ((float(r_) >= NECK_LOW_FRAC * N) if by_end else (float(r_) <= (1 - NECK_LOW_FRAC) * N)):
            # (a head sunk deep into a lying body has its neck by its middle: there a ring has to be right at the joint)
            if nk is None or abs(nk["t"] + 0.5 - float(r_)) > NECK_DEEP:
                return None
        if nk is not None:
            # behind, where that piece's back is flat, it leans on the head with its lower edge at the joint (laid half on
            # such a back it stood off the head like a hoop); in front it passes under the face
            half, front = 0.5 * float(p.M) * float(p.h), self._neck_front(nk, nk["J"])
            flat = np.clip(-other.signed_distance(nk["J"])[2] @ nk["n"], 0.0, 1.0)
            nk["down"] = self._under_face(parent, nk, half) * front - half * flat * _smoothstep((0.8 - front) / 0.4)
        return nk

    def _neck_front(self, nk, X):
        """How far to the front of a head's neck the points X are, seen along the neck: 1 under its face, 0 at the nape."""
        n = nk["n"]
        f = nk["parent"].point(0.5 * float(nk["parent"].p.N), 0.0)[0] - nk["C"]
        rad = X - nk["C"]
        f, rad = _norm(f - (f @ n) * n), _norm(rad - (rad @ n)[..., None] * n)
        return 0.5 + 0.5 * (rad @ f)

    def _under_face(self, head, nk, half):
        """How much lower (mm, along the neck) than the joint a neckband has to pass at the front of a head, for its upper
        edge, `half` its width over its middle, to stay under the face there: a sleeping animal's chin is on its paws."""
        from .presets import FACE_BELOW_EYES, SNOUTS, _face_name
        spots = [(head.point(float(r), float(a))[0], 0.5 * float(np.max(f.get("height_mm") or f.get("size_mm") or 1.2)))
                 for f in self.spec.get("face", []) if f.get("on") in (head.name, head.p.id)
                 and any(k in _face_name(f) for k in ("eye",) + FACE_BELOW_EYES)
                 for r, a in [q[:2] for q in f.get("points") or []] + (
                     [(f["at"]["round"], f["at"].get("az", 0.0))] if isinstance((f.get("at") or {}).get("round"), (int, float))
                     else [])]
        for x in self.entries:
            q = self.inst.get(x.get("name"))
            if q is not None and x.get("on") == head.name and any(k in x["name"].lower() for k in SNOUTS):
                T, TH = np.meshgrid(np.linspace(0.0, q.p.M, 9), np.linspace(0.0, 2 * np.pi, 24), indexing="ij")
                spots += [(X, 0.0) for X in q.base(T, TH).reshape(-1, 3)]
        if not spots:
            return 0.0
        X, size = np.array([q[0] for q in spots]), np.array([q[1] for q in spots])
        J = nk["J"][np.argmax(_norm(nk["J"] - nk["C"]) @ _norm(X - nk["C"]).T, axis=0)]        # (the joint under each)
        need = half + NECK_UNDER_FACE + size - np.einsum("ij,j->i", J - X, nk["n"])
        return float(np.clip(np.max(need / np.maximum(self._neck_front(nk, X), 0.5)), 0.0, 2.5 * half))

    def _joint_curve(self, parent, other, by_end):
        """The closed curve where `parent` meets `other` (see _neck_joint), walked along the parent's meridians
        toward its end (`by_end`) or its start."""
        M = float(parent.p.M)
        ts = np.linspace(0.02, M - 0.02, 161)
        if not by_end:
            ts = ts[::-1]                               # walked from the far end toward the seam
        ths = 2 * np.pi * np.arange(72) / 72
        T, TH = np.meshgrid(ts, ths, indexing="ij")
        X = parent.base(T, TH)
        sd, P, _ = other.signed_distance(X.reshape(-1, 3))
        # (far beyond the open end of the other piece its nearest stitches read "inside" here and there, up to the crown of
        # the head sewn on it: they meet where they touch)
        sd = sd.reshape(T.shape)
        touch = np.linalg.norm(X - P.reshape(X.shape), axis=2) < NECK_TOUCH * float(parent.p.h)
        tj = np.full(len(ths), np.nan)
        for j in range(len(ths)):
            col = sd[:, j]
            into = np.nonzero((col[:-1] >= 0) & (col[1:] < 0) & touch[1:, j])[0]
            if len(into):
                i = into[0]
                tj[j] = ts[i] + (ts[i + 1] - ts[i]) * col[i] / (col[i] - col[i + 1])
        ok = np.isfinite(tj)
        if ok.sum() < 0.3 * len(ths):
            return None
        if not ok.all():
            # under an overhang: the joint's round, carried on between the meridians that have one
            k = np.nonzero(ok)[0]
            tj = np.interp(np.arange(len(ths)), np.concatenate([k - len(ths), k, k + len(ths)]),
                           np.concatenate([tj[k]] * 3))
        for _ in range(2):                              # fabric does not follow a jagged line
            tj = np.convolve(np.concatenate([tj[-2:], tj, tj[:2]]), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
        J = parent.base(tj, ths)
        C = J.mean(axis=0)
        _, _, Vt = np.linalg.svd(J - C)
        n = _norm(Vt[2])
        hc = parent.base(np.full_like(ths, 0.5 * M), ths).mean(axis=0)
        if float((C - hc) @ n) < 0:
            n = -n
        L = float(np.linalg.norm(np.roll(J, -1, axis=0) - J, axis=1).sum())
        return {"J": J, "C": C, "n": n, "other": other, "len": L, "parent": parent, "t": float(np.mean(tj))}

    def _neck_fit(self, inst, e, neck):
        """The neckband's ring fitted to its neck: as many stitches as go round it where the band lies (even, snug).
        A ring more than NECK_FIT_ST stitches off (a hoop as wide as the head's cheeks, or one too tight to go
        round) is replaced: the piece and the pattern then state the count that fits."""
        p = inst.p
        lift = 0.70 * p.thick + 0.35
        inst.neck = neck
        inst.set_frame(neck["n"], e.get("front"))
        ths = 2 * np.pi * np.arange(96) / 96
        X = self._neck_points(inst, np.array([0.5 * float(p.M)]), ths, lift)
        circ = float(np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1).sum())
        want = max(12, int(round(circ / p.w / 2.0)) * 2)
        if abs(int(p.counts[0]) - want) <= NECK_FIT_ST:
            return inst
        part = next((q for q in self.spec["parts"] if q.get("id") == p.id), None)
        if part is None or getattr(p, "shell", None) is not None:
            return inst
        rounds = [f"ring {want}"] + [str(want)] * (p.N - 1)
        if any("rib" in str(r) for r in part.get("rounds", [])):
            rounds = [f"ring {want}", f"rib {want} x{max(1, p.N - 1)}"]
        old = part["rounds"]
        part["rounds"] = rounds
        try:
            new = PieceDef(p.id, part, self.yarn)
        except Exception:  # noqa: BLE001 - a ring that cannot be remade stays as written
            part["rounds"] = old
            return inst
        self.defs[p.id] = new
        return Instance(new, inst.name, mirror=inst.mirror)

    def _neck_points(self, inst, tg, ths, lift):
        """A neckband's stitches: every round a copy of the joint curve, the rounds side by side across it (half
        on the piece, half on the one it is sewn on), moved straight out from the neck's axis until they clear both
        surfaces. The band bridges the crease between the two like a rolled kerchief tied round a neck (each
        round stands NECK_BRIDGE of the way out to the widest one at its place): a strip seen all round, neither
        a thread lost in the crease nor a hoop."""
        nk = inst.neck
        J, C, n = nk["J"], nk["C"], nk["n"]
        e1, e2 = inst.R[:, 0], inst.R[:, 1]
        phi = np.arctan2((J - C) @ e2, (J - C) @ e1)
        o = np.argsort(phi)
        ph = np.concatenate([phi[o] - 2 * np.pi, phi[o], phi[o] + 2 * np.pi])
        Jo = np.concatenate([J[o]] * 3)
        tw = np.mod(ths + np.pi, 2 * np.pi) - np.pi
        Jt = np.stack([np.interp(tw, ph, Jo[:, c]) for c in range(3)], axis=1)          # (ng, 3)
        p = inst.p
        s = (tg - 0.5 * float(p.M)) * float(p.h) + float(nk.get("shift", 0.0))
        down = np.interp(tw, ph, np.concatenate([nk["down"][o]] * 3)) if "down" in nk else np.zeros(len(tw))
        X = Jt[None, :, :] + (s[:, None] + down)[:, :, None] * n[None, None, :]
        rad = Jt - C
        rad = rad - (rad @ n)[:, None] * n[None, :]
        rad = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)       # out from the neck's axis
        a, b = nk["parent"], nk["other"]
        out = np.zeros(X.shape[:2])
        R3 = np.broadcast_to(rad[None, :, :], X.shape)
        for _ in range(10):
            Q = (X + out[:, :, None] * R3).reshape(-1, 3)
            sa, _, Na = a.signed_distance(Q)
            sb, _, Nb = b.signed_distance(Q)
            use_a = sa <= sb
            sdm = np.where(use_a, sa, sb)
            Nm = np.where(use_a[:, None], Na, Nb)
            for o in nk.get("cloth", ()):                       # (a sweater that comes up to the head behind)
                sc, Pc, Nc = o.signed_distance(Q)
                off = np.linalg.norm(Q - Pc, axis=1)
                on = (sc < sdm) & (off < np.abs(sc) * 1.6 + 2.0) & ((off < 3.0) | ~o.past_rim(Q))
                sdm = np.where(on, sc, sdm)
                Nm = np.where(on[:, None], Nc, Nm)
            sdm, Nm = sdm.reshape(out.shape), Nm.reshape(X.shape)
            cos = np.clip(np.einsum("ijk,ijk->ij", Nm, R3), 0.35, 1.0)
            step = (lift - sdm) / cos
            out = np.maximum(out + np.clip(step, -2.0, 4.0), 0.0)
        if out.shape[0] > 1:
            # (a band on the shoulders lies on their slope: little to bridge)
            br = NECK_BRIDGE_OWN if nk.get("own_side") else NECK_BRIDGE
            out = (1 - br) * out + br * out.max(axis=0, keepdims=True)
        ker = np.array([0.25, 0.5, 0.25])
        for _ in range(2):
            out = np.stack([np.convolve(np.concatenate([r[-1:], r, r[:1]]), ker, mode="valid") for r in out])
        return (X + out[:, :, None] * R3).reshape(-1, 3)

    def _fall(self, inst, tg, ths, lift):
        """The fabric hangs from its chain ring and lies on the parent below it, `lift` mm off it at each step of
        `tg`: every spoke (a line of stitches from the ring outward) is laid along the parent's surface, downward from
        the ring, at its length along the fabric; a split (not joined) piece spreads round the parent only as far as
        each row's stitches reach, the rest stays open (the notch)."""
        p = inst.p
        parent, t0 = inst.fall
        # spoke length from the ring to each round boundary
        if getattr(p, "split", False):
            dist = tg * p.h
        else:
            dist = np.asarray(p._arc(np.clip(tg, 0, p.M)), float) - float(p._arc(0.0))
            dist = dist + np.maximum(tg - p.M, 0) * p.h
        # the parent's meridians below the ring, one per spoke direction (toward the parent's start when it was
        # worked bottom-up, toward its end when worked from the top, e.g. a head)
        a = parent.to_world(parent.p.anchor(min(t0 + 0.2, parent.p.M), **parent.lp)[None])[0]
        b = parent.to_world(parent.p.anchor(max(t0 - 0.2, 0.0), **parent.lp)[None])[0]
        # (a sleeve goes from the shoulder to the paw however the arm is held)
        if t0 > parent.p.M - 1.0 or (a - b)[1] >= 0 and t0 >= 1.0:
            tp_grid = np.linspace(min(t0, parent.p.M - 0.02), 0.02, 160)
        else:
            tp_grid = np.linspace(max(t0, 0.02), parent.p.M - 0.02, 160)
        # (a ring in a slanting plane, a sweater's neckline from under the chin up to the nape: each spoke starts where that
        # plane cuts the parent)
        slant = float(np.linalg.norm(np.cross(_norm(a - b), inst.R[:, 2]))) > FALL_SLANT
        if slant:
            ends = (parent.p.M - 0.02, 0.02)
            tp_grid = np.linspace(*(ends if tp_grid[-1] < tp_grid[0] else ends[::-1]), 320)

        def walk(thp):
            T_, TH_ = np.meshgrid(tp_grid, thp, indexing="ij")
            Q = parent.base(T_, TH_)
            arc = np.vstack([np.zeros((1, len(thp))), np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=2), axis=0)])
            if slant:
                past = (Q - inst.origin) @ inst.R[:, 2]
                k = np.clip(np.argmax(past > 0.0, axis=0), 1, len(tp_grid) - 1)
                j = np.arange(len(thp))
                part = np.clip(past[k - 1, j] / np.minimum(past[k - 1, j] - past[k, j], -1e-9), 0.0, 1.0)
                arc = arc - (arc[k - 1, j] + part * (arc[k, j] - arc[k - 1, j]))
            return arc
        # spoke directions in the parent's own angle
        def parent_theta(th_local):
            v = inst.R @ np.stack([np.cos(th_local), np.sin(th_local), np.zeros_like(th_local)])
            loc = parent.R.T @ v
            return np.arctan2(loc[1], loc[0])
        thp = parent_theta(ths)
        arc = walk(thp)
        out = np.zeros((len(tg), len(ths), 3))
        for i, d in enumerate(dist):
            th_i = ths
            if getattr(p, "split", False):
                # how far round the parent this row reaches at its depth
                t_at = np.array([np.interp(d, arc[:, j], tp_grid) for j in range(len(ths))])
                ring = parent.base(t_at, thp)
                circ = float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum())
                n = float(p.n_stitches(np.array([max(tg[i] - 1e-6, 0.0)]))[0])
                alpha = min(2 * np.pi, n * p.w / max(circ, 1e-6) * 2 * np.pi)
                thw = np.where((ths >= 0) & (ths <= 2 * np.pi), ths, np.mod(ths, 2 * np.pi))
                th_i = np.pi + (thw - np.pi) * alpha / (2 * np.pi)
                thp_i = parent_theta(th_i)
                arc_i = walk(thp_i)
            else:
                thp_i, arc_i = thp, arc
            t_i = np.array([np.interp(d, arc_i[:, j], tp_grid) for j in range(len(ths))])
            Q = parent.base(t_i, thp_i)
            N = parent.base_normal(t_i, thp_i)
            out[i] = Q + N * lift[i]
        return out

    def _drape(self, inst, P, d, table=None):
        """`bend: {"drape": true}`: an unstuffed piece hanging from its seam (a lop ear). Its centre line is laid
        out step by step from the seam: it leaves along `dir`, turns toward gravity with a limited curvature (the
        fabric's stiffness: `relax_mm` how soon it gives in, `min_radius_mm` the tightest curve) and where the next
        step would go into a stuffed piece already placed (the head) it turns away just enough to lie on it with
        `clear_mm` between the axis and that surface (reached gradually over the fold at the seam). Arc length =
        the piece's length, so nothing stretches; the curve stays in the plane of `dir` and the bend's `toward`;
        a pressed piece twists below the seam (piece.py `drape_twist`). An ear longer than the way down to the `table`
        (its height) turns there and lies on it."""
        p = inst.p
        b = p.bend
        bphi = float(inst.lp.get("bend_phi", 0.0))
        bdir = _norm(inst.R @ np.array([np.cos(bphi), np.sin(bphi), 0.0]))
        dd = _norm(d - (d @ bdir) * bdir)
        zt = float(p.z_t(p.M))
        L = zt - float(np.min(p.zb))
        ds = 0.5
        n = int(np.ceil(L / ds)) + 1
        relax = float(b.get("relax_mm", 14.0))
        kmax = 1.0 / float(b.get("min_radius_mm", 7.0))
        if getattr(p, "spoon", 0) > 0:
            half_th = 0.5 * p.spoon_gap()
            tw = inst.lp.get("drape_twist")
            if tw is not None and tw[1] < 0.5:
                # Untwisted spoon ear (shows a contrasting inner face): its angled width projects toward the head.
                w_mid = float(np.percentile(p.spoon_dims_from_r(p.rb)[0], 75))
                half_th = float(np.hypot(half_th * np.cos(bphi), 0.85 * w_mid * np.sin(bphi)))
        else:
            half_th = 0.5 * p.thick
        if b.get("snug"):
            # a soft lop ear slides down along the cheek, its fabric just touching it (not held a thickness and a
            # half off the head, which tipped it out like a helicopter blade)
            min_clear = max(0.5 * half_th + 0.5 * p.thick, 0.9 * half_th)
        else:
            min_clear = half_th + 1.55 * p.thick
        clear = max(float(b["clear_mm"]), min_clear) if "clear_mm" in b else min_clear
        fixed = float(b.get("seam_mm", 0.7 * float(p.z_t(p.M) - p.z_t(p.M - 1))))
        g = -WORLD_Y
        phi_g = float(np.arctan2(g @ bdir, g @ dd))
        lean = np.radians(float(b.get("lean_deg", 0.0)))
        if lean:
            # a lightly stuffed ear does not hang plumb: it comes to rest leaning out from the toy by `lean_deg`
            # (out = away from the toy's middle line where it is sewn on; the part of that lean that lies in the
            # drape's own plane - a piece sewn on the side of the head hangs in the plane that holds it)
            out_h = np.array([P[0], 0.0, P[2]])
            if np.linalg.norm(out_h) < 1e-6:
                out_h = np.array([d[0], 0.0, d[2]])
            if np.linalg.norm(out_h) > 1e-6:
                g = _norm(np.cos(lean) * g + np.sin(lean) * _norm(out_h))
                phi_g = float(np.arctan2(g @ bdir, g @ dd))
        # (a bow sewn on the head is not something an ear falls around: it lies over it; and what is sewn on the ear goes
        # where the ear goes)
        own = {q["name"] for _, q in self._sewn_on(inst.name)}
        mat = self._mat() if table is not None else None
        others = [o for o in self.inst.values() if o is not inst and o.placed and o.app is None and o.name not in own
                  and (o is mat or o.p.stuff != "none" and not is_soft(o.p)) and getattr(o, "knot_round", None) is None]
        # (nor do clothes put on before it let it through: a scarf's end hangs over the sweater)
        on = next((q.get("on") for q in self.entries if q.get("name") == inst.name), None)
        others += [o for o in self._clothes_before(inst.name) if o.name != on]

        def sd_at(X):
            """Distance to the nearest stuffed piece (negative inside). The nearest sample's normal says inside
            or outside only near that piece and roughly along its normal: far away, or off to the side of it,
            the point counts as outside (a stuffed ear on the other side of the head is not under this one)."""
            near = np.full(len(X), 1e9) if table is None else X[:, 1] - table
            for o in others:
                lo_b, hi_b = o.box()
                beside = np.linalg.norm(np.maximum(np.maximum(lo_b - 0.5 - X, X - hi_b - 0.5), 0.0), axis=1)
                outside = beside > 0
                if np.all(outside & (beside >= near)):              # (all of it is farther than what is found already)
                    continue
                sd, Q, _ = o.signed_distance(X)
                d = np.linalg.norm(X - Q, axis=1)
                # (only off the surface: right on it the sample spacing makes a just-inside point look sideways)
                sd = np.where((sd < 0) & (sd > -0.6 * d) & (d > 3.0), d, sd)
                # (no point inside a piece is farther than its widest radius from its surface: beyond that the
                # nearest sample's normal is no evidence - a stray inward normal on the body's neck sent a lop ear
                # sewn high on the head into the head, "around" a body 47 mm away)
                sd = np.where(d > o.p.max_radius() + 1.0, np.maximum(sd, d), sd)
                # (nor outside its bounding box: the rim of an open piece - a body's neck under the head - has
                # samples whose normals lean in, which made the air beside the head read as inside the body)
                near = np.minimum(near, np.where(outside, np.maximum(sd, d), sd))
            return near

        s = np.arange(n) * ds
        # Reach full clearance over ~1.6 * clear (d(need)/ds ~ 0.62 < 1 so a single ds step can keep up)
        # while capping at ~3.0 rounds so thick ears don't stay under-cleared down the cheek.
        ramp = min(1.6 * clear, 3.0 * p.h)

        def walk(clear):
            phi = np.zeros(n); ax = np.zeros(n); az = np.zeros(n)
            cur = 0.0
            # the seam sits ON the parent: the centre line starts on its surface and lifts off it gradually as the
            # fabric folds over the seam (half the ear's thickness away within ~2.5 clearances), instead of having to
            # be `clear` away at once - which sent every ear straight out from the head before it could fall (an arch)
            # Two phases, one rule: (1) out of the seam the fabric folds over it, lifting off the parent no faster
            # than a step can (the demanded clearance never runs ahead of the last one by more than 0.85 step, so a
            # free direction always exists and the line never jitters around the seam); (2) below the fold it
            # turns toward gravity with the fabric's stiffness and, where that would go into a stuffed piece (head,
            # body, arms), takes the free direction closest to the gravity-relaxed one. Directions are searched on
            # the whole circle (5 degrees, refined), turning at most 30 degrees a step unless nothing nearer is free.
            ring = np.radians(np.arange(0.0, 360.0, 5.0))
            sd_prev = float(sd_at(P[None])[0])
            for i in range(1, n):
                if s[i] > fixed:
                    step = np.clip((phi_g - cur) / relax, -kmax, kmax) * ds
                    target = cur + step
                else:
                    target = cur
                need = min(clear * min(1.0, s[i] / ramp), sd_prev + 0.6 * ds)

                def pos(a):
                    a = np.atleast_1d(a)
                    return (P + (az[i - 1] + ds * np.cos(a))[:, None] * dd + (ax[i - 1] + ds * np.sin(a))[:, None] * bdir)
                sd_t = float(sd_at(pos(target))[0])
                if sd_t >= need:
                    cur = target
                else:
                    # the fabric turns at most 25 degrees a step (60 when blocked): no loops, no fold-backs
                    cands = cur + np.radians(np.arange(-60.0, 60.01, 2.5))
                    sds = sd_at(pos(cands))
                    dev = np.abs(cands - target)
                    ok = sds >= need
                    if ok.any():
                        soft = ok & (np.abs(cands - cur) <= np.radians(25.0))
                        pick = np.nonzero(soft if soft.any() else ok)[0]
                        j = int(pick[np.argmin(dev[pick])])
                        # refine between the blocked target and the free direction: the fold angle changes smoothly
                        lo_a, hi_a = float(np.clip(target, cands[0], cands[-1])), float(cands[j])
                        for _ in range(6):
                            mid = 0.5 * (lo_a + hi_a)
                            if sd_at(pos(mid))[0] >= need:
                                hi_a = mid
                            else:
                                lo_a = mid
                        cur = hi_a
                    else:
                        # nothing reaches the clearance yet: turn where it grows most (nearest the target among
                        # near-equals: the kd distance is only good to a few tenths of a millimetre)
                        pick = np.nonzero(sds >= sds.max() - 0.15)[0]
                        cur = float(cands[pick[np.argmin(dev[pick])]])
                sd_prev = float(sd_at(pos(cur))[0])
                phi[i] = cur
                ax[i] = ax[i - 1] + ds * np.sin(cur)
                az[i] = az[i - 1] + ds * np.cos(cur)
            # bending stiffness: smooth the angle along the length with a C1 cubic ramp from 0 at the seam
            # (replaces the old hard clamp `ph_s[s <= fixed] = 0.0`, which created a sharp pipe-elbow kink)
            ker = np.exp(-0.5 * (np.arange(-10, 11) / 3.8) ** 2); ker /= ker.sum()
            ph_s = np.convolve(np.pad(phi, 10, mode="edge"), ker, mode="valid")
            blend_len = max(fixed * 2.2, 2.0)
            u = np.clip(s / blend_len, 0.0, 1.0)
            ph_s = ph_s * (u * u * (3.0 - 2.0 * u))
            ax = np.concatenate([[0.0], np.cumsum(ds * np.sin(ph_s[1:]))])
            az = np.concatenate([[0.0], np.cumsum(ds * np.cos(ph_s[1:]))])
            inst.lp["drape_table"] = (s, ph_s, ax, az)
            # the seam end does not move: re-seat with the table in place
            inst.origin = P - inst.R @ p.anchor(float(p.M), **inst.lp)
            inst.invalidate()

        walk(clear)

    def _redrape_hanging(self):
        """Second phase of a hanging ear (`bend.drape`): it was laid out when it was sewn on, before the pieces that
        come later in the assembly (arms, a second head piece, wings). Lay it out again with every stuffed piece in
        place, so it falls past the shoulder and arm instead of through them (`_drape` keeps its clearance from all
        of them); its rim is re-conformed to the head as before."""
        table = self._table()
        for e in self.entries:
            inst = self.inst.get(e.get("name"))
            seat = getattr(inst, "drape_seat", None) if inst is not None else None
            if seat is None:
                continue
            P, d, parent, e0, _ = seat
            own = {q["name"] for _, q in self._sewn_on(inst.name)}
            later = [o for o in list(self.inst.values())[seat[4]:] if o is not inst and o.app is None and o.name not in own
                     and o.p.stuff != "none" and not is_soft(o.p)]
            if not later and self._low(inst) > table - 0.5:
                continue
            inst.lp.pop("drape_table", None)
            self._drape(inst, P, d, table)
            inst.corrections = []
            inst.invalidate()
            if not inst.p.closed and e0.get("conform", True):
                self._conform(inst, parent, float(inst.p.M), float(e0.get("conform_span", 1.8)), e0.get("rim_arc"))
                inst.invalidate()
            if own:
                self._sew_on_again(inst.name)

    def _bent_buried(self, inst, e):
        """Share of a bent stuffed piece's free part (beyond ~2 rounds from its seam) that lies inside another
        stuffed piece (its parent included), and the worst depth."""
        p = inst.p
        tg = np.linspace(0.3, p.M - 0.3, max(12, int(p.M * 3)))
        dist = (p.M - tg) if e.get("attach", "end") == "end" else tg
        tg = tg[dist > 2.0]
        if not len(tg):
            return 0.0, 0.0
        ths = 2 * np.pi * np.arange(16) / 16
        T, TH = np.meshgrid(tg, ths, indexing="ij")
        X = inst.base(T, TH).reshape(-1, 3)
        worst = np.full(len(X), np.inf)
        for o in self.inst.values():
            if o is inst or not o.placed or o.app is not None or o.p.stuff == "none" or is_soft(o.p):
                continue
            worst = np.minimum(worst, o.penetration(X))
        inside = worst < -1.0
        return float(inside.mean()), float(-worst[inside].min()) if inside.any() else 0.0

    def _unbury_bent(self):
        """A curled stuffed tail (`bend` without `drape`: a corgi's/shiba's curl, a pig's twist) is sewn on as the
        pattern says, but a curl drawn toward the body ends up inside it and disappears. If more than a tenth of its
        free part is inside a stuffed piece, the piece is turned out about its seam (its `dir` tipped toward the
        parent's outward normal, in steps) until it lies on the outside; the entry states the `dir` used, so the
        written pattern and the 3D model agree. If no turn frees it, it is flagged. An ear bent down against the head
        is meant to touch it: one sewn on by itself hangs as a pair does."""
        for k, e in enumerate(list(self.entries)):
            inst = self.inst.get(e.get("name"))
            if inst is None or not inst.p.bend or inst.p.bend.get("drape") or is_soft(inst.p):
                continue
            if re.match(r"ears?(?![a-z])", inst.p.id):
                continue
            if inst.app is not None or e.get("around") or e.get("wear") or "on" not in e or e.get("mirror")                     or e.get("_mirror") or e.get("_pair_left") or e.get("attach", "end") != "end":
                continue
            if any(x.get("on") == inst.name for x in self.entries):
                continue
            frac, depth = self._bent_buried(inst, e)
            if frac <= 0.10:
                continue
            nP = e.get("_nP")
            if nP is None:
                continue
            d0 = _norm(np.asarray(e.get("dir", nP), float))
            best = (frac, depth, None)
            nPv = np.asarray(nP, float)
            parent = self.inst[self._side(e["on"], None)]

            def variants(d_base, nrm):
                out = []
                for kk in (0.0, 0.35, 0.7, 1.1, 1.6, 2.4, 4.0):
                    d1 = _norm(d_base + kk * nrm)
                    # the curl's plane too: as given, or rolled toward the body's up / its sides / away from it
                    tws = [None]
                    for v in (WORLD_Y, -nrm, np.cross(d1, WORLD_Y), -np.cross(d1, WORLD_Y)):
                        t = v - (v @ d1) * d1
                        if np.linalg.norm(t) > 0.3:
                            tws.append([round(float(x), 3) for x in _norm(t)])
                    out += [(d1, tw) for tw in tws]
                return out
            # turned about its seam first (the least change); then, if it is sewn where no turn frees it (under the
            # body, between the hind legs), sewn a few rounds further up the parent, pointing out from there
            trials = [(e.get("at"), d1, tw) for d1, tw in variants(d0, nPv) if not (tw is None and d1 @ d0 > 0.9999)]
            at0 = dict(e.get("at", {}))
            r0 = at0.get("round")
            if isinstance(r0, (int, float)):
                N = parent.p.N
                for dr in (3, 6, 9, 12, -3, -6):
                    r1 = float(r0) + dr
                    if not (1.0 <= r1 <= N - 1.0):
                        continue
                    at1 = dict(at0, round=r1)
                    _, n1 = parent.point(r1, at0.get("az", 0.0))
                    trials += [(at1, d1, tw) for d1, tw in variants(_norm(d0 + 1.5 * n1), n1)[::3]]
            keys0 = list(self.inst)                # (the pieces' order is the pattern's: the trials must keep it)
            for at1, d1, tw in trials:
                e1 = dict(e); e1["dir"] = [round(float(v), 3) for v in d1]
                e1["at"] = at1
                e1.pop("bend_toward", None)
                if tw is not None:
                    e1["bend_toward"] = tw
                old_inst, old_entries = self.inst.pop(e["name"]), list(self.entries)
                self.entries = [x for x in self.entries if x is not e]
                n_flags = len(self.flags)
                self._place(e1)
                f1, dp1 = self._bent_buried(self.inst[e["name"]], e1)
                if f1 < best[0] - 0.02:
                    best = (f1, dp1, e1)
                # restore, keep the best for last
                self.inst.pop(e["name"]); del self.flags[n_flags:]
                self.inst[e["name"]] = old_inst; self.entries = old_entries
                if f1 <= 0.04:
                    break
            if best[2] is not None:
                e1 = best[2]
                self.inst.pop(e["name"])
                idx = self.entries.index(e)
                self.entries = [x for x in self.entries if x is not e]
                self._place(e1)
                # keep the assembly order of entries (the pattern lists them in order)
                self.entries.remove(e1); self.entries.insert(idx, e1)
                e.clear(); e.update(e1, _turned=True)
                self.entries[idx] = e
                for se in self.spec.get("assembly", []):
                    if se.get("name", se.get("part")) == e["name"] and not se.get("mirror"):
                        se["dir"] = list(e1["dir"])
                        se["at"] = dict(e1["at"])
                        if "bend_toward" in e1:
                            se["bend_toward"] = list(e1["bend_toward"])
                self.flags.append(f"{e['name']}: its curl went {frac * 100:.0f}% into the body; turned out about the "
                                  f"seam (at {e1['at']}, dir {e1['dir']}, bend_toward {e1.get('bend_toward')}), now {best[0] * 100:.0f}% inside")
            for k_ in keys0:                       # (a trial takes the piece out and puts it back LAST)
                if k_ in self.inst:
                    self.inst[k_] = self.inst.pop(k_)
            # (a curl resting on the back always touches it: a third inside is where it starts to disappear)
            if best[0] > 0.35:
                self.flags.append(f"{e['name']}: tail buried inside body ({best[0] * 100:.0f}% of the curl, "
                                  f"{best[1]:.1f} mm deep): sew it higher / point dir away from the body / smaller deg")

    @staticmethod
    def _sticks_out(e):
        """Is the entry e an ear, a tail or a wing (STICKS_OUT) sewn on by one end: it hangs from the toy or sticks out of it and
        never carries it."""
        words = re.findall("[a-z]+", re.sub("([A-Z])", r"_\1", str(e.get("part", ""))).lower())
        return "on" in e and bool(STICKS_OUT & set(words)) and not any(e.get(k) for k in ("applique", "around", "wear", "across"))

    @staticmethod
    def _low(inst):
        """The height of the lowest point of a placed piece."""
        return float(inst.kd()[1][:, 1].min())

    def _table(self, without=()):
        """The height of the table the toy sits on: the lowest point of the pieces that carry it (but for those `without`)."""
        hang = [*without, *(e["name"] for e in self.entries if self._sticks_out(e))]
        hang += [q["name"] for n in hang for _, q in self._sewn_on(n)]
        low = [self._low(o) for o in self.inst.values() if o.placed and o.name not in hang]
        return min(low or [self._low(o) for o in self.inst.values()] or [0.0])

    def _mat(self):
        """The blanket a toy lies on (a comforter's: wide, low and unstuffed, the piece everything else stands on), or None.
        What hangs down from the toy lies on it, as on a table."""
        e = self.entries[0] if self.entries else {}
        inst = self.inst.get(e.get("name"))
        if inst is None or "on" in e or not inst.placed or inst.app is not None or inst.p.stuff != "none":
            return None
        size = np.ptp(inst.kd()[1], axis=0)
        return inst if size[1] < MAT_LOW * min(size[0], size[2]) else None

    def _off_the_table(self):
        """A tail or a wing that points down through the table would hold the toy up there: it is turned up about its seam until
        its end lies on the table (level at the most). The pattern states the direction used; the second of a pair goes the
        same way. A tail a toy ends in (a mermaid's, a ghost's: sewn on underneath, straight down) is what it stands on."""
        table = self._table()
        for e in list(self.entries):
            inst = self.inst.get(e.get("name"))
            if inst is None or not self._sticks_out(e) or e.get("attach", "end") != "end" or e.get("_nP") is None \
                    or getattr(inst, "drape_seat", None) is not None or self._low(inst) > table - TABLE_TOUCH:
                continue
            d0, nP = _norm(np.asarray(e.get("dir", e["_nP"]), float)), np.asarray(e["_nP"], float)
            level = next((v for v in (d0 * [1, 0, 1], nP * [1, 0, 1]) if np.linalg.norm(v) > 0.2), None)
            if level is None or (d0[1] < -0.85 and nP[1] < -0.6):
                continue
            left = next((x for x in self.entries if x.get("name") == e.get("_pair_left")), None)
            if left is not None and left.get("_raised"):
                self._place_again(e, dir=[-left["dir"][0], *left["dir"][1:]], _raised=True)
                continue
            level, lo, hi = _norm(level), float(np.arcsin(np.clip(d0[1], -1.0, 1.0))), TABLE_TURN
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                self._place_again(e, dir=[round(float(v), 3) for v in np.cos(mid) * level + np.sin(mid) * WORLD_Y])
                lo, hi = (lo, mid) if self._low(self.inst[e["name"]]) > table - TABLE_TOUCH else (mid, hi)
            self._place_again(e, dir=[round(float(v), 3) for v in np.cos(hi) * level + np.sin(hi) * WORLD_Y], _raised=True)
            self._sew_on_again(e["name"])

    def _rest_soft_pieces(self):
        """Unstuffed open pieces (ears, flaps) are soft fabric: where their free part would pass through another
        piece (a folded ear tip bending into the head, a hanging ear cutting through the cheek), it lies on that
        piece's surface instead. Each cross-section moves as a whole (the two layers of a pressed ear stay
        together) by the deepest penetration found in it, smoothed along the piece; nothing moves at the seam."""
        table, mat = self._table(), self._mat()
        worn = {q.get("id") for q in self.spec.get("parts", []) if q.get("layer") == "clothing"}
        for e in self.entries:
            inst = self.inst.get(e.get("name"))
            if inst is None or not is_soft(inst.p) or inst.app is not None:
                continue
            if getattr(inst, "worn", None) is not None:       # a worn cap / hood keeps the shape its rounds make
                continue
            if getattr(inst, "push", None) is not None or getattr(inst, "edge_face", None) is not None:
                continue
            if "on" not in e or e.get("around") or getattr(inst.p, "motif", None) is not None:
                continue
            p = inst.p
            tg = np.linspace(0, p.M, int(p.M * 3) + 1)
            ng = max(48, 2 * max(p.counts))
            ths = 2 * np.pi * np.arange(ng) / ng
            T, TH = np.meshgrid(tg, ths, indexing="ij")
            P = inst.base(T, TH).reshape(-1, 3)
            lift = 0.5 * p.thick + 0.4
            # only the free part counts: the first ~2.5 rounds from the seam are sewn into / pressed against the
            # parent by construction
            attach_end = e.get("attach", "end") == "end"
            dist = (p.M - tg) if attach_end else tg
            free = np.repeat(dist > 2.5, ng)
            depth = np.zeros(len(tg))
            push_w = np.zeros((len(tg), 3))                    # need-weighted sum of the push directions per row
            rows = P.reshape(len(tg), ng, 3).mean(axis=1)
            stands = float((rows[int(np.argmax(dist))] - rows[int(np.argmin(dist))]) @ WORLD_Y) > 0
            own = {inst.name} | {q["name"] for _, q in self._sewn_on(inst.name)}     # (what is sewn on it goes where it goes)
            for o in self.inst.values():
                if o.name in own or not o.placed or o.app is not None:
                    continue
                if (o.p.stuff == "none" or is_soft(o.p)) and getattr(o, "worn", None) is None and o is not mat:
                    continue
                if stands and getattr(o, "worn", None) is not None:
                    under = o.signed_distance(rows[[int(np.argmin(dist)), int(np.argmax(dist))]])[0]
                    if under[0] < 0 < under[1]:
                        continue                          # (an ear that stands up under a hat comes out through a slit in it)
                tree, SP, SN, ST = o.kd()
                dd, ii = tree.query(P)
                sd = np.einsum("ij,ij->i", P - SP[ii], SN[ii])
                # points closer than `lift` to o's surface (or inside it), where the nearest sample's normal is
                # trustworthy (the point lies along it) and o is near: the need grows from 0 at `lift`, so a
                # tiny change of the inputs changes the push a little (it used to jump in on/off)
                inbox = np.all((P >= SP.min(0) - 0.5) & (P <= SP.max(0) + 0.5), axis=1)   # (see _drape sd_at)
                ok = (np.abs(sd) >= 0.6 * dd - 0.3) & (dd < 1.1 * o.p.max_radius()) & free & inbox
                brim = brim_round(o.p.counts, [r.loop for r in o.p.rounds])
                if brim is not None:
                    ok &= ST[ii] <= brim              # (a brim is the softer of the two: it does not hold an ear out)
                need = np.where(ok & (sd < lift), lift - sd, 0.0).reshape(len(tg), ng)
                if not need.any():
                    continue
                n_g = SN[ii].reshape(len(tg), ng, 3)
                push_w += np.einsum("ij,ijk->ik", need * need, n_g)
                depth = np.maximum(depth, need.max(axis=1))
            if depth.max() < 1.0:
                continue
            if "drape_table" in inst.lp and getattr(inst.p, "bend", None) and inst.p.bend.get("snug")                     and depth.max() < DRAPE_REST_MM:
                # a lop ear laid out by _drape (again by _redrape_hanging once every stuffed piece was in place)
                # rests snug on the cheek by design: pushing it off again only tipped it out like a blade
                continue
            # one push per cross-section (the two layers of a pressed ear stay together): as deep as its deepest
            # point, along the need-weighted mean of the normals there (continuous, not the single deepest one)
            dirs = _norm(push_w)
            shift = dirs * depth[:, None]
            # the seam end does not move (sewn on); the free part follows over ~2 rounds; smooth along the piece
            wgt = np.clip((dist - 0.6) / 2.0, 0.0, 1.0)
            wgt = wgt * wgt * (3 - 2 * wgt)
            # a cross-section that must move carries the free part beyond it along (fabric does not stretch):
            # going out from the seam the push never shrinks; its direction blends by size
            order = np.argsort(dist)
            run = np.zeros(3)
            for i in order:
                m0, m1 = float(np.linalg.norm(run)), float(depth[i])
                if m0 + m1 > 1e-9:
                    dv = run + shift[i]
                    nd = np.linalg.norm(dv)
                    run = dv / nd * max(m0, m1) if nd > 1e-9 else run
                shift[i] = run
            # a soft piece bends along its length, it cannot step sideways: the push changes over ~3 rounds
            # (sigma 1.5 rounds; 0.7 rounds left a ledge where the push turned from the head's side to its cheek)
            hw = 14
            ker = np.exp(-0.5 * (np.arange(-hw, hw + 1) / 4.5) ** 2); ker /= ker.sum()
            sm = np.stack([np.convolve(np.pad(shift[:, c], hw, mode="edge"), ker, mode="valid") for c in range(3)], 1)
            sm *= wgt[:, None]
            # (a wing pushed down off a round belly ends on the table)
            sm[:, 1] += wgt * np.maximum(table - TABLE_TOUCH - (P.reshape(len(tg), ng, 3)[..., 1].min(axis=1) + sm[:, 1]), 0.0)
            vec = sm[:, None, :].repeat(ng, axis=1)
            inst.push = (tg, ng, vec)
            inst.invalidate()
            if e["part"] not in worn:                         # (a garment's hood lies on the back: nothing to say)
                self.flags.append(f"{inst.name}: soft piece laid on the pieces it would pass through "
                                  f"(up to {depth.max():.1f} mm)")
            self._sew_on_again(inst.name)

    def _sewn_on(self, name):
        """(its place in the assembly, entry) of what is sewn on the piece `name`, and of what is sewn on that."""
        out, names = [], {name}
        for k, e in enumerate(self.entries):
            if "on" in e and self._side(e["on"], None) in names:
                out.append((k, e))
                names.add(e["name"])
        return out

    def _sew_on_again(self, name):
        """What is sewn on the piece `name` (the points of a crown, the sail of a boat) is placed again: the piece was laid
        elsewhere after them."""
        for _, e in self._sewn_on(name):
            self._place_again(e)

    def _place_again(self, e, **keys):
        """The piece of the entry e placed anew, with these keys of the entry changed. The order of the pieces stays as it is in
        the pattern."""
        order, loose, flags = list(self.inst), (self.cord_meshes, self.flat_meshes), list(self.flags)
        k = next(i for i, x in enumerate(self.entries) if x is e)
        rest = self.entries[:k] + self.entries[k + 1:]
        e.update(keys)
        self.entries = list(rest)
        self.inst.pop(e["name"], None)
        for ms in loose:
            ms[:] = [m for m in ms if m["name"].split("@")[-1] != e["name"]]
        self._place(e)
        self.entries = rest[:k] + [e] + rest[k:]
        self.flags = flags + [q for q in self.flags[len(flags):] if q not in flags]
        for q in order:
            self.inst[q] = self.inst.pop(q)
        at = {e["name"]: k for k, e in enumerate(self.entries)}
        for ms in loose:
            ms.sort(key=lambda m: at[m["name"].split("@")[-1]])

    def _wrap_around_solids(self):
        """Re-drape every `around: true` garment (dress, sweater, skirt, collar, scarf ring) AFTER all solid body
        parts (head, arms, legs, tail) are placed, so limbs/head placed later in assembly never poke through clothes."""
        order = self._worn_order()
        sleeves = [q for q in order if self._is_sleeve(q)]
        clothes = [q for q in order if q not in sleeves]
        for e in clothes:
            self._lay_on(self.inst[e["name"]], e)
        # (a neckband goes over the shoulders as the arms are sewn on in the end; the sleeves are laid along them)
        for e in (clothes if self._arms_over_layers() else []) + sleeves:
            self._lay_on(self.inst[e["name"]], e)

    def _arms_over_layers(self):
        """Arms hang over the clothes. In two garments (a hoodie under a pinafore) a thin arm at the toy's side was drowned: it is
        turned out about its seam until it lies on them. The second of a pair goes the same way. `avoid: false` leaves an arm
        where it is told (a pattern read back gives it as it was sewn on, turned out already). Returns whether any was turned."""
        turned = False
        for e in list(self.entries):
            inst, host = self.inst.get(e.get("name")), self.inst.get(e.get("on"))
            if inst is None or host is None or "arm" not in str(e["part"]).lower() or e.get("around") or inst.app is not None \
                    or e.get("attach", "end") != "end" or e.get("_nP") is None or e.get("avoid") is False \
                    or getattr(inst.p, "motif", None) is not None:
                continue
            cloths = [self.inst[q["name"]] for q in self._worn_order() if q.get("on") == e["on"]]
            cloths = [c for c in cloths if any(c.p.N > BAND_ROUNDS or self._other_half(c, o) for o in cloths)]
            left = next((x for x in self.entries if x.get("name") == e.get("_pair_left")), None)
            if left is not None:
                if left.get("_over_layers"):
                    self._place_again(e, dir=[-left["dir"][0], *left["dir"][1:]], avoid=False, _over_layers=True)
                    self._sew_on_again(e["name"])
                    turned = True
                continue
            d0 = _norm(np.asarray(getattr(inst, "avoid_dir", e.get("dir", e["_nP"])), float))
            if len(cloths) < 2 or d0[1] > -ARM_HANGS:
                continue
            out = _norm(np.asarray(e["_nP"], float) * [1, 0, 1])
            out, turn = _norm(out - (out @ d0) * d0), 0.0
            for _ in range(4):
                inst = self.inst[e["name"]]
                ts = np.linspace(0.0, 0.8 * inst.p.M, 24)
                X = np.array([inst.to_world(inst.p.anchor(t, **inst.lp)[None])[0] for t in ts])
                far = np.linalg.norm(X - inst.to_world(inst.p.anchor(inst.p.M, **inst.lp)[None])[0], axis=1)
                sd, Q, N = host.signed_distance(X)
                tops = np.array([self._cloth_top([c], Q, N) for c in cloths])
                sunk = tops.max(axis=0) + 0.5 * inst.p.thick - sd
                more = np.where((tops > 0.0).sum(axis=0) > 1, sunk / np.maximum(far, 1.0), 0.0).max()
                if more < 0.02 or turn >= ARM_TURN:
                    break
                turn = min(turn + more, ARM_TURN)
                d = np.cos(turn) * d0 + np.sin(turn) * out
                self._place_again(e, dir=[round(float(v), 3) for v in d], avoid=False, _over_layers=True)
            if turn:
                self._sew_on_again(e["name"])
                turned = True
        return turned

    def _lift_over_cloth(self):
        """What is sewn on flat over a garment (its `under`: a penguin's wings over its sweater) lies on the cloth, and comes
        down to the toy beside it in an easy slope. Left on the toy itself, it had the garment come out through it."""
        cloths = [self.inst[e["name"]] for e in self.entries if e.get("around") and e.get("name") in self.inst]
        over = {c.name: self._sewn_over(c.name) for c in cloths if c.placed}
        for inst in self.inst.values():
            laid = [c for c in cloths if inst.name in over.get(c.name, ())]
            if not laid or inst.app is None or inst.along is not None or getattr(inst, "drape", None) is not None:
                continue
            p = inst.p
            tg, ng = np.linspace(0.0, float(p.M), int(p.M * 4) + 1), max(48, 2 * max(p.counts))
            P = inst.base(*np.meshgrid(tg, 2 * np.pi * np.arange(ng) / ng, indexing="ij")).reshape(-1, 3)
            _, Q, N = inst.app[0].signed_distance(P)
            up = np.max([c.top(Q, N) for c in laid], axis=0)
            if up.max() <= 0.0:
                continue
            inst.push = (tg, ng, (_eased(up, Q, p.w)[:, None] * N).reshape(len(tg), ng, 3))
            inst.invalidate()

    def _clear_draped(self):
        """Push draped flat cloth (`drape: true`, unless `drape_over: false`) smoothly out of neighboring solid
        pieces (e.g., chest, arms, head) so bandanas, bibs, and capes never sink inside the toy."""
        for inst in self.inst.values():
            if not getattr(inst, "drape_over", False) or getattr(inst, "drape", None) is None or inst.app is None:
                continue
            parent = inst.app[0]
            p = inst.p
            tg = np.linspace(0.0, float(p.M), max(16, int(p.M * 4) + 1))
            ng = max(72, 2 * max(p.counts))
            ths = 2 * np.pi * np.arange(ng) / ng
            T, TH = np.meshgrid(tg, ths, indexing="ij")
            inst.drape_push = None
            P0 = inst.base(T, TH)
            P = P0.reshape(-1, 3).copy()
            flat = p.flat_points_m(T, TH, mirror=inst.mirror) if getattr(p, "motif", None) is not None \
                else p.flat_points(T, TH)
            lies = inst._drape_past(np.reshape(flat[0], -1) + inst.drape.get("off", (0.0, 0.0))[1]) <= 0
            lift = 0.55 * float(p.thick) + 0.2
            pen_thresh = 0.25 * float(p.thick)
            others = [o for o in self.inst.values() if o.placed and o is not inst and o is not parent
                      and o.app is None and not is_soft(o.p)]
            if not others:
                continue
            for _ in range(5):
                moved = False
                for o in others:
                    sd, Q, NQ = o.signed_distance(P)
                    near = np.linalg.norm(P - Q, axis=1) < np.abs(sd) * 1.6 + 2.5
                    hit = lies & near & (sd < pen_thresh) & (sd > -inside_depth(o.p))
                    if np.any(hit):
                        P[hit] += (lift - sd[hit])[:, None] * NQ[hit]
                        moved = True
                if not moved:
                    break
            diff = (P - P0.reshape(-1, 3)).reshape(P0.shape)
            if float(np.linalg.norm(diff, axis=-1).max()) > 0.2:
                # softly cap cloth push so narrow limbs never blast bandana corners into stiff wings,
                # while giving enough headroom (7.5 mm) to cleanly clear deep body/arm collisions
                mag = np.linalg.norm(diff, axis=-1, keepdims=True)
                max_push = 7.5
                diff = diff * np.where(mag > 1e-6, (max_push * np.tanh(mag / max_push)) / np.maximum(mag, 1e-6), 1.0)
                # smooth twice along both cloth axes so the fabric bends softly over a collar/chin
                ker = np.array([0.15, 0.22, 0.26, 0.22, 0.15])
                for _ in range(2):
                    for c in range(3):
                        for k in range(diff.shape[0]):
                            diff[k, :, c] = np.convolve(np.pad(diff[k, :, c], 2, mode="wrap"), ker, mode="valid")
                        for j in range(diff.shape[1]):
                            diff[:, j, c] = np.convolve(np.pad(diff[:, j, c], 2, mode="edge"), ker, mode="valid")
                inst.drape_push = (tg, ng, diff)
                inst.invalidate()

    @staticmethod
    def _rib_lift(p, tg):
        """How much farther (mm) than plain fabric ribbing has to lie off what is under it, at each step `tg` along a
        piece: its back posts sink in between the front ones, and what is under a cuff came through there."""
        ribs = np.array([float(r.loop == "rib") for r in p.rounds])
        at = np.clip(np.ceil(tg - 1e-6).astype(int) - 1, 0, p.N - 1)
        return RIB_UNDER_MM * p.w / 4.0 * ribs[at]

    def _lay_on(self, inst, e):
        """Push a draped piece out of the pieces under it and add ruffles where its rounds are too long."""
        p = inst.p
        tg = np.linspace(0, p.M, int(p.M * 4) + 1)
        ng = max(96, 3 * max(p.counts))
        split = getattr(p, "split", False)
        ths = np.linspace(0, 2 * np.pi, ng) if split else 2 * np.pi * np.arange(ng) / ng
        inst.push_open = bool(split)
        T, TH = np.meshgrid(tg, ths, indexing="ij")
        inst.push = None
        P0 = inst.base(T, TH)
        lift = 0.70 * p.thick + 0.35
        need = np.repeat(lift + self._rib_lift(p, tg), ng)              # (how far off what is under it each point lies)
        if getattr(inst, "neck", None) is not None:
            inst.neck["cloth"] = self._cloth_under(inst, e)
            P = self._neck_points(inst, tg, ths, lift)
        elif getattr(inst, "fall", None) is not None:
            P = self._fall(inst, tg, ths, need[::ng]).reshape(-1, 3)
        else:
            P = P0.reshape(-1, 3).copy()
        others = [o for o in self.inst.values() if o.placed and o is not inst and o.app is None
                  and getattr(o, "push", None) is None]
        over = self._sewn_over(inst.name)
        if over:
            others = [o for o in others if o.name not in over]
        cloth = self._cloth_under(inst, e)
        others = self._drop_worn(e, others) + cloth
        if getattr(inst, "fall", None) is not None:
            # a sleeve comes out of the garment as its arm comes out of the body: turned out of the body, its first rounds
            # were crushed at the shoulder
            limb, t0 = inst.fall
            pe = next((q for q in self.entries if q.get("name") == limb.name), {})
            if "on" in pe and pe.get("attach", "end") == "end" and t0 > limb.p.M - 1.0:
                others = [o for o in others if o.name != self._side(pe["on"], None)]
        # a narrow band (a bandana's, a collar) round the body's neck end, part of its ring under the head sewn there:
        # lifted out of the head along the head's own normal it left the body and came out of the crease in
        # shreds. A band stays on the piece it is tied round and slides along it from under the other one
        band_par = None
        if (e.get("around") and p.N <= BAND_ROUNDS and not split and getattr(inst, "neck", None) is None
                and getattr(inst, "fall", None) is None and e.get("on") in self.inst):
            band_par = self.inst[e["on"]]
            # (a flat piece - a wing sewn on by its edge - or tiny surface spikes/ornaments have no neck body to
            # push a collar out of: without this, the band's back rose over spine spikes or wings in a vertical loop)
            min_r = 0.35 * float(p.max_radius())
            others = [o for o in others if getattr(o.p, "motif", None) is None
                      and not (float(o.p.max_radius()) < min_r and o.p.N <= 5)]
        if getattr(inst, "neck", None) is not None and inst.neck["cloth"]:
            # (laid already, clear of these: pushed off a head and off the sweater under it stitch by stitch it was torn at the nape)
            laid = [inst.neck["parent"], inst.neck["other"], *inst.neck["cloth"]]
            others = [o for o in others if not any(o is q for q in laid)]
        if getattr(inst, "neck", None) is not None:
            # (the same for a band on its neck: flat wings or small spine spikes/knots never hump the collar upward)
            min_r = 0.35 * float(p.max_radius())
            others = [o for o in others if getattr(o.p, "motif", None) is None
                      and not (float(o.p.max_radius()) < min_r and o.p.N <= 5)]
        if e.get("around") and e.get("on") in self.inst:
            # a skirt goes on under the arms: a limb sewn on above its waist hangs over it (laid over the arms too,
            # the skirt swallowed the hands in two lumps - pockets nobody asked for)
            par = self.inst[e["on"]]
            y_hi, y_lo = float(P0[..., 1].max()), float(P0[..., 1].min())
            y_waist = y_hi - 0.4 * (y_hi - y_lo) - 0.5 * p.h      # (a bodice round the chest: the arms come out of it)
            over, bodice = set(), any(self._other_half(inst, self.inst[q["name"]]) for q in self._worn_order())
            # (sewn on the body, or on another garment round it: arms sewn on a pinafore's bodice)
            hosts = {par.name} | {q.get("name") for q in self.entries if q.get("on") == par.name and q.get("around")
                                  and q.get("name") in self.inst}
            for q in self.entries:
                r_ = (q.get("at") or {}).get("round")
                if q.get("on") not in hosts or q.get("name") not in self.inst or not isinstance(r_, (int, float)):
                    continue
                o = self.inst[q["name"]]
                flat = getattr(o.p, "motif", None) is not None      # (a wing sewn on by its edge, however wide it is)
                if q.get("around") or q.get("wear") or o.app is not None or \
                        (not flat and o.p.max_radius() > 0.6 * par.p.max_radius()):
                    continue
                seam = float(self.inst[q["on"]].point(float(r_), float((q.get("at") or {}).get("az", 0.0)))[0][1])
                # (arms lower down too: a bodice was held up by them and showed the body under it)
                low = y_lo - o.p.r_t(o.p.M) if "arm" in str(q["part"]).lower() and (p.N > BAND_ROUNDS or bodice) else y_waist
                if seam > low + 0.5 * p.h:
                    over.add(o.name)
            if self._is_frill(e):
                # (its feet and its tail come out through a skirt: whichever stitches lay outside of their middle went round them
                # in a torn ball, the others left them out)
                over |= {o.name for o in others if o is not par and self._comes_out(o, inst, par)}
            others = [o for o in others if o.name not in over]
        worked, length = P0, float(p.counts[0]) * float(p.w)
        hangs = getattr(inst, "neck", None) is not None or getattr(inst, "fall", None) is not None
        if e.get("around") and not hangs and e.get("on") in self.inst:
            # (a garment too: worked as a tube it stood round a sleeper's flat body like a hoop)
            frill = self._is_frill(e)
            on = self._on_section(inst, self.inst[e["on"]], P0, lift, length, None if p.N <= BAND_ROUNDS and not frill else tg, frill)
            if on is not None:
                worked, P = on, on.reshape(-1, 3)
            elif band_par is not None:
                P = self._hug_band(P, band_par, lift, ng, length)
        ring = bool(e.get("around")) and not split and not hangs
        # (a neckband rises over an arm sewn on right under the head in one easy curve, too: moved off it stitch by stitch
        # it had a step before and behind each shoulder)
        band = getattr(inst, "neck", None) is not None and not split
        if band:
            worked = P.reshape(P0.shape).copy()
        # (what comes out through the cloth under it, a tail, draws that up along itself: it is no place to lie on)
        solid = [o for o in others if o.name != e.get("on") and not any(o is q for q in cloth)]
        drawn = {o.name: self._up_against(o, solid, float(need.max()) + 1.0) for o in others if any(o is q for q in cloth)}
        for _ in range(LAY_PASSES if ring or band else 5):
            moved = False
            for o in others:
                R = inside_depth(o.p)
                near = o.in_reach(P, 1.6 * max(float(need.max()), R) + 2.0)
                X, lies = P[near], need[near]
                sd, Q, NQ = o.signed_distance(X)
                off = np.linalg.norm(X - Q, axis=1)
                hit = (off < np.abs(sd) * 1.6 + 2.0) & (sd < lies) & (sd > -R)
                if o.name in drawn and np.any(hit):
                    hit[hit] = ~drawn[o.name][o.kd()[0].query(X[hit], workers=_workers(int(hit.sum())))[1]]
                if o.name != e.get("on"):
                    # (right at its surface the reading is good there too: a neckband lies over a shoulder's seam)
                    far = hit & (off >= 3.0)
                    hit[far] = ~o.past_rim(X[far])
                if np.any(hit):
                    at, gap = near[hit], (lies - sd)[hit]
                    step = gap[:, None] * NQ[hit]
                    if band_par is not None and o is not band_par and not is_soft(o.p):
                        Np = band_par.signed_distance(P[at])[2]
                        tan = NQ[hit] - np.einsum("ij,ij->i", NQ[hit], Np)[:, None] * Np
                        ln = np.linalg.norm(tan, axis=1, keepdims=True)
                        # (where the two normals agree - on the body's pole behind the head - away from the
                        # other piece's middle)
                        away = P[at] - o.to_world(o.p.anchor(0.5 * o.p.M, **o.lp)[None])[0]
                        away = away - np.einsum("ij,ij->i", away, Np)[:, None] * Np
                        away = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6)
                        tan = np.where(ln > 0.35, tan / np.maximum(ln, 1e-6), away)
                        step = np.minimum(gap / np.maximum(ln[:, 0], 0.35), BAND_SLIDE_STEP)[:, None] * tan
                    P[at] += step
                    moved = True
            if not moved:
                break
            if ring or band:
                P = self._keep_fabric(P.reshape(P0.shape), worked).reshape(-1, 3)
        if ring:
            P = self._over_patches(inst, e, P)
        if getattr(inst, "fall", None) is not None and e.get("on") == self.entries[0]["name"]:
            # (a toy worked in one piece sits down on cloth that comes to the table: it is pressed flat under it, into the soft
            # base of the toy)
            low = [float(o.base(*np.meshgrid(np.linspace(0, o.p.M, 24), np.linspace(0, 2 * np.pi, 24)))[..., 1].min())
                   for o in [inst.fall[0]] + others if o.app is None]
            if min(low) > low[0] - 1.0:
                P[:, 1] = np.maximum(P[:, 1], low[0] + need)
        if getattr(inst, "neck", None) is not None and inst.neck.get("own_side") and p.M >= 2:
            # (a band's edges go straight on under the head, as stiff as its rounds are: turned out by it they stood off the
            # neck in little beaks)
            out, _, Np = self.inst[e["on"]].signed_distance(P)
            out = out.reshape(P0.shape[:2])
            a, b = np.searchsorted(tg, (1.0, p.M - 1.0))
            most = np.full(out.shape, np.inf)
            most[:a], most[b + 1:] = np.maximum(out[a], lift), np.maximum(out[b], lift)
            P = P - np.maximum(out - most, 0.0).reshape(-1, 1) * Np
        P = P.reshape(P0.shape)
        # ruffles: a round longer than the circle it lies on folds into waves (amplitude from the extra length)
        ext = np.zeros(P.shape)
        circ = np.linalg.norm(np.roll(P, -1, axis=1) - P, axis=2).sum(axis=1)
        # (where a round of decreases begins, the fabric is already as wide as that round)
        nst = np.minimum(p.n_stitches(np.clip(tg - 1e-6, 0, p.M)), p.n_stitches(np.clip(tg + 0.3, 0, p.M))).astype(float)
        nst[0] = p.counts[0]
        if getattr(p, "shell", None) is not None and p.N >= 2:
            # an edging of shells spends its extra stitches on the scallops themselves (drawn in the fabric's own
            # plane by the shell outline), not on waves: the round lies as flat as the round under it
            nst = np.where(tg > p.M - 1, np.minimum(nst, float(p.counts[-2])), nst)
        if not getattr(p, "split", False):
            nrm = np.cross(np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1),
                           np.vstack([P[1:2] - P[0:1], P[2:] - P[:-2], P[-1:] - P[-2:-1]]))
            nrm = _norm(nrm)
            ref = P.mean(axis=(0, 1))
            sgn = np.sign(np.einsum("ijk,ijk->ij", nrm, P - ref)).mean()
            nrm = nrm * (1.0 if sgn >= 0 else -1.0)
            for i in range(len(tg)):
                ex = nst[i] * p.w / max(circ[i], 1e-6) - 1.0
                if ex > 0.04 and tg[i] > 0.5:
                    k = max(3, int(round(nst[i] / 6)))
                    lam = circ[i] / k
                    A = 0.9 * lam / np.pi * np.sqrt(ex)
                    ramp = min(1.0, (tg[i] - 0.5) / 1.5)
                    ext[i] = nrm[i] * (A * ramp * (0.5 + 0.5 * np.sin(k * ths)))[:, None]
            if getattr(p, "shell", None) is not None and p.N >= 2:
                # ... and every shell (5 dc crowded into one stitch) cups outward: a thick ruffle of little
                # bobbles round the hem, not a flat paper scallop
                g_, hs_ = p.shell
                fsh = np.clip((np.interp(np.mod(ths, 2 * np.pi), g_, hs_) - 0.3) / 1.7, 0.0, 1.0)
                # the tall stitches of a shell have nowhere to lie flat: the edging rolls on itself round the hem's edge
                # (out, down and back in), each shell a plump bobble, pinched where the shells meet (a ruffle with
                # body, not a paper edge)
                i0 = int(np.nonzero(tg <= p.M - 1 + 1e-9)[0][-1])
                if i0 >= 1:
                    tdir = _norm(P[i0] - P[i0 - 1])
                    n0 = nrm[i0]
                    rho = SHELL_ROLL_MM * (0.3 + 0.7 * fsh)
                    for i in range(i0 + 1, len(tg)):
                        phi = min(tg[i] - (p.M - 1), 1.0) * SHELL_ROLL_TURN * np.pi
                        Q = P[i0] + tdir * (rho * (1 - np.cos(phi)))[:, None] + n0 * (rho * np.sin(phi))[:, None]
                        ext[i] = Q - P[i]
        inst.push = (tg, ng, P - P0 + ext)
        inst.invalidate()

    @staticmethod
    def _up_against(cloth, pieces, gap):
        """Which samples of a garment lie within `gap` mm of these pieces."""
        X = cloth.kd()[1]
        found = np.zeros(len(X), bool)
        for o in pieces:
            near = o.in_reach(X, gap)
            found[near] |= np.linalg.norm(X[near] - o.signed_distance(X[near])[1], axis=1) < gap
        return found

    def _worn_order(self):
        """The entries of what goes round the toy from the innermost out: in the order it is put on, but a frill that hangs
        from a ring under the frill before it goes under that one (the layers of a tutu)."""
        order = []
        for e in self.entries:
            if not e.get("around") or e.get("hoop") or not getattr(self.inst.get(e.get("name")), "placed", False):
                continue
            k, ring = len(order), self.inst[e["name"]].origin
            if self._is_frill(e):
                k = min((i for i, q in enumerate(order) if q.get("on") == e.get("on") and self._is_frill(q)
                         and self.inst[q["name"]].origin[1] > ring[1] + 0.5), default=k)
            order.insert(k, e)
        return order

    def _is_frill(self, e):
        """A frill or a skirt: it hangs from its ring and grows wider (round an animal on four legs, wider than that is)."""
        inst, par = self.inst[e["name"]], self.inst.get(e.get("on"))
        hangs = float(inst.R[1, 2]) < -0.7 or par is not None and abs(float(inst.R[1, 2])) < 0.3 and \
            inst.p.counts[-1] >= FRILL_WIDER * max(par.p.counts)
        return hangs and inst.p.counts[-1] >= FRILL_WIDER * inst.p.counts[0]

    @staticmethod
    def _comes_out(piece, cloth, host):
        """Whether a piece sewn on `host` reaches out through the cloth that hangs round that. (One that the hem just rests on
        does not.)"""
        X = piece.kd()[1]
        off, Q, N = host.signed_distance(X)
        up = cloth.top(Q, N)
        return float(np.mean((up > 0.0) & (off - up > 0.25 * piece.p.max_radius()))) > COMES_OUT

    def _cloth_under(self, inst, e):
        """What is worn under a band or a garment that goes round the toy (a sweater and its neckband under a scarf, a
        sweater under a pinafore): it lies on that. Laid on the toy itself, it had their stitches come out between its own.
        (A sleeve comes out of its garment, and the bodice and the skirt of a dress go up and down from the same ring.)"""
        limbs = [q["name"] for q in self.entries if q.get("around") and q.get("fall") and self._is_sleeve(q)]
        if not e.get("around") or inst.name in limbs:
            return []
        out = []
        for q in self._worn_order():
            o = self.inst[q["name"]]
            if o is inst:
                break
            if getattr(o, "push", None) is not None and o.name not in limbs and not self._other_half(inst, o):
                out.append(o)
        return out

    @staticmethod
    def _other_half(a, b):
        """The bodice and the skirt of one dress: worked from the same ring, one up and one down."""
        return a is not b and float(a.R[:, 2] @ b.R[:, 2]) < 0.0 and float(np.linalg.norm(a.origin - b.origin)) < 0.5 * a.p.h

    def _is_sleeve(self, e):
        """Cloth that lies along a piece which is itself sewn on another one: an arm, not the body."""
        host = next((q for q in self.entries if q.get("name") == e.get("on")), {})
        return "on" in host

    def _names_beside(self, name, after=False):
        """The names of the pieces sewn on before the piece `name` (`after`: later than it)."""
        names = [q.get("name") for q in self.entries]
        k = names.index(name) if name in names else len(names)
        return set(names[k + 1:] if after else names[:k])

    def _clothes_before(self, name, after=False):
        """What goes round the toy (not round an arm) and is put on before the piece `name` (`after`: later than it)."""
        some = self._names_beside(name, after)
        return [self.inst[q["name"]] for q in self._worn_order() if q["name"] in some and not self._is_sleeve(q)]

    @staticmethod
    def _cloth_top(clothes, X, N):
        """How high (mm) these pieces worn round the toy lie over the points X of what is under them (normals N)."""
        return np.max([o.top(X, N) for o in clothes if getattr(o, "push", None) is not None] or [np.zeros(len(X))], axis=0)

    def _over_patches(self, inst, e, P):
        """The points P of a band laid round a piece, over what was sewn flat on that piece before it (a penguin's wings) or on
        the clothes under it (a hoodie's pocket): the thick ones came up through it. Little ones (the bobbles of a sheep's wool)
        it goes between."""
        before = self._names_beside(inst.name)
        for host in [self.inst.get(e.get("on")), *self._cloth_under(inst, e)]:
            flat = [o for o in self.inst.values() if o.name in before and o.app is not None and o.app[0] is host
                    and o.along is None and getattr(o, "drape", None) is None and o.name not in self._sewn_over(inst.name)
                    and float(o.p.max_radius()) >= PATCH_UNDER_REL * float(inst.p.max_radius())]
            if flat:
                off, Q, N = host.signed_distance(P)
                up = np.max([o.top(Q, N) for o in flat], axis=0)
                P = P + np.where(up > 0, np.maximum(up + 0.5 * inst.p.thick + PATCH_UNDER_MM - off, 0.0), 0.0)[:, None] * N
        return P

    @staticmethod
    def _keep_fabric(P, P0):
        """One pass of what the fabric itself does while it is laid over other pieces: its rounds keep their
        distance and the move is shared with the stitches around it. Pushed stitch by stitch, a band's
        rounds piled up in the crease under a head while single rounds jumped out of it (a paper-like zigzag),
        and a hem was cut where a boot began."""
        X = P.copy()
        v0 = np.diff(P0, axis=0)
        L = np.linalg.norm(v0, axis=2, keepdims=True)
        for _ in range(3):
            for first in (0, 1):
                a = np.arange(first, X.shape[0] - 1, 2)
                if not len(a):
                    continue
                v = X[a + 1] - X[a] + 0.05 * v0[a]                # (two rounds on one line part along their own way)
                ln = np.linalg.norm(v, axis=2, keepdims=True)
                c = 0.5 * (ln - np.clip(ln, 0.94 * L[a], 1.10 * L[a])) * v / np.maximum(ln, 1e-9)
                X[a] += c
                X[a + 1] -= c
        D = X - P0
        D = 0.25 * np.roll(D, 1, axis=1) + 0.5 * D + 0.25 * np.roll(D, -1, axis=1)
        if D.shape[0] > 2:
            E = np.concatenate([D[:1], D, D[-1:]], axis=0)
            D = 0.25 * E[:-2] + 0.5 * D + 0.25 * E[2:]
        return P0 + D

    def _drop_worn(self, e, others):
        """A garment round the body is never pushed out of a piece worn on another piece (a hat on the head): an open
        worn cup's inside reads as "inside" to points well below its opening, so a scarf or a pair of dungarees under
        a bucket or frog hat flared out into a wide cone. Pieces worn on the garment's own piece still count."""
        if not e.get("around"):
            return others
        worn = {q.get("name") for q in self.entries if q.get("wear") and q.get("on") != e.get("on")}
        return [o for o in others if o.name not in worn]

    @staticmethod
    def _on_section(inst, par, P0, lift, length_mm, rows=None, frill=False):
        """A band round a piece that is not round (a slice of toast, a loaf's oval body): it goes on stitch by stitch along the
        piece's own rounds. Worked as a circle it went through a slice's thin sides and was torn there. `P0`: its points as
        worked, a row of them for each step along it. None: the piece is round, or the band too long for it. `rows`: where on a
        garment those steps are; a round of it longer than the piece's own hangs off it all round (an open jacket's hem). A
        `frill` leaves the piece at its ring and widens from there as it was worked."""
        d, C = inst.R[:, 2], inst.origin
        ts = np.linspace(0.02, par.p.M - 0.02, 8 * int(par.p.M) + 1)
        mid = np.array([par.to_world(par.p.anchor(t, **par.lp)[None])[0] for t in ts])
        k = int(np.argmin(np.linalg.norm(mid - C, axis=1)))
        axis = _norm(mid[min(k + 4, len(ts) - 1)] - mid[max(k - 4, 0)])

        def spoke(az):
            v = par.base(np.array([ts[k]]), np.array([par.theta(az)]))[0] - mid[k]
            return v - (v @ axis) * axis
        r = [float(np.linalg.norm(spoke(a))) for a in np.arange(0.0, 360.0, 15.0)]
        if min(r) > BAND_ROUND * max(r):
            return None
        u, v = _norm(spoke(0.0)), spoke(90.0)
        v = _norm(v - (v @ u) * u)
        rel = P0[0] - C
        az = np.degrees(np.arctan2(rel @ v, rel @ u))
        th = np.array([par.theta(a) for a in az])
        T, TH = np.meshgrid(ts, th, indexing="ij")
        X = par.base(T, TH)
        along = (X - C) @ d
        want = ((P0 - C) @ d)
        t = np.empty(want.shape)
        for i in range(len(th)):
            # (from the band's own round out as far as the piece goes on one way: its ends are domes)
            q = along[:, i] if along[-1, i] >= along[0, i] else -along[:, i]
            step = np.diff(q) > 0
            lo = k - int(np.argmin(step[:k][::-1])) if not step[:k].all() else 0
            hi = k + int(np.argmin(step[k:])) if not step[k:].all() else len(ts) - 1
            w = want[:, i] if along[-1, i] >= along[0, i] else -want[:, i]
            t[:, i] = np.interp(w, q[lo:hi + 1], ts[lo:hi + 1]) if hi > lo else ts[k]
        TH = np.broadcast_to(th, t.shape)
        N = par.base_normal(t, TH)
        P = par.base(t, TH) + lift * N
        if frill:
            out = _norm(N[0] - (N[0] @ d)[:, None] * d)
            wide = np.linalg.norm(P0 - C - want[..., None] * d, axis=2).mean(axis=1)
            return P[0] + (wide - wide[0])[:, None, None] * out + (want - want[0])[..., None] * d
        round_mm = np.linalg.norm(np.roll(P, -1, axis=1) - P, axis=2).sum(axis=1)
        if rows is not None:
            left_out = inst.p.opening["stitches"] if getattr(inst.p, "opening", None) else 0
            worked = (inst.p.n_stitches(rows) + left_out * (rows > 1.0)) * float(inst.p.w)
            return P + (np.maximum(worked - round_mm, 0.0) / (2 * np.pi))[:, None, None] * N
        return P if round_mm[0] >= 0.8 * length_mm else None

    @staticmethod
    def _hug_band(P, band_par, lift, ng, length_mm):
        """A narrow band tied round a piece hugs it: its ring is worked as a circle, but round a body pressed flat (a
        loaf's oval body, a slice of toast: `flatten` keeps the perimeter, so the stitch count still fits) the
        circle stood off the flat sides like a hoop. Points standing off the piece by more than a millimetre are
        drawn in onto its surface (the push out of the other pieces comes after); a band that already fits a
        round body is left as it is, and so is a band too long for the piece (drawn in, its ring would be
        shorter than its stitches: it hangs loose, and the check flags it as floating). A round that touches the
        piece nowhere stands up free of it - a crown's rim on a head - and stays as it was worked."""
        sd, Q, NQ = band_par.signed_distance(P)
        far = sd > lift + 1.0
        far &= np.repeat(sd.reshape(-1, ng).min(axis=1) <= lift + 1.0, ng)
        if not np.any(far):
            return P
        H = P.copy()
        H[far] = Q[far] + NQ[far] * lift
        ring = H.reshape(-1, ng, 3)[0]
        if float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum()) < 0.8 * length_mm:
            return P
        return H

    def _locate_on(self, parent, X):
        """(round, az) of the point of `parent` nearest to X (two passes: coarse grid, then a fine one)."""
        M = parent.p.M
        t0, th0, dt, dth = M / 2, np.pi, M / 2, np.pi
        for k in range(3):
            ts = np.clip(np.linspace(t0 - dt, t0 + dt, 41), 0.02, M - 0.02)
            ths = np.linspace(th0 - dth, th0 + dth, 121)
            T, TH = np.meshgrid(ts, ths, indexing="ij")
            P = parent.base(T, TH)
            i = np.unravel_index(int(np.argmin(np.linalg.norm(P - X, axis=-1))), T.shape)
            t0, th0 = float(T[i]), float(TH[i])
            dt, dth = dt / 8, dth / 12
        az = float((parent.az_of_theta(th0) + 180) % 360 - 180)
        return {"round": round(t0 + 0.5, 2), "az": round(az, 1)}

    def _eyes_at(self, e, parent, one=False):
        """(round, az) between the eyes sewn on `parent` (safety eyes, embroidered or stitched closed ones); one=True:
        the eye on the entry's side (the toy's left eye, the right one for the right copy of a pair)."""
        from .coats import eye_items, eye_place
        pts = []
        for f in eye_items(self.spec):
            try:
                host = self._side(f["on"], None)
            except KeyError:
                continue
            if host != parent.name and f["on"] != parent.name:
                continue
            at = eye_place(f)
            r, a = at["round"], float(at.get("az", 0.0))
            pts.append((float(r), a))
            if f.get("mirror"):
                pts.append((float(r), -a))
        if not pts:
            raise ValueError(f"{e['name']}: anchor 'eyes' but no eyes on {parent.name}")
        if one:
            left = max(pts, key=lambda q: q[1])
            return {"round": round(left[0], 3), "az": round(-left[1] if e.get("_mirror") else left[1], 3)}
        r = float(np.mean([p[0] for p in pts]))
        a = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians([p[1] for p in pts]))),
                                        np.mean(np.cos(np.radians([p[1] for p in pts]))))))
        return {"round": round(r, 3), "az": round(a, 3)}

    @staticmethod
    def _arc_weight(inst, ths, arc, ramp=20.0):
        """1 on the sewn part of the rim (`rim_arc`: [from, to] az of the piece's last round, degrees), 0 on the
        free part, a short smooth ramp between (the fabric bends where the seam ends)."""
        if not arc:
            return np.ones_like(ths)
        a0, a1 = float(arc[0]), float(arc[1])
        az = np.asarray(inst.az_of_theta(ths), float)
        mid = (a0 + a1) / 2
        half = ((a1 - a0) % 360) / 2 if a1 != a0 else 180.0
        d = np.abs((az - mid + 180) % 360 - 180) - half          # <0 inside the arc
        return np.clip(1 - d / ramp, 0.0, 1.0) ** 2 * (3 - 2 * np.clip(1 - d / ramp, 0.0, 1.0))

    def _seat_rim(self, inst, parent, nP, mode="mid", arc=None):
        """Seat an open rim on the parent. 'mid' (default): between the median and the farthest rim point (a round
        opening on a gently curved parent). 'curve': the median only — a wide flattened edge sewn following a
        strongly curved parent (a big cat ear on a round head); `conform` then lays the edge on the surface."""
        ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        if arc:                                  # only the sewn part of the rim sits on the parent
            ths = ths[self._arc_weight(inst, ths, arc) > 0.99]
        t = np.full_like(ths, float(inst.p.N))
        for _ in range(4):
            rim = inst.base(t, ths, with_corr=False)
            sd, _, _ = parent.signed_distance(rim)
            shift = float(np.median(sd)) if mode == "curve" else 0.5 * (np.median(sd) + np.max(sd))
            inst.origin = inst.origin - nP * shift
            if abs(shift) < 0.05:
                break

    def _drowned(self, inst, parent, pressed):
        """Whether a shallow stuffed cup (a muzzle, a cheek) seated by its rim and `pressed` in has its front under the
        parent's surface. Sewn on where the face slopes away under it, a cup that points forward goes in with its upper
        half: the face showed through the middle of the muzzle and left two ragged tufts of it. Its seam follows the
        curve of the face then ('curve')."""
        p = inst.p
        if (inst.app is not None or p.stuff == "none" or float(np.ptp(p.zb)) > 1.3 * p.max_radius()
                or p.max_radius() > 0.6 * parent.p.max_radius()):
            return False
        T, TH = np.meshgrid(np.linspace(0.0, 0.5 * p.M, 7), np.linspace(0, 2 * np.pi, 48, endpoint=False), indexing="ij")
        sd, _, _ = parent.signed_distance(inst.base(T, TH).reshape(-1, 3) + pressed)
        return float(np.mean(sd < 0.0)) > 0.05

    def _rim_span(self, inst, parent, arc=None):
        """Over how many rounds a flared rim (a soft muzzle's skirt) is eased onto its parent. Sewn onto a curved
        parent with its axis off the surface's normal, one side of the rim meets the parent early and the other has
        to reach for it: the fabric takes that up over as many rounds as the reach needs at ~0.7 of a round's
        height each (pulled in over the default 1.6 rounds, the far side folded into a lip under the piece), at
        most 45 % of the piece. Read from the piece and its seat alone, so the written pattern gives it too."""
        ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        if arc:
            ths = ths[self._arc_weight(inst, ths, arc) > 0.99]
        rim = inst.base(np.full_like(ths, float(inst.p.N)), ths, with_corr=False)
        sd, _, _ = parent.signed_distance(rim)
        reach = float(np.percentile(sd, 97) - np.percentile(sd, 3))
        return float(np.clip(reach / (0.7 * inst.p.h), 1.6, max(1.6, 0.45 * inst.p.N)))

    def _conform(self, inst, target, t_rim, span, arc=None):
        """Pull the rim of `inst` onto the surface of `target`, blending over `span` rounds (with `arc`, only the
        sewn part of the rim; the rest stays free)."""
        ths = np.linspace(0, 2 * np.pi, 192, endpoint=False)
        t = np.full_like(ths, t_rim)
        rim = inst.base(t, ths, with_corr=True)
        sd, Q, NQ = target.signed_distance(rim)
        # the sewn edge tucks just under the parent's yarn so no lip floats above the seam
        vec = -(sd + 0.25 * inst.p.w)[:, None] * NQ
        if arc:
            vec = vec * self._arc_weight(inst, ths, arc)[:, None]
        inst.corrections.append((t_rim - span, span, ths, vec))
        inst.invalidate()

    def _lift_dips(self, inst, parent):
        """A shallow cup sewn on by its rim (a muzzle, a cheek) on a rounder parent: between the rim and its front its wall
        can dip into the parent, which then shows through it as a slit along the seam. The fabric there lies on the
        parent instead. Only shallow dips between two parts that are outside: a piece pressed into its parent on
        purpose (deeper than a stitch and a half) stays pressed in."""
        p = inst.p
        inst.dips = None
        if inst.app is not None or float(np.ptp(p.zb)) > 1.3 * p.max_radius():
            return
        nt, ng = max(12, int(4 * p.M)), 96
        tg = np.linspace(0.0, float(p.M), nt)
        T, TH = np.meshgrid(tg, np.linspace(0, 2 * np.pi, ng, endpoint=False), indexing="ij")
        P = inst.base(T, TH)
        sd, _, NQ = parent.signed_distance(P.reshape(-1, 3))
        sd, NQ = sd.reshape(nt, ng), NQ.reshape(nt, ng, 3)
        rim = np.clip((p.M - tg) / 0.9, 0.0, 1.0)[:, None]
        need = np.maximum(rim * 0.55 * p.thick - (1.0 - rim) * 0.25 * p.w - sd, 0.0)
        far = need.max(axis=0)
        front = sd[: max(2, nt // 3)].min(axis=0) > 0.0
        ok = front * (far > 0.15) * (1.0 - _smooth01((far / p.w - 1.0) / 0.5))
        if not ok.any():
            return
        need = need * ok
        # (eased over the neighbouring stitches, or the lifted part ends in a step)
        for k in (np.roll(need, 1, 1), np.roll(need, -1, 1)):
            need = np.maximum(need, 0.6 * k)
        # (not a `push`: that is what tells a garment from the stuffed pieces it is laid over)
        inst.dips = (tg, ng, need[..., None] * NQ)
        inst.invalidate()

    def _join_fit(self, e, pdef, parent, at, j):
        """Where to crochet a piece in so it looks as designed. Joined along a round, a piece can only hinge about
        that round: a leg meant to point forward from the side of a body would point sideways where it was sewn.
        So the join slides along the round (and up to a round up or down) to the place where the piece, hinged
        there, puts its free end and its middle closest to where the sewn design has them. Returns (round, az)."""
        az0 = float(at.get("az", 0.0))
        P0, n0 = parent.point(float(at["round"]), az0)
        d0 = _norm(np.asarray(e.get("dir", n0), float)) if e.get("dir_mode", "world") != "normal" else n0
        L = float(pdef.zb.max() - pdef.zb.min())
        tip0, mid0 = P0 + L * d0, P0 + 0.5 * L * d0
        best = None
        for jj in (j - 1, j, j + 1):
            if jj < 2 or jj > parent.p.N:
                continue
            n = parent.p.counts[jj - 1]
            step = 360.0 / n
            for kk in range(-int(60 / step) - 1, int(60 / step) + 2):
                az = az0 + kk * step / 2
                P, nP = parent.point(jj, az)
                th = parent.theta(az); t = float(jj) - 0.5
                T = _norm(parent.base(np.array([t]), np.array([th + 0.01]))[0]
                          - parent.base(np.array([t]), np.array([th - 0.01]))[0])
                dd = d0 - (d0 @ T) * T
                if np.linalg.norm(dd) < 0.2 or float(_norm(dd) @ nP) < -0.2:
                    continue                 # (would point into the parent)
                dd = _norm(dd)
                cost = (float(np.linalg.norm(P + L * dd - tip0)) + float(np.linalg.norm(P + 0.5 * L * dd - mid0))
                        + 0.5 * float(np.linalg.norm(P - P0)))      # (the base itself should not wander far)
                if best is None or cost < best[0]:
                    best = (cost, jj, az)
        if best is None:
            return j, az0
        return best[1], best[2]

    def _join_conform(self, inst, parent, e, span):
        """A crocheted-in edge lies on the stitches that hold it: the pressed rim is laid along the joined run of the
        parent round, end to end (the fabric near the edge stretches or gathers to the run's length, as it does when
        k parent stitches go through k pairs), its two layers kept apart, tucked just under the parent's yarn."""
        from .nosew import stitch_theta
        jn = e["_join"]
        j, n, s, k = jn["round"], jn["n"], jn["st_start"], jn["k"]
        ws = s - 0.5 + np.linspace(0.0, float(k), 4 * k + 1)
        tj = np.full(len(ws), float(j) - 0.5)
        thj = stitch_theta(j, n, ws)
        run = parent.base(tj, thj)
        run_n = parent.base_normal(tj, thj)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))])
        arc = arc / max(float(arc[-1]), 1e-9)
        ths = np.linspace(0, 2 * np.pi, 192, endpoint=False)
        t_rim = float(inst.p.N)
        rim = inst.base(np.full_like(ths, t_rim), ths, with_corr=True)
        u = _norm(run[-1] - run[0])
        c = rim.mean(0)
        proj = (rim - c) @ u
        f = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-9)
        tgt = np.stack([np.interp(f, arc, run[:, i]) for i in range(3)], -1)
        N = _norm(np.stack([np.interp(f, arc, run_n[:, i]) for i in range(3)], -1))
        off = (rim - c) - proj[:, None] * u                   # across the seam: the two layers
        off = off - np.einsum("ij,ij->i", off, N)[:, None] * N
        tgt = tgt + off - 0.25 * inst.p.w * N
        inst.corrections.append((t_rim - span, span, ths, tgt - rim))
        inst.invalidate()

    def soft_tip(self, inst):
        """The tip of a pointed hat worn by a creature: nothing is in it, so it flops over (soft.py) and the pattern says to
        leave it empty. -> (the middle of the hat where the top of the head is in it, the way up from there, how tall it is
        above that, how wide it is there), mm. None: any other piece - a low cone, a roof, a helmet or a lantern's lid is
        stuffed and stands up."""
        p, worn = inst.p, getattr(inst, "worn", None)
        if worn is None or p.closed or p.stuff != "none" or not pointed(p.counts, p.w, p.h):
            return None
        words = re.split(r"[^a-zа-яё]+", f"{p.id} {p.d.get('name_en', '')} {p.d.get('name_ru', '')}".lower())
        if not any(w in SOFT_HAT_WORDS or w.startswith(SOFT_HAT_STEMS) for w in words):
            return None
        entry = next((e for e in self.entries if e["name"] == worn["parent"]), {})
        on_it = {worn["parent"], *(e["name"] for e in self.entries if e.get("on") == worn["parent"])}
        eyes = any(f.get("on") in on_it and "eye" in f"{f.get('id', '')} {f.get('type', '')}".lower()
                   for f in self.spec.get("face", []))
        if not eyes and "on" in entry and "head" not in str(worn["parent"]).lower():
            return None
        th = np.arange(24) * np.pi / 12
        rings = inst.base(*np.meshgrid(np.linspace(0.0, float(p.M), 60), th, indexing="ij"))
        mid = rings.mean(axis=1)
        ax = _norm(mid[0] - mid[-1]) if not p.bend else -worn["axis"]
        up, wide = (mid - mid[-1]) @ ax, np.linalg.norm(rings - mid[:, None], axis=-1).mean(axis=1)
        head = self.inst[worn["parent"]].samples()[0] - mid[-1]
        top = float((head @ ax)[np.linalg.norm(head - (head @ ax)[:, None] * ax, axis=1) < wide.max()].max(initial=0.0))
        order = np.argsort(up)
        tall, width = float(up.max()) - top, 2 * float(np.interp(top, up[order], wide[order]))
        return None if tall < TIP_WIDTHS * width else (mid[-1] + top * ax, ax, tall, width)

    def _avoid(self, inst, parent, P, nP, d, e):
        """Swing a limb away from the pieces it would pass through, keeping its attachment point.

        The limb turns about its seam toward the outward horizontal direction (an arm resting against the belly
        rather than inside it); a little contact is allowed, as stuffed pieces press into each other."""
        others = [o for o in self.inst.values() if o.placed]
        attach = e.get("attach", "end")
        if e.get("avoid_toward") is not None:
            out = _norm(np.array(e["avoid_toward"], float))
        else:
            out = nP - (nP @ WORLD_Y) * WORLD_Y
            out = _norm(out if np.linalg.norm(out) > 1e-3 else nP)
        dd = d.copy()
        tol = -float(e.get("contact", 0.3)) * inst.p.max_radius()
        k = 0
        clear = False
        limited = False
        worst = 0.0
        max_turn = np.radians(float(e.get("max_turn", 90)))
        for k in range(25):
            Pts, _, T = inst.samples(per_round=2, per_stitch=0.7)
            far = Pts[T < 0.55 * inst.p.M] if attach == "end" else Pts[T > 0.45 * inst.p.M]  # the free half
            worst = min(min(o.penetration(far).min(), 0.0) for o in others)
            if worst > tol:
                clear = True
                break
            nxt = _norm(dd + 0.06 * out)
            if np.arccos(np.clip(nxt @ _norm(d), -1, 1)) > max_turn:
                limited = True
                break
            dd = nxt
            self._frame(inst, dd, e)
            self._seat(inst, parent, P, nP, e)
        inst.avoid_dir = [float(x) for x in dd]
        inst.avoid_turn = float(np.degrees(np.arccos(np.clip(dd @ _norm(d), -1, 1))))
        if not clear:
            why = f"max_turn {np.degrees(max_turn):.0f} deg reached" if limited else "after turning away"
            self.flags.append(f"{inst.name}: presses {-worst:.1f} mm into other pieces ({why}; avoid)")
        elif k:
            ang = np.degrees(np.arccos(np.clip(dd @ _norm(d), -1, 1)))
            self.flags.append(f"{inst.name}: turned {ang:.0f} deg away from other pieces (avoid)")

    # colours ---------------------------------------------------------------------------------------------
    def chart(self, inst: Instance):
        """Colour name of every output stitch, per round (az mirrored for mirrored instances)."""
        p = inst.p
        out = []
        inside = {id(z): _inner_rows(inst, z) for z in p.zones if z.get("inner") and "runs" not in z}
        for i, n in enumerate(p.counts, 1):
            # where stitch k really sits: the stitch columns drift along the spiral (LEAN stitches per round, as
            # drawn by _mesh_piece), so a zone drawn at az 0 must take the stitches that end up at az 0, not the
            # ones that started there - otherwise blazes and patches slide sideways off the face as rounds go on
            th = 2 * np.pi * (np.arange(n) + 0.5 - LEAN * (i - 0.5)) / n
            az = inst.az_of_theta(th)
            az = (az + 180) % 360 - 180
            col = np.array([p.colour] * n, dtype=object)
            side = "R" if inst.mirror or inst.name.endswith("_R") else "L"
            for z in p.zones:
                if "runs" in z:
                    continue
                if z.get("side", side) != side:          # a zone on one copy of a mirrored pair only
                    continue
                r0, r1 = z.get("rounds", [1, p.N])
                zz = z.get("zigzag")
                amp = float(zz.get("amp", 1.0)) if isinstance(zz, dict) else 0.0
                if not (r0 - amp <= i <= r1 + amp):
                    continue
                m = np.ones(n, bool)
                if isinstance(zz, dict) and amp > 0:
                    teeth = max(1.0, float(zz.get("teeth", 6)))
                    phase = float(zz.get("phase", 0.0))
                    edge = str(zz.get("edge", "end"))
                    u = teeth * (az + phase) / 360.0
                    wave = amp * (2.0 * np.abs(2.0 * (u - np.floor(u + 0.5))) - 1.0)
                    lo_r = (r0 + wave) if edge in ("start", "both") else np.full(n, float(r0))
                    hi_r = (r1 + wave) if edge in ("end", "both") else np.full(n, float(r1))
                    m &= (i >= lo_r) & (i <= hi_r)
                if "patch" in z:
                    m &= self._patch_mask(inst, i, n, th, z["patch"])
                if z.get("inner"):
                    m &= inside[id(z)][i - 1]
                if "az" in z:
                    m &= _az_in(az, z["az"])
                if "shape" in z:
                    m &= _in_polygon(i, az, z["shape"])
                for el in (z[k] for k in ("ellipse", "within") if k in z):    # (within = what shows of a face in a hood)
                    (rc, ac), (rr, ar) = el["center"], el["radii"]
                    da = (az - ac + 180) % 360 - 180
                    m &= ((i - rc) / rr) ** 2 + (da / ar) ** 2 <= 1.0
                if "stripes" in z:
                    m &= stripe_mask(z["stripes"], i, az, p.N)
                if "spots" in z:
                    m &= spot_mask(z["spots"], i, az)
                if "colour" in z:
                    col[m] = z["colour"]
            # a written multi-colour round: colour runs in working order from the round-start marker (what a
            # pattern says: "2 sc in orange, 15 sc in white, ..."); a tube is worked toward decreasing theta, a
            # flat applique is seen from its right side. `side` limits it to one copy of a mirrored pair.
            side = "R" if inst.mirror or inst.name.endswith("_R") else "L"
            for z in p.zones:
                if "runs" not in z or int(z.get("round", 0)) != i or z.get("side", side) != side:
                    continue
                seq = [c for c, k in z["runs"] for _ in range(int(k))]
                if len(seq) != n:
                    raise ValueError(f"{p.id} R{i}: colour runs make {len(seq)} stitches, the round has {n}")
                col = np.array(seq if inst.app is not None else seq[::-1], dtype=object)
            out.append(list(col))
        return out

    # patches: colour zones placed by millimetres on the surface -------------------------------------------
    def _patch_anchor(self, inst, pz, flip):
        """World centre and normal of a patch, and whether it lies on the toy's left. `flip` = evaluate the
        mirror image (the right-hand copy of a pair, or the second half of a `mirror: true` patch)."""
        if "eye" in pz:
            from .coats import eye_items, eye_place
            want = str(pz["eye"]).upper()[:1]
            if flip:
                want = "R" if want == "L" else "L"
            for f in eye_items(self.spec):
                at, on = eye_place(f), f["on"]
                a = float(at.get("az", 0.0))
                cands = [("L" if a >= 0 else "R", a, None)]
                if f.get("mirror"):
                    cands.append(("R" if a >= 0 else "L", -a, "R"))
                for sd, az, pair_side in cands:
                    if sd != want:
                        continue
                    if on in self.pairs or on + "_L" in self.inst:
                        return self.inst[self._side(on, pair_side or "L")].point(at["round"], a)
                    return self.inst[self._side(on, None)].point(at["round"], az)
            raise ValueError(f"patch: no {want} eye on this toy")
        at = pz.get("at", {})
        rnd, az = at.get("round", "end"), float(at.get("az", 0.0))
        on = pz.get("on")
        if on is None or on == inst.p.id or on == inst.name:
            host = inst
            if flip and not inst.mirror:            # a `mirror: true` patch on an unpaired piece
                az = -az
        elif on in self.pairs or on + "_L" in self.inst:
            sd = str(pz.get("anchor_side", "L")).upper()[:1]
            if flip:
                sd = "R" if sd == "L" else "L"
            host = self.inst[self._side(on, sd)]
        else:
            host = self.inst[self._side(on, None)]
            if flip:
                az = -az
        return host.point(rnd, az)

    def patch_frame(self, inst, pz, flip=False):
        """Centre (offset included), normal, 'out' and 'up' tangent directions and the side sign of a patch."""
        c, nrm = self._patch_anchor(inst, pz, flip)
        nrm = _norm(nrm)
        up = WORLD_Y - (WORLD_Y @ nrm) * nrm
        if np.linalg.norm(up) < 0.35:
            up = WORLD_Z - (WORLD_Z @ nrm) * nrm
        up = _norm(up)
        side_v = _norm(np.cross(up, nrm))       # toward +X for a surface facing front
        sgn = 1.0 if c[0] > 1.0 else (-1.0 if c[0] < -1.0 else (-1.0 if flip else 1.0))
        if side_v @ WORLD_X * sgn < 0:
            side_v = -side_v
        off = pz.get("offset_mm", [0.0, 0.0])
        c = c + float(off[0]) * side_v + float(off[1]) * up
        return c, nrm, side_v, up, sgn

    def _patch_mask(self, inst, i, n, th, pz):
        """Stitches of round i inside a patch: an ellipse (`size_mm` [width, height] or a diameter) lying on the
        surface around an anchor - (round, az) on this or another piece (`on`), or an eye (`eye`: "L"/"R") -
        moved by `offset_mm` [out, up] (out = away from the toy's middle line, up = the toy's up along the
        surface; toward the toy's front on top of the head), turned by `rotate` (deg, counter-clockwise as seen
        from outside), with an irregular edge `wobble` (0..0.5, seeded by `seed`: a real coat patch). It covers
        every piece it reaches (each piece names it in its own `colours`; `exact: true` keeps it on its own side
        of the toy on a mirrored pair); `mirror: true` adds the mirror image; `anchor_side` "R" anchors it on the
        right-hand copy of a mirrored `on` piece.
        The pattern lists the stitches it takes, round by round, like any colour zone."""
        out = np.zeros(n, bool)
        P = N = None
        # `exact`: the patch is where its anchor says on every piece it reaches (a spot on one side of the toy);
        # otherwise the right-hand copy of a pair gets the mirror image, like any zone
        own = bool(inst.mirror) and not pz.get("exact")
        for flip in ((False, True) if pz.get("mirror") else (False,)):
            flip = flip != own
            c, nrm, side_v, up, sgn = self.patch_frame(inst, pz, flip)
            size = pz.get("size_mm", 10.0)
            w, h = (float(size), float(size)) if np.isscalar(size) else (float(size[0]), float(size[1]))
            if P is None:
                T = np.full(n, i - 0.5)
                P = inst.base(T, np.asarray(th, float))
                # (the side the piece was worked to face: where a head sunk in it bends the last rounds outward,
                # a round of them faced down and stayed out of the patch)
                N = inst.base_normal(T, np.asarray(th, float), with_corr=False)
            d = P - c
            du, dv, dn = d @ side_v, d @ up, d @ nrm
            rot = np.radians(float(pz.get("rotate", 0.0))) * (-1 if sgn < 0 else 1)
            cu, sv = np.cos(rot), np.sin(rot)
            x = (cu * du + sv * dv) / (w / 2)
            y = (-sv * du + cu * dv) / (h / 2)
            rr = np.hypot(x, y)
            wob = float(pz.get("wobble", 0.0))
            if wob:
                rng = np.random.default_rng(int(pz.get("seed", 1)))
                ph = rng.uniform(0, 2 * np.pi, 3)
                phi = np.arctan2(y, x)
                rr = rr / (1 + wob * (0.55 * np.sin(2 * phi + ph[0]) + 0.3 * np.sin(3 * phi + ph[1])
                                      + 0.15 * np.sin(5 * phi + ph[2])))
            near = np.abs(dn) <= 0.5 * max(w, h) + 4.0
            out |= (rr <= 1.0) & near & ((N @ nrm) > 0.0)
        if out.any() and not pz.get("hidden"):
            # stitches covered by another piece (the head under a sewn-on muzzle) stay in the main colour: nobody
            # sees them, and the crocheter is spared the colour changes (`hidden: true` paints them anyway)
            k = np.nonzero(out)[0]
            hidden = np.zeros(n, bool)
            for other in self.inst.values():
                if other is inst or other.app is not None or not getattr(other, "placed", True):
                    continue
                try:
                    under = other.penetration(P[k]) < -1.0
                    if under.any() and not other.p.closed and other.p.stuff == "none":
                        # cloth hides what it lies over: a collar that stands out from the neck has the whole body
                        # behind its wrong side, 20 mm below it
                        u = other.signed_distance(P[k])[1] - P[k]
                        under &= np.einsum("ij,ij->i", u, N[k]) >= 0.7 * np.linalg.norm(u, axis=1)
                except Exception:      # noqa: BLE001 - a piece without a usable surface hides nothing
                    continue
                hidden[k[under]] = True
            if hidden.any():
                # ... from either end of a run only: a hole in it is two more colour changes
                seen = np.nonzero(out & ~hidden)[0]
                keep = np.zeros(n, bool)
                for a, b in zip(seen, np.roll(seen, -1)):
                    between = np.arange(a, a + (b - a) % n + 1) % n if a != b else np.array([a])
                    keep[between if out[between].all() else [a, b]] = True
                out = keep
        return out

    # mesh ------------------------------------------------------------------------------------------------
    def yarn_of(self, p):
        """The kind of yarn (yarns.KINDS) the piece `p` is crocheted from: its own `fibre`, or the toy's."""
        kind = str((getattr(p, "d", None) or {}).get("fibre") or "").casefold()
        return kind if kind in yarns.KINDS else yarns.toy_yarn(self.yarn)

    def _strand_yarn(self, name=None):
        """The yarn of a cord, a flat strip or a strap (entry `name`): the toy's or its part's own `fibre`. A single
        chain shows no pile and no curls: in a yarn that has them it is drawn as a fluffy strand."""
        pid = next((e["part"] for e in self.entries if e.get("name", e["part"]) == name), name)
        kind = str((self.cords.get(pid) or self.flats.get(pid) or {}).get("fibre") or "").casefold()
        kind = kind if kind in yarns.KINDS else yarns.toy_yarn(self.yarn)
        return {"plush": "wool", "teddy": "mohair", "fur": "mohair"}.get(kind, kind)

    def _build(self, ku, kv, relief, chenille=None):
        self.dimples = []
        parts = []
        for name, inst in self.inst.items():
            kind = self.yarn_of(inst.p) if chenille is None else ("plush" if chenille else "cotton")
            parts.append(self._mesh_piece(inst, ku, kv, relief, kind))
        loose = copy.deepcopy(self.cord_meshes) + copy.deepcopy(self.flat_meshes)
        if chenille is None:
            for m in loose:
                if m["mat"] == MAT["yarn"]:
                    m["yarn"] = self._strand_yarn(m["name"].split("@")[-1])
        parts.extend(loose)
        parts.extend(self._knot_wraps(parts))
        parts.extend(self._wing_ribs())
        self._recess_appliques(parts)
        self._press_loops(parts)
        self._seam_pinch(parts)
        self._face(parts)
        for inst in self.inst.values():
            parts.extend(self._loop_stitches(inst, parts))
        by_name = {m["name"]: m for m in parts}
        patch_names = {e.get("name") for e in self.entries if e.get("applique")} \
            | {e.get("name_r") for e in self.entries if e.get("applique")}
        for entry_d in self.dimples:
            name, c, n_eye, rad, depth = entry_d[:5]
            sculpt_cheek = entry_d[5] if len(entry_d) > 5 else False
            # a safety eye's washer (or needle-sculpted eye indentation `sculpt_mm`) pulls the fabric in around the eye
            m = by_name[name]
            dv = m["V"] - c
            d = np.linalg.norm(dv, axis=1)
            w = np.exp(-(d / rad) ** 2 * 1.5)
            # The washer compresses raised loops as well as pulling the
            # fabric into a socket. Don't let a yarn crown cut into a bead.
            near, soft = (.40, .53) if m.get("chenille") else (.74, .38)
            pressure = .95 * (1. - _smooth01((d / rad - near) / soft))
            shift = m["ROFF"] * pressure[:, None]
            m["V"] = m["V"] - shift
            m["ROFF"] = m["ROFF"] - shift
            m["AMP"] = m["AMP"] * (1. - pressure)
            m["V"] = m["V"] - n_eye * (depth * w)[:, None]
            # patches sewn flat over the socket (a penguin's face mask, a dog's eye patch) are pulled in with the
            # fabric under them, and the eye sits ON the patch: left where they were, the patch closed over a sunk
            # eye like a lid and the eye tore through it
            cover = 0.0
            for m2 in parts:
                i2 = m2.get("inst")
                if i2 is None or i2.app is None or getattr(i2.app[0], "name", None) != name or "ROFF" not in m2 \
                        or m2.get("name") not in patch_names:
                    continue
                dv2 = m2["V"] - c
                d2 = np.linalg.norm(dv2, axis=1)
                if not (d2 < rad).any():
                    continue
                near = d2 < 0.75 * rad
                if near.any():
                    cover = max(cover, float(np.percentile(dv2[near] @ n_eye, 90)) - float(np.percentile(dv[d < 0.75 * rad] @ n_eye, 90)) if (d < 0.75 * rad).any() else 0.0)
                m2["V"] = m2["V"] - n_eye * (depth * np.exp(-(d2 / rad) ** 2 * 1.5))[:, None]
            if cover > 0.3:
                for m3 in parts:
                    fi = m3.get("face_item") or {}
                    if fi.get("type") == "safety_eye" and fi.get("on") == name.split("@")[0] \
                            and float(np.linalg.norm(m3["V"].mean(0) - c)) < rad:
                        m3["V"] = m3["V"] + n_eye * min(cover, 4.0)
            if sculpt_cheek and depth > 1.5:
                # real needle sculpting (утяжка) slightly puffs the lower cheek just below/outside the socket
                ring = np.exp(-((d - rad * 1.35) / (rad * 0.55)) ** 2) * np.clip(-(dv[:, 1]) / max(rad, 1e-6), 0.0, 1.0)
                m["V"] = m["V"] + n_eye * (0.28 * depth * ring)[:, None]
        self._seam_shading(parts)
        self._patch_shading(parts)
        self._eye_shading(parts)
        for m in parts:
            m["N"] = vertex_normals(m["V"], m["F"])
            if "ROFF" in m and "NB" not in m:
                # the surface under the stitch relief (dimples, insets included): the renderer lights it with the
                # relief of every stitch drawn per pixel (render.py), sharper than the mesh can carry
                m["NB"] = vertex_normals(m["V"] - m["ROFF"], m["F"])
            ff = getattr(m.get("inst"), "fold_from", None)
            if ff is not None and "ROW" in m and len(m["ROW"]) == len(m["V"]):
                # a folded cuff's turned-up rounds show their other side, from the fold on: the surface there looks the
                # other way (left as worked, its normals looked INTO the hat and the cuff was lit as a dark glossy band)
                turned = np.asarray(m["ROW"]) > ff - 0.5
                for k in ("N", "NB"):
                    if k in m:
                        m[k] = np.where(turned[:, None], -m[k], m[k])
        parts.extend(self._fluff_all(parts))
        # warn when two draped appliques sit on top of each other on the same parent (duplicate piece / Z-fighting)
        draped = [e for e in self.entries if e.get("applique") and e.get("drape") and e.get("name") in self.inst]
        for i in range(len(draped)):
            for j in range(i + 1, len(draped)):
                a, b = draped[i], draped[j]
                if a.get("on") == b.get("on"):
                    ra = (a.get("at") or {}).get("round", 0)
                    rb = (b.get("at") or {}).get("round", 0)
                    aa = float((a.get("at") or {}).get("az", 0.0))
                    ab = float((b.get("at") or {}).get("az", 0.0))
                    daz = abs((aa - ab + 180.0) % 360.0 - 180.0)
                    if isinstance(ra, (int, float)) and isinstance(rb, (int, float)) and abs(float(ra) - float(rb)) < 4.0 and daz < 20.0:
                        self.flags.append(
                            f"{a['name']} and {b['name']}: two draped appliques overlap at the same spot on {a['on']} "
                            f"(causes Z-fighting); remove the duplicate and edit the existing one"
                        )
        # geometric sanity guards: detached seams, buried accessories/garments, and hovering worn hats
        part_by_name = {m["name"]: m for m in parts if m.get("inst") is not None}
        kd_cache = {}
        def _kd_of(nm):
            if nm not in kd_cache:
                kd_cache[nm] = cKDTree(part_by_name[nm]["V"][::2])
            return kd_cache[nm]
        acc_words = ("bandana", "scarf", "bib", "bow", "pocket", "collar", "tie", "wing", "skirt", "dress", "cape")
        lies_across = {e.get("name"): e.get("on") for e in self.entries if e.get("across")}
        sewn_on = {e.get("name"): e.get("on") for e in self.entries}
        for e in self.entries:
            nm = e.get("name")
            par_nm = e.get("on")
            if not nm or not par_nm or nm not in part_by_name or par_nm not in part_by_name:
                continue
            m = part_by_name[nm]
            inst = m["inst"]
            V_sample = m["V"][::max(1, len(m["V"]) // 400)]
            # 1) Detached/floating attached piece
            if not e.get("applique") and not e.get("around") and not e.get("wear"):
                d_min = _attachment_gap(_kd_of(par_nm), m["V"], V_sample)
                if d_min is not None:
                    self.flags.append(
                        f"{nm}: floats {d_min:.1f} mm away from {par_nm} (detached seam — check at / dir / sink / bend)"
                    )
            # 2) Hovering worn hat crown (a pointed hat's tip stands as high over the head as it is worked)
            if e.get("wear") and not pointed(inst.p.counts, inst.p.w, inst.p.h):
                par_inst = self.inst[par_nm]
                crown_pt = inst.base(np.array([0.0]), np.array([0.0]))
                sd_c = float(par_inst.signed_distance(crown_pt)[0][0])
                # (a domed beanie stands a little off the crown: the air under its top is part of its shape; a hat with a
                # brim keeps that shape - on a flat or a narrow head it stands on its brim, as high as it is deep)
                brim = brim_round(inst.p.counts, [q.loop for q in inst.p.rounds])
                deep = 0.0 if brim is None else abs(float(inst.p.z_t(brim)) - float(inst.p.z_t(0.0))) + inst.p.h
                if sd_c > max(10.0, 0.6 * par_inst.p.max_radius(), deep):
                    self.flags.append(
                        f"{nm}: worn hat crown hovers {sd_c:.0f} mm above {par_nm} "
                        f"(move at closer to top round or widen hat counts)"
                    )
            # 3) Buried accessory / garment inside another solid piece (e.g., bandana buried inside head)
            if e.get("applique") or e.get("around") or any(w in nm.lower() for w in acc_words):
                for other_nm, other_inst in self.inst.items():
                    if other_nm in (nm, par_nm) or other_inst.app is not None or other_inst.p.stuff == "none":
                        continue
                    if getattr(inst, "fall", None) is not None and other_nm == sewn_on.get(par_nm):
                        continue                # (a sleeve goes into the shoulder with its arm, which lies against the body)
                    # penetration(): only points behind that piece's surface and near it count (a raw signed
                    # distance calls everything on the far side of a small arm "inside" it)
                    # (nor does what lies past an open end: a flower on the head is not in the body under it)
                    buried = float(((other_inst.penetration(V_sample) < -0.8) & ~other_inst.past_end(V_sample)).mean())
                    # (a backpack lies on a kerchief's triangle on the same back: its corners are seen beside it)
                    under = e.get("applique") and lies_across.get(other_nm) == par_nm
                    if buried > (0.75 if under else 0.38):
                        self.flags.append(
                            f"{nm}: {buried * 100:.0f}% buried inside {other_nm} (hidden! Move at away from {other_nm}; "
                            f"on a horizontal body place a chest bandana near the front pole / lower chest az 180)"
                        )
                        break
        # ground the toy; say so when something other than the body (and its feet) holds it up.
        # Loose yarn (fringe strands, chain cords) never holds a toy up: it lies on the floor.
        cords = self._cord_parts(parts)
        loose = [m for m in parts if m["name"].startswith("fringe@") or any(m is c for c in cords)]
        solid = [m for m in parts if not any(m is l for l in loose)]
        ymin = min(m["V"][:, 1].min() for m in solid)
        for m in loose:
            m["V"][:, 1] = np.maximum(m["V"][:, 1], ymin + 0.6)
        lowest = min(solid, key=lambda m: m["V"][:, 1].min())
        root = parts[0]
        lift = root["V"][:, 1].min() - ymin
        support = ("leg", "foot", "feet", "paw", "thigh", "haunch", "sole", "base")
        # (a swing's seat hangs from its rope with the toy on it: it is meant to be the lowest)
        hung = {e.get("on") for e in self.entries if e.get("to")}
        # (a rattle's wooden ring carries the head sewn on it)
        ring = lowest["mat"] in (MAT["wood"], MAT["metal"])
        # (a lying toy rests on the cloth it wears, as thick as that is)
        cloth = lowest.get("inst")
        worn = cloth is not None and any(e["name"] == lowest["name"] and e.get("around") for e in self.entries)
        if lift > 3.0 + (cloth.p.thick if worn else 0.0) and lowest["name"] not in hung and not ring \
                and not any(k in lowest["name"].lower() for k in support):
            self.flags.append(f"ground: the toy rests on {lowest['name']}; the {root['name']} is {lift:.0f} mm above the floor")
        root_inst = root.get("inst")
        if root_inst is not None and abs(float(root_inst.R[:, 2] @ WORLD_Y)) < 0.5 and lift <= 3.0:
            # On a horizontal/quadruped body resting on its belly, flag legs/paws stuck high on the flanks
            # that never reach the floor (classic "potato with vestigial nubs" failure mode).
            for m in solid[1:]:
                nm = m["name"].lower()
                if any(k in nm for k in ("leg", "foot", "feet", "paw")) and "@" not in nm:
                    gap = float(m["V"][:, 1].min() - ymin)
                    if gap > 12.0:
                        self.flags.append(
                            f"ground: {m['name']} hangs {gap:.0f} mm above the floor on horizontal {root['name']} "
                            f"(floating flank nub); attach lower on the underside (az 135..160) and lengthen rounds"
                        )
                        break
        self._check_garments_ears(parts, ymin)
        self._check_feet_pompoms()
        for m in parts:
            m["V"][:, 1] -= ymin
        self.ground_shift = -ymin
        return parts

    FOOT_WORDS = ("foot", "feet", "paw", "flipper_foot", "webbed")

    # fluff: a brushed (or boucle) halo over a piece --------------------------------------------------------
    def _fluff_all(self, parts):
        """Halo meshes for every piece with a `fluff` key (see _fluff)."""
        out = []
        keep_clear, over_face = [], []
        for m in parts:
            fi = m.get("face_item") or {}
            if fi.get("type") in ("safety_eye", "eye", "safety_nose") or (
                    fi.get("type") in ("satin", "stitch", "felt")
                    and str(fi.get("id") or fi.get("role") or "").startswith(
                        ("eye", "nose", "mouth", "smile", "line", "tongue", "nostril", "lid", "brow", "white"))):
                keep_clear.append(m["V"][:: max(1, len(m["V"]) // 300)])
                # (and the room in front of it: a long hair passes some way over the fabric)
                ahead = _norm(np.asarray(m["N"], float).mean(axis=0) + 1e-9)
                over_face += [keep_clear[-1] + LOCK["CLEAR"] * k * ahead for k in range(LOCK["AHEAD"])]
        clear = cKDTree(np.vstack(keep_clear)) if keep_clear else None
        self._fluff_face = cKDTree(np.vstack(over_face)) if over_face else None
        # the coat is combed back from the nose (or the front of the head when it has none)
        nose = [m["V"].mean(axis=0) for m in parts
                if (m.get("face_item") or {}).get("type") == "safety_nose"
                or str((m.get("face_item") or {}).get("id") or "").startswith("nose")]
        if nose:
            self._fluff_origin = nose[0]
        else:
            allv = np.vstack([m["V"] for m in parts if m.get("mat", 0) == MAT["yarn"]])
            self._fluff_origin = allv[np.argmax(allv[:, 2] + 0.3 * allv[:, 1])]
        pieces = [m for m in parts if m.get("inst") is not None and "ROFF" in m]
        for i, m in enumerate(parts):
            inst = m.get("inst")
            if inst is None or "C" not in m or m.get("mat", 0) != MAT["yarn"] or not m["name"] == inst.name:
                continue
            fl, all_over = inst.p.d.get("fluff"), YARN_COAT.get(m.get("yarn"))
            if fl and not isinstance(fl, dict):
                fl = {"amount": float(fl)}
            coats = [(fl or all_over, None)]
            if fl and ("only" in fl or "rounds" in fl):
                # a pile on some of its stitches; the others keep what the toy's own yarn gives them
                m["PILE"] = self._pile_stitches(m, fl)
                coats = [(fl, m["PILE"]), (all_over, ~m["PILE"])]
            over = [q["V"] for q in pieces if q is not m]
            over = cKDTree(np.vstack(over)) if over else None
            capped = self._under_hats(inst, m["V"])
            for fl, where in coats:
                if not fl:
                    continue
                here = ~capped if where is None else where & ~capped
                grown = m if here.all() else dict(m, F=m["F"][here[m["F"]].all(axis=1)])
                if not len(grown["F"]):
                    continue
                coat = (self._curls if fl.get("curl") else self._fluff)(grown, fl, clear, seed=i, over=over)
                if coat is not None:
                    if where is None:
                        m["yarn"] = coat["yarn"]          # (the fabric under it is seen only between the hairs)
                    out.append(coat)
        return out

    def _under_hats(self, inst, V):
        """Which points of a piece are in a hat that is worn on it: its hair lies flat there (a lion's mane stood out through
        the back of a witch hat, where the cone leaves the head)."""
        under = np.zeros(len(V), bool)
        for o in self.inst.values():
            if (getattr(o, "worn", None) or {}).get("parent") == inst.name:
                under |= np.isfinite(o.penetration(V))
        return under

    def _pile_stitches(self, m, fl):
        """Which vertices of a piece's mesh are of the stitches a pile grows on: those worked in one of the colours
        `only`, those of the rounds `rounds` [first, last], or both."""
        there = np.ones(len(m["V"]), bool)
        if "only" in fl:
            names = [fl["only"]] if isinstance(fl["only"], str) else list(fl["only"])
            want = np.array([self.colours[c] for c in names if c in self.colours], float).reshape(-1, 3)
            own = np.asarray(m.get("CB", m["C"]), float)
            there &= (np.abs(own[:, None] - want[None]).max(axis=2) < 0.004).any(axis=1)
        if "rounds" in fl:
            first, last = (float(r) for r in fl["rounds"])
            there &= (m["T"] >= first - 1.0) & (m["T"] <= last)
        return there

    def _curls(self, m, fl, clear, seed=0, over=None):
        """The fabric of a boucle / teddy yarn (`fibre`: "teddy", or `fluff` with `curl`: a poodle, a bichon, a lamb):
        nothing but plump little curls lying every way, close enough that no stitch shows between them."""
        a = float(np.clip(fl.get("amount", 0.7), 0.0, 1.0))
        if a <= 0:
            return None
        th = float(self.yarn.get("thickness_mm", 0.45 * float(self.yarn.get("stitch_mm", 4.0))))
        R = CURL["RING"] * float(fl.get("length_mm", 2.0 * th)) / 2.0
        rng = np.random.default_rng(1000 + seed)
        gap = CURL["GAP"] * R / float(fl.get("density", 1.0)) ** 0.5 / (0.55 + 0.45 * a)
        P, N, C = _scatter(m["V"], m.get("NB", m["N"]), m["C"], m["F"], gap, rng)
        if over is not None and len(P):
            free = ~_covered(P, N, over, 2.5 * R)         # (none under a sewn-on patch: they would grow through it)
            P, N, C = P[free], N[free], C[free]
        size = R * rng.uniform(0.78, 1.22, len(P))
        if clear is not None and len(P):
            # (smaller ones close to an eye or the mouth, and none that would reach over it)
            near = clear.query(P, k=1)[0]
            size = size * np.clip(near / (4.0 * R), 0.5, 1.0)
            free = near > CURL["CLEAR"] * size
            P, N, C, size = P[free], N[free], C[free], size[free]
        n = len(P)
        if n < 4:
            return None
        # a curl is one and a bit turns of a thin strand, closing in on itself, in a plane of its own
        way = _norm(rng.normal(0, 1, (n, 3)) + 0.35 * N)
        e1 = _norm(np.cross(way, np.where(np.abs(way[:, :1]) < 0.9, WORLD_X, WORLD_Y)))
        e2 = np.cross(way, e1)
        t = np.linspace(0.0, 1.0, CURL["NODES"])
        turn = 2 * np.pi * CURL["TURNS"] * t[None, :] + rng.uniform(0, 2 * np.pi, (n, 1))
        r = (1.0 - 0.42 * t)[None, :] * size[:, None]
        path = (e1[:, None] * np.cos(turn)[..., None] + e2[:, None] * np.sin(turn)[..., None]) * r[..., None]
        path = path + way[:, None] * (CURL["RISE"] * size[:, None] * (t - 0.5)[None, :])[..., None]
        mid = P + N * (size * CURL["OUT"] * rng.uniform(0.75, 1.25, n))[:, None]
        path = path + mid[:, None]
        # down between the others a curl is in their shade, on top of them it is in the light
        up = np.einsum("ijk,ik->ij", path - P[:, None], N) / (2.0 * R)
        tone = np.interp(up, [0.0, 0.55, 1.0], [CURL["DARK"], 0.96, CURL["LIGHT"]]) * rng.normal(1.0, 0.05, (n, 1))
        col = np.clip(C[:, None] * tone[..., None], 0.0, 1.0)
        plump = np.sqrt(np.maximum(1.0 - np.abs(2 * t - 1) ** 4, 0.02))                       # (its ends are round)
        out = fibre_tubes(path, CURL["THICK"] * R * plump, N, col, sides=5, round=CURL["ROUND"],
                          frame=(_norm(path - mid[:, None]), np.repeat(way[:, None], len(t), axis=1)))
        out.update(name=f"fringe@{m['name']}~fluff", fluff=True, yarn="teddy", H=np.full(len(out["V"]), LOOSE + 1.0))
        return out

    def _fluff(self, m, fl, clear, seed=0, over=None):
        """A piece brushed after crocheting (`fluff`: amount 0..1, or {amount, length_mm, curl 0..1, droop 0..1,
        lift 0..1, comb "back" | "down" | "tip" | "point", density, fibre}), or crocheted from fur yarn:
        a slicker brush pulls fibres out of acrylic / wool yarn into a soft halo that hides the stitches - the
        fluffy coat of a Pomeranian, a Persian, a Samoyed or an Angora rabbit. (`curl` > 0 = a boucle yarn's little
        curls instead: _curls.) Fibres root in the fabric, take the colour of the stitch they grow
        from (a brushed tabby keeps its stripes), stand out along the surface and droop a little; they stay off the
        eyes, nose and mouth and are shorter round them.
        A strand of fur yarn worked into some of its stitches (`only`, `rounds`: _pile_stitches) makes a lion's mane or
        the tuft of a tail; `tips` (a colour) is what its hairs end in, `spiky` 0..1 rolls them to points (the spines
        of a hedgehog); `locks` 0..1 gathers long hair into locks that hang down the piece (_locks); comb "crown" lets it
        fall from the top of the head all round, over the forehead too, trimmed over the eyes (a Highland's fringe)."""
        a = float(np.clip(fl.get("amount", 0.7), 0.0, 1.0))
        if a <= 0:
            return None
        droop = float(np.clip(fl.get("droop", 0.35), 0.0, 1.0))
        th = float(self.yarn.get("thickness_mm", 0.45 * float(self.yarn.get("stitch_mm", 4.0))))
        L0 = float(fl.get("length_mm", (2.2 + 3.4 * a) * th))              # fibres 2-6 strands of yarn long
        comb = fl.get("comb", "back")
        rng = np.random.default_rng(1000 + seed)
        V, F, C = m["V"], m["F"], m["C"]
        Nv = m.get("NB", m["N"])
        A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        area = float(A.sum())
        dens = (0.8 + 1.6 * a) * float(fl.get("density", 1.0)) / max(th, 0.5) ** 2
        n = int(min(90000, area * dens))
        if n < 10:
            return None
        tri = rng.choice(len(F), size=n, p=A / area)
        u, v = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        w = 1 - u - v
        f = F[tri]
        P = V[f[:, 0]] * w[:, None] + V[f[:, 1]] * u[:, None] + V[f[:, 2]] * v[:, None]
        Nn = _norm(Nv[f[:, 0]] * w[:, None] + Nv[f[:, 1]] * u[:, None] + Nv[f[:, 2]] * v[:, None])
        col = C[f[:, 0]] * w[:, None] + C[f[:, 1]] * u[:, None] + C[f[:, 2]] * v[:, None]
        L = L0 * rng.uniform(0.55, 1.15, n)
        if over is not None:
            free = ~_covered(P, Nn, over, 2.5 * th)       # (none under a sewn-on patch: they would grow through it)
            P, Nn, col, L, tri = P[free], Nn[free], col[free], L[free], tri[free]
            n = len(P)
            if n < 10:
                return None
        fringe, locks = comb == "crown", float(np.clip(fl.get("locks", 0.0), 0.0, 1.0))
        if clear is not None:
            dist, _ = clear.query(P, k=1)
            # (hair in locks is trimmed one by one where it would hang over an eye: _locks)
            near = np.clip((dist - 0.8) / (6.0 if fringe else (0.6 if locks else 2.2) * L0 + 2.0), 0.0, 1.0)
            keep = near > 0.12
            P, Nn, col, L, near, tri = P[keep], Nn[keep], col[keep], L[keep], near[keep], tri[keep]
            if not fringe:
                L = L * (0.35 + 0.65 * near)      # short fur round the eyes, the nose and the mouth
            n = len(P)
            if n < 10:
                return None
        # direction: combed like an animal's coat - back from the nose and down the body - lifted off the fabric
        # at the root and laid along it toward the tip (fibres standing straight out read as a hedgehog's spines)
        down = np.array([0.0, -1.0, 0.0])
        flow = (P - self._fluff_origin) / max(1.0, float(np.ptp(P[:, 1]) if len(P) else 1.0))
        if comb == "down":      # a long coat parted along the back and falling straight down the sides
            flow = 0.35 * _norm(flow + 1e-9) + down * 2.0
        elif fringe:
            flow = np.tile(down, (n, 1))
        elif comb in ("tip", "point"):   # along the piece to its first round: the brush of a tail, the tuft on an ear
            flow = down * (0.5 * droop) - _uphill(V, F[tri], m["T"])
        else:
            flow = _norm(flow + 1e-9) + down * (0.6 + 0.8 * droop)
        tang = flow - (np.einsum("ij,ij->i", flow, Nn))[:, None] * Nn
        tang = np.where(np.linalg.norm(tang, axis=1, keepdims=True) > 1e-4, _norm(tang + 1e-9), 0.0)
        rnd = _norm(rng.normal(0, 1, (n, 3)))
        rnd = rnd - (np.einsum("ij,ij->i", rnd, Nn))[:, None] * Nn
        tang = _norm(tang + rnd * 0.55 + 1e-9)
        if clear is not None and not fringe:
            # (and it is combed out of the eyes, off the nose and the mouth)
            away = P - clear.data[clear.query(P, k=1)[1]]
            away = away - np.einsum("ij,ij->i", away, Nn)[:, None] * Nn
            tang = _norm(tang + 1.6 * (1.0 - near)[:, None] * _norm(away + 1e-9) + 1e-9)
        lift = float(fl.get("lift", 0.5))           # how far the root stands off the fabric (0 flat .. 1 out)
        S = 4 if not locks else LOCK["STEPS"]       # segments per fibre
        t = np.linspace(0.0, 1.0, S + 1)
        tone = 1.0
        # the fibre leaves the fabric at `lift` and bends over along the comb toward its tip
        bend = (lift * (1.0 - 0.75 * t))[None, :, None]
        dseg = _norm(Nn[:, None, :] * bend + tang[:, None, :] * (1.0 - bend))
        step = (L[:, None] / S)[:, :, None] * dseg
        pts = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(step[:, :-1], axis=1)], axis=1)
        pts = pts + (P - 0.2 * th * Nn)[:, None, :]
        d = _norm(pts[:, -1] - pts[:, 0] + 1e-9)
        ref = np.where(np.abs(d[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        e1 = _norm(np.cross(d, ref))
        e2 = np.cross(d, e1)
        ph = rng.uniform(0, 2 * np.pi, n)
        wav = 0.10 * L[:, None] * np.sin(np.pi * t[None, :] * 1.3 + ph[:, None])
        pts = pts + e1[:, None, :] * (wav * t[None, :])[:, :, None]
        if comb == "point":     # ... twisted together there: every hair runs in to the line straight out of that end
            end = m["T"] < 0.5
            top, way = V[end].mean(axis=0), _norm(Nv[end].sum(axis=0))
            off = (pts - top) - ((pts - top) @ way)[..., None] * way
            pts = pts - off * (0.9 * t ** 0.8)[None, :, None]
        if locks:
            way = flow if clear is None or fringe else flow + 1.6 * (1.0 - near)[:, None] * _norm(away + 1e-9)
            pts, tone, free = self._locks(m, P, Nn, L, way, th, lift, locks, self._fluff_face, rng)
            pts, P, Nn, col, tone = pts[free], P[free], Nn[free], col[free], tone[free]
            n = len(P)
            if n < 10:
                return None
            d = _norm(pts[:, -1] - pts[:, 0] + 1e-9)
            e1 = _norm(np.cross(d, np.where(np.abs(d[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))))
            e2 = np.cross(d, e1)
        # a fibre is a thin three-sided tube, tapering to its tip
        sides = 3
        r = th * 0.075 * float(fl.get("fibre", 1.0)) * (1.0 - 0.7 * t)
        spiky, apart = float(np.clip(fl.get("spiky", 0.0), 0.0, 1.0)), 0.6 * dens ** -0.5
        if spiky:                                   # (one little cone for all the hairs that gather to its point)
            r = np.maximum(r, spiky * 0.55 * apart * (1.0 - t))
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring = (np.cos(ang)[None, None, :, None] * e1[:, None, None, :]
                + np.sin(ang)[None, None, :, None] * e2[:, None, None, :]) * r[None, :, None, None]
        Vf = (pts[:, :, None, :] + ring).reshape(-1, 3)
        Nf = (np.cos(ang)[None, None, :, None] * e1[:, None, None, :] + np.sin(ang)[None, None, :, None]
              * e2[:, None, None, :])
        Nf = _norm((0.3 * Nf + 0.7 * Nn[:, None, None, :]) * np.ones((1, S + 1, 1, 1))).reshape(-1, 3)
        k = np.arange(S)[:, None] * sides + np.arange(sides)[None, :]
        k1 = np.arange(S)[:, None] * sides + (np.arange(sides)[None, :] + 1) % sides
        quad = np.stack([np.stack([k, k1 + sides, k + sides], -1), np.stack([k, k1, k1 + sides], -1)], 2)
        quad = quad.reshape(-1, 3)
        per = (S + 1) * sides
        Ff = (quad[None, :, :] + (np.arange(n) * per)[:, None, None]).reshape(-1, 3)
        # colour: the stitch's own, a little varied, the tips catching more light
        shade = rng.normal(1.0, 0.045, n)[:, None, None] * (0.95 + 0.15 * t)[None, :, None] * tone
        Cf = np.clip(col[:, None, :] * shade, 0, 1)
        if fl.get("tips"):
            tip = np.asarray(self.colours.get(fl["tips"], hex_rgb("#888888")), float)
            Cf = Cf + (tip - Cf) * np.interp(t, [0.35, 0.8], [0.0, 1.0])[None, :, None]
        Cf = np.repeat(Cf[:, :, None, :], sides, axis=2).reshape(-1, 3)
        return {"name": f"fringe@{m['name']}~fluff", "V": Vf.astype(float), "F": Ff.astype(np.int64),
                "C": Cf, "N": Nf, "UV": np.zeros((len(Vf), 2)), "H": np.full(len(Vf), 0.55), "mat": MAT["yarn"],
                "fluff": True, "yarn": "fur", "TIPS": bool(fl.get("tips")) or locks > 0, "SPIKY": spiky, "APART": apart,
                "LOCKS": locks,
                "FIBRES": np.column_stack([np.arange(n) * per, np.full(n, S + 1), np.full(n, sides),
                                           np.zeros(n), np.zeros(n)]).astype(np.int64)}

    def _locks(self, m, P, Nn, L, way, th, lift, locks, clear, rng):
        """Long hair in locks: the hairs that grow close together run together into one, pointed at its end, that hangs
        down along the piece (and free of it where the piece turns under). P, Nn, L, way: where each hair grows, the way
        out of the fabric there, how long it is, which way it is combed. -> the paths of the hairs, their light at each
        point (darker between two locks), and which hairs stay: a lock is trimmed before it reaches an eye."""
        V, Nv = m["V"], m.get("NB", m["N"])
        long = float(np.median(L))
        gap = float(np.clip(LOCK["GAP"] * long, LOCK["LEAST"] * th, LOCK["MOST"] * th))
        # one lock's root for every `gap` mm: hairs taken in turn, unless one taken already is too near
        left, roots = np.arange(len(P)), []
        while len(left):
            pairs = cKDTree(P[left]).query_pairs(gap, output_type="ndarray")
            first = np.ones(len(left), bool)
            first[pairs.max(axis=1)] = False
            new = left[first]
            roots.append(new)
            left = left[~first & ~np.isfinite(cKDTree(P[new]).query(P[left], distance_upper_bound=gap)[0])]
        roots = np.concatenate(roots)
        of = roots[cKDTree(np.hstack([P[roots], 0.5 * gap * Nn[roots]])).query(np.hstack([P, 0.5 * gap * Nn]))[1]]
        S = LOCK["STEPS"]
        fabric, hair = cKDTree(V), cKDTree(P)
        at = P[roots] + 0.4 * th * Nn[roots]
        step = (L[roots] * rng.uniform(0.85, 1.1, len(roots)) / S)[:, None]
        path = [at]
        for s in range(S):
            near = fabric.query(at)[1]
            out = _norm(Nv[near] + 1e-9)
            high = np.einsum("ij,ij->i", at - V[near], out)
            go = _norm(way[hair.query(at)[1]] + 1e-9)
            go = _norm(go - np.minimum(np.einsum("ij,ij->i", go, out), 0.0)[:, None] * out + 1e-9)
            rise = lift * (1.0 - (s + 0.5) / S) ** 1.5
            go = _norm(go * (1.0 - rise) + out * rise)
            # (it lies on the hair under it: never into the fabric)
            at = at + step * go
            at = at + np.clip(LOCK["OVER"] * th - high, 0.0, None)[:, None] * out * 0.5
            path.append(at)
        path = np.stack(path, axis=1)
        t = np.linspace(0.0, 1.0, S + 1)
        # it waves a little from side to side
        along = _norm(path[:, -1] - path[:, 0] + 1e-9)
        side = _norm(np.cross(along, Nn[roots]) + 1e-9)
        phase = rng.uniform(0.0, 2.0 * np.pi, len(roots))
        wave = LOCK["WAVE"] * L[roots][:, None] * np.sin(2.0 * np.pi * LOCK["TURNS"] * t[None] + phase[:, None])
        path = path + side[:, None] * ((wave - wave[:, :1]) * t[None] ** 0.7)[..., None]
        row = np.full(len(P), -1)
        row[roots] = np.arange(len(roots))
        j = row[of]
        off = P - P[roots][j]
        reach = np.clip(np.linalg.norm(off, axis=1) / gap, 0.0, 1.0)
        k, line = np.arange(len(P))[:, None], path[j]

        def hairs(far):
            # each hair runs along its lock, closer and closer to the middle of it, as `far` as it goes
            u = far[:, None] * t[None]
            i = np.minimum((u * S).astype(int), S - 1)
            f = (u * S - i)[..., None]
            at = line[k, i] * (1.0 - f) + line[k, i + 1] * f
            return at + (off - 0.6 * th * Nn)[:, None] * (1.0 - locks * np.minimum(1.25 * u, 1.0) ** 0.8)[..., None]
        far = (1.0 - 0.35 * reach ** 2) * rng.uniform(0.75, 1.0, len(P))         # (the outer ones are shorter)
        pts, stay = hairs(far), np.ones(len(P), bool)
        if clear is not None:
            # trimmed over an eye, the nose and the mouth
            off_eye = clear.query(pts.reshape(-1, 3), distance_upper_bound=LOCK["CLEAR"])[0].reshape(len(P), S + 1)
            hit = np.isfinite(off_eye)
            cut = np.where(hit.any(axis=1), np.maximum(hit.argmax(axis=1) - 1.0, 0.0) / S, 1.0)
            pts, stay = hairs(far * cut), cut > 0.2
        light = 1.0 - LOCK["DARK"] * (reach[:, None] ** 1.5) * (1.0 - 0.6 * t[None])
        light = light * rng.normal(1.0, 0.05, len(roots))[j][:, None]
        return pts, light[..., None], stay

    def _check_feet_pompoms(self):
        """A foot crocheted as an open, unstuffed cup and pressed (nearly) flat is two layers of fabric: a thin
        sliver under the toy (penguin feet in review). A pompom crocheted as a closed piece of a few rounds is a squat
        studded disc, not the fluffy ball of a yarn pompom. Both are flagged with what to use instead."""
        seen = set()
        for inst in self.inst.values():
            p = inst.p
            if p.id in seen:
                continue
            seen.add(p.id)
            name = (p.id + " " + str(getattr(p, "name_en", "") or "")).lower()
            if (any(w in name for w in self.FOOT_WORDS) and not p.closed and p.stuff == "none"
                    and p.flatten >= 0.8):
                self.flags.append(f"{p.id}: foot is an unstuffed cup pressed {p.flatten * 100:.0f}% flat - a thin "
                                  f"sliver of two fabric layers; use preset foot (a lightly stuffed oval paddle) or "
                                  f"stuff it lightly with flatten <= 0.5")
            if "pompom" in name or "pom-pom" in name or "pom_pom" in name:
                self.flags.append(f"{p.id}: pompom crocheted as a piece reads as a studded disc; use a yarn pompom "
                                  f"(face item type pompom, or preset beanie with pompom: true)")

    SKIRT_WORDS = ("skirt", "dress", "pinafore", "tutu")

    def _check_garments_ears(self, parts, ymin):
        """Structural flags a viewer would see at once: a bell skirt that hangs down over standing legs (a lampshade
        on the floor), and a hanging ear (bend.drape) whose seam-to-tip line sticks out sideways instead of falling
        down along the head."""
        from .presets import FORELEGS
        by = {m["name"]: m for m in parts}
        for e in self.entries:
            # a neckband / collar ring (`around`, not flared) that does not touch the piece it is worn on: a hoop
            # in the air (a bandana ring moved onto a horizontal body's end hangs round it like a hula hoop)
            if not e.get("around") or e.get("hoop"):
                continue
            nm = e.get("name", "")
            m, inst = by.get(nm), self.inst.get(nm)
            par = self.inst.get(e.get("on", ""))
            if m is None or inst is None or par is None:
                continue
            c = inst.p.counts
            if c[-1] >= 1.3 * c[0] or any(w in f"{e.get('part', '')} {nm}".lower() for w in self.SKIRT_WORDS):
                continue
            sd = par.signed_distance(np.asarray(m["V"], float))[0]
            for o in self._cloth_under(inst, e):                        # (or on the sweater under it)
                sd = np.minimum(sd, o.signed_distance(np.asarray(m["V"], float))[0])
            nk = getattr(inst, "neck", None)
            if nk is not None:
                # round a neck joint the band lies on two pieces and bridges the crease between them: worn when
                # its edges rest on one or the other
                sd = np.minimum(sd, nk["other"].signed_distance(np.asarray(m["V"], float))[0])
                gap = float(np.percentile(sd, 25)) - 0.5 * float(inst.p.thick)
            else:
                gap = float(np.median(sd)) - 0.5 * float(inst.p.thick)
                # (a crown or a hat's rim stands up free on its first round: it is worn when that round rests on it)
                foot = np.asarray(m["V"], float)[np.asarray(m["T"]) <= 0.5] if "T" in m else np.zeros((0, 3))
                if len(foot):
                    gap = min(gap, float(np.median(par.signed_distance(foot)[0])) - 0.5 * float(inst.p.thick))
            if gap > COLLAR_FLOAT_MM:
                self.flags.append(f"{nm}: collar/band floats {gap:.0f} mm off the {e.get('on')} (median) (a hoop in "
                                  f"the air, not worn); put it where its ring fits snugly - on a quadruped the neck is "
                                  f"the head's lower rounds (or use preset bandana / collar on the head)")
        legs = [m for m in parts if any(k in m["name"].lower() for k in ("leg", "foot", "feet"))
                and m.get("inst") is not None and float(m["inst"].R[:, 2] @ WORLD_Y) > 0.5]
        for e in self.entries:
            if not e.get("around") or e.get("hoop"):
                continue
            nm = e.get("name", "")
            key = f"{e.get('part', '')} {nm}".lower()
            m = by.get(nm)
            inst = self.inst.get(nm)
            if m is None or inst is None:
                continue
            c = inst.p.counts
            flare = c[-1] >= 1.3 * c[0]
            if not (any(w in key for w in self.SKIRT_WORDS) or flare) or not legs:
                continue
            if abs(float(inst.R[1, 2])) < 0.3:
                continue                                        # (round an animal on four legs it stands behind them)
            hem = float(m["V"][:, 1].min())
            if getattr(inst.p, "shell", None) is not None:
                hem += SHELL_ROLL_MM            # (the rolled shell ruffle hangs under the fabric's own edge)
            ytop = max(float(np.asarray(q["V"])[:, 1].max()) for q in parts)
            for lg in legs:
                top = float(lg["V"][:, 1].max())
                bot = float(lg["V"][:, 1].min())
                if top > float(m["V"][:, 1].max()) and any(k in lg["name"].lower() for k in FORELEGS):
                    continue                                    # (a sitting cat's front leg: it hangs over the skirt)
                L = max(top - bot, 1e-6)
                vis = (hem - bot) / L
                # (a leg's top is sewn up inside the body: 46% of a short leg "showed" below a bell skirt whose
                # ruffle hung 15 mm off the floor on a 157 mm bunny - the legs were hidden in every view)
                if vis < SKIRT_LEG_VISIBLE or hem - ymin < SKIRT_HEM_FLOOR * max(ytop - ymin, 1e-6):
                    self.flags.append(f"{nm}: skirt covers/swallows legs - its hem is {max(hem - ymin, 0):.0f} mm above "
                                      f"the floor, {max(vis, 0) * 100:.0f}% of {lg['name']} shows below it; put its "
                                      f"ring higher on the body (waist ~50-55% of the body's height) or shorten it")
                    break
        worn_ = {q.get("id") for q in self.spec.get("parts", []) if q.get("layer") in ("clothing", "accessory")}
        for e in self.entries:
            inst = self.inst.get(e.get("name"))
            if inst is None or not inst.p.bend or not inst.p.bend.get("drape") or e.get("attach", "end") != "end":
                continue
            if e.get("part") in worn_:
                continue                    # (a lowered hood or a scarf end lies along the back: not an ear)
            ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            t_seam, folded = float(inst.p.M), float(inst.p.bend.get("deg", 0)) >= 110
            if folded:
                # (folded over at a crease right by the seam - a puppy's flop ear: the flap below the crease is
                # what hangs, the few rounds standing off the temple above it are meant to)
                t_seam = max(0.0, t_seam - float(inst.p.bend.get("over", 2)) - 1.0)
            seam = inst.base(np.full_like(ths, t_seam), ths).mean(0)
            tip = inst.base(np.full_like(ths, 0.0), ths).mean(0)
            v = tip - seam
            if np.linalg.norm(v) < 1e-6:
                continue
            ang = float(np.degrees(np.arccos(np.clip(_norm(v) @ -WORLD_Y, -1, 1))))
            short = np.linalg.norm(v) <= 0.55 * max(inst.p.counts) * float(inst.p.w)
            if ang > (FLAP_MAX_DEG if short else HANG_MAX_DEG) and not self._over_a_hat(e, inst):
                self.flags.append(f"{inst.name}: hanging ear sticks out {ang:.0f} deg from straight down (horizontal "
                                  f"'helicopter' ear); make it long enough to reach the chin (preset ear kind lop does) and sew it on the upper side of the head")

    def _over_a_hat(self, e, inst):
        """Whether a hanging ear lies over the brim or the crown of a hat (which holds it off the head's side), or is sewn on
        that hat."""
        hats = [q for q in self.entries if q.get("wear") and q.get("name") in self.inst and e.get("on") in (q.get("on"), q["name"])]
        ear = inst.samples(per_round=2, per_stitch=1)[0]
        for q in hats:
            hat = self.inst[q["name"]]
            near = cKDTree(hat.samples(per_round=2, per_stitch=1)[0]).query(ear)[0].min()
            if q["name"] == e.get("on") or float(near) < inst.p.thick + hat.p.thick:
                return True
        return False

    def _recess_appliques(self, parts):
        """Appliques with `inset`: press the parent's fabric in under them so they sit flush, not on top."""
        by_name = {m["name"]: m for m in parts}
        for m in parts:
            inst = m.get("inst")
            if inst is None or inst.app is None or not getattr(inst, "inset", 0.0):
                continue
            parent = inst.app[0]
            host = by_name.get(parent.name)
            if host is None:
                continue
            tree = cKDTree(m["V"])
            d, _ = tree.query(host["V"], distance_upper_bound=6.0)
            d = np.minimum(d, 6.0)
            w = np.clip(1.0 - (d - 0.6) / 1.6, 0.0, 1.0)
            w = w * w * (3 - 2 * w)
            if not np.any(w > 0):
                continue
            host["V"] = host["V"] - fabric_normals(host) * (inst.inset * w)[:, None]

    def _lay_over(self, inst):
        """Patches sewn to one piece where they overlap (a cheek on a face mask, a rose on its leaf): the one lifted or
        padded higher lies on top, of two alike the later. Left at their own heights, one came up through the other."""
        def high(o):
            return o.app[1] + 0.8 * o.app[2]

        for o in list(self.inst.values()):
            if o.app is None or o.app[0] is not inst.app[0] or o in inst.over or o.along is not None \
                    or getattr(o, "drape", None) is not None:
                continue
            below, above = (o, inst) if high(inst) > high(o) - 0.05 else (inst, o)
            share = [float(np.mean(a.covers(*b.on_ground()))) for a, b in ((below, above), (above, below))]
            if max(share) > PATCH_OVER_FROM:
                above.over.append(below)
                for q in self.inst.values():
                    if q.app is not None and q.app[0] is inst.app[0]:
                        q.invalidate()

    def _press_loops(self, parts):
        """What is sewn on plush lies on its loops and presses them flat: left standing, the fat loops come up through
        the thinner piece (a pale muzzle with holes torn in its rim)."""
        by_name = {m["name"]: m for m in parts if "ROFF" in m}
        for e in self.entries:
            m, host = by_name.get(e.get("name")), by_name.get(e.get("on"))
            if m is None or host is None or m is host or not (host.get("chenille") or e.get("applique")):
                continue
            thick = max(1.0, host["inst"].p.w / PATCH_LIFT_AT) if host.get("inst") is not None else 1.0
            near, soft = (1.2, 1.6) if host.get("chenille") else (0.9 * thick, 0.9 * thick)
            # (its triangles' middles count too: those of a tall stitch are long, and a loop came up between their corners)
            tri = m["V"][m["F"]]
            piece = np.vstack([m["V"], tri.mean(axis=1), 0.5 * (tri[:, 0] + tri[:, 1]), 0.5 * (tri[:, 1] + tri[:, 2])])
            d = np.minimum(cKDTree(piece).query(host["V"], distance_upper_bound=4.0 * thick)[0], 4.0 * thick)
            press = 0.92 * (1.0 - _smooth01((d - near) / soft))
            shift = host["ROFF"] * press[:, None]
            host["V"] = host["V"] - shift
            host["ROFF"] = host["ROFF"] - shift
            host["AMP"] = host["AMP"] * (1.0 - press)
            if e.get("applique") and m.get("inst") is not None and m["inst"].app is not None:
                # (the gaps between its own tall stitches end above that fabric: deeper ones were holes with the parent in them)
                own, under = m["V"] - m["ROFF"], host["V"] - host["ROFF"]
                out, away = vertex_normals(own, m["F"]), vertex_normals(under, host["F"])[cKDTree(under).query(own)[1]]
                out = out * np.where(np.einsum("ij,ij->i", out, away) < 0.0, -1.0, 1.0)[:, None]
                gap = PATCH_GAP - m["inst"].app[1] - np.einsum("ij,ij->i", m["ROFF"], out)
                up = out * np.maximum(gap, 0.0)[:, None]
                m["V"], m["ROFF"] = m["V"] + up, m["ROFF"] + up

    def _cord_parts(self, parts):
        names = {c["name"] for c in self.cord_meshes}
        return [m for m in parts if m["name"] in names and m["mat"] == MAT["yarn"] and "inst" not in m]

    # the sewn seam in a photo: a gentle soft line where the sewing yarn pulls two pieces together, and a subtle
    # halo of warm contact shadow round it. (depth, radius mm) of each; warm-tinted to avoid muddy charcoal rings.
    SEAM_LINE = (0.18, 1.8)
    SEAM_HALO = (0.06, 4.0)
    PATCH_SHADE = (0.26, 1.4)          # ... and along the edge of a piece sewn on flat
    # how far the parent's stuffing is pressed in along the seam of a sewn-on piece (mm, by the piece's size)
    SEAM_PINCH = (0.35, 0.70)

    def _seam_pinch(self, parts):
        """Sewing a stuffed piece on pulls the two fabrics together: the parent's stuffing gives way along the
        seam line, so the piece sits in a shallow crease instead of standing on the surface like a glued shape.
        Only the mesh moves (0.6-1.2 mm in a band a few mm wide); stitch counts and the pattern are untouched.
        Appliques, worn and wrapped pieces (they lie on the parent, they are not pulled into it) get none."""
        by_name = {m["name"]: m for m in parts if m.get("inst") is not None}
        lo_mm, hi_mm = self.SEAM_PINCH
        for e in self.entries:
            nm, par = e.get("name"), e.get("on")
            if nm not in by_name or par not in by_name or e.get("applique") or e.get("around") or e.get("wear"):
                continue
            m, host = by_name[nm], by_name[par]
            inst = m["inst"]
            p = inst.p
            if inst.app is not None or host["inst"].app is not None or getattr(p, "motif", None) is not None:
                continue
            V = m["V"]
            if not p.closed and "T" in m and len(m["T"]) == len(V):
                # an open piece is sewn on by its opening (or by its start, attach: "start")
                end = e.get("attach", "end") == "end"
                sel = (m["T"] >= p.M - 1.5) if end else (m["T"] <= 1.5)
                cand = V[sel]
            else:
                cand = V
            if not len(cand):
                continue
            if "_kd_pinch" not in host:
                host["_kd_pinch"] = cKDTree(host["V"])
            d, _ = host["_kd_pinch"].query(cand, distance_upper_bound=1.8)
            seam = cand[np.isfinite(d)]
            if len(seam) < 8 or len(seam) > 0.45 * len(V):
                continue                       # not touching, or lying on the parent all over (not a seam line)
            # the seam's size sets how hard the yarn pulls: a horn's small ring 0.6 mm, a muzzle or a leg 1.2 mm
            size = float(np.linalg.norm(seam.max(axis=0) - seam.min(axis=0)))
            depth = float(np.clip(0.035 * size, lo_mm, hi_mm))
            sigma = 1.6 + 0.9 * depth
            tree = cKDTree(seam[::2])
            lo, hi = seam.min(axis=0) - 3 * sigma, seam.max(axis=0) + 3 * sigma
            idx = _in_box(host["V"], lo, hi)
            if not len(idx):
                continue
            dh, _ = tree.query(host["V"][idx], distance_upper_bound=3 * sigma)
            active = np.isfinite(dh)
            idx = idx[active]
            if not len(idx):
                continue
            w = np.exp(-(dh[active] / sigma) ** 2)
            # Only triangles incident on a pulled vertex contribute to its normal.
            # Preserve face order so each accumulation rounds exactly as before.
            adjacent = np.zeros(len(host["V"]), dtype=bool)
            adjacent[idx] = True
            faces = host["F"]
            use = adjacent[faces[:, 0]] | adjacent[faces[:, 1]] | adjacent[faces[:, 2]]
            n0 = fabric_normals(host, faces[use])[idx]
            host["V"][idx] = host["V"][idx] - n0 * (depth * w)[:, None]
        for m in parts:
            m.pop("_kd_pinch", None)

    def _seam_shading(self, parts):
        """Darken yarn where two pieces touch (the sewn seam and the crease between pressed pieces), so pieces
        of the same colour still read as separate pieces sewn together, as in a photo: a narrow deep seam line
        (SEAM_LINE) inside a soft halo of contact shadow (SEAM_HALO).

        Only a crease is shaded, not a covered area: a vertex whose nearest neighbour lies straight behind it
        (a hat's fabric over the head, a garment over the body) faces away from the contact and stays as it is,
        while the head beside the hat's brim, or beside an ear's base, has the other piece standing next to it."""
        # flush appliques lie on their parent everywhere: they get no seam shading and cast none. A draped
        # garment with its own thickness (a bandana, a cape, a scarf) casts its contact shadow on what it lies on.
        def flush(m):
            inst = m.get("inst")
            return inst is not None and inst.app is not None

        def garment(m):
            return flush(m) and getattr(m["inst"], "drape_thick", 0.0) > 0

        yarn = [m for m in parts if m["mat"] == MAT["yarn"] and not m.get("no_seam")]
        recv = [m for m in yarn if not flush(m)]
        cast = [m for m in yarn if not flush(m) or garment(m)]
        if len(cast) < 2 and not (len(cast) == 1 and len(recv) > 1):
            return
        (k1, r1), (k2, r2) = self.SEAM_LINE, self.SEAM_HALO
        reach = 2.2 * r2
        # warm subsurface bounce tint inside plush yarn crevices (mean = 1.0, avoids cold dirty grey-black rings)
        warm_tint = np.array([0.88, 1.00, 1.12])
        # distances are taken between the surfaces under the stitch relief: measured on the relief itself, every
        # stitch's hollow is nearer than its crown and the seam comes out as a scribble instead of a soft line
        def surf(m):
            return m["V"] - m["ROFF"] if "ROFF" in m and len(m["ROFF"]) == len(m["V"]) else m["V"]

        # the strands of a fringe are taken together, as one piece: they are sewn into no seam with each other (and each of the
        # two thousand spines of a hedgehog against each took minutes)
        def piece(m):
            return m["name"] if m["name"].startswith("fringe@") else id(m)
        casts = {}
        for m in cast:
            casts.setdefault(piece(m), []).append(m)
        pts = [np.concatenate([surf(m)[::3] for m in ms]) for ms in casts.values()]
        trees = [cKDTree(P) for P in pts]
        # a vertex further than `reach` from a piece's bounding box has no neighbour of it within reach: only the
        # vertices inside the (grown) box are queried; the distances that are used are the same
        boxes = [(P.min(axis=0) - reach, P.max(axis=0) + reach) for P in pts]
        for m in recv:
            V = surf(m)
            Nv = None
            f = np.ones(len(V))
            for j, (own, t) in enumerate(zip(casts, trees)):
                if own == piece(m):
                    continue
                lo, hi = boxes[j]
                idx = _in_box(V, lo, hi)
                if not len(idx):
                    continue
                d, k = t.query(V[idx], distance_upper_bound=reach)
                ok = np.isfinite(d)
                if not ok.any():
                    continue
                idx, d, k = idx[ok], d[ok], k[ok]
                if Nv is None:
                    Nv = vertex_normals(V, m["F"])
                    if "ROFF" in m:
                        m["NB"] = Nv  # same unrelieved surface used for per-pixel lighting
                to = pts[j][k] - V[idx]
                facing = np.einsum("ij,ij->i", to, Nv[idx]) / np.maximum(d, 1e-6)
                # 0 when the other piece is straight behind this vertex, 1 when it stands beside or over it
                side = np.clip((facing + 0.75) / 0.45, 0.0, 1.0)
                side = np.where(d < 0.25, 1.0, side)
                if garment(casts[own][0]):
                    # the cloth lies on this piece: its edge throws the soft halo only (it is not sewn into a seam)
                    g = 1.0 - k2 * 1.4 * np.exp(-(d / r2) ** 2) * side
                else:
                    g = 1.0 - (1.0 - (1.0 - k1 * np.exp(-(d / r1) ** 2)) * (1.0 - k2 * np.exp(-(d / r2) ** 2))) * side
                f[idx] = np.minimum(f[idx], g)
            m.setdefault("C0", m["C"])       # the yarn's own colours (the pattern's), before the contact shade
            dark = 1.0 - f
            m["C"] = np.clip(m["C"] * (1.0 - dark[:, None] * warm_tint[None, :]), 0.0, 1.0)

    def _patch_shading(self, parts):
        """A patch stands off the fabric it is sewn to by its thickness: a soft shade lies along its edge on that fabric,
        and on a patch under it. Without it the patch looked printed on."""
        warm_tint = np.array([0.88, 1.00, 1.12])
        k, r = self.PATCH_SHADE
        by_name = {m["name"]: m for m in parts if "ROFF" in m}
        for inst in self.inst.values():
            m = by_name.get(inst.name)
            if m is None or inst.app is None or getattr(inst, "drape", None) is not None:
                continue
            n = max(120, 3 * max(inst.p.counts))
            rim = inst.base(np.full(n, float(inst.p.M)), np.arange(n) * 2 * np.pi / n)
            tree = cKDTree(rim)
            for o in (inst.app[0], *inst.over):
                host = by_name.get(o.name)
                if host is None:
                    continue
                V = host["V"] - host["ROFF"]
                idx = _in_box(V, rim.min(0) - 2.2 * r, rim.max(0) + 2.2 * r)
                if len(idx):
                    dark = k * np.exp(-(tree.query(V[idx])[0] / r) ** 2)
                    host.setdefault("C0", host["C"])
                    host["C"] = host["C"].copy()
                    host["C"][idx] = np.clip(host["C"][idx] * (1.0 - dark[:, None] * warm_tint), 0.0, 1.0)

    # the shade round a safety eye: (depth, reach) of the dark gap at its rim and of the soft halo round it; the reach
    # is a share of the eye's radius
    EYE_LINE = (0.34, 0.13)
    EYE_HALO = (0.12, 0.42)

    def _eye_shading(self, parts):
        """An eye's washer pulls it into the fabric: the yarn dips to its rim and the gap there is dark. Without that
        shade the bead looks like a sticker on the face."""
        warm_tint = np.array([0.88, 1.00, 1.12])
        (k1, r1), (k2, r2) = self.EYE_LINE, self.EYE_HALO
        for eye in parts:
            if eye.get("EYE") is None:
                continue
            E = eye["V"][:int(eye["EYE"]["n_dome"])]
            c = E.mean(axis=0)
            r = float(np.linalg.norm(E - c, axis=1).max())
            tree = cKDTree(E)
            for m in parts:
                if m["mat"] != MAT["yarn"]:
                    continue
                idx = _in_box(m["V"], c - 2.0 * r, c + 2.0 * r)
                if not len(idx):
                    continue
                d, _ = tree.query(m["V"][idx], distance_upper_bound=r)
                ok = np.isfinite(d)
                idx, d = idx[ok], d[ok] / r
                dark = 1.0 - (1.0 - k1 * np.exp(-(d / r1) ** 2)) * (1.0 - k2 * np.exp(-(d / r2) ** 2))
                m.setdefault("C0", m["C"])
                col = np.array(m["C"], float)
                col[idx] = np.clip(col[idx] * (1.0 - dark[:, None] * warm_tint[None, :]), 0.0, 1.0)
                m["C"] = col

    @staticmethod
    def _crisp_edges(p, last):
        """The rounds after which the fabric turns at once: the rim of a flat base, of a hoof's sole, of a cup."""
        if getattr(p, "motif", None) is not None or last < 2:
            return ()
        e = np.arange(1, last)
        a, b = (np.stack([p.r_t(e + s) - p.r_t(e + s - 0.04), p.z_t(e + s) - p.z_t(e + s - 0.04)], 1) for s in (-0.04, 0.08))
        long = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        return set(e[(a * b).sum(1) < 0.94 * long].tolist())                 # (20 degrees)

    @staticmethod
    def _worked_down(inst, last):
        """A piece made from its top down, like a head from its crown: as they were made, its stitches stand on their heads."""
        t, th = np.meshgrid(np.arange(last + 1.0), np.arange(12) * np.pi / 6, indexing="ij")
        way = inst.base(t, th)
        long = np.linalg.norm(np.diff(way, axis=0), axis=-1).sum(axis=0).mean()
        return (way[0] - way[-1]).mean(axis=0) @ WORLD_Y > WORKED_DOWN * long

    def _mesh_piece(self, inst, ku, kv, relief, kind="cotton"):
        p = inst.p
        chenille = kind == "plush"
        w = p.w
        chart = self.chart(inst)
        verts, cols, uvs, hs, tri, ts = [], [], [], [], [], []
        nrmls = []                    # per vertex: the fabric's own normal (without the stitch relief)
        amps, roffs = [], []          # per vertex: relief amplitude (mm) and relief offset, for the renderer's bump
        cnts, downs = [], []          # per vertex: its round and the stitch counts round it, and which of these three rounds
        #                               are drawn the other way up (render.stitch_yarn)
        rows, charted = [], []        # per vertex: its row in the chart of stitch colours; the chart (a colour per stitch)
        base_idx = 0
        bands = list(range(1, p.N + 1)) + ([p.N + 1] if p.closed else [])
        # (a post stands on the round it is worked into, and ribbing has no up)
        upside = set(bands) - {i + 1 for i in p.tall_rounds()} if self._worked_down(inst, bands[-1]) else set()
        # popcorns: (centre round parameter, centre angle, stitches of its round) of every popcorn of the piece. Each is
        # a round ball ~2 stitches across and ~1.8 rounds tall (5 dc gathered), so it spills into the neighbouring
        # rounds: as wide there as in its own, however many stitches they have (or the ball is torn between them)
        pops = []
        for r_i, rd_ in enumerate(p.rounds, 1):
            if rd_.loop == "popcorn":
                # (a panel's row starts at its left edge, not at the middle of the front)
                k_, a0_ = 0, (-np.pi if p.panel.seam_front else -np.pi / 2) if p.panel is not None else 0.0
                for o_ in rd_.ops:
                    if o_ == "pop":
                        pops.append((r_i - 0.35, a0_ + 2 * np.pi * (k_ + 0.5 - LEAN * (r_i - 0.5)) / rd_.n, rd_.n))
                    k_ += op_cp(o_)[1]
        pops = np.array(pops) if pops else None
        ribbed_loops = getattr(p, "motif", None) is None and sum(1 for r_ in p.rounds if r_.loop in ("blo", "flo")) >= 3
        patch = inst.app is not None and not chenille and not p.closed and getattr(inst, "drape_thick", 0.0) <= 0
        crisp = self._crisp_edges(p, bands[-1]) if inst.app is None else ()
        for b in bands:
            n = p.counts[min(b, p.N) - 1]
            nu = n * ku + 1
            nv = kv + 1
            u = np.linspace(0, n, nu)
            # (where rounds meet they overlap a little; the first round from its middle and the last to its edge do not)
            ov = 0.04 if 1 < b < bands[-1] else 0.0
            v = np.linspace(-0.04 if b == bands[-1] == 2 else -ov, 1 + ov, nv)
            if patch and b == bands[-1]:
                ends = [inst.base(np.full(24, float(t_)), np.arange(24) * np.pi / 12) for t_ in (b - 1, b)]
                turn = min(PATCH_TURN_MM / max(float(np.linalg.norm(ends[1] - ends[0], axis=1).mean()), 1e-6), 0.5)
                v = np.concatenate([np.linspace(v[0], 1 - turn, nv - 2), [1 - 0.45 * turn, 1.0]])
            U, Vv = np.meshgrid(u, v, indexing="ij")
            T = (b - 1) + Vv
            Vv = np.clip(Vv, 0, 1)
            TH = 2 * np.pi * U / n
            if chenille:
                # A wavy row boundary is shared by the bands on BOTH sides.
                # Use angular coordinates so adding stitches cannot move it.
                def drift(edge):
                    if edge == 0 or edge == bands[-1]:
                        return 0.
                    k = p.counts[min(edge, p.N) - 1]
                    return (.09 * np.sin(TH * k + edge * 1.71)
                            + .055 * np.sin(TH * max(1, k // 3) - edge * 2.32))
                T += drift(b - 1) * (1 - Vv) + drift(b) * Vv
            B = inst.base(T, TH)
            Nn = inst.base_normal(T, TH)
            if patch and b == bands[-1]:
                B = self._scallop(inst, B, np.mod(U + LEAN * T, 1.0), inst.from_edge(T, TH).max(axis=1))
            fu = np.mod(U + LEAN * T, 1.0)
            if chenille:
                from .chenille import loop_height
                H = loop_height(U + LEAN * T, Vv, n, b)
            else:
                H = stitch_height(fu, 1.0 - Vv if b in upside else Vv)
            rib = p.rounds[min(b, p.N) - 1].loop == "rib"
            fold = getattr(inst, "fold_from", None)
            turned_up = fold is not None and b > fold                  # (a cuff's rounds, worn wrong side out)
            shown = H                                                  # the relief of the side that is seen
            if rib:
                # (fpdc, bpdc) ribbing: front-post columns stand out, back-post columns sink in between, each where its
                # post is drawn (render.stitch_yarn); from the wrong side it is the other way round. They grow out of
                # the plain round next to them: sunk right from its edge, every other one left a slit there
                full = np.ones_like(Vv)
                for beside, edge in ((b - 1, Vv), (b + 1, 1.0 - Vv)):
                    if 1 <= beside <= p.N and p.rounds[beside - 1].loop != "rib":
                        full = full * _smooth01(edge / 0.35)
                post = RIB_DEEP * np.cos(np.pi * (U + LEAN * T - 0.5))
                shown = H + full * (0.45 + (-post if turned_up else post) - H)
                H = H + full * (0.45 + post - H)
            if getattr(p, "motif", None) is not None:
                amp = 0.22 * w * relief
            else:
                r_loc = p.r_t(T) + p.oval / 2
                if inst.app is not None:
                    r_loc = p._arc(np.clip(T, 0, p.M))       # a flat piece: distance from its start along the fabric
                amp = 0.25 * w * relief * np.clip(r_loc / (1.4 * w), 0.25, 1.0)
            if inst.app is not None and p.oval > 0:
                amp = amp * np.clip(T / 3.0, 0.2, 1.0)   # near the chain line the rounds fold over it: keep it calm
            if b == p.N + 1:
                amp = amp * (1 - 0.5 * Vv)
            if (not p.closed) and b == p.N:
                amp = amp * np.clip((1 - Vv) * 3, 0.3, 1.0)
            if rib:
                amp = amp * (1.0 + 0.25 * full)
            elif chenille:
                # Cap at thin applique edges. Keep the seam and facial landmarks
                # referenced to the original underlying fabric.
                amp = amp * (1.27 if inst.app is not None else 1.88)
            Nr = Nn
            for e, edge in ((b - 1, Vv), (b, 1.0 - Vv)):
                if e in crisp:
                    # (the relief of both rounds stands out along the line halfway between them, or their edges part and
                    # one looks into the toy: a slit along the rim of a hoof)
                    n0, n1 = (inst.base_normal(np.full(nu, e + s), TH[:, 0]) for s in (-0.08, 0.08))
                    mid = _norm(n0 + n1)
                    mid = mid / np.maximum(np.einsum("ij,ij->i", mid, n0), 0.6)[:, None]
                    Nr = Nr + (mid[:, None] - Nr) * (1.0 - _smooth01(edge / 0.35))[..., None]
            roff = Nr * (amp * (H - 0.45))[..., None]
            if fold is not None and b <= fold:
                # (the wall lies flat under its cuff, or its posts come out through the hollows of the cuff's)
                roff = roff * (1.0 - 0.8 * _smooth01((T - (2 * fold - p.M)) / 0.5))[..., None]
            if fold is not None and b in (fold, fold + 1):
                # (the fabric's outside turns inwards at the fold of a cuff, its stitches with it: they lie flat there,
                # or the two sides part along the fold)
                roff = roff * _smooth01(np.abs(T - fold) / 0.4)[..., None]
            if ribbed_loops:
                # ribbing in back loops (a horn): the free front loops of the round below stand out as a ring at
                # the lower edge of every back-loop round
                ring = np.zeros_like(Vv)
                if p.rounds[min(b, p.N) - 1].loop in ("blo", "flo"):
                    ring = ring + np.exp(-(Vv / 0.3) ** 2)
                if b < p.N and p.rounds[b].loop in ("blo", "flo"):
                    ring = ring + np.exp(-((1 - Vv) / 0.3) ** 2)
                # (fine rings: on a thin horn a full-height loop ring is a fifth of its radius - a stack of
                # beads, not a ribbed cone - so the ring is kept in proportion to the piece's girth)
                k_ring = float(np.clip(p.max_radius() / (2.6 * w), 0.35, 1.0))
                roff = roff + Nn * (0.3 * w * relief * k_ring * ring)[..., None]
            X = B + roff
            j = np.mod(np.floor(U + LEAN * T).astype(int), n)    # the stitch whose V is drawn here
            rd = p.rounds[min(b, p.N) - 1]
            if pops is not None:
                near = pops[np.abs(pops[:, 0] - (b - 0.5)) < 1.6]
                if len(near):
                    bump = np.zeros_like(T); over = np.zeros_like(T)
                    for t0, th0, n0 in near:
                        dth = (TH - th0 + np.pi) % (2 * np.pi) - np.pi
                        ds = dth * n0 / (2 * np.pi)                    # stitches along the round
                        up = 0.95
                        if not p.closed and t0 > p.N - 1:
                            # in the last round of an open edge the ball closes over the edge itself (cut off at it, it
                            # was an open shell of paper) and stands a little past it
                            t0, up = p.N - 0.52, 0.52
                        dt = (T - t0) / np.where(T > t0, up, 0.95)
                        bp = np.sqrt(np.clip(1.0 - (ds / 1.05) ** 2 - dt ** 2, 0.0, 1.0))
                        bump = np.maximum(bump, bp)
                        if up < 0.9:
                            over = np.maximum(over, np.sqrt(np.clip(1.0 - (ds / 1.05) ** 2, 0.0, 1.0))
                                              * np.clip((T - t0 + 0.5) / 0.75, 0.0, 1.0))
                    # (a popcorn is a shape of the fabric itself, not stitch relief: its gathered strands run over it)
                    X = X + Nn * (bump * 1.25 * w * relief)[..., None]
                    if over.any():
                        along = _norm(inst.base(np.clip(T, 0, p.M - 0.02) + 0.02, TH) - inst.base(np.clip(T, 0, p.M - 0.02), TH))
                        X = X + along * (over * 0.42 * p.h * relief)[..., None]
                    amp = np.where(bump > 0, 0.8 * amp, amp)
            cr = chart[min(b, p.N) - 1]
            cc = np.array([self.colours.get(cr[k], np.array([0.8, 0.2, 0.8])) for k in range(n)])
            C = cc[j]
            charted.append(cc)
            # (-1 below: the chain ring the piece is started from, seen along its edge; -2: a magic ring, no edge)
            # (half a stitch more: that round is ribbing, and its posts reach into this one)
            of = lambda i: p.counts[i - 1] + 0.5 * (p.rounds[i - 1].loop == "rib")
            below = of(min(b - 1, p.N)) if b > 1 else (-1 if p.start == "ring" else -2)
            # (-1 above: a free edge, the round's own loops show; -2: closed, there is no edge)
            above = of(min(b + 1, p.N)) if b < bands[-1] else (-2 if p.closed else -1)
            if fold is not None and not rib and b <= 2 * fold - p.M < b + 1:
                above = -3                              # (the next round lies under the cuff: its feet stuck out from there)
            # (a popcorn is five double crochets closed together: their posts, not one arch, run over the ball; the posts of
            # ribbing stand out and sink in by turns)
            posts = (RIB_CODE + int(turned_up)) if rib else 0
            if pops is not None and not chenille and rd.loop == "popcorn" and b <= p.N:
                posts = 2 if sum(1 for t0, _, _ in pops if abs(t0 - (b - 0.5)) < 0.3) * 3 >= n else 1
            cnts.append(np.tile([b - 1.0 + posts / 16.0, below, n, above], (nu * nv, 1)))
            downs.append(np.full(nu * nv, float((b - 1 in upside) + 2 * (b in upside) + 4 * (b + 1 in upside))))
            rows.append(np.full(nu * nv, b - 1.0))
            verts.append(X.reshape(-1, 3)); cols.append(C.reshape(-1, 3)); nrmls.append(Nn.reshape(-1, 3))
            if rib:
                # (the columns of ribbing are the fabric's own shape, not the relief of a stitch: they have to catch
                # the light, or a cuff is a flat band)
                roff = roff * (1.0 - full)[..., None]
            # (ribbing: the posts are geometry, and the yarn of each post still has its stitches - without them a
            # cuff rendered as a smooth glossy band of plastic)
            amps.append(np.broadcast_to(0.85 * amp if rib else amp, T.shape).reshape(-1))
            roffs.append(roff.reshape(-1, 3))
            uvs.append(np.stack([U + LEAN * T, T], -1).reshape(-1, 2)); hs.append(shown.reshape(-1))
            ts.append(T.reshape(-1))
            ii = np.arange(nu * nv).reshape(nu, nv) + base_idx
            a = ii[:-1, :-1]; bq = ii[1:, :-1]; c = ii[1:, 1:]; d = ii[:-1, 1:]
            if getattr(p, "opening", None) is not None and b > p.opening["from"]:
                # turned rows: the unworked front window (the face opening) has no fabric
                Tc = (T[:-1, :-1] + T[1:, 1:]) / 2; THc = (TH[:-1, :-1] + TH[1:, 1:]) / 2
                ok = ~p.in_opening(Tc, THc)
                a, bq, c, d = a[ok], bq[ok], c[ok], d[ok]
            tri.append(np.concatenate([np.stack([a, bq, c], -1).reshape(-1, 3),
                                       np.stack([a, c, d], -1).reshape(-1, 3)]))
            base_idx += nu * nv
        V = np.concatenate(verts); F = np.concatenate(tri)
        if inst.app is not None:
            F = F[:, ::-1]
        C = np.concatenate(cols); UV = np.concatenate(uvs); Hh = np.concatenate(hs); Tt = np.concatenate(ts)
        AMP = np.concatenate(amps); ROFF = np.concatenate(roffs)
        CNT = np.concatenate(cnts); DOWN = np.concatenate(downs); ROW = np.concatenate(rows)
        if getattr(p, "opening", None) is not None:
            # the face opening's window has no fabric: drop its vertices too (nothing may sit in the hole)
            used = np.zeros(len(V), bool); used[F.reshape(-1)] = True
            remap = np.cumsum(used) - 1
            F = remap[F]
            V, C, UV, Hh, Tt, AMP, ROFF, CNT, DOWN, ROW = (x[used] for x in (V, C, UV, Hh, Tt, AMP, ROFF, CNT, DOWN, ROW))
        n_front = len(V)
        face = getattr(inst, "edge_face", None)
        if face is not None and getattr(p, "motif", None) is not None:
            # a motif standing out on its edge: front face + back face (both with real outward stitch relief!) and a
            # rounded crocheted rim tube all round
            layers = int(getattr(p, "layers", 1))
            gap = (2.45 if layers == 2 else 1.15) * p.thick
            Cb = C
            rim_amp = 0.0
            B_front = V - ROFF
            # ensure front winding faces +face so both front & back normals point cleanly outward
            Nf_tri = vertex_normals(B_front, F)
            if float((Nf_tri @ face).mean()) < 0.0:
                F = F[:, ::-1]
            if getattr(p, "fold", 0.0) > 0 or layers == 2 or inst.along is not None:
                # a folded piece (a leaf rolled into an ear) has no one plane: its back lies a fabric's thickness
                # behind along its own normals; two layers joined by the border round: a plump double rim
                Nf = np.concatenate(nrmls)
                if getattr(p, "opening", None) is not None:
                    Nf = Nf[used]
                if float((Nf @ face).mean()) < 0.0:
                    Nf = -Nf
                # near the foundation chain (T -> 0), the two sides of the chain meet at a line where finite-diff
                # normals can flip or lean apart (opening a slit on the back): blend smoothly to +face there
                chain_w = np.clip(Tt / 0.18, 0.0, 1.0) if inst.along is None else np.ones(len(Tt))
                Nf = _norm(Nf * chain_w[:, None] + np.asarray(face, float)[None, :] * (1.0 - chain_w)[:, None])
                # front relief pushed along +Nf, back relief pushed outward along -Nf (real stitches on BOTH sides!)
                front_h = np.einsum("ij,ij->i", ROFF, Nf)
                back_roff = -Nf * front_h[:, None]
                back = B_front - Nf * gap + back_roff
                ol0 = inst.to_world(p.outline_local(mirror_y=inst.mirror))
                _, io = cKDTree(B_front).query(ol0)
                ol = ol0 - Nf[io] * (gap / 2)
                ol = np.vstack([ol, ol[:1]])
                tube = tube_mesh(ol, np.vstack([Nf[io], Nf[io][:1]]), gap / 2 * (1.18 if layers == 2 else 1.08), sides=8)
                # (the rim is the border round's stitches seen edge-on: plump stitch-sized relief along it)
                tube["UV"] = np.column_stack([tube["UV"][:, 0] / max(w, 1.0), tube["UV"][:, 1] / np.pi])
                rim_amp = (0.24 if layers == 2 else 0.17) * w * relief
                if layers == 2:
                    # (the back leaf is worked in the border round's colour)
                    lastc = chart[-1]
                    Cb = np.tile(self.colours.get(max(set(lastc), key=lastc.count), C[0]), (len(V), 1))
            else:
                nf_plane = np.asarray(face, float)
                front_h = np.einsum("ij,j->i", ROFF, nf_plane)
                back_roff = -nf_plane[None, :] * front_h[:, None]
                back = B_front - nf_plane * gap + back_roff
                ol = inst.to_world(p.outline_local(mirror_y=inst.mirror)) - nf_plane * (gap / 2)
                ol = np.vstack([ol, ol[:1]])
                tube = tube_mesh(ol, np.tile(nf_plane, (len(ol), 1)), gap / 2 * 1.08, sides=8)
                tube["UV"] = np.column_stack([tube["UV"][:, 0] / max(w, 1.0), tube["UV"][:, 1] / np.pi])
                rim_amp = 0.16 * w * relief
            last = chart[-1]
            rim_c = self.colours.get(max(set(last), key=last.count), C[0])
            nV = len(V)
            F = np.concatenate([F, F[:, ::-1] + nV, tube["F"] + 2 * nV])
            V = np.concatenate([V, back, tube["V"]])
            C = np.concatenate([C, Cb, np.tile(rim_c, (len(tube["V"]), 1))])
            UV = np.concatenate([UV, UV, tube["UV"]]); Hh = np.concatenate([Hh, Hh, np.full(len(tube["V"]), 0.6)])
            Tt = np.concatenate([Tt, Tt, np.full(len(tube["V"]), float(p.M))])
            AMP = np.concatenate([AMP, AMP.copy(), np.full(len(tube["V"]), rim_amp)])
            ROFF = np.concatenate([ROFF, back_roff, np.zeros((len(tube["V"]), 3))])
        elif face is not None and not getattr(p, "dish", 0) > 0:      # (a dish has its own rim and back layer)
            # two circles joined at the edge: the back circle in the piece's main colour, a yarn's thickness apart
            gap = 1.1 * p.thick
            back = V - face * gap
            Cb = np.tile(self.colours.get(p.colour, C[0]), (len(V), 1))
            F = np.concatenate([F, F[:, ::-1] + len(V)])
            V = np.concatenate([V, back]); C = np.concatenate([C, Cb])
            UV = np.concatenate([UV, UV]); Hh = np.concatenate([Hh, Hh]); Tt = np.concatenate([Tt, Tt])
        elif inst.app is not None and getattr(inst, "drape_thick", 0.0) > 0 and getattr(p, "motif", None) is not None:
            # a draped fabric accessory (bandana, scarf, cape) with real crocheted thickness:
            # verify front faces outward from parent (so stitched V_front is ALWAYS outside, never behind V_back!)
            parent = inst.app[0]
            Nf = vertex_normals(V, F)
            _, _, NQ = parent.signed_distance(V)
            if float(np.einsum("ij,ij->i", Nf, NQ).mean()) < 0.0:
                F = F[:, ::-1]
                Nf = -Nf
            if getattr(inst, "hang", None):
                # (the two faces stand off along the cloth's own normals: the relief's normals lean at the row
                # edges and opened slits between the rows)
                Nf = np.concatenate(nrmls)
                if float(np.einsum("ij,ij->i", Nf, NQ).mean()) < 0.0:
                    Nf = -Nf
            gap = 1.15 * p.thick * float(inst.drape_thick)
            V_front = V + Nf * (gap * 0.5)
            V_back = V - Nf * (gap * 0.5)
            nV = len(V)
            # plush rounded crocheted border tube along the motif's true outer perimeter (never internal band seams!)
            ol_xy = p.outline(k=160) - p.centre
            ox = ol_xy[:, 0]
            oy = -ol_xy[:, 1] if inst.mirror else ol_xy[:, 1]
            d_ol = np.hypot(np.diff(ox, append=ox[0]), np.diff(oy, append=oy[0]))
            keep_ol = d_ol > 1e-4
            ox, oy = ox[keep_ol], oy[keep_ol]
            t_zero = np.zeros_like(ox)
            saved_push = getattr(inst, "drape_push", None)
            if saved_push is not None:
                # sample smooth push offset from nearest surface vertex so border tracks pushed cloth cleanly
                inst.drape_push = None
                ol_base = inst._draped(ox, oy, t_zero, t_zero, inst.app[1], 0.0)
                inst.drape_push = saved_push
                tree_v = cKDTree(V)
                _, idx_near = tree_v.query(ol_base)
                # compute delta of draped surface vs unpushed surface at nearest vertices?
                # Simpler: project ol_base outward along parent normal to match nearest V height
                _, _, N_ol = parent.signed_distance(ol_base)
                delta_n = np.einsum("ij,ij->i", V[idx_near] - ol_base, N_ol)
                ol_pts = ol_base + np.maximum(0.0, delta_n)[:, None] * N_ol
            else:
                ol_pts = inst._draped(ox, oy, t_zero, t_zero, inst.app[1], 0.0)
                _, _, N_ol = parent.signed_distance(ol_pts)
            ol_pts = np.vstack([ol_pts, ol_pts[:1]])
            N_ol = np.vstack([N_ol, N_ol[:1]])
            tube = tube_mesh(ol_pts, N_ol, gap * 0.48, sides=8)
            tree_c = cKDTree(V)
            _, idx_c = tree_c.query(tube["V"])
            rim_C = C[idx_c]
            # scale border tube UV from mm/radians to stitch units so crocheted edge stitches match fabric gauge
            rim_uv = np.column_stack([tube["UV"][:, 0] / max(w, 1.0), tube["UV"][:, 1] / np.pi])
            F = np.concatenate([F, F[:, ::-1] + nV, tube["F"] + 2 * nV])
            V = np.concatenate([V_front, V_back, tube["V"]])
            C = np.concatenate([C, C, rim_C])
            UV = np.concatenate([UV, UV, rim_uv])
            Hh = np.concatenate([Hh, Hh, np.full(len(tube["V"]), 0.6)])
            Tt = np.concatenate([Tt, Tt, np.full(len(tube["V"]), float(p.M))])
            AMP = np.concatenate([AMP, np.zeros(nV), np.full(len(tube["V"]), 0.17 * w * relief)])
            ROFF = np.concatenate([ROFF, np.zeros((len(V) - n_front, 3))])
        if len(V) > len(AMP):          # back layers / rims: shaded by their own geometry
            pad_n = len(V) - len(AMP)
            AMP = np.concatenate([AMP, np.zeros(pad_n)])
            ROFF = np.concatenate([ROFF, np.zeros((pad_n, 3))])
        if len(V) > n_front:
            # a back layer has the front's stitches (in its own colour: not the chart's when it is worked in one
            # yarn), a rim tube has only its own run of them
            k_back = n_front if len(V) >= 2 * n_front else 0
            same = k_back and np.allclose(C[n_front:2 * n_front], C[:n_front])
            CNT = np.concatenate([CNT, CNT[:k_back], np.tile([-1.0, 0.0, 0.0, 0.0], (len(V) - n_front - k_back, 1))])
            DOWN = np.concatenate([DOWN, DOWN[:k_back], np.zeros(len(V) - n_front - k_back)])
            ROW = np.concatenate([ROW, ROW[:k_back] if same else np.full(k_back, -1.0),
                                  np.full(len(V) - n_front - k_back, -1.0)])
        m = {"name": inst.name, "V": V, "F": F, "C": C, "UV": UV,
             "H": Hh, "T": Tt, "mat": MAT["yarn"], "inst": inst, "AMP": AMP, "ROFF": ROFF,
             "CNT": CNT, "DOWN": DOWN, "ROW": ROW, "CHART": charted, "CB": C.copy(), "ROW_MM": float(p.h), "yarn": kind,
             "TALL": p.tall_rounds()}
        if chenille:
            m["chenille"] = True
        return m

    @staticmethod
    def _scallop(inst, B, fu, wide_there):
        """The last round of a patch (columns along its edge, rows out to it): every loop of its edge stands out.
        wide_there: how wide the round is at each column. Between two petals it is squeezed to nothing: there it stays
        under the fabric, or single points of it stick out."""
        up = inst.app[0].signed_distance(B[:, -1])[2]
        along = np.gradient(B[:, -1], axis=0)
        out = _norm(np.cross(along, up))
        out = out * np.sign(np.einsum("ij,ij->i", out, B[:, -1] - B[:, -2]).sum())
        far = np.linalg.norm(B[:, -1:] - B, axis=-1)
        # (a stitch squeezed narrow has a small loop: as big as a wide one's it was the tooth of a saw)
        wide = np.linalg.norm(along, axis=1) / max(abs(float(fu[1, 0] - fu[0, 0])), 1e-6)
        room = _smooth01((wide_there - 0.25) / 0.5)[:, None]
        amp = PATCH_BULGE * np.minimum(wide, inst.p.w)[:, None] * _smooth01(1.0 - far / PATCH_TURN_MM) * room
        sink = np.einsum("ikj,ij->ik", B - B[:, -1:], up) * (1.0 - room)
        return B + out[:, None] * (amp * np.cos(2 * np.pi * (fu - 0.5)))[..., None] - up[:, None] * sink[..., None]

    def _wing_ribs(self):
        """A flat fan's ribs (part key `ribs`: {"colour", "edge": true} - a bat or dragon wing): surface slip
        stitches worked from the fan's start out to each point of its edging (the wing's fingers), and along its
        upper straight edge (the leading edge) - raised cords of the rib colour on both sides of the membrane."""
        out = []
        defs = {q.get("id"): q for q in self.spec.get("parts", [])}
        for inst in self.inst.values():
            rb = (defs.get(inst.p.id) or {}).get("ribs")
            if not rb or getattr(inst.p, "motif", None) is None:
                continue
            M = float(inst.p.M)
            ths = np.linspace(0.0, 2 * np.pi, 361)
            rim = inst.base(np.full_like(ths, M), ths)
            c0 = inst.base(np.array([0.0]), np.array([np.pi]))[0]
            r = np.linalg.norm(rim - c0, axis=1)
            # the fingers end in the edging's points: where the edge stands furthest out
            tips = [i for i in range(3, 358) if r[i] >= r[i - 3:i + 4].max() - 1e-9 and r[i] > np.median(r) + 0.25 * inst.p.w]
            keep = []
            for i in tips:
                if not keep or i - keep[-1] > 12:
                    keep.append(i)
            th_r = [float(ths[i]) for i in keep]
            n_edge = 0
            if rb.get("edge", True) and rb.get("arm"):
                # a bat wing: the arm (from the body to the joint) and the leading edge (joint to the wing tip)
                th_r += [0.02, 2 * np.pi - 0.02]; n_edge = 2
            elif rb.get("edge", True):
                th_r.append(0.02 if rim[0, 1] >= rim[-1, 1] else 2 * np.pi - 0.02); n_edge = 1
            col = self.colours.get(rb.get("colour", "main"), hex_rgb("#888888"))
            rad = float(rb.get("thickness_mm", 2.2)) / 2
            for k, th in enumerate(th_r):
                is_edge = k >= len(th_r) - n_edge
                # inner finger ribs start just outside the joint so they never pile into a lumpy knot
                ts = np.linspace(0.05 if is_edge else 0.32, M, 20)
                P = inst.base(ts, np.full_like(ts, th))
                N = inst.base_normal(ts, np.full_like(ts, th))
                face = getattr(inst, "edge_face", None)
                rk = rad * (1.18 if is_edge else 0.92)
                if face is not None:
                    # a wing standing on its edge is a fabric with two sides: the slender surface slip-stitch cord
                    # runs through its middle and stands cleanly proud of both sides without bloating
                    half = 0.575 * float(inst.p.thick)
                    P = P - np.asarray(face, float) * half
                    rk = max(rk, half + (0.52 if is_edge else 0.36))
                # (surface slip stitches lie on the fabric as a chain)
                tube = chain_mesh(P, N, rk, float(inst.p.w))
                out.append(dict(tube, name=f"rib@{inst.name}", C=np.tile(col, (len(tube["V"]), 1)), mat=MAT["yarn"],
                                no_seam=True))
        return out

    def _knot_wraps(self, parts):
        """The yarn wrapped round a puffy bow's knot (the pattern's "wrap the middle tightly"): a few turns of the
        bow's own yarn side by side round its narrowest round - a narrow raised band that pinches the two loops
        apart, as on the real toy."""
        out = []
        by = {m["name"]: m for m in parts}
        for inst in self.inst.values():
            tk = getattr(inst, "knot_t", None)
            m = by.get(inst.name)
            if tk is None or m is None:
                continue
            ths = np.linspace(-np.pi, np.pi, 33)                 # (its ends meet behind)
            col = np.asarray(m["C"], float).mean(axis=0)
            h = float(inst.p.h)
            for k in np.arange(BOW_TURNS) - 0.5 * (BOW_TURNS - 1):
                t = float(np.clip(tk + k * 1.7 * BOW_WRAP_MM / h, 0.0, inst.p.M))
                ring = inst.base(np.full_like(ths, t), ths)
                c = ring[:-1].mean(axis=0)
                nrm = _norm(ring - c)
                ring = ring + nrm * (0.5 * float(inst.p.thick) + 0.3 * BOW_WRAP_MM)
                out.append(dict(yarn_strand(ring, nrm, BOW_WRAP_MM), name=f"wrap@{inst.name}"))
                out[-1]["C"] = np.tile(col, (len(out[-1]["V"]), 1))
        return out

    # face ------------------------------------------------------------------------------------------------
    def _face(self, parts):
        from .coats import closed_eye, eye_place
        by_name = {m["name"]: m for m in parts}
        items = []
        for f in self.spec.get("face", []):
            if f.get("mirror") and (f["on"] in self.pairs or f["on"] + "_L" in self.inst):
                a = dict(f, on=self._side(f["on"], "L")); b = dict(copy.deepcopy(f), on=self._side(f["on"], "R"))
                if "rotate" in b:
                    b["rotate"] = -b["rotate"]
                items += [a, b]
            elif f.get("mirror"):
                a = dict(f); b = copy.deepcopy(f)
                if "at" in f:
                    b["at"] = dict(f["at"]); b["at"]["az"] = -f["at"].get("az", 0)
                if "points" in b:
                    b["points"] = [[r, -az] for r, az in f["points"]]
                if "rotate" in b:
                    b["rotate"] = -b["rotate"]
                items += [a, b]
            else:
                items.append(f)
        for k_item, f in enumerate(items):
            inst = self.inst[self._side(f["on"], None)]
            host = by_name[inst.name]
            kind = f["type"]
            n_before = len(parts)
            self._face_item(parts, inst, host, f, kind)
            role, at = ("eye", eye_place(f)) if closed_eye(f) else (f.get("role"), f.get("at"))
            for m in parts[n_before:]:
                # which face item a mesh belongs to (a satin nose is many strands): visible.py groups by it
                m["face_item"] = {"index": k_item, "type": kind, "role": role, "id": f.get("id"), "on": inst.name, "at": at}
                if kind in ("safety_eye", "eye") and m["name"].startswith("felt@"):
                    # (the felt of an eye white is not the bead: told apart by what measures or groups eyes)
                    m["face_item"] = dict(m["face_item"], type="felt", role="white", id=None)

    def _face_item(self, parts, inst, host, f, kind):
        if kind in ("safety_eye", "eye"):
            made = self._eye(inst, host, f, parts)
            parts.extend(made if isinstance(made, list) else [made])
        elif kind == "safety_nose":
            parts.append(self._nose(inst, host, f))
        elif kind in ("stitch", "embroidery", "line"):
            parts.append(self._thread(inst, host, f, parts))
        elif kind == "strap":
            parts.append(self._strap(inst, host, f))
        elif kind == "satin":
            parts.extend(self._satin(inst, host, f))
        elif kind == "blush":
            self._blush(inst, host, f, parts)
        elif kind == "fringe":
            parts.extend(self._fringe(inst, host, f))
        elif kind == "felt":
            parts.append(self._felt(inst, host, f))
        elif kind == "pompom":
            parts.append(self._pompom(inst, host, f))
        elif kind == "button":
            parts.extend(self._button(inst, host, f, parts))
        else:
            self.flags.append(f"face item type {kind!r} not supported")

    def _surface_at(self, inst, host, rnd, az):
        P, n = inst.point(rnd, az)
        # snap to the actual (relief) mesh
        if "_kd" not in host:
            host["_kd"] = cKDTree(host["V"])
        d, i = host["_kd"].query(P)
        return P, n, host["V"][i]

    def _eye(self, inst, host, f, parts=()):
        size = float(f.get("size_mm", 9.0))
        r = size / 2
        P, n, Pm = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        sink = float(f.get("sink", 0.48))
        sculpt_mm = float(f.get("sculpt_mm", 0.0))
        # Two axes. The DOME follows the head's surface (n_dome, nearly the surface normal), so its rim lies snug on
        # the fabric all round and nothing sticks out at the side in profile. The LOOK (pupil, iris ring, glints)
        # turns well toward the viewer in front (n_look): the picture inside the lens is centred where the dome
        # faces forward and is laid out in the plane across the gaze, so at az 30..40 the toy looks at you and not
        # out to the sides.
        fwd = _norm(inst.R[:, 0]) if float(inst.R[:, 0] @ WORLD_Z) > 0.3 else WORLD_Z
        facing = float(n @ fwd) > 0.35
        n_dome = _norm(0.90 * n + 0.10 * fwd) if facing else n
        n_look = _norm(EYE_LOOK_N * n + (1.0 - EYE_LOOK_N) * fwd) if facing else n
        # a safety eye's washer pulls the eye into the fabric: it sits in a soft socket (seat), its rim among the
        # stitches round it, not over them like a button. Needle sculpting (sculpt_mm) deepens that further.
        seat = 0.06 * r if sculpt_mm <= 0 else 0.0
        # (lift_mm: the eye sits on a patch sewn or embroidered there)
        lift = float(f.get("lift_mm", 0.0))
        # (among fat loops or curls it sits higher: they came over its rim)
        over = OVER_LOOPS.get(self.yarn_of(inst.p), 0.0) * inst.p.w
        c = P + n * (r * (0.40 + EYE_PROUD - sink) + 0.20 - 0.65 * sculpt_mm - seat + over + lift)
        if lift > 0.0:                       # (on top of the threads: a big spot of satin is thicker than a small one)
            c = c + n * max(0.0, self._satin_height(inst, P, n, r, parts) - float((c - P) @ n))
        press = (r * 1.48, max(0.20 * r, min(sculpt_mm, 0.55 * r))) if sculpt_mm > 0 else (r * 1.35, 0.18 * r + seat)
        white_mm = float(f.get("white_mm", 0.0) or 0.0)
        if white_mm > 0.0:
            c = c + n * self._felt_lift(host, P, n, c, 0.5 * white_mm, r, press)
        rows = 48
        S = sphere(64, rows)
        aspect = f.get("aspect", 1.0)       # oval eyes: taller than wide
        up = _norm(WORLD_Y - (WORLD_Y @ n_dome) * n_dome)
        side = np.cross(n_dome, up)
        # a cabochon, not a ball: a low dome (EYE_DOME of the radius deep) with a full, softly rounded shoulder
        # (a superellipse profile), as moulded safety eyes are
        SV = _cabochon(S["V"])
        Mx = np.stack([side * r, up * r * aspect, n_dome * r * EYE_DOME], axis=1)
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#151313"))
        # the gaze frame: where the lens faces the viewer most (a gentle shift, never over the rim), and the plane
        # across the gaze in which the pupil is round
        t_l = n_look - (n_look @ n_dome) * n_dome
        shift = EYE_SHIFT * t_l                                # of the radius, toward the viewer's side
        up_l = _norm(WORLD_Y - (WORLD_Y @ n_look) * n_look)
        side_l = np.cross(up_l, n_look)                        # (toward the viewer's right)
        Minv = np.linalg.inv(Mx)

        def _g(l):
            return np.hypot(l[0], l[1]) ** EYE_SHOULDER + max(l[2], 0.0) ** EYE_SHOULDER - 1.0

        def on_dome(q):
            """The lens point in front of q along the gaze (q in world, near the dome)."""
            a0, d0 = Minv @ (q - c), Minv @ n_look
            lo_, hi_ = 0.0, 4.0 * r                              # (inside the cabochon .. well in front of it)
            # start under the surface: slide back along the gaze until inside
            t0 = -(a0[2] / d0[2]) if abs(d0[2]) > 1e-9 else 0.0   # on the dome's base plane
            lo_ = t0
            for _ in range(40):
                mid = 0.5 * (lo_ + hi_)
                if _g(a0 + mid * d0) > 0.0:
                    hi_ = mid
                else:
                    lo_ = mid
            return q + n_look * (0.5 * (lo_ + hi_))

        def dome_normal(p):
            l = Minv @ (p - c)
            rh = max(np.hypot(l[0], l[1]), 1e-9)
            g = np.array([rh ** (EYE_SHOULDER - 2.0) * l[0], rh ** (EYE_SHOULDER - 2.0) * l[1],
                          max(l[2], 1e-9) ** (EYE_SHOULDER - 1.0)])
            return _norm(Minv.T @ g)
        centre = on_dome(c + shift * r)
        # the nearest rim sets the picture's scale: the pupil keeps a ring of iris on every side (the ring itself
        # runs out to the lens's own rim, so it is a little wider on the side the eye looks away from)
        rim = c + np.stack([np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)),
                            np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False)), np.zeros(48)], 1) @ Mx.T
        dr_ = rim - centre
        k_l = 0.5 + 0.5 * float(np.min(np.hypot((dr_ @ side_l) / r, (dr_ @ up_l) / (r * aspect))))

        def seen_at(sv):
            """Where points of the dome lie in the picture: 0 = the pupil's middle, 1 = the nearest rim."""
            dv = sv @ Mx.T + c - centre
            return np.stack([(dv @ side_l) / (r * k_l), (dv @ up_l) / (r * aspect * k_l)], -1)
        pupil = float(np.clip(f.get("pupil", EYE_PUPIL), 0.3, 0.92)) if f.get("iris") else 1.0
        if f.get("iris"):
            SV = _pupil_edge(S["V"], rows, lambda sv: np.linalg.norm(seen_at(sv), axis=-1), pupil)
        rho = np.clip(np.hypot(SV[:, 0], SV[:, 1]), 0.0, 1.0)
        V = SV @ Mx.T + c
        UV = seen_at(SV)
        UV[SV[:, 2] < 0] *= 4.0                                # (the back of the housing: outside the picture)
        er = np.hypot(UV[:, 0], UV[:, 1])
        iris_rgb = None
        C = np.tile(col, (len(V), 1))
        if f.get("iris"):
            # a coloured safety eye: a deep black pupil (EYE_PUPIL of the eye by default) and a thin warm ring of
            # iris round it, lit from below as a glass lens throws the light, a fine dark limbus at the very rim.
            # The vertex colours are the same picture the studio renderer draws per pixel (the GLB carries them).
            iris_rgb = np.asarray(self.colours.get(f["iris"], hex_rgb(f["iris"]) if str(f["iris"]).startswith("#") else col), float)
            ring = (er > pupil) & (rho < 0.97) & (SV[:, 2] >= 0)
            low = np.clip(0.5 - 0.5 * UV[:, 1] / np.maximum(er, 1e-6), 0.0, 1.0)      # 1 at the bottom of the ring
            # dark glass: the ring is a shade under the yarn-card colour, only a little lighter at the bottom, so the
            # eye reads as one deep bead and not as a bright saucer round a hole (the startled, vacant look)
            lit = (EYE_RING[0] + EYE_RING[1] * low ** 1.5) * (1.0 - 0.55 * np.clip((rho - 0.84) / 0.13, 0.0, 1.0))
            iris_s = np.clip(iris_rgb @ [0.3, 0.59, 0.11] + EYE_RING_SAT * (iris_rgb - iris_rgb @ [0.3, 0.59, 0.11]), 0.0, 1.0)
            C[ring] = np.clip(iris_s[None, :] * lit[ring, None], 0.0, 1.0)
        F = S["F"]
        n_dome_v = len(V)
        hl = f.get("highlight")
        if hl:
            # ONE catchlight, laid on the lens in the gaze frame so it sits at the same spot in both eyes: the window of
            # the studio, an upright white oval on the side the light comes from (EYE_GLINT). A second spark as big
            # reads as a glassy stare; how the window fades and the table in the glass are the renderer's.
            k = 1.0 if hl is True else float(hl)
            spots = [(EYE_GLINT[0], EYE_GLINT[1], EYE_GLINT[2] * k / np.sqrt(EYE_GLINT_OVAL[0]), *EYE_GLINT_OVAL)]
            if int(f.get("glints", 1) or 1) >= 2:
                # the eye the picture shows with two catchlights: a small second dot opposite the first
                spots.append((EYE_GLINT_2[0], EYE_GLINT_2[1], EYE_GLINT_2[2] * k, 1.0, 0.0))
            for (u_s, u_u, rad, asp, tilt) in spots:
                p0 = on_dome(centre + (side_l * u_s + up_l * u_u * aspect) * r * k_l)
                nn = dome_normal(p0)
                e2 = _norm(up_l - (up_l @ nn) * nn); e1 = np.cross(e2, nn)
                a1 = np.cos(tilt) * e1 + np.sin(tilt) * e2; a2 = -np.sin(tilt) * e1 + np.cos(tilt) * e2
                H_ = sphere(20, 12)
                HV = H_["V"].copy()
                hr = np.hypot(HV[:, 0], HV[:, 1])
                HV[:, :2] *= (np.maximum(np.abs(HV[:, 0]), np.abs(HV[:, 1])) / np.maximum(hr, 1e-9))[:, None] ** 0.35 if asp < 1 else 1.0
                Mh = np.stack([a1 * r * rad, a2 * r * rad * asp, nn * r * rad * 0.10], axis=1)
                F = np.vstack([F, H_["F"][:, ::-1] + len(V)])         # (its outside out: viewers draw no other side)
                V = np.vstack([V, HV @ Mh.T + p0 + nn * (0.03 + 0.06 * r * rad)])
                C = np.vstack([C, np.tile(hex_rgb("#ffffff"), (len(HV), 1))])
        white = None
        if white_mm > 0.0:
            # an eye white: a felt disc put on the eye's post under the bead, so it shows as a white edge round it
            # (all round, or a crescent on the side it is shifted to: white_at = [out, up] mm, out = away from the
            # toy's middle line). It lies on the yarn round the socket, a shallow cup; a felt part of its own.
            off = f.get("white_at") or [0.0, 0.0]
            out_sgn = 1.0 if float(side @ WORLD_X) * float(n @ WORLD_X) >= 0 else -1.0     # (an eye on a cheek faces out)
            wr = white_mm / 2.0
            nr_, na_ = 6, 56
            rr_ = np.linspace(0.0, 1.0, nr_); aa_ = np.linspace(0, 2 * np.pi, na_, endpoint=False)
            R_, A_ = np.meshgrid(rr_, aa_, indexing="ij")
            wc = c + side * (float(off[0]) * out_sgn) + up * float(off[1]) + n_dome * (EYE_WHITE_LIFT * r)
            WV = (wc + (R_ * np.cos(A_) * wr)[..., None] * side + (R_ * np.sin(A_) * wr * aspect)[..., None] * up
                  + (R_ ** 2 * EYE_WHITE_CUP * r)[..., None] * n_dome)
            # (soft: on the side where the head stands higher it bends up and lies on the loops)
            bend = np.clip((R_ - r / wr) / max(1.0 - r / wr, 1e-6), 0.0, 1.0)
            WV = (WV + n_dome * (bend * self._over_the_yarn(host, WV[-1], n_dome, wr, press))[..., None]).reshape(-1, 3)
            WF = []
            for i_ in range(nr_ - 1):
                for j_ in range(na_):
                    a0 = i_ * na_ + j_; a1 = i_ * na_ + (j_ + 1) % na_
                    b0 = (i_ + 1) * na_ + j_; b1 = (i_ + 1) * na_ + (j_ + 1) % na_
                    WF += [[a0, b1, b0], [a0, a1, b1]]
            white = {"name": f"felt@{inst.name}", "V": WV, "F": np.array(WF),
                     "C": np.tile(hex_rgb(EYE_WHITE), (len(WV), 1)),
                     "UV": np.stack([(WV - wc) @ side, (WV - wc) @ up], -1),
                     "H": np.ones(len(WV)), "mat": MAT["felt"]}
        self.dimples.append((inst.name, c, n, *press, sculpt_mm > 0))
        # the picture's own coordinates in the gaze plane (0 at the pupil's centre .. 1 at the nearest rim) for the
        # renderer's lens; the glints carry none (0, 0) and are told by EYE's count of dome vertices
        UVa = np.zeros((len(V), 2))
        UVa[:n_dome_v] = UV
        eye = {"name": f"eye@{inst.name}", "V": V, "F": F, "C": C,
                "UV": UVa, "H": np.ones(len(V)), "mat": MAT["plastic"],
                "EYE": {"iris": iris_rgb, "pupil": pupil, "n_dome": n_dome_v, "glints": bool(hl),
                        "glint": 0.0 if not hl else min(EYE_GLINT[2] * (1.0 if hl is True else float(hl)) / k_l, 0.6)
                        + (1.0 if int(f.get("glints", 1) or 1) >= 2 else 0.0),
                        "rho": np.where(SV[:, 2] >= 0, rho, 2.0)}}
        return [eye, white] if white is not None else eye

    @staticmethod
    def _satin_height(inst, P, n, r, parts):
        """How high over the fabric's point P the embroidery on that piece stands within r of it (0: there is none)."""
        satin = [m["V"] for m in parts if m["name"] == f"satin@{inst.name}"]
        if not satin:
            return 0.0
        off = np.vstack(satin) - P
        high = off @ n
        here = high[(np.linalg.norm(off - high[:, None] * n, axis=1) < r) & (np.abs(high) < 2.0 * r)]
        return float(np.percentile(here, 95)) if len(here) else 0.0

    def _felt_lift(self, host, P, n, c, wr, r, press):
        """How far an eye goes up for the felt disc on its post: the edge of the disc (radius wr) lies on the loops round the
        socket (`press`: how wide and how deep the eye pulls the fabric in). A small eye's was lost between them."""
        turn = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        side = _norm(np.cross(n, WORLD_Y if abs(float(n @ WORLD_Y)) < 0.9 else WORLD_X))
        ring = P + wr * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.cross(side, n))
        loops = np.percentile((self._project(host, ring, n, 0.0) - P) @ n, 80)
        socket = press[1] * np.exp(-(wr / press[0]) ** 2 * 1.5)
        edge = float((c - P) @ n) + (EYE_WHITE_LIFT + EYE_WHITE_CUP) * r
        return float(np.clip(loops - socket + 0.2 - edge, 0.0, 0.45 * r))

    def _over_the_yarn(self, host, rim, n, wr, press):
        """How far each point of a felt disc's rim (radius wr, points in order round it) has to come up along n to lie on the
        loops of the yarn there, in one soft wave."""
        socket = press[1] * np.exp(-(wr / press[0]) ** 2 * 1.5)
        up = np.maximum((self._project(host, rim, n, 0.0) - rim) @ n - socket + EYE_WHITE_OVER, 0.0)
        near = np.max([np.roll(up, k) for k in range(-3, 4)], axis=0)
        return np.maximum(np.mean([np.roll(near, k) for k in range(-3, 4)], axis=0), up)

    def _nose(self, inst, host, f):
        size = f.get("size_mm", [10, 7])
        if not isinstance(size, list):
            size = [size, size * 0.75]
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        up = _norm(WORLD_Y - (WORLD_Y @ n) * n)
        side = np.cross(n, up)
        shape = f.get("shape", "oval")
        S = rounded_triangle(28, 10) if shape == "triangle" else sphere(24, 14)
        Mx = np.stack([side * size[0] / 2, up * size[1] / 2, n * min(size) * 0.38], axis=1)
        c = P + n * 0.2
        V = S["V"] @ Mx.T + c
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#151313"))
        return {"name": f"nose@{inst.name}", "V": V, "F": S["F"], "C": np.tile(col, (len(V), 1)),
                "UV": np.zeros((len(V), 2)), "H": np.ones(len(V)), "mat": MAT["plastic"]}

    def _thread_path(self, inst, host, pts, lift, sewn=()):
        """Smooth curve across the surface through (round, az) points; cubic spline for >=3 pts (no sharp V kinks).
        `sewn`: the meshes of what is sewn on flat there, which the line goes over."""
        tt = np.array([inst.t_of_round(r) for r, a in pts], float)
        aa = np.array([a for r, a in pts], float)
        # unwrap azimuth along shortest path between consecutive points
        for k in range(len(aa) - 1):
            aa[k + 1] = aa[k] + ((aa[k + 1] - aa[k] + 180.0) % 360.0 - 180.0)
        if len(pts) >= 3:
            # centripetal parameterization prevents overshoot on unevenly spaced smile/brow control points
            seg = np.hypot(np.diff(tt) * 2.5, np.diff(aa) * 0.12)
            seg = np.maximum(seg, 1e-4)
            u = np.concatenate([[0.0], np.cumsum(np.sqrt(seg))])
            us = np.linspace(0.0, u[-1], max(32, 16 * (len(pts) - 1)))
            T = CubicSpline(u, tt, bc_type="natural")(us)
            A = CubicSpline(u, aa, bc_type="natural")(us)
            TA = np.stack([T, inst.theta(A)], -1)
        else:
            s = np.linspace(0, 1, 24)
            T = tt[0] + (tt[1] - tt[0]) * s
            A = aa[0] + (aa[1] - aa[0]) * s
            TA = np.stack([T, inst.theta(A)], -1)
        P = inst.base(TA[:, 0], TA[:, 1])
        if inst.app is not None and len(pts) >= 3:
            # (straight across a flat patch, over its middle too: in rounds and degrees the line ran round that)
            Q = inst.base(tt, inst.theta(aa))
            u = np.concatenate([[0.0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(Q, axis=0), axis=1)))])
            P = CubicSpline(u, Q, bc_type="natural")(np.linspace(0.0, u[-1], len(P)))
            g = np.stack(np.meshgrid(np.linspace(0.0, inst.p.M, 8 * inst.p.N + 1), np.linspace(0.0, 2 * np.pi, 72, endpoint=False),
                                     indexing="ij"), -1).reshape(-1, 2)
            TA = g[cKDTree(inst.base(g[:, 0], g[:, 1])).query(P)[1]]
        if "_kd" not in host:
            host["_kd"] = cKDTree(host["V"])
        N = inst.base_normal(TA[:, 0], TA[:, 1])
        # ride snugly on top of the stitch crowns (CROWNS avoids hovering above curved forehead domes),
        # and smoothly tuck both thread ends into the yarn where the needle enters/exits so brows & smiles never float
        d, idx = host["_kd"].query(P, k=12)
        nb = host["V"][idx]
        proj = np.einsum("ijk,ik->ij", nb - P[:, None, :], N)
        h = np.clip(np.percentile(proj, CROWNS, axis=1), -0.25 * inst.p.w, 0.85 * inst.p.w)
        for m in sewn:
            h = _over_patch(m["V"], P, N, h, inst.p.w)
        if len(h) >= 7:
            ker = np.array([0.08, 0.14, 0.18, 0.20, 0.18, 0.14, 0.08])
            h = np.convolve(np.pad(h, 3, mode="edge"), ker, mode="valid")
        n_pts = len(h)
        s_u = np.linspace(0.0, 1.0, n_pts)
        # smooth needle-entry taper over outer ~15% at both ends: dives cleanly into the plush stitches
        tuck = np.sin(np.pi * s_u) ** 0.32 if n_pts >= 6 else np.ones(n_pts)
        lifts = float(lift) * (1.25 * tuck - 0.45) - 0.45 * (1.0 - tuck) * np.maximum(h, 0.0)
        return P + N * (h + lifts)[:, None], N

    def _thread(self, inst, host, f, parts=()):
        if inst.name == "muzzle" and abs(float(inst.R[:, 2] @ WORLD_Z)) > 0.7:
            azs = [abs(float(pt[1])) for pt in f.get("points", []) if len(pt) >= 2]
            # a smile's corners may rise to the muzzle's sides (az ~90: a W right under a top-front nose, as the
            # concepts draw it); only a line that climbs past the sides onto the upper half rings the nose
            if azs and min(azs) < MUZZLE_SMILE_AZ:
                self.flags.append(
                    f"{inst.name}: embroidered line reaches az {min(azs):.0f} (upper half of a forward muzzle — "
                    f"creates a bull-ring around the nose); keep muzzle smiles on the lower half (az 90..180..-90)"
                )
        th = float(f.get("thickness_mm", 1.3))
        # (lying on the stitches' crowns, only its two ends pulled in: half sunk between plump strands, a small
        # smile broke up into dashes)
        over = 0.6 * OVER_LOOPS.get(self.yarn_of(inst.p), 0.0) * inst.p.w
        flat = [m for m in parts if (o := self.inst.get(m["name"])) is not None and o.app is not None and o.app[0] is inst
                and getattr(o.p, "kind", None) not in ORNAMENTS]
        P, N = self._thread_path(inst, host, f["points"], lift=th * 0.45 + over + float(f.get("lift_mm", 0.0)), sewn=flat)
        tube = floss_mesh(P, N, th / 2)
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#151313"))
        return {"name": f"thread@{inst.name}", "V": tube["V"], "F": tube["F"], "C": np.tile(col, (len(tube["V"]), 1)),
                "UV": tube["UV"], "H": np.ones(len(tube["V"])), "mat": MAT["thread"]}

    def _project(self, host, pts, n, lift):
        """Points near the surface (a tangent-plane drawing) laid snugly onto the relief mesh along n."""
        if "_kd" not in host:
            host["_kd"] = cKDTree(host["V"])
        for _ in range(2):
            d, idx = host["_kd"].query(pts, k=10)
            nb = host["V"][idx]
            h = np.percentile(np.einsum("ijk,k->ij", nb - pts[:, None, :], n), LOOPS, axis=1)
            pts = pts + n * h[:, None]
        return pts + n * lift

    def _pull_loops_flat(self, host, f, c):
        """An embroidered eye (its rim, its stitch of light) with its middle at c: its threads pull the loops under it and
        right beside it flat, as the washer of a bead does. Left standing in a chunky yarn, the next loop took a bite out of an
        eye that was seen from the side."""
        if (f.get("role") not in ("eye", "rim", "glint") and f.get("id") != "eye_ring") or "ROFF" not in host:
            return
        wide = max(float(q.get("width_mm", 0.0)) for q in [f] + self.spec.get("face", [])
                   if q.get("type") == "satin" and q.get("on") == f["on"] and q.get("at") == f["at"])
        reach = 0.5 * wide + EYE_BESIDE * float(self.yarn["stitch_mm"])
        flat = 0.9 * (1.0 - _smooth01((np.linalg.norm(host["V"] - c, axis=1) / reach - 0.7) / 0.6))
        gone = host["ROFF"] * flat[:, None]
        host["V"] = host["V"] - gone
        host["ROFF"] = host["ROFF"] - gone
        host["AMP"] = host["AMP"] * (1.0 - flat)
        host.pop("_kd", None)

    def _over_the_loops(self, host, pts, n, strands, lift):
        """The strands of a satin patch (as many points each) laid on the fabric the way pulled thread lies: over the tops
        of the loops, not down into every gap between them (in a chunky yarn an eye as wide as one stitch came out as
        crumbs). Only the two ends of a strand go down into the fabric."""
        down = np.einsum("ij,j->i", self._project(host, pts, n, 0.0) - pts, n)
        bow = np.sum((pts[:, None] - pts[None]) ** 2, axis=2) / (2.0 * SATIN_SAG)
        top = np.min(np.max(down[None] - bow, axis=1)[None] + bow, axis=1)
        ends = np.zeros((strands, len(pts) // strands), bool)
        ends[:, [0, -1]] = True
        return pts + n * (np.where(ends.ravel(), down, top) + lift)[:, None]

    def _wrap_drawing(self, host, P, n, side, up, xs, ys, lift=0.0, step=1.2, taut=False):
        """A drawing in mm laid ON a curved surface: the point (x, y) of the drawing is where a walk of its length
        from P ends, going its way along the surface (each step re-seated on the fabric around it, the heading
        turned with the surface). Projected flat along one normal instead, a patch as wide as the tip of a muzzle
        it is worked over lost its lower half down the muzzle's side and lay on top like a lid. `taut`: it lies on the
        tops of the loops like a tight cloth, not down between them. `host["tops"]`: where these tops are, if not at LOOPS.
        -> points, their surface normals."""
        if "_kd" not in host:
            host["_kd"] = cKDTree(host["V"])
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        r = np.hypot(xs, ys)
        d = (xs[:, None] * side + ys[:, None] * up) / np.maximum(r, 1e-9)[:, None]
        pts, nn = np.tile(np.asarray(P, float), (len(xs), 1)), np.tile(n, (len(xs), 1))
        k = max(1, int(np.ceil(float(r.max()) / step)))
        for _ in range(k):
            pts = pts + d * (r / k)[:, None]
            _, idx = host["_kd"].query(pts, k=12)
            nb = host["V"][idx]
            c = nb.mean(axis=1)
            m = np.linalg.svd(nb - c[:, None, :], full_matrices=False)[2][:, 2, :]     # the fabric's plane there
            m = m * np.sign(np.einsum("ij,ij->i", m, nn))[:, None]
            m = _norm(0.5 * (m + nn))                       # (half way: a single stitch's bump does not steer it)
            pts = pts - m * np.einsum("ij,ij->i", pts - c, m)[:, None]
            d = d - m * np.einsum("ij,ij->i", d, m)[:, None]
            d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            nn = m
        _, idx = host["_kd"].query(pts, k=10)
        h = np.percentile(np.einsum("ijk,ik->ij", host["V"][idx] - pts[:, None, :], nn), host.get("tops", LOOPS), axis=1)
        if taut:
            # the ground without its loops (each point's mean over a stitch or so), then the ball that rolls over what
            # stands up from it
            far = (xs[:, None] - xs) ** 2 + (ys[:, None] - ys) ** 2
            near = np.exp(-far / (2.0 * TAUT_MM ** 2))
            near /= near.sum(axis=1, keepdims=True)
            nn = _norm(near @ nn)
            ground = near @ pts
            stand = np.einsum("ij,ij->i", pts + nn * h[:, None] - ground, nn)
            bow = far / (2.0 * SATIN_SAG)
            top = np.min(np.max(stand[None] - bow, axis=1)[None] + bow, axis=1)
            pts = pts + nn * np.einsum("ij,ij->i", ground - pts, nn)[:, None]
            return pts + nn * (top + lift)[:, None], nn
        return pts + nn * (h + lift)[:, None], nn

    def _strap(self, inst, host, f):
        """A crocheted chain (or a narrow strip) sewn along the surface: backpack straps, headbands, collars."""
        th = float(f.get("thickness_mm", self.yarn["stitch_mm"] * 0.8))
        wd = float(f.get("width_mm", 0.0))
        if wd > th:
            # a flat strip (a pinafore's shoulder strap): ch N + a few rows of sc, lying flat on the surface
            P, N = self._over_clothes(inst, host, f, th * 0.6)
            tube = ribbon_mesh(P, N, wd, th, gauge=(float(self.yarn["stitch_mm"]), float(self.yarn["round_mm"])))
        else:
            P, N = self._over_clothes(inst, host, f, th * 0.35)
            tube = chain_mesh(P, N, th / 2, float(f.get("link_mm", self.yarn["stitch_mm"] * 0.8)))
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#888888"))
        return dict(tube, name=f"strap@{inst.name}", C=np.tile(col, (len(tube["V"]), 1)), mat=MAT["yarn"],
                    yarn=self._strand_yarn())

    def _over_clothes(self, inst, host, f, lift):
        """The path of a strap along the piece `inst`, `lift` mm off it, over the garments round the toy: the one it belongs to,
        and those put on before that (a backpack over a sweater). What is put on after it (a scarf) covers it."""
        P, N = self._thread_path(inst, host, f["points"], lift=lift)
        Q = inst.signed_distance(P)[1]
        own = str(f.get("id", "")).rsplit("_", 1)[0]
        names = [q.get("name") for q in self.entries if str(q["part"]) == own or str(q["part"]).startswith(own + "_")]
        if not names:
            # (a strap without a name, as a pattern gives it, belongs to the last garment that one of its ends is sewn to)
            ends = [o for o in self._clothes_before(None) if (o._over_points(Q[[0, -1]], N[[0, -1]], 24)[1] < inst.p.w).any()]
            names = [o.name for o in ends[-1:]]
        clothes = self._clothes_before(names[0] if names else None) + [self.inst[n] for n in names if n in self.inst]
        # (a neckband counts with its sweater; a collar or a scarf by itself lies over the straps)
        long = {str(o.p.id) for o in clothes if o.p.N > BAND_ROUNDS}
        clothes = [o for o in clothes if o.name in names or o.p.d.get("group") in long
                   or any(o.p.id == g or str(o.p.id).startswith(g + "_") for g in long)]
        if not clothes:
            return P, N
        up, sunk = np.zeros(len(P)), np.zeros(len(P))
        for o in clothes:
            top = self._cloth_top([o], Q, N)
            up = np.maximum(up, np.where(top > 0.0, top + self._rib_lift(o.p, np.linspace(0, o.p.M, 24)).max(), 0.0))
        up = _eased(up, Q, inst.p.w)
        after = self._names_beside(names[0], after=True) if names else ()
        hangs = [o for o in self.inst.values() if o.name in after and getattr(o, "drape", None) is not None]
        for o in self._clothes_before(names[0], after=True) + hangs if names else []:
            if o.name not in names:
                high, beside = o._over_points(Q, N, 24)
                sunk = np.maximum(sunk, lift + up + UNDER_CLOTH - np.where(beside < 2.0, high, np.inf).min(axis=1))
        for _ in range(3):
            sunk[1:-1] = 0.25 * sunk[:-2] + 0.5 * sunk[1:-1] + 0.25 * sunk[2:]
        return P + (up - sunk)[:, None] * N, N

    def _satin(self, inst, host, f):
        """Satin-stitched patch (an embroidered nose): horizontal strands filling a shape drawn in mm in the
        surface's tangent plane (up = the toy's up), laid over the stitches."""
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        wid = float(f.get("width_mm", f.get("width_st", 3.0) * inst.p.w))
        hgt = float(f.get("height_mm", f.get("height_rounds", 2.0) * inst.p.h))
        shape = f.get("shape", "triangle")
        th = float(f.get("thickness_mm", 1.15))
        up = _norm(WORLD_Y - (WORLD_Y @ n) * n); side = np.cross(n, up)
        if f.get("rotate"):
            a = np.radians(float(f["rotate"]))
            side, up = np.cos(a) * side + np.sin(a) * up, -np.sin(a) * side + np.cos(a) * up
        # dense fine embroidery strands (velvety plush satin nose instead of sparse stacked bars)
        th_eff = min(th, 0.95) if "strands" not in f else th
        nstr = max(6, int(f.get("strands", round(hgt / (th_eff * 0.42)))))
        # offset_mm [right, up] as seen looking at that surface (a highlight on an embroidered eye);
        # lift_mm lays it over earlier embroidery (white satin on black satin)
        off = f.get("offset_mm") or [0, 0]
        self._pull_loops_flat(host, f, P)
        P = P - float(off[0]) * side + float(off[1]) * up
        lift = float(f.get("lift_mm", 0.0))
        out = []
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#151313"))
        # a nose is a plump little cushion (padding stitches under the satin), softly rounded: never a hard flat
        # oval sticker or a razor triangle. "oval" / "triangle" on a nose build as their soft forms
        is_nose = "nose" in (str(f.get("role") or "") + str(f.get("id") or "")).lower()
        if is_nose:
            shape = {"oval": "soft_oval", "triangle": "rounded_triangle"}.get(shape, shape)
            return self._satin_nose(inst, host, f, P, n, side, up, (wid, hgt, shape), col)
        # (what is no nose lies flat: padded as high as a big patch, a spot of a few millimetres was a bead)
        pad = float(f.get("pad_mm", min(0.09 * min(wid, hgt), 0.9)))
        # (how far across the patch each strand lies, its points in the drawing)
        strands, run = [], np.linspace(-1.0, 1.0, 18)
        if shape == "heart":
            # worked from the top edge down, so the dip between the two lobes shows
            nstr = max(7, int(f.get("strands", round(wid / (th_eff * 0.42)))))
            for k in range(nstr):
                u = 2.0 * (k + 0.5) / nstr - 1.0
                top, low = heart_edges(abs(u))
                strands.append(((k + 0.5) / nstr, np.full(18, 0.5 * wid * u),
                                0.25 * hgt * (top + low + (top - low) * run)))
        else:
            for k in range(nstr):
                s_ = (k + 0.5) / nstr                      # 0 top .. 1 bottom
                half = max(0.5 * wid * satin_half(shape, s_), th_eff * 0.45)
                strands.append((s_, half * run, np.full(18, hgt / 2 - s_ * hgt)))
        wrapped = shape == "wedge"
        # (a broad spot goes with the curve of the cheek under it: laid flat, the yarn came over its edge)
        broad = not wrapped and f.get("role") != "eye" and max(wid, hgt) > SATIN_FLAT_MM
        if broad:
            laid, lie = (np.split(q, nstr) for q in self._wrap_drawing(
                host, P, n, side, up, np.concatenate([xs for _, xs, _ in strands]),
                np.concatenate([ys for _, _, ys in strands]), lift, taut=True))
        elif not wrapped:
            flat = P + np.concatenate([xs[:, None] * side + ys[:, None] * up for _, xs, ys in strands])
            laid = np.split(self._over_the_loops(host, flat, n, nstr, lift), nstr)
        for k, (s_, xs, ys) in enumerate(strands):
            # gentle plush dome puff in the center, smoothly tucked into the yarn at both strand ends
            u_x = 1.0 - run ** 2
            dome = np.sqrt(u_x) * np.sin(np.pi * s_)
            edge_tuck = (u_x ** 0.35 - 0.55) * (th_eff * 0.65)
            if wrapped:
                # (a stripe is worked round a forehead: millimetres along the surface)
                pts, nn = self._wrap_drawing(host, P, n, side, up, xs, ys, lift)
                pts = pts + nn * (edge_tuck + pad * dome)[:, None]
            else:
                nn = lie[k] if broad else np.tile(n, (len(xs), 1))
                pts = laid[k] + nn * (edge_tuck + pad * dome)[:, None]
            tube = floss_mesh(pts, nn, th_eff * 0.54, sides=8, dive=0.0)
            out.append({"name": f"satin@{inst.name}", "V": tube["V"], "F": tube["F"],
                        "C": np.tile(col, (len(tube["V"]), 1)), "UV": tube["UV"], "H": np.ones(len(tube["V"])),
                        "mat": MAT["thread"]})
        return out

    def _satin_nose(self, inst, host, f, P, n, side, up, size, col):
        """An embroidered nose, a plump little cushion (padding stitches under the satin) with round corners: fine threads
        side by side from its top edge down, closing in towards its point, and on a triangle one more laid across the
        top. It is worked OVER the tip of a muzzle, in millimetres along the surface."""
        wid, hgt, shape = size
        th = float(np.clip(NOSE_THREAD * wid, *NOSE_THREAD_MM))
        pad = float(f.get("pad_mm", min(0.24 * min(wid, hgt), 1.9)))
        s = np.linspace(0.0, 1.0, 161)                                      # 0 top .. 1 bottom
        edge = np.array([satin_half(shape, v) for v in s])
        lean = NOSE_FAN.get(shape, 0.0)
        xs, ys, rise = [], [], []
        for u in np.linspace(-1.0, 1.0, max(5, int(np.ceil(wid / (0.6 * th))))) * (1.0 - 0.5 * th / wid):
            x = u * (1.0 - lean * s)
            inside = np.flatnonzero(np.abs(x) <= edge)
            if len(inside) < 2:
                continue
            t = np.linspace(s[inside[0]], s[inside[-1]], NOSE_STEPS)
            x = np.interp(t, s, x)
            q = np.linspace(-1.0, 1.0, NOSE_STEPS)
            xs.append(0.5 * wid * x)
            ys.append(hgt * (0.5 - t))
            rise.append(pad * (1.0 - q ** 2) ** 0.4 * np.sqrt(np.clip(1.0 - (x / np.maximum(np.interp(t, s, edge), 1e-3)) ** 2, 0.04, 1.0)))
        if shape in NOSE_BAR:
            x = np.linspace(-1.0, 1.0, NOSE_STEPS) * NOSE_BAR[shape]
            top = np.array([s[np.flatnonzero(edge >= abs(v))[0]] for v in x])
            xs.append(0.5 * wid * x)
            ys.append(hgt * (0.5 - top) - 0.45 * th)
            rise.append(np.full(NOSE_STEPS, 0.45 * pad + 0.55 * th))
        xs, ys, rise = (np.concatenate(v) for v in (xs, ys, rise))
        pts, nn = self._wrap_drawing(host, P, n, side, up, xs, ys, lift=float(f.get("lift_mm", 0.0)), taut=True)
        pts = pts + nn * (rise + 0.1 * th)[:, None]
        out = []
        for k in range(0, len(xs), NOSE_STEPS):
            tube = floss_mesh(pts[k:k + NOSE_STEPS], nn[k:k + NOSE_STEPS], 0.5 * th, sides=8)
            out.append({"name": f"satin@{inst.name}", "V": tube["V"], "F": tube["F"], "C": np.tile(col, (len(tube["V"]), 1)),
                        "UV": tube["UV"], "H": np.ones(len(tube["V"])), "mat": MAT["thread"]})
        return out

    def _fringe(self, inst, host, f):
        """Yarn strands knotted along a line (a lark's head knot per strand, both ends hanging): a unicorn's mane,
        a highland cow's fringe, a lion's mane, doll hair.

        points: the line on the piece as [round, az] points; count: strands along it; length_mm: hanging length;
        droop 0..1: 0 = strands stick out along the surface normal, 1 = they fall straight down; curl (deg):
        curl along their length (curly hair, cow fringe); spread: random variation; colours: list cycled along the
        line (a rainbow mane). ringlet: crocheted curls instead of strands, so many mm across (see _ringlets)."""
        if f.get("ringlet"):
            return self._ringlets(inst, host, f)
        pts = f["points"]
        n = int(f.get("count", 12))
        L = float(f.get("length_mm", 20))
        th = float(f.get("thickness_mm", self.yarn.get("thickness_mm", 1.9) * 1.1))
        droop = float(f.get("droop", 0.6))
        curl = np.radians(float(f.get("curl", 0)))
        spread = float(f.get("spread", 0.15))
        brushed = float(f.get("brushed", 0) or 0)
        rng = np.random.default_rng(int(f.get("seed", 7)))
        cols = f.get("colours") or [f.get("colour", "black")]
        P, N = self._thread_path(inst, host, pts, lift=0.0)
        seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        paths, sides, lengths, colours, draws = [], [], [], [], []
        down = -WORLD_Y
        m = max(12, int(L / 1.2))
        ts = np.linspace(0, 1, m)
        for k in range(n):
            s_ = (k + 0.5) / n * seg[-1]
            i = int(np.clip(np.searchsorted(seg, s_) - 1, 0, len(P) - 2))
            a = (s_ - seg[i]) / max(seg[i + 1] - seg[i], 1e-9)
            p0 = P[i] * (1 - a) + P[i + 1] * a
            nrm = _norm(N[i] * (1 - a) + N[i + 1] * a)
            tang = _norm(P[i + 1] - P[i])
            for half in ((-1, 1) if f.get("doubled", True) else (1,)):
                d0 = _norm(nrm * (1 - droop) + down * droop + rng.normal(0, spread, 3) * 0.6)
                side = _norm(np.cross(d0, tang)) if np.linalg.norm(np.cross(d0, tang)) > 1e-6 else tang
                Lk = L * (1 + rng.normal(0, spread * 0.4))
                ck = curl * (1 + rng.normal(0, 0.15)) * (1.0 if half > 0 else 0.85)
                # the strand leaves the surface along d0, sags toward 'down' (gravity) and curls OUTWARD (away from
                # the surface it is knotted to) by `curl` degrees over its length
                g = _norm(d0 * (1 - ts * droop * 0.6)[:, None] + down * (ts * droop * 0.6)[:, None])
                v = nrm - (g @ nrm)[:, None] * g
                lean = np.linalg.norm(v, axis=1, keepdims=True)
                v = np.where(lean > 1e-6, v / np.maximum(lean, 1e-12), side)
                ang = (ck * ts)[:, None]
                dirs = _norm(g * np.cos(ang) + v * np.sin(ang))
                paths.append(p0 + nrm * th * 0.3 + half * tang * th * 0.35 + np.vstack(
                    [[0, 0, 0], np.cumsum(dirs[:-1] * (Lk / (m - 1)), axis=0)]))
                sides.append(side)
                lengths.append(Lk)
                colours.append(self.colours.get(cols[k % len(cols)], hex_rgb("#888888")))
                if brushed > 0:
                    n_fib = int(12 + 28 * brushed)
                    draws.append((rng.random((n_fib, 5)), rng.normal(0, 0.03, n_fib + 1)))
        if not paths:
            return []
        # strands rest on the toy instead of passing through it
        paths = self._rest_on_toy(inst, f, np.concatenate(paths), th).reshape(-1, m, 3)
        if brushed > 0:
            return self._brushed_strands(inst, f, paths, th, np.array(lengths), brushed, np.array(colours), draws)
        out = []
        for path, side, col in zip(paths, sides, colours):
            out.append(dict(yarn_strand(path, np.tile(side, (m, 1)), th / 2), name=f"fringe@{inst.name}"))
            out[-1]["C"] = np.tile(col, (len(out[-1]["V"]), 1))
        return out

    def _loop_stitches(self, inst, parts=()):
        """The long loops of a piece's loop-stitch rounds: one per stitch, both its ends in the stitch, hanging down over
        the rounds below and lying on the toy. Those that would hang over an eye or a nose are pulled up short beside it."""
        p = inst.p
        rows = [i for i, r in enumerate(p.rounds) if r.loop == "loops"]
        if not rows:
            return []
        chart = self.chart(inst)
        th = 0.8 * float(self.yarn.get("thickness_mm", 1.9))
        rng = np.random.default_rng(11)
        m = 13
        s = np.linspace(0.0, 1.0, m)
        P, S, C = [], [], []
        features = []
        for q in parts:
            if q["name"].split("@")[0] in ("eye", "nose", "satin", "button", "thread") and q["name"].split("@")[-1] == inst.name:
                mid = (q["V"].min(0) + q["V"].max(0)) / 2
                features.append((mid, float(np.linalg.norm(q["V"] - mid, axis=1).max())))
        for i in rows:
            n = p.counts[i]
            t = np.full(n, i + 0.6)
            az = 2 * np.pi * (np.arange(n) + 0.5 - LEAN * t) / n
            p0, nrm = inst.base(t, az), _norm(inst.base_normal(t, az))
            side = _norm(inst.base(t, az + 0.01) - p0)
            out = _norm(nrm * 0.75 - WORLD_Y * 0.65 + rng.normal(0, 0.10, (n, 3)))
            side = _norm(side + rng.normal(0, 0.18, (n, 3)))
            length = p.loop_mm * (1 + rng.normal(0, 0.06, n))
            reach = np.sin(np.pi * s) ** 0.8
            wide = -0.22 * p.w * np.cos(np.pi * s) - 0.20 * p.w * np.sin(2 * np.pi * s)
            sag = 0.35 * reach ** 2                              # (the far end of a loop hangs straighter down)
            dirs = _norm(out[:, None] - WORLD_Y * sag[None, :, None])
            path = p0[:, None] + (length[:, None] * reach)[..., None] * dirs + wide[None, :, None] * side[:, None]
            for c, r in features:
                over = np.linalg.norm(path - c, axis=2).min(axis=1) < r + th
                path[over] = p0[over, None] + (0.3 * p.w * reach)[None, :, None] * dirs[over] \
                    + wide[None, :, None] * side[over, None]
            P.append(path)
            S.append(np.repeat(nrm[:, None], m, axis=1))
            C += [self.colours.get(c, hex_rgb("#888888")) for c in chart[i]]
        P, S = np.concatenate(P), np.concatenate(S)
        P = self._rest_on_toy(inst, {}, P.reshape(-1, 3), th).reshape(P.shape)
        made = []
        for path, nr, col in zip(P, S, C):
            made.append(dict(yarn_strand(path, nr, th / 2, sides=6), name=f"fringe@{inst.name}"))
            made[-1]["C"] = np.tile(col, (len(made[-1]["V"]), 1))
        return made

    def _ringlets(self, inst, host, f):
        """Crocheted curls sewn on by one end along a line: a chain worked back with two stitches in every loop, which rolls
        up into a corkscrew by itself. Each lies on the toy, as the line of its middle runs down it under its own weight, and
        hangs free from where the toy ends. count, length_mm, colours, spread and seed as for strands; ringlet: how thick a
        curl is (mm across); fall: the way they are laid from the line - left or right (the toy's own), front, back."""
        n, L, R = int(f.get("count", 6)), float(f.get("length_mm", 30)), 0.5 * float(f["ringlet"])
        cols = f.get("colours") or [f.get("colour", "black")]
        rng = np.random.default_rng(int(f.get("seed", 7)))
        P, N = self._thread_path(inst, host, f["points"], lift=0.0)
        seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        at = np.linspace(0.0, seg[-1], n) if n > 1 else np.array([0.5 * seg[-1]])
        P, N = (np.stack([np.interp(at, seg, q[:, k]) for k in range(3)], 1) for q in (P, N))
        N = _norm(N)
        way = {"left": WORLD_X, "right": -WORLD_X, "front": WORLD_Z, "back": -WORLD_Z}.get(f.get("fall"), np.zeros(3))
        long = L * np.clip(1.0 + rng.normal(0.0, 0.4 * float(f.get("spread", 0.15)), n), 0.7, 1.3)
        m = max(10, int(np.ceil(L / 1.5)))
        step = (long / (m - 1))[:, None]
        v = way + 1e-3 * WORLD_Z - WORLD_Y
        v = _norm(v - np.einsum("ij,j->i", N, v)[:, None] * N)
        line = [P + 0.5 * R * N]
        for j in range(1, m):
            pull = way * max(0.0, 1.0 - 2.5 * j / m) - WORLD_Y
            q = self._rest_on_toy(inst, f, line[-1] + step * _norm(0.75 * v + 0.25 * pull), 1.5 * R)
            v = _norm(q - line[-1])
            line.append(line[-1] + step * v)
        line = np.stack(line, 1)
        line[:, 1:-1] = 0.25 * line[:, :-2] + 0.5 * line[:, 1:-1] + 0.25 * line[:, 2:]
        T = _norm(np.gradient(line, axis=1))
        U = [_norm(N - np.einsum("ij,ij->i", N, T[:, 0])[:, None] * T[:, 0])]
        for j in range(1, m):                                       # (carried along the line without a twist)
            U.append(_norm(U[-1] - np.einsum("ij,ij->i", U[-1], T[:, j])[:, None] * T[:, j]))
        U = np.stack(U, 1)
        rad = 0.46 * R
        out = []
        for i in range(n):
            turns = max(1.5, long[i] / (2.05 * rad))
            s = np.linspace(0.0, 1.0, int(14 * turns))
            C, u, t = (np.stack([np.interp(s, np.linspace(0, 1, m), q[i, :, k]) for k in range(3)], 1) for q in (line, U, T))
            a = 2 * np.pi * (turns * s + rng.random())
            d = _norm(np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(t, u))
            wide = (R - rad) * np.minimum(1.0, 0.45 + 0.55 * s * long[i] / (0.9 * R)) * (1.0 - 0.25 * s ** 4)
            curl = chain_mesh(C + wide[:, None] * d, d, rad, 0.8 * self.yarn["stitch_mm"], sides=9)
            col = self.colours.get(cols[i % len(cols)], hex_rgb("#888888"))
            out.append(dict(curl, name=f"fringe@{inst.name}", C=np.tile(col, (len(curl["V"]), 1)), mat=MAT["yarn"]))
        return out

    def _worn_over(self, inst):
        """The pieces a head's hair is under: what is worn on that piece, and what is sewn on it."""
        over = {e.get("name") for e in self.entries if e.get("wear") and e.get("on") in (inst.name, inst.p.id)}
        for _ in range(3 if over else 0):
            over |= {e.get("name") for e in self.entries if e.get("on") in over}
        return over

    def _rest_on_toy(self, inst, f, path, th):
        """Loose yarn points pushed out of every piece they would pass through (they lie on the toy)."""
        over = self._worn_over(inst)
        for o in self.inst.values():
            if o is inst and f.get("edge") or o.name in over:
                continue        # knotted into the free edge of a strip: they hang off that edge; a hat lies on the hair
            sd, Q, NQ = o.signed_distance(path)
            dq = np.linalg.norm(path - Q, axis=1)
            # (what passes through a collar or a hem is not inside it: only the fabric itself is in the way)
            hoop = getattr(o.p, "start", None) == "ring" and not o.p.closed and getattr(o.p, "stuff", "none") == "none"
            near = dq < (o.p.thick + th if hoop else 1.2 * o.p.max_radius())
            # off the side of an open rim the nearest-sample normal does not face the point: no push there
            facing = np.abs(sd) > 0.5 * dq - 1e-6
            # ... and nothing outside the piece's own bounds is inside it (a ring scarf's inward normals
            # reached strands a hand's width below it)
            Pk = o.kd()[1]
            inbox = np.all((path > Pk.min(0) - 1.0) & (path < Pk.max(0) + 1.0), axis=1)
            push = np.where(near & facing & inbox & (sd < th * 0.6), th * 0.6 - sd, 0.0)
            path = path + NQ * push[:, None]
        return path

    def _brushed_strands(self, inst, f, paths, th, lengths, b, colours, draws):
        """The strands of a brushed fringe (`brushed` 0..1), one mesh each: a strand's knot keeps a short twisted root, then
        the plies are combed apart into a soft fan of fine fibres that widens toward the tip - a fluffy ruff, mane or tuft
        instead of a bundle of stiff cords (a grass skirt). paths: (strands, points, 3); draws: to each strand the random
        numbers of its fibres (0..1, five a fibre) and of their shades."""
        S, m = paths.shape[:2]
        T = _norm(np.gradient(paths, axis=1))
        U = _norm(np.cross(T, _aside(T)))
        W = np.cross(T, U)
        t = np.linspace(0.0, 1.0, m)
        root = 0.16
        grow = np.clip((t - root) / (1 - root), 0, 1) ** 0.7
        R = b * (0.9 * th + 0.24 * lengths[:, None]) * grow          # the fan's radius along the strand
        fr = max(0.1, th * 0.12)
        u = np.stack([q for q, _ in draws])
        ang, wav, ph = (q[..., None] for q in (2 * np.pi * u[..., 0], 1.5 + 2.0 * u[..., 2], 2 * np.pi * u[..., 3]))
        rad = np.sqrt(0.04 + 0.96 * u[..., 1])[..., None]            # spread evenly over the fan's section
        a = ang + 0.8 * np.sin(wav * np.pi * t + ph)                 # each fibre waves a little
        r = R[:, None] * rad * (1 + 0.18 * np.sin(wav * 1.7 * np.pi * t + ph))
        P = paths[:, None] + U[:, None] * (np.cos(a) * r)[..., None] + W[:, None] * (np.sin(a) * r)[..., None]
        keep = np.maximum(4, (m * (0.78 + 0.22 * u[..., 4])).astype(int))      # cut ends at different lengths
        there = np.arange(m) < keep[..., None]
        P[there] = self._rest_on_toy(inst, f, P[there], fr * 2)

        # every strand: its root, then its fibres; tubes of as many rings are made together
        r_idx = max(3, int(root * m) + 2)
        rings = np.concatenate([np.full((S, 1), r_idx), keep], 1)
        n_side = np.where(np.arange(rings.shape[1]) == 0, 6, 4)
        nV, nF = rings * n_side + 2, 2 * rings * n_side
        v0, f0 = (np.concatenate([np.zeros((S, 1), int), np.cumsum(q, 1)], 1) for q in (nV, nF))      # (within its strand)
        shade = np.stack([q for _, q in draws])
        size, faces = v0[:, -1], f0[:, -1]
        vs, fs = (np.concatenate([[0], np.cumsum(q)]) for q in (size, faces))
        V, UV, C = np.empty((vs[-1], 3)), np.empty((vs[-1], 2)), np.empty((vs[-1], 3))
        F = np.empty((fs[-1], 3), np.int64)
        for k, sides_ in ((0, 6), (1, 4)):
            for n in np.unique(rings[:, :1] if k == 0 else rings[:, 1:]):
                i, j = np.nonzero((rings == n) & (n_side == sides_))
                line = paths[i, :n] if k == 0 else P[i, j - 1, :n]
                tube = tubes_mesh(line, th * 0.42 if k == 0 else fr, sides=sides_)
                at = (vs[i] + v0[i, j])[:, None] + np.arange(tube["V"].shape[1])
                V[at], UV[at] = tube["V"], tube["UV"]
                C[at] = np.clip(colours[i] * (1.09 + shade[i, j])[:, None], 0, 1)[:, None]    # combed fibre catches the light
                F[(fs[i] + f0[i, j])[:, None] + np.arange(len(tube["F"]))] = tube["F"] + v0[i, j][:, None, None]
        out = []
        for i in range(S):
            at, k = slice(vs[i], vs[i + 1]), rings.shape[1]
            # (export.light_fibres thins these)
            fib = np.stack([v0[i, :-1], rings[i], n_side, np.full(k, 2), np.arange(k) == 0], -1).astype(np.int64)
            out.append({"name": f"fringe@{inst.name}", "V": V[at], "F": F[fs[i]:fs[i + 1]], "C": C[at], "UV": UV[at],
                        "H": np.full(size[i], 0.55), "mat": MAT["yarn"], "FIBRES": fib})
        return out

    def _blush(self, inst, host, f, parts):
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        # `size_mm`: one number is a round blush; [width, height] is an oval, its width laid round the piece and
        # its height up the piece (a cheek on the turn of a head is rubbed in wider than tall to LOOK round from
        # the front)
        s = f.get("size_mm", 8)
        wide, tall = (float(s[0]), float(s[1])) if isinstance(s, (list, tuple)) else (float(s), float(s))
        col = self.colours.get(f.get("colour", "pink"), hex_rgb(BLUSH_COLOUR))
        strength = float(f.get("strength", 0.72))
        # measure on the base surface under stitch relief so stitch crowns & valleys blend smoothly without speckling
        V = host["V"] - host["ROFF"] if "ROFF" in host and len(host["ROFF"]) == len(host["V"]) else host["V"]
        D = V - P
        across = np.cross(inst.R[:, 2], n)
        if wide == tall or float(np.linalg.norm(across)) < 1e-6:   # round, or on a pole (no "round the piece" there)
            u = np.linalg.norm(D, axis=1) / max(min(wide, tall) / 2, 1e-6)
        else:
            across = _norm(across)
            up = np.cross(n, across)
            u = np.sqrt((D @ across / (wide / 2)) ** 2 + (D @ up / (tall / 2)) ** 2
                        + (D @ n / (min(wide, tall) / 2)) ** 2)
        # a blush rubbed in with a dry brush: strongest in the middle, thinning out evenly to nothing a little past
        # `size_mm` (measured on photos of blushed toys: no core, no edge), and half see-through - it dyes the yarn
        # rosy, a dark or an orange yarn too, instead of lying on it as a pale patch
        w = strength * np.exp(-BLUSH_FALL * np.clip(u, 0.0, 4.0) ** BLUSH_POW)
        light = host["C"][:, :3] @ [0.30, 0.59, 0.11]
        mask = _smooth01((np.median(light) - light - 0.10) / 0.15) * _smooth01((0.38 - light) / 0.15)
        w = w * (1.0 - (1.0 - BLUSH_ON_MASK) * mask)
        w = np.where(w < 0.004, 0.0, w)
        host["C"] = rubbed(host["C"], col, w[:, None])
        # (kept apart from the yarn's own colour too: the renderer colours stitch by stitch, render.stitch_yarn)
        t0 = host.get("TINT")
        t0 = np.zeros((len(w), 4)) if t0 is None else t0
        host["TINT"] = np.hstack([t0[:, :3] * (1 - w[:, None]) + col * w[:, None],
                                  1 - (1 - t0[:, 3:]) * (1 - w[:, None])])

    @staticmethod
    def _bows_away(inst, P, n, r):
        """How a surface curves away round its point P: it is so many times the square of the distance (mm) from the normal n
        there below P; measured `r` mm out. 0 where it is flat or hollow."""
        a = np.arange(8) * np.pi / 4
        e1 = _norm(np.cross(n, WORLD_X if abs(n[0]) < 0.9 else WORLD_Y))
        ring = P + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * np.cross(n, e1))
        return max(0.0, float(np.median(inst.signed_distance(ring)[0]))) / (r * r)

    def _pompom(self, inst, host, f):
        """A yarn pompom (wound round a pompom maker or two card rings, tied in the middle, the loops cut and
        trimmed to a ball of `size_mm`) sewn on at `at`: a dense ball of cut strands standing out from its tied middle,
        which sits a little less than its radius off the surface (it is sewn by the tie, the strands puff round it).
        Where a strand is cut its plies spring apart, so the ball's outside is all little brushes of fibre.
        `count` strands (default from the size: the cut ends that show), `seed` varies them."""
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        D = float(f.get("size_mm", 35.0))
        R = D / 2
        th = float(self.yarn.get("thickness_mm", 1.9))
        cnt = int(f.get("count", np.clip(POMPOM["ENDS"] * (D / th) ** 2, 120, 1400)))
        k = int(np.clip(POMPOM["FIBRES"] // cnt, 5, 16))        # fibres of one cut end
        rng = np.random.default_rng(int(f.get("seed", 11)))
        # `sink` (mm): tied down hard on an unstuffed crown, the ball sits that much deeper in the hat's soft top
        # (a slouchy beanie's crown gathers round the tie; at most half its radius)
        C = P + n * (0.88 * R - float(np.clip(float(f.get("sink", 0.0)), 0.0, 0.5 * R)))
        i = np.arange(cnt) + 0.5
        phi, tht = np.arccos(1 - 2 * i / cnt), np.pi * (1 + 5 ** 0.5) * i
        dirs = np.stack([np.cos(tht) * np.sin(phi), np.cos(phi), np.sin(tht) * np.sin(phi)], 1)
        dirs = _norm(dirs + rng.normal(0, 0.05, dirs.shape))
        e1 = _norm(np.cross(dirs, np.where(np.abs(dirs[:, :1]) < 0.9, WORLD_X, WORLD_Y)))
        e2 = np.cross(dirs, e1)
        # each fibre: its place in the strand (a disc), turned a little on the way out, further apart at the cut
        rad, ang = np.sqrt(rng.uniform(0.02, 1.0, (cnt, k))), rng.uniform(0, 2 * np.pi, (cnt, k))
        long = R * (1 + rng.normal(0, POMPOM["UNEVEN"], (cnt, 1))) * (1 - 0.13 * rng.uniform(0, 1, (cnt, k)) ** 2)
        t = np.linspace(0.0, 1.0, 6)
        out = POMPOM["ROOT"] + (1 - POMPOM["ROOT"]) * t
        wide = 0.5 * th * (0.75 + POMPOM["SPLAY"] * t ** 2)
        a = ang[..., None] + 1.1 * t + 0.5 * rng.normal(0, 1, (cnt, k, 1)) * t ** 2
        X = (dirs[:, None, None] * (long[..., None] * out)[..., None]
             + e1[:, None, None] * (np.cos(a) * rad[..., None] * wide)[..., None]
             + e2[:, None, None] * (np.sin(a) * rad[..., None] * wide)[..., None]).reshape(-1, len(t), 3)
        # (the twist it was spun with stays in every fibre as a soft wave)
        wave = rng.uniform(0, 2 * np.pi, (len(X), 1)) + 5.5 * t
        lean, way = rng.uniform(0, POMPOM["LEAN"], (len(X), 1)) * (1 - POMPOM["ROOT"]) * R, rng.uniform(0, 2 * np.pi, (len(X), 1))
        c = 0.24 * th * (0.3 + 0.7 * t) * np.cos(wave) + lean * t ** 2 * np.cos(way)
        d = 0.24 * th * (0.3 + 0.7 * t) * np.sin(wave) + lean * t ** 2 * np.sin(way)
        X = X + np.repeat(e1, k, axis=0)[:, None] * c[..., None] + np.repeat(e2, k, axis=0)[:, None] * d[..., None]
        # on the crown they are pushed aside: they fan out over it instead of going through, and go down with it all round
        flat = X - (X @ n)[..., None] * n
        bow = self._bows_away(inst, P, n, 0.6 * R)
        low = np.minimum(X @ n + float((C - P) @ n) + bow * np.einsum("...i,...i->...", flat, flat) - 0.35 * th, 0.0)
        X = X - low[..., None] * n + _norm(flat + 1e-9) * (-0.35 * low)[..., None]
        soft = np.repeat(dirs, k, axis=0)
        # (the cut ends catch the light, between them it is deep: drawn all in one tone the ball read as a burr)
        base = np.asarray(self.colours.get(f.get("colour", "black"), hex_rgb("#888888")), float)
        tone = np.repeat(rng.normal(1.0, 0.03, cnt), k) * rng.normal(1.0, 0.015, len(X))
        col = np.clip(base * POMPOM_LIFT * tone[:, None, None] * (0.8 + 0.2 * t ** 0.7)[None, :, None], 0.0, 1.0)
        m = fibre_tubes(C + X, POMPOM["THICK"] * th * (1.0 - 0.35 * t ** 3), soft, col)
        # the packed strands under the cut ends: a dense ball, no daylight between the strands
        core = sphere(96, 60)
        cv = core["V"] * (POMPOM["CORE"] * R * rng.uniform(0.94, 1.0, (len(core["V"]), 1)))
        side = cv - (cv @ n)[:, None] * n
        cv = cv - np.minimum(cv @ n + float((C - P) @ n) + bow * np.einsum("ij,ij->i", side, side), 0.0)[:, None] * n
        nv = len(m["V"])
        return {**m, "name": f"pompom@{inst.name}", "V": np.vstack([m["V"], C + cv]),
                "N": np.vstack([m["N"], core["V"]]), "F": np.vstack([m["F"], core["F"] + nv]),
                "C": np.vstack([m["C"], np.clip(base * POMPOM_LIFT * rng.uniform(0.55, 0.95, (len(cv), 1)), 0, 1)]),
                "UV": np.zeros((nv + len(cv), 2)), "H": np.concatenate([m["H"], np.full(len(cv), LOOSE)]),
                "SOLID": nv}

    def _felt(self, inst, host, f):
        """A felt or crocheted flat shape glued/sewn on (ellipse in mm, rotated), following the surface."""
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        a, b = f.get("size_mm", [10, 7])
        rot = np.radians(f.get("rotate", 0.0))
        up = _norm(WORLD_Y - (WORLD_Y @ n) * n); side = np.cross(n, up)
        e1 = np.cos(rot) * side + np.sin(rot) * up; e2 = -np.sin(rot) * side + np.cos(rot) * up
        holes = self._felt_holes(inst, P, n, max(a, b))
        nr, na = (8, 48) if not holes else (18, 96)
        rr = np.linspace(0, 1, nr); aa = np.linspace(0, 2 * np.pi, na, endpoint=False)
        R_, A_ = np.meshgrid(rr, aa, indexing="ij")
        X, Y = R_ * np.cos(A_), R_ * np.sin(A_)
        if f.get("shape") == "teardrop":
            # an egg drawn out to a soft point at the bottom (before the tilt): a dog's mask round an eye that runs
            # down towards the muzzle, a panda's eye patch
            X = X * (1.0 + 0.24 * Y)
            Y = Y * (1.0 + 0.22 * np.clip(-Y, 0.0, None))
            X = X / np.abs(X).max()
            Y = (Y - 0.5 * (Y.max() + Y.min())) / (0.5 * (Y.max() - Y.min()))
        pts = P + (X * a / 2)[..., None] * e1 + (Y * b / 2)[..., None] * e2
        pts = pts.reshape(-1, 3)
        snapped = np.zeros(len(pts), bool)
        for hc, hr in holes:
            # the eye goes on over the felt (its post through a snipped hole): the felt stops at the bead's rim
            dv = pts - hc
            dv = dv - np.outer(dv @ n, n)
            dist = np.linalg.norm(dv, axis=1)
            inside = dist < hr
            if inside.any():
                u = np.where(dist[inside, None] > 1e-6, dv[inside] / np.maximum(dist[inside, None], 1e-6), e1)
                pts[inside] = hc - n * float((hc - P) @ n) + u * hr
                snapped |= inside
        if "_kd" not in host:
            host["_kd"] = cKDTree(host["V"])
        d, idx = host["_kd"].query(pts, k=8)
        nb = host["V"][idx]
        h = np.einsum("ijk,k->ij", nb - pts[:, None, :], n).max(axis=1)
        # a small shape glued on a bigger one (a peacock's eye spot on its ring) lies on top of it, whichever is named
        # first: at the same height the two showed through each other in scraps
        level = 0
        for g in self.spec.get("face", []):
            if g is f or g.get("type") != "felt" or g.get("on") != f.get("on") or "at" not in g:
                continue
            ga, gb = g.get("size_mm", [10, 7])
            if ga * gb <= a * b * 1.02:
                continue
            for az in {float(g["at"].get("az", 0)), -float(g["at"].get("az", 0)) if g.get("mirror") else float(g["at"].get("az", 0))}:
                if np.linalg.norm(self._surface_at(inst, host, g["at"]["round"], az)[0] - P) < 0.5 * min(ga, gb):
                    level += 1
                    break
        top = np.maximum(h, 0) + 0.5 + FELT_THICK_MM * level
        # (a sheet of wool: it bridges the small dips between the stitches, and its cut edge is soft and round)
        rim = pts.reshape(nr, na, 3)[-1] - P
        flat = ~snapped
        top[flat] = 0.35 * top[flat] + 0.65 * _sheet(pts[flat], top[flat], 1.6)
        V = pts + n * top[:, None]
        out = _norm(rim - np.outer(rim @ n, n))
        edge = V[-na:]
        V = np.vstack([V[:-na], edge - out * (0.30 * FELT_THICK_MM), edge + n * (-0.22 * FELT_THICK_MM),
                       edge + out * 0.12 - n * (0.75 * FELT_THICK_MM), edge - n * (1.7 * FELT_THICK_MM)])
        snapped = np.concatenate([snapped, np.zeros(3 * na, bool)])
        nr += 3
        F = []
        for i in range(nr - 1):
            for j in range(na):
                a0 = i * na + j; a1 = i * na + (j + 1) % na; b0 = (i + 1) * na + j; b1 = (i + 1) * na + (j + 1) % na
                for tri in ([a0, b1, b0], [a0, a1, b1]):
                    if not snapped[tri].all():
                        F.append(tri)
        col = self.colours.get(f.get("colour", "black"), hex_rgb("#151313"))
        d = V - P
        return {"name": f"felt@{inst.name}", "V": V, "F": np.array(F), "C": np.tile(col, (len(V), 1)),
                "UV": np.stack([d @ e1, d @ e2 + 0.7 * (d @ n)], -1), "H": np.ones(len(V)), "mat": MAT["felt"]}

    def _button(self, inst, host, f, parts):
        """A real button sewn on: a round disc with a raised soft rim, 2 or 4 holes and the thread that goes through them.
        `material`: "plastic" (glossy, the default) or "wood"; `holes`: 2 or 4; `thread`: its colour."""
        size = float(f.get("size_mm", 8.0)); r = size / 2.0
        four = int(f.get("holes", 4 if size >= 7.0 else 2)) == 4
        wood = f.get("material") == "wood"
        P, n, _ = self._surface_at(inst, host, f["at"]["round"], f["at"].get("az", 0))
        # it lies on whatever cloth is topmost there: a bib or a coat front over the body it is named on
        own = next((q["name"] for q in reversed(self.entries) if str(f.get("id", "")).startswith(str(q["part"]) + "_")), None)
        later = {o.name for o in self._clothes_before(own, after=True)}
        off = np.vstack([m["V"][_in_box(m["V"], P - 9.0 - r, P + 9.0 + r)] for m in parts
                         if m["mat"] == MAT["yarn"] and m["name"] not in later]) - P
        up_ = off @ n
        # (... and a sweater under that)
        most = max(8.0, 5.0 + float(self._cloth_top(self._clothes_before(own), P[None], n[None])[0]))
        off = up_[(np.linalg.norm(off - up_[:, None] * n, axis=1) < 0.9 * r) & (up_ > -2.0) & (up_ < most)]
        lift = float(off[off > off.max() - 1.4].mean()) if len(off) else 0.0
        rot = np.radians(f.get("rotate", 0.0))
        up = _norm(WORLD_Y - (WORLD_Y @ n) * n); side = np.cross(up, n)
        e1 = np.cos(rot) * side + np.sin(rot) * up; e2 = -np.sin(rot) * side + np.cos(rot) * up
        base = P + n * (lift + float(f.get("lift_mm", 0.0)) - 0.1)
        thick = float(np.clip(0.24 * size, 1.3, 2.6))
        # its profile from the middle out: a shallow dish, a round rim, the side
        rr = np.array([0, .10, .19, .28, .37, .46, .55, .63, .70, .76, .82, .88, .93, .97, .995, 1.0, .985, .95])
        zz = np.array([.70, .70, .70, .70, .70, .70, .71, .75, .83, .93, .99, 1.0, .96, .87, .72, .52, .25, 0.0]) * thick
        na = 56
        th = np.linspace(0, 2 * np.pi, na, endpoint=False)
        XY = (rr[:, None, None] * r * np.stack([np.cos(th), np.sin(th)], -1)[None]).reshape(-1, 2)
        Z = np.repeat(zz, na)
        gap, hole = (0.245 if four else 0.27) * r, max(0.115 * r, 0.42)
        at = gap * (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) if four else np.array([[1.0, 0], [-1.0, 0]]))
        drop = np.zeros(len(XY), int)
        for k, c in enumerate(at, 1):
            dv = XY - c
            dist = np.linalg.norm(dv, axis=1)
            inside = dist < 1.35 * hole
            XY[inside] = c + dv[inside] / np.maximum(dist[inside, None], 1e-6) * hole
            drop[inside] = k
        F = []
        for i in range(len(rr) - 1):
            a0 = i * na + np.arange(na); a1 = i * na + (np.arange(na) + 1) % na
            F += [np.stack([a0, a0 + na, a1 + na], -1), np.stack([a0, a1 + na, a1], -1)]
        F = np.concatenate(F)
        k = drop[F]
        F = F[~((k[:, 0] > 0) & (k[:, 0] == k[:, 1]) & (k[:, 1] == k[:, 2]))]
        col = np.asarray(self.colours.get(f.get("colour", "wood" if wood else "white"), hex_rgb(WOOD if wood else "#f6f1e7")), float)
        C = np.tile(col, (len(XY), 1))
        # the holes' walls, down into the dark under the button
        for c in at:
            m = 14
            t = np.linspace(0, 2 * np.pi, m, endpoint=False)
            ring = c + 1.02 * hole * np.stack([np.cos(t), np.sin(t)], -1)
            o = len(XY)
            XY = np.vstack([XY, ring, ring, c[None]])
            Z = np.concatenate([Z, np.full(m, 0.70 * thick), np.full(m, 0.25 * thick), [0.25 * thick]])
            C = np.vstack([C, np.tile(0.55 * col, (m, 1)), np.tile(0.22 * col, (m + 1, 1))])
            j = np.arange(m); j1 = (j + 1) % m
            F = np.vstack([F, np.stack([o + j, o + j1, o + m + j1], -1), np.stack([o + j, o + m + j1, o + m + j], -1),
                           np.stack([o + m + j, o + m + j1, np.full(m, o + 2 * m)], -1)])
        V = base + XY[:, :1] * e1 + XY[:, 1:] * e2 + Z[:, None] * n
        rng = np.random.default_rng(zlib.crc32(f"{inst.name}{f.get('id')}{f['at']}".encode()))
        disc = {"name": f"button@{inst.name}", "V": V, "F": F, "C": C, "UV": np.zeros((len(V), 2)),
                "H": np.full(len(V), wood_grain(col)), "mat": MAT["wood" if wood else "button"],
                "NB": np.column_stack([XY, Z]) + rng.uniform(-60, 60, 3)}
        # the thread: across, from hole to hole, two strands side by side
        rad = float(np.clip(0.055 * size, 0.30, 0.45))
        tc = self.colours.get(f.get("thread", "dark" if "dark" in self.colours else f.get("colour", "white")), 0.45 * col)
        out = [disc]
        for a, b in (((0, 2), (1, 3)) if four else ((0, 1),)):
            way = _norm(at[b] - at[a]); off = np.array([-way[1], way[0]]) * rad * 0.95
            for s_ in (-1, 1):
                q = np.linspace(0, 1, 12)[:, None]
                xy = at[a] * (1 - q) + at[b] * q + s_ * off
                z = 0.70 * thick + rad * (0.75 + 0.9 * np.sin(np.pi * q[:, 0]) ** 0.6 * (1.0 if a == 0 else 1.7))
                path = base + xy[:, :1] * e1 + xy[:, 1:] * e2 + z[:, None] * n
                m = floss_mesh(path, np.tile(n, (len(path), 1)), rad, sides=9, dive=2.2)
                out.append(dict(m, name=f"button@{inst.name}", C=np.tile(tc, (len(m["V"]), 1)), H=np.ones(len(m["V"])),
                                mat=MAT["thread"]))
        return out

    def _felt_holes(self, inst, P, n, extent):
        """[(centre, radius)] of the eyes on this piece that a felt shape centred at P reaches: the felt goes under
        them, so it stops at the bead (or at its white felt disc)."""
        out = []
        for e in self.spec.get("face", []):
            if e.get("type") not in ("safety_eye", "eye") or "at" not in e:
                continue
            try:
                if self.inst[self._side(e["on"], None)] is not inst:
                    continue
            except KeyError:
                continue
            size = e.get("size_mm", 9.0)
            r = float(size if np.isscalar(size) else size[0]) / 2.0
            r = max(r, float(e.get("white_mm", 0.0) or 0.0) / 2.0)
            azs = [e["at"].get("az", 0)] + ([-e["at"].get("az", 0)] if e.get("mirror") else [])
            for az in azs:
                C, _ = inst.point(float(e["at"]["round"]), float(az))
                C = np.asarray(C, float)
                dv = C - P
                if np.linalg.norm(dv - (dv @ n) * n) < extent / 2.0 + r:
                    out.append((C, 0.86 * r))          # (a little less: its cut edge is under the bead)
        return out


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _points_over(tree, P, X, N, k):
    """The k of the points P (their `tree`) nearest to each point X: how high they are over it along N, how far beside it."""
    v = P[tree.query(X, k=[*range(1, k + 1)], workers=_workers(len(X)))[1]] - X[:, None]
    up = np.einsum("ikj,ij->ik", v, N)
    return up, np.linalg.norm(v - up[..., None] * N[:, None], axis=2)


def _over_patch(V, P, N, h, w):
    """The heights `h` of an embroidered line over the points P of a piece (normals N), where a patch with the vertices V is
    sewn on that piece: most of the line on the patch, it is worked through both and lies on top (a closed eye drawn on a
    panda's head was under its eye patch). A line that only runs in under the patch stays as it is."""
    tree = cKDTree(V)
    on = _points_over(tree, V, P + h[:, None] * N, N, 1)[1][:, 0] < 0.5 * w
    if on.mean() < LINE_ON_PATCH:
        return h
    for _ in range(2):          # (from under the patch the nearest stitches are its lowest: once more from their height)
        up = np.percentile(_points_over(tree, V, P + h[:, None] * N, N, 12)[0], CROWNS, axis=1)
        h = np.where(on, np.maximum(h, h + up), h)
    return h


def _eased(up, X, w):
    """How high something sewn on over the edge of a garment lies at its points X, where the cloth under them is `up` high:
    it comes down from the cloth in an easy slope (`w`: how wide a stitch is)."""
    far = np.linalg.norm(X[:, None] - X[None], axis=2)
    up = (up - CLOTH_SLOPE * np.maximum(far - w, 0.0)).max(axis=1)
    near = np.exp(-((far / (0.5 * w)) ** 2))
    return np.maximum(near @ up / near.sum(axis=1), 0.0)


def _soft_corners(X, Y, r):
    """The points of a flat rectangle about its middle, its corners round: what lies in the last `r` mm both ways goes onto
    a quarter of a disc (yarn turns a corner in a curve; a cut one made a pocket or a bib a paper card)."""
    a, b = np.abs(X).max(), np.abs(Y).max()
    r = min(r, 0.8 * a, 0.8 * b)
    p, q = (np.clip(1.0 - (half - np.abs(Z)) / r, 0.0, 1.0) for half, Z in ((a, X), (b, Y)))
    return (X - np.sign(X) * r * p * (1.0 - np.sqrt(1.0 - 0.5 * q * q)),
            Y - np.sign(Y) * r * q * (1.0 - np.sqrt(1.0 - 0.5 * p * p)))


def _on_grid(Q, x, y, X, Y):
    """The values Q on the grid x by y at the points (X, Y) of it, bilinear."""
    i, j = (np.clip(np.interp(P, g, np.arange(len(g), dtype=float)), 0.0, len(g) - 1.0001) for P, g in ((X, x), (Y, y)))
    i0, j0 = i.astype(int), j.astype(int)
    fi, fj = (i - i0)[..., None], (j - j0)[..., None]
    return ((Q[i0, j0] * (1.0 - fj) + Q[i0, j0 + 1] * fj) * (1.0 - fi)
            + (Q[i0 + 1, j0] * (1.0 - fj) + Q[i0 + 1, j0 + 1] * fj) * fi)


def _gathered(X, Y, width, height, pinch, thick):
    """A flat strip gathered in its middle and wrapped with yarn: a bow. The knot is a bundle of folded fabric (never
    thinner than the yarn allows) as wide as the turns of yarn round it; the two loops open out of it, puff towards the
    viewer, curl back at their long edges and end in a round side; soft pleats run out of the knot. Returns the new
    X and Y, how far each point stands off the strip's plane, and how much thicker the fabric is there."""
    half = 0.5 * width
    band = min((0.85 * (BOW_TURNS - 1) + 1.0) * BOW_WRAP_MM, 0.3 * half)
    s = np.clip((np.abs(X) - band) / (half - band), 0.0, 1.0)
    v = Y / (0.5 * height)
    knot = min(max((1.0 - pinch) * height, 2.0 * thick), 0.6 * height)
    fold = np.exp(-(s / 0.32) ** 2)
    Y = Y * (1.0 - (1.0 - knot / height) * fold) * (1.0 - 0.10 * s ** 4)
    X = X * (1.0 + (0.12 * (1.0 - v ** 2) - 0.05 * v ** 4) * s ** 2)
    puff = 0.32 * height * np.sin(0.86 * np.pi * s ** 0.8) * (1.0 - 0.8 * v ** 2)
    pleats = 0.06 * height * np.cos(2.5 * np.pi * v) * np.exp(-(s / 0.45) ** 2) * (1.0 - np.exp(-(s / 0.12) ** 2))
    return X, Y, puff + pleats, 0.6 * thick * fold


# ---- mesh helpers ----------------------------------------------------------------------------------------

def _attachment_gap(parent, V, sample):
    """Return the same minimum gap as the full query, only if detached."""
    # A single contact rules out a gap. A miss proves nothing: a sparse
    # sample may step over the seam, so check every vertex before reporting.
    if np.isfinite(parent.query(sample, distance_upper_bound=2.6)[0]).any():
        return None
    # On coarse builds a seam can land halfway between sampled vertices.
    spaced = parent.data[::max(1, len(parent.data) // 200)]
    spacing = float(np.median(parent.query(spaced, k=2)[0][:, 1]))
    limit = 2.6 + 0.5 * max(spacing - 2.0, 0.0)
    if np.isfinite(parent.query(V, distance_upper_bound=limit)[0]).any():
        return None
    # cKDTree's bound is strict, including the equality case here.
    d_min = float(parent.query(V)[0].min())
    return d_min if d_min > limit else None


def _in_box(V, lo, hi):
    x, y, z = V.T
    return np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) &
                          (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2]))


def vertex_normals(V, F):
    a = V[F[:, 0]]
    fn = np.cross(V[F[:, 1]] - a, V[F[:, 2]] - a)
    if V.dtype == np.float64 and len(F) > 200:
        # bincount adds doubles sequentially. Group corners as in add.at below
        # (all first corners, then all second, then all third), not by triangle.
        indices = np.asarray(F.T, dtype=np.intp, order="C").ravel()
        return _norm(np.column_stack([
            np.bincount(indices, weights=np.tile(component, 3), minlength=len(V)) for component in fn.T
        ]))
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return _norm(N)


def fabric_normals(m, faces=None):
    """The normals of a piece's fabric without the relief of its stitches. Those of the relief lean at the edges of a round
    (up on one side, down on the other): moved along them, two rounds came apart and the inside showed through the slit."""
    V = m["V"] - m["ROFF"] if "ROFF" in m and len(m["ROFF"]) == len(m["V"]) else m["V"]
    return vertex_normals(V, m["F"] if faces is None else faces)


def sphere(nu, nv):
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False); v = np.linspace(0, np.pi, nv)
    U, Vv = np.meshgrid(u, v, indexing="ij")
    V = np.stack([np.sin(Vv) * np.cos(U), np.sin(Vv) * np.sin(U), np.cos(Vv)], -1).reshape(-1, 3)
    F = []
    for i in range(nu):
        for j in range(nv - 1):
            a = i * nv + j; b = ((i + 1) % nu) * nv + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return {"V": V, "F": np.array(F)}


def _cabochon(V):
    """The points of a unit sphere on a safety eye's dome (EYE_SHOULDER), its height still 1."""
    rho = np.clip(np.hypot(V[:, 0], V[:, 1]), 0.0, 1.0)
    high = (1.0 - rho ** EYE_SHOULDER) ** (1.0 / EYE_SHOULDER)
    return np.stack([V[:, 0], V[:, 1], np.where(V[:, 2] >= 0, high, -high)], 1)


def _pupil_edge(V, rows, seen, pupil, gap=0.006):
    """The dome of an eye with an iris, from the vertices of sphere(nu, rows): the rings of its front are moved along it so that
    the pupil's edge (where seen(points) = pupil) runs between two of them that lie close together. The vertices carry the
    picture's colours, and on the plain grid a pupil that looks aside had a stepped edge."""
    turn = np.arctan2(V[1::rows, 1], V[1::rows, 0])            # (the angle of every column)
    polar = np.linspace(0.0, np.pi, rows)
    rim = int(np.searchsorted(np.sin(polar[: rows // 2]), 0.97))

    def at(p):
        return _cabochon(np.stack([np.sin(p) * np.cos(turn), np.sin(p) * np.sin(turn), np.cos(p)], 1))
    lo, hi = np.zeros(len(turn)), np.full(len(turn), polar[rim] - 0.05)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        inside = seen(at(mid)) < pupil
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    last = int(np.clip(np.searchsorted(polar, np.median(lo)) - 1, 2, rim - 3))              # (the last ring in the pupil)
    grid = np.tile(polar, (len(turn), 1))
    grid[:, : last + 1] = polar[: last + 1] * ((lo - gap) / polar[last])[:, None]
    out = (polar[last + 1: rim + 1] - polar[last + 1]) / (polar[rim] - polar[last + 1])
    grid[:, last + 1: rim + 1] = (lo + gap)[:, None] + out * (polar[rim] - lo - gap)[:, None]
    p = grid.ravel()
    a = np.repeat(turn, rows)
    return _cabochon(np.stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)], 1))


def heart_edges(u):
    """The outline of a heart in satin stitch, in half heights, at u from its middle (0) to its side (1): (its upper edge over a
    lobe, its lower edge from the point up)."""
    return 0.42 + 0.58 * float(np.sqrt(max(0.0, 1.0 - (2.0 * u - 1.0) ** 2))), -1.0 + 1.42 * u ** 1.15


def satin_half(shape, s):
    """Half-width (0..1 of the patch's half width) of a satin-stitched shape at height s (0 = top, 1 = bottom)."""
    s = float(np.clip(s, 0.0, 1.0))
    if shape == "triangle":
        # softly rounded plush inverted-triangle nose (no razor-sharp top corners)
        return float(np.sqrt(min(1.0, s / 0.22)) * (1.0 - 0.88 * s) ** 0.82)
    if shape == "rounded_triangle":
        # a plump upside-down triangle with every corner round: a full round top edge, widest a third of the way
        # down, sides curving in to a blunt round chin (a puppy's / a bear's button nose)
        top = (1.0 - (1.0 - min(1.0, s / 0.34)) ** 2.4) ** (1 / 2.4)
        side = 1.0 - 0.62 * max(0.0, (s - 0.30) / 0.70) ** 1.35
        chin = (1.0 - (1.0 - min(1.0, (1.0 - s) / 0.30)) ** 2.2) ** (1 / 2.2)
        return float(top * side * chin)
    if shape == "heart":
        return float(np.sqrt(min(1.0, s / 0.18)) * min(1.0, 1.18 * (1.0 - 0.86 * s))
                     * (0.85 + 0.15 * np.sin(np.pi * s)))
    if shape == "wedge":
        # a stripe that runs out to a point (a tiger's): a round head, widest a quarter of the way down
        head = (1.0 - (1.0 - min(1.0, s / 0.26)) ** 2) ** 0.5
        return float(head * (1.0 - max(0.0, (s - 0.26) / 0.74) ** 1.25))
    if shape == "soft_oval":
        # a bean / cushion: a superellipse (a touch fuller than an ellipse at its ends) a little wider above its middle
        e = (1.0 - abs(2.0 * s - 1.0) ** 2.2) ** (1 / 2.2)
        return float(e * (1.0 - 0.14 * (s - 0.42)))
    return float(np.sqrt(max(1 - (2 * s - 1) ** 2, 0)))


def rounded_triangle(nu, nv, rounding=0.32):
    """A dome over a rounded, flat-topped triangle pointing down (a safety nose), unit half-size."""
    A = np.array([[-1.0, 0.62], [1.0, 0.62], [0.0, -0.95]]) * (1 - rounding * 0.6)

    def sdf(p):
        d = np.full(len(p), np.inf); inside = np.ones(len(p), bool)
        for i in range(3):
            a, b = A[i], A[(i + 1) % 3]
            e = b - a; w = p - a
            t = np.clip((w @ e) / (e @ e), 0, 1)
            d = np.minimum(d, np.linalg.norm(w - np.outer(t, e), axis=1))
            inside &= (e[0] * w[:, 1] - e[1] * w[:, 0]) < 0
        return np.where(inside, -d, d) - rounding

    s = sphere(nu, nv)
    V = s["V"].copy()
    ang = np.arctan2(V[:, 1], V[:, 0])
    dirs = np.stack([np.cos(ang), np.sin(ang)], -1)
    lo = np.zeros(len(V)); hi = np.full(len(V), 3.0)
    for _ in range(30):
        mid = (lo + hi) / 2
        inside = sdf(dirs * mid[:, None]) < 0
        lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
    V[:, 0] *= lo; V[:, 1] *= lo
    return {"V": V, "F": s["F"]}


def _even_path(P, N, step, least=12, most=900):
    """A path and its normals resampled evenly, a point every `step` mm or so: (points, normals, mm along it)."""
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.linspace(0, L[-1], int(np.clip(round(L[-1] / step), least, most)) + 1)
    at = lambda X: np.stack([np.interp(s, L, X[:, k]) for k in range(3)], 1)
    return at(P), _norm(at(N)), s


def ribbon_mesh(P, N, width, thick, sides=16, gauge=(4.0, 3.6)):
    """A flat strip along a surface path: an elliptic tube, `width` across the surface and `thick` along its normal
    N (per point), with rounded edges. It is worked lengthwise (ch N, then rows of sc): `gauge` = (stitch, row) in mm
    gives it its stitches, rows across the strip."""
    T = _even_path(P, np.gradient(P, axis=0), gauge[0] / 6.0)[1]       # (turning evenly from point to point)
    P, N, L = _even_path(P, N, gauge[0] / 6.0)
    Nn = _norm(N - np.einsum("ij,ij->i", N, T)[:, None] * T)
    B = _norm(np.cross(T, Nn))
    # (the front half and the back half each have the strip's rows: the angle runs edge to edge over either face, and
    # the two columns at an edge are apart, so no triangle runs the rows back)
    half = np.linspace(-0.5 * np.pi, 0.5 * np.pi, sides // 2 + 1)
    a = np.concatenate([half, half + np.pi])
    ring = np.cos(a)[None, :, None] * Nn[:, None, :] / max(thick, 1e-6) + np.sin(a)[None, :, None] * B[:, None, :] / max(width, 1e-6)
    V = P[:, None, :] + (0.5 * thick * np.cos(a)[None, :, None] * Nn[:, None, :]
                         + 0.5 * width * np.sin(a)[None, :, None] * B[:, None, :])
    n, k = len(P), len(a)
    V = V.reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(k):
            a0 = i * k + j; a1 = i * k + (j + 1) % k
            b0 = a0 + k; b1 = a1 + k
            F += [[a0, b1, b0], [a0, a1, b1]]
    c0 = len(V); c1 = c0 + 1
    V = np.vstack([V, P[0], P[-1]])
    for j in range(k):
        F += [[c0, j, (j + 1) % k], [c1, (n - 1) * k + (j + 1) % k, (n - 1) * k + j]]
    rows = max(1, round(width / gauge[1]))
    across = rows * (0.5 + 0.5 * np.sin(np.concatenate([half, -half])))
    UV = np.stack([np.repeat(L / gauge[0], k), np.tile(across, n)], -1)
    UV = np.vstack([UV, [[0, 0.5 * rows], [L[-1] / gauge[0], 0.5 * rows]]])
    NB = np.vstack([_norm(ring).reshape(-1, 3), -T[:1], T[-1:]])
    AMP = np.full(len(V), 0.16 * gauge[0]); AMP[-2:] = 0.0
    # winding: same orientation test as tube_mesh (outward = along Nn at angle 0)
    return {"V": V, "F": np.array(F), "UV": UV, "NB": NB, "AMP": AMP, "H": _baked(UV)}


def _baked(uv):
    """The relief of the stitches at (along the row, row) `uv`, for the grooves in plain vertex colours (to_glb)."""
    return stitch_height(np.mod(uv[:, 0], 1.0), np.mod(uv[:, 1], 1.0))


def rubbed(yarn, col, a):
    """The yarn's colours (n, 3) with a blush of the colour `col` rubbed on them at the strength `a` (n, 1): the
    renderer's `rubbed`. A powder is half see-through: it dyes the yarn as much as it covers it. On a green or blue
    yarn the dye alone goes brown, so there more is rubbed in, until the cheek reads pink."""
    col = np.asarray(col, float)
    dyed = yarn * col / np.maximum(col.max(axis=-1, keepdims=True), 1e-3)
    mx = np.maximum(yarn.max(axis=1, keepdims=True), 0.05)
    cool = np.clip(3.0 * (mx - yarn[:, :1]) / mx, 0.0, 1.0)
    body = BLUSH_BODY + (BLUSH_COOL - BLUSH_BODY) * cool
    a = np.minimum(a * (1.0 + BLUSH_MORE * cool), 1.0)
    return yarn * (1.0 - a) + a * (body * col + (1.0 - body) * dyed)


LOOSE = 2.0                     # the height of a loose fibre's mesh: tells the renderer to light it as fluff


def _uphill(V, F, value):
    """The way a value per vertex grows fastest across each triangle F: unit vectors in its plane."""
    a, b, c = (V[F[:, k]] for k in range(3))
    edges = np.stack([c - b, a - c, b - a], axis=1)
    across = np.cross(np.cross(b - a, c - a)[:, None], edges)
    return _norm(np.einsum("ijk,ij->ik", across, value[F]) + 1e-12)


def _scatter(V, N, C, F, gap, rng):
    """Points strewn evenly over a mesh, no two closer than `gap` mm and no hole much wider: (P, N, C) of each."""
    a, b, c = (V[F[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(5.0 * area.sum() / gap ** 2)
    if n < 1:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    tri = F[np.searchsorted(np.cumsum(area), rng.uniform(0, area.sum(), n)).clip(0, len(F) - 1)]
    r1, r2 = np.sqrt(rng.uniform(size=n)), rng.uniform(size=n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[..., None]
    P, N, C = ((X[tri] * w).sum(axis=1) for X in (V, N, C))
    # every point in turn (they are in no order) stays unless one that stays already is too near
    left, keep = np.arange(n), []
    while len(left):
        pairs = cKDTree(P[left]).query_pairs(gap, output_type="ndarray")
        first = np.ones(len(left), bool)
        first[pairs.max(axis=1)] = False              # (those with no earlier neighbour)
        new = left[first]
        keep.append(new)
        near = cKDTree(P[new]).query(P[left], distance_upper_bound=gap)[0]
        left = left[~first & ~np.isfinite(near)]
    keep = np.concatenate(keep)
    keep = keep[np.linalg.norm(N[keep], axis=1) > 1e-6]
    return P[keep], _norm(N[keep]), C[keep]


def _sheet(P, h, reach):
    """The heights h of a cloth over the points P, each evened out with those within `reach` mm."""
    if not len(P):
        return h
    d, i = cKDTree(P).query(P, k=min(24, len(P)))
    w = np.exp(-(d / reach) ** 2)
    return (h[i] * w).sum(axis=1) / w.sum(axis=1)


def _covered(P, N, over, reach):
    """Which points P of a fabric (N its way out) lie right under another piece (a KD-tree of its points)."""
    d, i = over.query(P, distance_upper_bound=reach)
    hit = np.isfinite(d)
    out = np.zeros(len(P), bool)
    out[hit] = np.einsum("ij,ij->i", over.data[i[hit]] - P[hit], N[hit]) > -0.15 * reach
    return out


def fibre_tubes(P, rad, soft, C, sides=3, round=0.2, frame=None):
    """Many fine fibres at once: P (fibres, points, 3) their paths, rad one radius per point, soft (fibres, 3) the way
    the ball or coat they stand on faces (they are shaded with it, all but `round` of it: a fluff, not a heap of
    wires), C (fibres, points, 3) their colours. frame: two directions across a fibre at each of its points (a curl
    needs them); a nearly straight one has the same two all along. -> a mesh with the FIBRES rows
    export.light_fibres thins."""
    n, m = P.shape[:2]
    if frame is None:
        d = _norm(P[:, -1] - P[:, 0] + 1e-9)
        e1 = _norm(np.cross(d, np.where(np.abs(d[:, :1]) < 0.9, WORLD_X, WORLD_Y)))
        frame = (e1[:, None], np.cross(d, e1)[:, None])
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None, None, :, None]
    ring = np.broadcast_to(np.cos(a) * frame[0][:, :, None] + np.sin(a) * frame[1][:, :, None], (n, m, sides, 3))
    V = P[:, :, None] + ring * np.broadcast_to(rad, (m,))[None, :, None, None]
    N = _norm(round * ring + (1 - round) * soft[:, None, None])
    k = np.arange(m - 1)[:, None] * sides + np.arange(sides)[None, :]
    k1 = np.arange(m - 1)[:, None] * sides + (np.arange(sides)[None, :] + 1) % sides
    quad = np.stack([np.stack([k, k1 + sides, k + sides], -1), np.stack([k, k1, k1 + sides], -1)], 2).reshape(-1, 3)
    per = m * sides
    F = (quad[None] + (np.arange(n) * per)[:, None, None]).reshape(-1, 3)
    return {"V": V.reshape(-1, 3), "N": N.reshape(-1, 3), "F": F, "C": np.repeat(C, sides, axis=1).reshape(-1, 3),
            "UV": np.zeros((n * per, 2)), "H": np.full(n * per, LOOSE), "mat": MAT["yarn"],
            "FIBRES": np.column_stack([np.arange(n) * per, np.full(n, m), np.full(n, sides), np.zeros(n),
                                       np.zeros(n)]).astype(np.int64)}


def ring_mesh(C, e1, e2, R, r, around=72, sides=20):
    """A smooth round ring: centre C, radius R in the plane of e1, e2, r thick. NB = mm from its centre (for the grain
    of a wooden one)."""
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)[:, None, None]
    b = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None, :, None]
    out = np.cos(a) * e1 + np.sin(a) * e2
    D = R * out + r * (np.cos(b) * out + np.sin(b) * _norm(np.cross(e1, e2)))
    i, j = np.meshgrid(np.arange(around), np.arange(sides), indexing="ij")
    i1, j1 = (i + 1) % around, (j + 1) % sides
    a0, a1, b0, b1 = (x.ravel() for x in (i * sides + j, i * sides + j1, i1 * sides + j, i1 * sides + j1))
    D = D.reshape(-1, 3)
    return {"V": C + D, "NB": np.column_stack([D @ e2, D @ e1, D @ np.cross(e1, e2)]),
            "F": np.concatenate([np.stack([a0, b0, b1], -1), np.stack([a0, b1, a1], -1)])}


def bead_mesh(C, axis, R, cord, around=36, rows=18):
    """A round bead on a cord `cord` thick that runs along `axis`: a ball, a little flat at the hole."""
    e1 = _norm(np.cross(axis, WORLD_X if abs(axis[0]) < 0.9 else WORLD_Y)); e2 = np.cross(axis, e1)
    hole = min(1.15 * cord, 0.6 * R)
    lim = np.arcsin(np.clip(hole / R, 0.0, 0.95))
    t = np.concatenate([[lim * 0.9], np.linspace(lim, np.pi - lim, rows), [np.pi - lim * 0.9]])
    r, z = R * np.sin(t), 0.93 * R * np.cos(t)
    z[0] -= 0.25 * R; z[-1] += 0.25 * R                      # (the hole's edge turns in)
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    D = (r[:, None, None] * (np.cos(a)[None, :, None] * e1 + np.sin(a)[None, :, None] * e2)
         + z[:, None, None] * axis).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(t) - 1), np.arange(around), indexing="ij")
    j1 = (j + 1) % around
    a0, a1, b0, b1 = (x.ravel() for x in (i * around + j, i * around + j1, (i + 1) * around + j, (i + 1) * around + j1))
    return {"V": C + D, "NB": np.column_stack([D @ axis, D @ e1, D @ e2]), "H": np.ones(len(D)), "UV": np.zeros((len(D), 2)),
            "F": np.concatenate([np.stack([a0, b0, b1], -1), np.stack([a0, b1, a1], -1)])}


def wood_grain(colour):
    """How much of its grain a wooden thing shows: all of it bare or oiled, a trace through a coat of paint."""
    r, g, b = np.asarray(colour, float)[:3]
    bare = r > g > b and 0.60 < g / max(r, 1e-6) < 0.92 and b < 0.86 * g
    return 1.0 if bare else 0.16


def _aside(T):
    """A direction that is not along T, for each of them."""
    return np.where(np.abs(T[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))


def tubes_mesh(P, rad, sides=8, N0=None):
    """Round tubes with capped ends along paths of as many points each: P (tubes, points, 3). N0: where the first side of
    each is (default: anywhere). Returns V, UV (tubes, vertices, ...) and the faces F that all of them have."""
    K, n = P.shape[:2]
    T = _norm(np.gradient(P, axis=1))
    # parallel-transport the first normal along the path (double reflection method)
    n0 = np.cross(T[:, 0], _aside(T[:, 0])) if N0 is None else N0 - np.einsum("ij,ij->i", N0, T[:, 0])[:, None] * T[:, 0]
    n0 = np.where(np.linalg.norm(n0, axis=1, keepdims=True) < 1e-6, np.cross(T[:, 0], _aside(T[:, 0])), n0)
    Nn = np.empty_like(P)
    Nn[:, 0] = _norm(n0)

    def mirrored(v, q):                    # (q reflected across the plane that v stands on)
        c = np.einsum("ij,ij->i", v, v)
        far = np.einsum("ij,ij->i", v, q) * np.where(c > 1e-12, 2.0 / np.maximum(c, 1e-12), 0.0)
        return q - far[:, None] * v
    for i in range(n - 1):
        v1 = P[:, i + 1] - P[:, i]
        turned = mirrored(T[:, i + 1] - mirrored(v1, T[:, i]), mirrored(v1, Nn[:, i]))
        Nn[:, i + 1] = np.where(np.einsum("ij,ij->i", v1, v1)[:, None] < 1e-12, Nn[:, i], turned)
    Nn = _norm(Nn)
    B = _norm(np.cross(T, Nn))
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = (P[:, :, None] + rad * (np.cos(a)[:, None] * Nn[:, :, None] + np.sin(a)[:, None] * B[:, :, None])).reshape(K, -1, 3)
    V = np.concatenate([V, P[:, :1] - T[:, :1] * rad * 0.5, P[:, -1:] + T[:, -1:] * rad * 0.5], 1)
    i, j = (q.reshape(-1) for q in np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij"))
    a0, a1 = i * sides + j, i * sides + (j + 1) % sides
    wall = np.stack([a0, a1 + sides, a0 + sides, a0, a1, a1 + sides], -1).reshape(-1, 3)        # outward-facing winding
    j, last, c0 = np.arange(sides), (n - 1) * sides, n * sides
    k = (j + 1) % sides
    caps = np.stack([np.full(sides, c0), j, k, np.full(sides, c0 + 1), last + k, last + j], -1).reshape(-1, 3)
    L = np.concatenate([np.zeros((K, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), axis=1)], 1)
    UV = np.stack([np.repeat(L, sides, axis=1), np.broadcast_to(np.tile(a, n), (K, n * sides))], -1)
    ends = np.stack([np.stack([0 * L[:, -1], 0 * L[:, -1]], -1), np.stack([L[:, -1], 0 * L[:, -1]], -1)], 1)
    return {"V": V, "F": np.concatenate([wall, caps]), "UV": np.concatenate([UV, ends], 1)}


def tube_mesh(P, N, rad, sides=8):
    """A round tube with capped ends along the path P, its first side toward the first of the normals N."""
    m = tubes_mesh(np.asarray(P, float)[None], rad, sides, N0=np.asarray(N, float)[None, 0])
    return {"V": m["V"][0], "F": m["F"], "UV": m["UV"][0]}


def floss_mesh(P, N, rad, sides=12, dive=1.0):
    """A strand of embroidery floss along a path: a round tube whose two ends round off and go into the fabric (`dive`
    of its radius: the holes the needle left through), not cut-off pipe ends. UV = (mm along it, the angle round it from
    its top, -pi..pi): the renderer twists its plies along them."""
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    m = int(np.clip(round(L[-1] / max(0.55 * rad, 0.22)), 12, 400)) + 1
    # (closer together at the ends, where it rounds off)
    e = np.linspace(0.0, 1.0, m)
    s = L[-1] * (e - 0.12 * np.sin(2 * np.pi * e) / np.pi * min(1.0, 6 * rad / max(L[-1], 1e-6)))
    P = np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)
    N = _norm(np.stack([np.interp(s, L, N[:, k]) for k in range(3)], 1))
    end = np.minimum(s, L[-1] - s) / max(rad, 1e-6)
    P = P - N * (dive * 1.3 * rad * np.clip(1.0 - end / 2.4, 0.0, 1.0) ** 2)[:, None]
    T = _norm(np.gradient(P, axis=0))
    Nn = _norm(N - np.einsum("ij,ij->i", N, T)[:, None] * T)
    B = _norm(np.cross(T, Nn))
    a = np.linspace(-np.pi, np.pi, sides + 1)
    r = rad * np.sqrt(np.clip(1.0 - (1.0 - np.clip(end / 1.1, 0.0, 1.0)) ** 2, 0.02, 1.0))
    ring = np.cos(a)[None, :, None] * Nn[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]
    V = (P[:, None, :] + r[:, None, None] * ring).reshape(-1, 3)
    k = sides + 1
    i, j = np.meshgrid(np.arange(m - 1), np.arange(sides), indexing="ij")
    a0 = (i * k + j).reshape(-1)
    F = np.concatenate([np.stack([a0, a0 + k + 1, a0 + k], -1), np.stack([a0, a0 + 1, a0 + k + 1], -1)])
    return {"V": V, "F": F, "UV": np.stack([np.repeat(s, k), np.tile(a, m)], -1)}


def yarn_strand(P, N, rad, sides=9):
    """A loose strand of the toy's yarn along a path (a fringe, a mane, the wraps of a bow's knot): a round tube with
    rounded ends; its plies are drawn by the renderer (AMP = -radius: a strand, not stitches), and lie in H for the
    plain vertex colours."""
    m = floss_mesh(P, N, rad, sides=sides, dive=0.0)
    ph = 3.0 * m["UV"][:, 1] + YARN_TURN / rad * m["UV"][:, 0]
    m.update(NB=vertex_normals(m["V"], m["F"]), AMP=np.full(len(m["V"]), -float(rad)), H=0.5 + 0.5 * np.cos(ph),
             mat=MAT["yarn"])
    return m


def chain_mesh(P, N, rad, link, sides=12, relief=1.0):
    """A crochet chain (a strap, a cord, an edging's braid) along a path: a round tube that carries its links as
    stitches for the renderer - a V of two strands per link in front (N) and one behind - and swells a little in the
    middle of every link. `link` = the length of one link (mm), `rad` the chain's radius."""
    P, N, s = _even_path(P, N, max(link / 6.0, 0.35))
    m = len(s)
    T = _norm(np.gradient(P, axis=0))
    Nn = _norm(N - np.einsum("ij,ij->i", N, T)[:, None] * T)
    B = _norm(np.cross(T, Nn))
    links = max(1, round(s[-1] / max(link, 1e-6)))
    v = s / max(s[-1], 1e-9) * links                                  # whole links from end to end
    # (one more column than sides: the seam runs along the underside, and no triangle turns the angle back)
    a = np.linspace(-np.pi, np.pi, sides + 1)
    r = rad * (0.90 + 0.14 * np.sin(np.pi * np.mod(v, 1.0)) ** 2)
    end = np.minimum(s, s[-1] - s)
    r = r * np.sqrt(np.clip(1.0 - (1.0 - np.clip(end / max(rad, 1e-6), 0.0, 1.0)) ** 2, 0.05, 1.0))      # rounded ends
    ring = np.cos(a)[None, :, None] * Nn[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]
    V = (P[:, None, :] + r[:, None, None] * ring).reshape(-1, 3)
    k = sides + 1
    i, j = np.meshgrid(np.arange(m - 1), np.arange(sides), indexing="ij")
    a0 = (i * k + j).reshape(-1)
    F = np.concatenate([np.stack([a0, a0 + k + 1, a0 + k], -1), np.stack([a0, a0 + 1, a0 + k + 1], -1)])
    UV = np.stack([np.tile(0.5 + a / np.pi, m), np.repeat(v, k)], -1)
    NB = np.broadcast_to(ring, (m, k, 3)).reshape(-1, 3)
    return {"V": V, "F": F, "UV": UV, "NB": NB, "AMP": np.full(len(V), 0.34 * rad * relief), "H": _baked(UV)}


def load(path):
    with open(path, encoding="utf-8-sig") as fh:
        return Toy(json.load(fh))
