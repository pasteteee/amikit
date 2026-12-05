"""Measured math shape for an existing spec (shape only).

For each part of an engine spec, the measured perimeter profile P(s) of the same part (amikit.shapefit/1: rx, ry
along the part axis, from the AI preview's part outlines) is resampled onto the part's OWN rounds by height fraction
and scaled so its widest round keeps the old stitch count. So a cap head becomes the measured dome, a straight body the
measured pear, while the part's length (number of rounds), start, back-loop rounds, colours, stuffing, placement and
face stay as they were: the look of the old engine is kept and only the outline follows the picture.

Measurements are not used where they are unreliable: a profile cut open by an occluding part while the piece is
closed (the body under a head), or fewer than 4 samples. `mix` blends measured and old counts (1 = measured).

    from amikit.shapemath import reshape, role
    new_spec, why = reshape(spec, "head", shapefit_part, mix=1.0)

Callers keep a reshape only when their own check (silhouettes against the pictures) does not get worse.
"""
from __future__ import annotations

import copy
import re

import numpy as np

from .formfit import ellipse_perimeter, steps_from_counts
from .piece import PieceDef

def role(pid):
    s = pid.lower()
    for pat, r in [(r'^head$', 'head'), (r'^body$', 'body'), (r'ear', 'ear_l'), (r'muzzle|snout|beak', 'muzzle'),
                   (r'front_leg|arm|flipper|wing', 'arm_l'), (r'hind_leg|hind_foot|^leg|^foot', 'leg_l'), (r'tail', 'tail'),
                   (r'horn', 'horn'), (r'muff', 'muff_l')]:
        if re.search(pat, s): return r

def legal(c, c0):
    out = [int(c0)]
    for x in c[1:]:
        p = out[-1]; x = int(round(min(max(x, p / 2.0 + 0.5), p * 1.5)))
        out.append(max(x, 3))
    return out

def reshape(spec, pid, sp, mix=1.0, keep_close=False):
    y = spec.get('yarn')
    part = next(p for p in spec['parts'] if p['id'] == pid)
    old = PieceDef(pid, part, y)
    n = len(old.counts)
    prof = np.asarray(sp['profile'], float)
    if len(prof) < 4: return None, 'few samples'
    P = ellipse_perimeter(prof[:, 1], prof[:, 2])
    if old.closed and P[-1] > 0.55 * P.max() and P[0] > 0.55 * P.max(): return None, 'cut both ends'
    if old.closed and P[-1] > 0.55 * P.max() and not keep_close: return None, 'cut open (occluded)'
    s = prof[:, 0]; s = (s - s[0]) / max(s[-1] - s[0], 1e-6)
    z = np.asarray(old.zb, float)
    if len(z) == n + 2: z = z[1:-1]
    elif len(z) == n + 1: z = 0.5 * (z[:-1] + z[1:])
    f = (z - z[0]) / max(z[-1] - z[0], 1e-6)
    if f[-1] < f[0]: f = 1 - f
    Pi = np.interp(f, s, P)
    oc = np.asarray(old.counts, float)
    tgt = Pi / Pi.max() * oc.max()
    if keep_close and old.closed:
        # the measured outline is reliable down to its widest round (below it the part is usually hidden by the
        # piece it sits on): measured rounds to there, then the old piece's own closing decreases (the rounds after
        # its last widest round), with even rounds at the widest count between, so the length stays the same
        m = int(np.argmax(Pi >= 0.995 * Pi.max()))
        tail = oc[int(np.where(oc == oc.max())[0][-1]) + 1:]
        mid = max(n - (m + 1) - len(tail), 0)
        tgt = np.concatenate([tgt[:m + 1], np.full(mid, oc.max()), tail])[:n]
        if len(tgt) < n: tgt = np.concatenate([tgt, oc[len(tgt):]])
    tgt = mix * tgt + (1 - mix) * oc
    new = legal(tgt, oc[0])
    loops = [i + 1 for i, r in enumerate(old.rounds) if getattr(r, 'loop', 'both') == 'blo']
    first = part['rounds'][0]
    m = re.match(r'ch\s+(\d+)', first)
    steps = steps_from_counts(new, 'ch' if m else 'mr', int(m.group(1)) if m else None, blo=loops)
    steps[0] = first
    sp2 = copy.deepcopy(spec)
    for p in sp2['parts']:
        if p['id'] == pid: p['rounds'] = steps
    return sp2, f'{oc.astype(int).tolist()} -> {new}'


def section_fit(spec, pid, sp, strength=1.0, max_coef=0.18):
    """Non-circular rounds from the measured cross-section: per round, the front, back and side extents of the part
    (side = rx, front = ry + cy, back = ry - cy from the AI outlines) give the Fourier terms of the round's radius
    by angle, r(th) = r0 (1 + a1 cos th + a2 cos 2th): a1 > 0 the front is fuller than the back (cheeks, a muzzle
    pushed forward), a2 < 0 the round is wider than deep. Writes part['section'] = [[round, a1, a2], ...] (the
    piece keeps each round's fabric length, see piece.PieceDef). Returns (new_spec, why) or (None, why)."""
    y = spec.get('yarn')
    part = next(p for p in spec['parts'] if p['id'] == pid)
    old = PieceDef(pid, part, y)
    n = len(old.counts)
    prof = np.asarray(sp['profile'], float)
    if len(prof) < 6 or prof.shape[1] < 5: return None, 'few samples'
    if part.get('flatten') or part.get('spoon') or part.get('dish') or str(part['rounds'][0]).startswith('ch'):
        return None, 'flat or oval piece'
    s = prof[:, 0]; s = (s - s[0]) / max(s[-1] - s[0], 1e-6)
    k = np.ones(5) / 5
    sm = lambda v: np.convolve(np.pad(v, 2, mode='edge'), k, mode='valid')
    rx, ry, cy = sm(prof[:, 1]), sm(prof[:, 2]), sm(prof[:, 4])
    F, B, S = ry + cy, np.maximum(ry - cy, 1e-3), rx
    r0 = (F + B) / 4 + S / 2
    a2 = (F + B) / (2 * r0) - 1
    a1 = (F - B) / (2 * r0)
    z = np.asarray(old.zb, float)
    if len(z) == n + 2: z = z[1:-1]
    elif len(z) == n + 1: z = 0.5 * (z[:-1] + z[1:])
    f = (z - z[0]) / max(z[-1] - z[0], 1e-6)
    if f[-1] < f[0]: f = 1 - f
    A1 = np.interp(f, s, a1); A2 = np.interp(f, s, a2)
    # near the poles the rounds are tiny and the outline is mostly the neighbours: fade the terms in and out
    w = np.clip(np.minimum(f, 1 - f) / 0.15, 0, 1) * strength
    A1 = np.clip(A1 * w, -max_coef, max_coef); A2 = np.clip(A2 * w, -max_coef, max_coef)
    if part.get('stuff') == 'firm':
        A1 *= 0.85; A2 *= 0.85                     # firm stuffing rounds a piece out
    rows = [[i + 1, round(float(A1[i]), 3), round(float(A2[i]), 3)] for i in range(n)]
    sp2 = copy.deepcopy(spec)
    for p in sp2['parts']:
        if p['id'] == pid: p['section'] = rows
    return sp2, f'a1 {A1.min():+.2f}..{A1.max():+.2f}, a2 {A2.min():+.2f}..{A2.max():+.2f}'
