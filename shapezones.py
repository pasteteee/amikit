"""Colour zones and face features of fitted parts, read from the pictures (used by amikit.shapefit).

Every visible pixel of a part is classified to a yarn colour of the toy (k-means on the toy's pixels, named by the
nearest yarn shade) and mapped onto the part's fitted surface as (s_mm, az): s along the part's axis, az around it
(0 = the part's front, +90 = its left). Zones are the cells (2 mm x 6 deg) whose colour is not the part's main
colour, traced to polygons. A central part (no side) seen from one side gets the unseen side by mirroring az.

Face items (eyes, brows, mouth, blush) are found on the head: eyes = the two biggest dark round blobs, brows and
mouth = thin dark strokes above / below the eyes (polylines), blush = pinkish blobs on the cheeks.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

S_STEP, AZ_STEP = 2.0, 6.0


def _smooth(rgb, k=5):
    """Stitch texture removed (median of each colour channel), so pixels classify as yarn, not as light and shade."""
    return np.stack([ndimage.median_filter(rgb[..., c], size=k) for c in range(3)], -1)


def _lab(rgb):
    from skimage.color import rgb2lab
    return rgb2lab(np.clip(rgb / 255.0, 0, 1))


def _same_yarn(c1, c2, de):
    """Light and shade of one yarn: same hue, chroma within 1.6x (shade lowers L and chroma together);
    near-neutral colours by plain distance."""
    ch1, ch2 = np.hypot(c1[1], c1[2]), np.hypot(c2[1], c2[2])
    if min(ch1, ch2) < 12:
        return np.linalg.norm(c1 - c2) < de
    dh = abs((math.degrees(math.atan2(c1[2], c1[1]) - math.atan2(c2[2], c2[1])) + 180) % 360 - 180)
    lr = max(c1[0], c2[0]) / max(min(c1[0], c2[0]), 1.0)
    cr = max(ch1, ch2) / min(ch1, ch2)
    if lr > 2.5 and cr < 0.5 * lr:
        # far darker but nearly as saturated: a dark yarn (brown socks under cream), not a shadow
        return False
    return dh < 14 and cr < 2.0


def _palette(imgs, views, parts, k=14, seed=0, merge_de=16.0):
    anchors = _anchor_colours(parts)
    if len(anchors) >= 2:
        return _palette_anchored(imgs, views, parts, anchors, seed)
    return _palette_kmeans(imgs, views, parts, k, seed, merge_de)


def _anchor_colours(parts):
    """The yarn colours the part map names (one per part, from the labeler), merged when nearly equal."""
    out = []
    for p in parts:
        h = p.get("colour")
        if p.get("kind") == "face_feature" or not (isinstance(h, str) and h.startswith("#") and len(h) == 7):
            continue
        c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
        if all(np.linalg.norm(_lab(c[None])[0] - _lab(o[None])[0]) > 10 for o in out):
            out.append(c)
    return out


def _yarn_names():
    from .custom import PALETTE
    names = {n: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for n, (h, _) in PALETTE.items()}
    names.update({"orange": np.array([218, 99, 55.0]), "sage": np.array([154, 160, 127.0])})
    return {n: _lab(v[None])[0] for n, v in names.items()}


def _lit(Xi, fallback):
    if len(Xi) < 5:
        return Xi.mean(0) if len(Xi) else fallback
    lum = Xi @ np.array([0.299, 0.587, 0.114])
    return np.median(Xi[lum >= np.percentile(lum, 60)], 0)


def _palette_anchored(imgs, views, parts, anchors, seed=0, far_de=24.0, k_extra=5):
    """Palette seeded by the part map's colours: every toy pixel goes to the nearest named colour by hue and
    chroma (lightness counts a quarter, so the shade of a yarn stays that yarn); pixels far from all of them form
    extra colours (a tail tip the labeler did not name). Each colour = the lit 40 % of its pixels."""
    X = []
    for vid, path in imgs.items():
        a = _smooth(np.asarray(Image.open(path).convert("RGB"), float))
        m = np.zeros(a.shape[:2], bool)
        for p in parts:
            if vid in p["visible"]:
                m |= p["visible"][vid]
        X.append(a[m][:: max(1, int(m.sum() // 40000))])
    X = np.concatenate(X)
    L = _lab(X)
    w = np.array([0.25, 1.0, 1.0])
    A = _lab(np.stack(anchors))
    d = np.sqrt((((L[:, None] - A[None]) * w) ** 2).sum(-1))
    lab = d.argmin(1)
    far = d.min(1) > far_de
    cols = [X[(lab == i) & ~far] for i in range(len(A))]
    if far.sum() > 0.004 * len(X):
        Lf, Xf = L[far], X[far]
        rng = np.random.default_rng(seed)
        C = Lf[rng.choice(len(Lf), min(k_extra, len(Lf)), replace=False)]
        for _ in range(20):
            lf = np.argmin((((Lf[:, None] - C[None]) * w) ** 2).sum(-1), 1)
            C = np.array([Lf[lf == i].mean(0) if (lf == i).any() else C[i] for i in range(len(C))])
        for i in range(len(C)):
            if (lf == i).sum() > 0.004 * len(X):
                cols.append(Xf[lf == i])
    nl = _yarn_names()
    pal = {}
    for Xi in cols:
        if len(Xi) < 0.003 * len(X):
            continue
        c = _lit(Xi, X[0])
        cl = _lab(c[None])[0]
        if any(np.linalg.norm((cl - _lab(v[None])[0]) * w) < 10 for v in pal.values()):
            continue
        n = min(nl, key=lambda q: np.linalg.norm(nl[q] - cl))
        while n in pal:
            n = n + "_2"
        pal[n] = c
    return pal


def _palette_kmeans(imgs, views, parts, k=14, seed=0, merge_de=16.0):
    """The toy's yarn colours: k-means in Lab on smoothed pixels, clusters closer than merge_de merged, each named
    by the nearest common yarn shade."""
    from .custom import PALETTE
    names = {n: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for n, (h, _) in PALETTE.items()}
    names.update({"orange": np.array([218, 99, 55.0]), "sage": np.array([154, 160, 127.0])})
    X = []
    for vid, path in imgs.items():
        a = _smooth(np.asarray(Image.open(path).convert("RGB"), float))
        m = np.zeros(a.shape[:2], bool)
        for p in parts:
            if vid in p["visible"]:
                m |= p["visible"][vid]
        X.append(a[m][:: max(1, int(m.sum() // 40000))])
    X = np.concatenate(X)
    L = _lab(X)
    rng = np.random.default_rng(seed)
    C = L[rng.choice(len(L), k, replace=False)]
    for _ in range(30):
        lab = np.argmin(((L[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([L[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(k)])
    cnt = np.bincount(lab, minlength=k).astype(float)

    def lit(Xi):
        # the yarn's own colour: the lit pixels (brightest 40 %), not the shadowed folds
        if len(Xi) < 5:
            return Xi.mean(0) if len(Xi) else X[0]
        lum = Xi @ np.array([0.299, 0.587, 0.114])
        return np.median(Xi[lum >= np.percentile(lum, 60)], 0)
    rgbc = np.array([lit(X[lab == i]) for i in range(k)])
    keep = [i for i in np.argsort(-cnt) if cnt[i] > 0.004 * len(L)]
    groups = []
    for i in keep:
        for g in groups:
            if _same_yarn(C[i], C[g[0]], merge_de):
                g.append(i)
                break
        else:
            groups.append([i])
    nl = {n: _lab(v[None])[0] for n, v in names.items()}
    pal = {}
    for g in groups:
        c = lit(X[np.isin(lab, g)])
        cl = _lab(c[None])[0]
        n = min(nl, key=lambda q: np.linalg.norm(nl[q] - cl))
        while n in pal:
            n = n + "_2"
        pal[n] = c
    return pal


def _classify(rgb, pal):
    keys = list(pal)
    P = _lab(np.stack([pal[k] for k in keys]))
    w = np.array([0.25, 1.0, 1.0])
    return np.array(keys, object)[np.argmin((((_lab(rgb)[:, None] - P[None]) * w) ** 2).sum(-1), 1)]


def _slice_at(f, s):
    prof = np.asarray(f["profile"], float)
    return [np.interp(s, prof[:, 0], prof[:, k]) if prof.shape[1] > k else 0 * s for k in range(1, 5)]


def map_pixels(f, view, xy):
    """Pixels (N, 2) on a fitted part -> (s_mm, az_deg, ok) on its visible side."""
    o = np.asarray(f["frame"]["origin_mm"], float)
    a = np.asarray(f["frame"]["axis"], float)
    fr = np.asarray(f["frame"]["front"], float)
    from .shapefit import part_left
    le = part_left(a, fr)
    P0 = view.unproject(xy, view.depth(o))
    # s: along the axis as seen in the picture (an axis tilted toward the camera is foreshortened)
    a2 = np.array([a @ view.right, a @ view.up])
    na = np.linalg.norm(a2)
    d = P0 - o
    d2 = np.stack([d @ view.right, d @ view.up], 1)
    s = (d2 @ a2) / max(na * na, 1e-6)
    rx, ry, cx, cy = _slice_at(f, s)
    perp2 = np.array([-a2[1], a2[0]]) / max(na, 1e-6)
    q = d2 @ perp2
    n3 = perp2[0] * view.right + perp2[1] * view.up
    az = np.radians(np.arange(-180, 180, 1.0))
    # points of each slice's ellipse, their offset across the picture and their depth
    Q = (cx[:, None] * (le @ n3) + cy[:, None] * (fr @ n3) + ry[:, None] * np.cos(az) * (fr @ n3)
         + rx[:, None] * np.sin(az) * (le @ n3))
    D = ry[:, None] * np.cos(az) * (fr @ view.t) + rx[:, None] * np.sin(az) * (le @ view.t)
    cost = np.abs(Q - q[:, None]) - 1e-3 * D          # nearest offset, the camera-facing one on ties
    vis = D >= -0.05 * np.maximum(rx, ry)[:, None]
    cost = np.where(vis, cost, cost + 1e3)
    j = np.argmin(cost, 1)
    ok = np.take_along_axis(cost, j[:, None], 1)[:, 0] < 0.25 * np.maximum(rx, 1.0) + 0.6
    return s, np.degrees(az[j]), ok


def _polys(grid, s_edges, az_edges):
    from skimage import measure
    g = np.pad(grid.astype(float), 1)
    out = []
    for c in measure.find_contours(g, 0.5):
        if len(c) < 4:
            continue
        si = np.clip(c[:, 0] - 1, 0, len(s_edges) - 1)
        ai = np.clip(c[:, 1] - 1, 0, len(az_edges) - 1)
        pts = np.stack([np.interp(si, np.arange(len(s_edges)), s_edges),
                        np.interp(ai, np.arange(len(az_edges)), az_edges)], 1)
        step = max(1, len(pts) // 40)
        out.append([[round(float(x), 1), round(float(y), 1)] for x, y in pts[::step]])
    return out


def _part_zones(f, p, view, rgb, pal, face_px):
    vis = p.get("surface_visible", p["visible"])[view.id] & ~face_px
    ys, xs = np.where(vis)
    if len(xs) < 30:
        return None
    sub = slice(None, None, max(1, len(xs) // 60000))
    xy = np.stack([xs[sub], ys[sub]], 1).astype(float)
    cls = _classify(rgb[ys[sub], xs[sub]], pal)
    s, az, ok = map_pixels(f, view, xy)
    xy, cls, s, az = xy[ok], cls[ok], s[ok], az[ok]
    if len(cls) < 10:
        return None
    L = float(np.asarray(f["profile"])[-1, 0])
    ns, na = int(math.ceil(L / S_STEP)) + 1, int(360 / AZ_STEP)
    si = np.clip((s / S_STEP).astype(int), 0, ns - 1)
    ai = np.clip(((az + 180) / AZ_STEP).astype(int), 0, na - 1)
    names = sorted(set(cls))
    az_edges_all = -180 + (np.arange(na) + 0.5) * AZ_STEP
    cnt = np.zeros((len(names), ns, na))
    for k, n in enumerate(names):
        m = cls == n
        np.add.at(cnt[k], (si[m], ai[m]), 1)
    seen = cnt.sum(0) > 0
    grid = np.argmax(cnt, 0)
    seen_az = (az.min(), az.max())
    # the main colour is the one at the part's sides (it goes on round the back, which no view saw); the
    # most common colour only when the sides are not known
    side = seen & ((np.abs(az_edges_all - seen_az[0]) < 25) | (np.abs(az_edges_all - seen_az[1]) < 25))[None, :]
    pick = side if (side.sum() >= 5 and p.get("kind") not in ("clothing", "clothing_detail", "accessory")) else seen
    main = names[int(np.bincount(grid[pick], minlength=len(names)).argmax())]
    hexc = p.get("colour")
    if isinstance(hexc, str) and hexc.startswith("#") and len(hexc) == 7 and pal is not None:
        # the part map names the part's yarn: the nearest toy colour that the part actually shows
        c = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)], float)
        shown = [n for n in names if (grid[seen] == names.index(n)).mean() > 0.1]
        if shown:
            main = min(shown, key=lambda n: np.linalg.norm(_lab(pal[n][None])[0] - _lab(c[None])[0]))
    mirrored = False
    if not p.get("side") and p.get("kind") in ("head", "body", "tail", "muzzle", "default", None):
        mi = na - 1 - np.arange(na)
        fill = ~seen & seen[:, mi]
        grid = np.where(fill, grid[:, mi], grid)
        seen = seen | fill
        mirrored = bool(fill.any())
    # one cell of smoothing so stitch texture does not make ragged zones
    zones = []
    s_edges = (np.arange(ns) + 0.5) * S_STEP
    az_edges = -180 + (np.arange(na) + 0.5) * AZ_STEP
    for k, n in enumerate(names):
        if n == main:
            continue
        g = (grid == k) & seen
        g = ndimage.binary_opening(g, iterations=1)
        if g.sum() < max(3, 0.04 * seen.sum()):
            continue
        zones.append({"colour": n, "shape": _polys(g, s_edges, az_edges), "cells": int(g.sum())})
    return {"main_colour": main, "zones": zones, "seen_az": [round(float(seen_az[0])), round(float(seen_az[1]))],
            "mirrored_unseen_side": mirrored, "view": view.id}


def _face(fh, ph, view, rgb):
    head = ph.get("surface_visible", ph["visible"])[view.id]
    lum = _smooth(rgb, 3).mean(-1)
    dark = head & (lum < 70)
    min_area = 0.0006 * head.sum()
    lab, n = ndimage.label(dark)
    comps = []
    for i in range(1, n + 1):
        m = lab == i
        a = int(m.sum())
        if a < min_area:
            continue
        ys, xs = np.where(m)
        h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
        comps.append({"m": m, "area": a, "fill": a / (h * w), "c": (xs.mean(), ys.mean()), "bbox": (xs.min(), ys.min(), xs.max(), ys.max())})
    comps.sort(key=lambda c: -c["area"])
    eyes = [c for c in comps if c["fill"] > 0.5][:2]
    items, face_px = [], np.zeros(head.shape, bool)
    for e in eyes:
        x0, y0, x1, y1 = e["bbox"]
        e["m"] = ndimage.binary_fill_holes(e["m"])
        s, az, _ = map_pixels(fh, view, np.array([e["c"], [x0, e["c"][1]], [x1, e["c"][1]]], float))
        # width on the surface: arc between the left and right edge points
        rx = _slice_at(fh, s[:1])[0][0]
        size = abs(math.radians(az[2] - az[1])) * rx
        items.append({"type": "safety_eye", "on": fh["id"], "s_mm": round(float(s[0]), 1), "az_deg": round(float(az[0]), 1),
                      "size_mm": round(float(max(size, (x1 - x0) * view.s)), 1)})
        face_px |= ndimage.binary_dilation(e["m"], iterations=4)
    eye_y = np.mean([e["c"][1] for e in eyes]) if eyes else None
    strokes = []
    for c in comps:
        if any(c is e for e in eyes) or c["fill"] > 0.5:
            continue
        ys, xs = np.where(c["m"])
        order = np.argsort(xs)
        idx = order[np.linspace(0, len(order) - 1, 8).astype(int)]
        s, az, _ = map_pixels(fh, view, np.stack([xs[idx], ys[idx]], 1).astype(float))
        kind = "brow" if (eye_y is not None and c["c"][1] < eye_y) else "mouth"
        strokes.append((kind, c, s, az))
    # keep strokes that belong to the face: between / around the eyes, brows above them, the mouth below
    if eyes:
        e_az = [it["az_deg"] for it in items if it["type"] == "safety_eye"]
        e_s = np.mean([it["s_mm"] for it in items if it["type"] == "safety_eye"])
        lo, hi = min(e_az) - 30, max(e_az) + 30
        ok = [t for t in strokes if lo <= np.median(t[3]) <= hi and np.ptp(t[3]) < 80
              and (-25 < e_s - np.median(t[2]) < 0 if False else True)
              and ((t[0] == "brow" and 0 < e_s - np.median(t[2]) < 30) or (t[0] == "mouth" and 0 < np.median(t[2]) - e_s < 35))]
        brows = sorted([t for t in ok if t[0] == "brow"], key=lambda t: -t[1]["area"])[:2]
        mouth = sorted([t for t in ok if t[0] == "mouth"], key=lambda t: -t[1]["area"])[:1]
        strokes = brows + mouth
    for kind, c, s, az in strokes:
        items.append({"type": kind, "on": fh["id"], "line": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(s, az)],
                      "colour": "brown"})
        face_px |= ndimage.binary_dilation(c["m"], iterations=3)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blush = head & (r > 215) & (g > 150) & (g < 205) & (r - g > 35) & (r - g < 80) & (g - b > -5) & ~face_px
    blush = ndimage.binary_opening(blush, iterations=2)
    lab, n = ndimage.label(blush)
    sizes = ndimage.sum(blush, lab, range(1, n + 1))
    for i in np.argsort(sizes)[::-1][:2]:
        if sizes[i] < 150:
            continue
        ys, xs = np.where(lab == i + 1)
        s, az, _ = map_pixels(fh, view, np.array([[xs.mean(), ys.mean()]]))
        items.append({"type": "blush", "on": fh["id"], "s_mm": round(float(s[0]), 1), "az_deg": round(float(az[0]), 1),
                      "size_mm": round(float(2 * math.sqrt(sizes[i] / math.pi) * view.s), 1)})
    return items, face_px


def _face_from_partmap(fitted, parts, view):
    """Face items from the part map's face features (and blush markings) in one view, mapped onto the fitted part
    that carries them (a nose on a bear's muzzle, an octopus' eyes on its body)."""
    items, px = [], None
    for p in parts:
        pid = str(p.get("id", ""))
        kind = p.get("kind")
        if not (kind == "face_feature" or (kind == "marking" and pid.startswith("blush"))):
            continue
        m = p["visible"].get(view.id)
        if m is None or m.sum() < 6:
            continue
        host = fitted.get(p.get("parent"))
        if host is None:
            continue
        px = m.copy() if px is None else (px | m)
        ys, xs = np.where(m)
        c = np.array([[xs.mean(), ys.mean()]])
        s, az, _ = map_pixels(host, view, c)
        size = round(float(2 * math.sqrt(m.sum() / math.pi) * view.s), 1)
        base = {"on": host["id"], "s_mm": round(float(s[0]), 1), "az_deg": round(float(az[0]), 1), "size_mm": size,
                "from": pid}
        if pid.startswith("eye"):
            if p.get("attach") == "embroidered":
                order = np.argsort(xs)
                idx = order[np.linspace(0, len(order) - 1, 6).astype(int)]
                ss, aa, _ = map_pixels(host, view, np.stack([xs[idx], ys[idx]], 1).astype(float))
                items.append({"type": "embroidered_eye", "on": host["id"], "from": pid,
                              "line": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(ss, aa)]})
            else:
                items.append(dict(base, type="safety_eye"))
        elif pid.startswith("nose"):
            items.append(dict(base, type="nose"))
        elif pid.startswith("mouth"):
            order = np.argsort(xs)
            idx = order[np.linspace(0, len(order) - 1, 8).astype(int)]
            ss, aa, _ = map_pixels(host, view, np.stack([xs[idx], ys[idx]], 1).astype(float))
            items.append({"type": "mouth", "on": host["id"], "from": pid,
                          "line": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(ss, aa)]})
        elif pid.startswith("blush"):
            items.append(dict(base, type="blush"))
        else:
            items.append(dict(base, type=pid))
    if px is not None:
        px = ndimage.binary_dilation(px, iterations=3)
    return items, px


def extract(fitted, views, parts, imgs, prefer=None):
    pal = _palette(imgs, views, parts)
    by = {p["id"]: p for p in parts}
    zones, face = {}, []
    raw = {vid: np.asarray(Image.open(p).convert("RGB"), float) for vid, p in imgs.items()}
    rgbs = {vid: _smooth(r) for vid, r in raw.items()}
    face_px = {vid: np.zeros(r.shape[:2], bool) for vid, r in rgbs.items()}
    head = next((f for f in fitted.values() if f.get("kind") == "head"), None)
    if head is None:   # a toy whose face is on its body (an octopus): the part that carries the eyes
        eye = next((p for p in parts if p.get("kind") == "face_feature" and str(p.get("id", "")).startswith("eye")), None)
        head = fitted.get(eye.get("parent")) if eye else None
    if head is not None:
        hv = [v for v in by[head["id"]]["visible"] if v in rgbs]
        vid = prefer if prefer in hv else max(hv, key=lambda v: by[head["id"]]["visible"][v].sum(), default=None)
        if vid:
            pm_face, pm_px = _face_from_partmap(fitted, parts, views[vid])
            face, face_px[vid] = _face(head, by[head["id"]], views[vid], raw[vid])
            if pm_face:
                # the part map's own eyes / nose / mouth / blush win; the detector adds what it lacks (brows)
                have = {it["type"] for it in pm_face} | {"mouth"}
                face = pm_face + [it for it in face if it["type"] not in have and not
                                  (it["type"] == "safety_eye" and "embroidered_eye" in have)]
                face_px[vid] |= pm_px
    for pid, f in fitted.items():
        p = by[pid]
        cand = [v for v in p["visible"] if v in rgbs]
        if not cand:
            continue
        vid = prefer if prefer in cand and p["visible"][prefer].sum() > 0.5 * max(p["visible"][v].sum() for v in cand) \
            else max(cand, key=lambda v: p["visible"][v].sum())
        z = _part_zones(f, p, views[vid], rgbs[vid], pal, face_px[vid])
        if z:
            zones[pid] = z
    return {"zones": zones, "face": face,
            "palette": {n: "#%02x%02x%02x" % tuple(int(x) for x in c) for n, c in pal.items()}}
