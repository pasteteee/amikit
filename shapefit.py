"""Shape fit: part outlines in one or more pictures -> the 3D form of every part (amikit.shapefit/1).

    python -m amikit.shapefit <partmap_dir> <out_dir> [--height-mm 200] [--voxel-mm 1.5]

Input is an `amikit.partmap/1` folder (partmap.json + masks/<view>/<part>.png): per view the camera (azimuth,
elevation, fov) and the toy's silhouette; per part its kind, parent, layer and, per view, a visible mask and
(optionally) an amodal mask (the full outline, hidden parts estimated).

Every part becomes a generalised cylinder: a straight axis from its start (the magic-ring end) to its end (the
open end or the seam on the parent) and an elliptical cross-section per slice, rx side to side and ry front to back.
That is the form a piece worked in rounds can take, so the engine can turn it into stitch counts round by round.

- Two or more views that see a part (at least ~30 degrees apart): visual hull. A voxel survives when it projects
  inside the part's outline in every view that has the part (and inside the toy's silhouette in the others); the
  axis and the slices are read from the surviving voxels (second moments per slice, so a lumpy hull from slightly
  inconsistent AI views still gives smooth ellipses).
- One view: the outline gives the axis and the width per slice; the depth comes from a prior per kind (a head is
  ~0.9 as deep as it is wide, an ear ~0.3) and the part's depth from where it is sewn on its parent (in front of
  the parent when it is drawn over it, behind when the parent covers it).

The fit is checked by projecting the fitted solids back into every view: silhouette IoU per view and per part.

Frame (SPEC.md): mm, x = the toy's left, y = up, z = front. az 0 = a part's front, +90 = its left (axis x front).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

FORMAT = "amikit.shapefit/1"

# depth / width of a cross-section when only one view sees the part, by kind
DEPTH_RATIO = {"head": 0.88, "body": 0.92, "ear": 0.30, "arm": 1.0, "leg": 1.0, "tail": 0.85, "muzzle": 0.75,
               "clothing": 0.12, "accessory": 0.6, "clothing_detail": 0.3, "default": 0.9}
# which end the crochet starts at: the end away from the parent ('tip'), or top / bottom of the toy
START = {"head": "top", "body": "bottom", "default": "tip"}
UPRIGHT = {"head", "body"}          # worked around a vertical axis
SURFACE_KINDS = {"marking", "face_feature"}           # drawn on a part, not a solid of their own
SURFACE_ATTACH = {"colour_zone", "embroidered"}
FLAT = {"ear", "clothing"}          # flat-ish pieces get a thickness
TOWARD_PARENT = {"leg"}             # a leg (a wide boot) runs into the body, whatever its outline's long side


# ------------------------------------------------------------------------------------------------ camera
class View:
    """Orthographic camera of one picture (fov <= ~20 deg is close to orthographic for a toy filling the frame).

    right = (cos az, 0, -sin az); toward the camera t = (sin az cos el, sin el, cos az cos el); up = t x right.
    Image: x = x0 + u / s, y = y0 - v / s with u = p.right, v = p.up and s = mm per pixel."""

    def __init__(self, vid, az, el, size, s, x0, y0, fov=0.0):
        self.id, self.az, self.el, self.size, self.s, self.x0, self.y0, self.fov = vid, az, el, size, s, x0, y0, fov
        a, e = math.radians(az), math.radians(el)
        self.right = np.array([math.cos(a), 0.0, -math.sin(a)])
        self.t = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
        self.up = np.cross(self.t, self.right)

    def project(self, p):
        p = np.asarray(p, float)
        u, v = p @ self.right, p @ self.up
        return np.stack([self.x0 + u / self.s, self.y0 - v / self.s], -1)

    def depth(self, p):
        return np.asarray(p, float) @ self.t

    def unproject(self, xy, d=0.0):
        """Image pixels (..., 2) at camera depth d -> toy space points."""
        xy = np.asarray(xy, float)
        u = (xy[..., 0] - self.x0) * self.s
        v = (self.y0 - xy[..., 1]) * self.s
        d = np.broadcast_to(np.asarray(d, float), u.shape)
        return u[..., None] * self.right + v[..., None] * self.up + d[..., None] * self.t


# ------------------------------------------------------------------------------------------------ partmap
def _mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def load_partmap(d, height_mm=200.0):
    """Read an amikit.partmap/1 folder. Returns (views {id: View}, silhouettes {id: mask}, parts [dict]).
    Each part gets 'masks' {view: amodal-or-visible mask} and 'visible' {view: visible mask}."""
    d = Path(d)
    pm = json.loads((d / "partmap.json").read_text(encoding="utf-8"))
    views, sils = {}, {}
    for v in pm["views"]:
        sil = _mask(d / v["silhouette"])
        ys, xs = np.where(sil)
        gy = float(v.get("ground_y", ys.max()))
        ty = float(v.get("top_y", ys.min()))
        s = float(v["mm_per_px"]) if v.get("mm_per_px") else height_mm / max(gy - ty, 1.0)
        # the toy's centre line: the root part's centre if known, else the silhouette's
        x0 = v.get("center_x")
        views[v["id"]] = View(v["id"], float(v.get("azimuth_deg", 0)), float(v.get("elevation_deg", 0)),
                              tuple(v.get("size", sil.shape[::-1])), s, None if x0 is None else float(x0), gy,
                              float(v.get("fov_deg", 0)))
        sils[v["id"]] = sil
    parts = []
    for p in pm["parts"]:
        q = dict(p)
        if q.get("side") in ("center", "centre", "none"):
            q["side"] = None
        q["masks"], q["visible"], q["front_of_parent"] = {}, {}, {}
        for vid, pv in (p.get("views") or {}).items():
            if vid not in views or not pv:
                continue
            vis = _mask(d / pv["mask"]) if pv.get("mask") else None
            am = _mask(d / pv["amodal"]) if pv.get("amodal") else None
            if vis is None and am is None:
                continue
            q["visible"][vid] = vis if vis is not None else am
            q["masks"][vid] = am
            q["_occ"] = q.get("_occ", {})
            q["_occ"][vid] = (pv.get("occluded_by") or [], pv.get("depth"))
        parts.append(q)
    by = {p["id"]: p for p in parts}
    # what lies on a part's surface (markings, eyes, embroidery) belongs to its outline: masks do not overlap
    for p in parts:
        if p.get("kind") in SURFACE_KINDS or p.get("attach") in SURFACE_ATTACH:
            par = by.get(p.get("parent"))
            while par is not None and (par.get("kind") in SURFACE_KINDS or par.get("attach") in SURFACE_ATTACH):
                par = by.get(par.get("parent"))
            if par is not None:
                for vid, m in p["visible"].items():
                    par.setdefault("_surface", {}).setdefault(vid, []).append(m)
    for p in parts:
        for vid in list(p["visible"]):
            # its own pixels plus what is drawn on it: what the colour zones and the face are read from
            sv = p["visible"][vid].copy()
            for extra in p.get("_surface", {}).get(vid, []):
                sv |= extra
            p.setdefault("surface_visible", {})[vid] = sv
            if p["masks"].get(vid) is not None:
                continue
            m = p["visible"][vid].copy()
            for extra in p.get("_surface", {}).get(vid, []):
                m |= extra
            if p.get("kind") in UPRIGHT:
                # a head or body is round: what an arm, a scarf or the head covers is filled by its convex hull
                from skimage.morphology import convex_hull_image
                m = convex_hull_image(m) & sils[vid]
            p["masks"][vid] = m
        # in front of the parent in a view: the parent does not hide it (and it is not deeper than the parent)
        par = by.get(p.get("parent"))
        for vid, (occ, dep) in p.get("_occ", {}).items():
            pdep = (par or {}).get("_occ", {}).get(vid, ([], None))[1] if par else None
            p["front_of_parent"][vid] = (p.get("parent") not in occ) and (dep is None or pdep is None or dep <= pdep)
        if p.get("kind") in SURFACE_KINDS or p.get("attach") in SURFACE_ATTACH:
            p["masks"] = {}          # not a solid of its own; the zones and the face read it from the colours
    # centre line per view: the root (body) mask's mean x
    root = next((p for p in parts if not p.get("parent")), None)
    for vid, v in views.items():
        if v.x0 is None:
            m = root["masks"].get(vid) if root else None
            m = m if m is not None else sils[vid]
            v.x0 = float(np.where(m)[1].mean())
    return views, sils, parts


# ------------------------------------------------------------------------------------------------ geometry
def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def part_front(axis):
    """The part's az 0 direction: toy front (+z) made perpendicular to the axis; 'up' for forward-pointing parts."""
    axis = _unit(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
    f = ref - (ref @ axis) * axis
    return _unit(f)


def part_left(axis, front):
    """The part's az +90 direction: the toy's left (+x) side of the part (SPEC.md), whichever way its axis runs.
    axis x front when that points to +x (an upward axis), else front x axis (a head worked top -> neck)."""
    left = np.cross(_unit(axis), _unit(front))
    if left[0] < -1e-9 or (abs(left[0]) <= 1e-9 and left[1] < 0):
        left = -left
    return left


def frame_of(part):
    a = _unit(part["frame"]["axis"])
    f = _unit(part["frame"]["front"])
    return np.asarray(part["frame"]["origin_mm"], float), a, f, part_left(a, f)


def surface(part, n_az=48, n_s=None):
    """Mesh points (n_s, n_az, 3) of a fitted part (ends closed by its first/last slice)."""
    o, a, f, l = frame_of(part)
    prof = np.asarray(part["profile"], float)
    if n_s is not None and len(prof) != n_s:
        s_new = np.linspace(prof[0, 0], prof[-1, 0], n_s)
        prof = np.stack([s_new] + [np.interp(s_new, prof[:, 0], prof[:, k]) for k in range(1, prof.shape[1])], 1)
    az = np.radians(np.linspace(0, 360, n_az, endpoint=False))
    s, rx, ry = prof[:, 0:1], prof[:, 1:2], prof[:, 2:3]
    cx = prof[:, 3:4] if prof.shape[1] > 3 else 0 * s
    cy = prof[:, 4:5] if prof.shape[1] > 4 else 0 * s
    pts = (o + s[..., None] * a + cx[..., None] * l + cy[..., None] * f
           + (ry * np.cos(az))[..., None] * f + (rx * np.sin(az))[..., None] * l)
    return pts


def rasterise(part, view, shape):
    """Silhouette of a fitted part in a view (filled quads of its surface + end caps)."""
    pts = surface(part, n_az=40)
    xy = view.project(pts)
    im = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(im)
    ns, na = xy.shape[:2]
    for i in range(ns - 1):
        for j in range(na):
            k = (j + 1) % na
            d.polygon([tuple(xy[i, j]), tuple(xy[i, k]), tuple(xy[i + 1, k]), tuple(xy[i + 1, j])], fill=255)
    for i in (0, ns - 1):
        d.polygon([tuple(p) for p in xy[i]], fill=255)
    return np.asarray(im) > 127


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ------------------------------------------------------------------------------------------------ one view
def _slices_2d(uv, axis2, step):
    """Slices of a 2D point set along axis2: rows (t, half-width, centre offset) plus the perpendicular."""
    perp = np.array([-axis2[1], axis2[0]])
    t = uv @ axis2
    q = uv @ perp
    t0, t1 = t.min(), t.max()
    n = max(int(math.ceil((t1 - t0) / step)), 2)
    edges = np.linspace(t0, t1, n + 1)
    rows = []
    for i in range(n):
        sel = (t >= edges[i]) & (t <= edges[i + 1])
        if sel.sum() < 3:
            continue
        lo, hi = np.percentile(q[sel], [0.5, 99.5])
        rows.append(((edges[i] + edges[i + 1]) / 2, (hi - lo) / 2, (hi + lo) / 2))
    return np.array(rows), perp, t0, t1


def _parent_hit(parent, view, xy, in_front):
    """Camera depth where the camera ray through pixel xy meets the parent's fitted surface (front or back)."""
    pts = surface(parent, n_az=72, n_s=60).reshape(-1, 3)
    pxy = view.project(pts)
    dd = view.depth(pts)
    r = np.linalg.norm(pxy - np.asarray(xy, float), axis=1)
    near = r < max(np.percentile(r, 1.5), 2.0)
    if not near.any():
        near = r <= r.min() + 1e-6
    return float(dd[near].max() if in_front else dd[near].min()), float(r.min() * view.s)


def fit_single(part, view, mask, parent=None, parent_layer=None, step_mm=2.0):
    """One-view generalised cylinder (see the module doc)."""
    kind = part.get("kind", "default")
    ys, xs = np.where(mask)
    xy = np.stack([xs, ys], 1).astype(float)
    uv = np.stack([(xy[:, 0] - view.x0) * view.s, (view.y0 - xy[:, 1]) * view.s], 1)
    if kind in UPRIGHT:
        axis2 = np.array([0.0, 1.0])
    else:
        c = uv - uv.mean(0)
        w, V = np.linalg.eigh(c.T @ c)
        axis2 = V[:, -1]
        if parent is not None and kind == "ear":
            # an ear: from its point (the pixel farthest from the head's centre) to the middle of its base (the
            # pixels nearest to the head); the outline's long side runs across a slanted triangle
            pc = view.project(np.asarray(parent["frame"]["origin_mm"]) + _unit(parent["frame"]["axis"]) *
                              np.asarray(parent["profile"])[:, 0].mean())
            pc_uv = np.array([(pc[0] - view.x0) * view.s, (view.y0 - pc[1]) * view.s])
            dist = np.linalg.norm(uv - pc_uv, axis=1)
            tip = uv[np.argmax(dist)]
            base = uv[dist <= np.percentile(dist, 15)].mean(0)
            axis2 = _unit(base - tip)
        elif parent is not None and (kind in TOWARD_PARENT or (w[-1] < 1.8 * w[0] and kind not in FLAT)):
            # a squat piece (a foot wider than tall): its long side says nothing; it points at its parent
            pc = view.project(np.asarray(parent["frame"]["origin_mm"]) + _unit(parent["frame"]["axis"]) *
                              np.asarray(parent["profile"])[:, 0].mean())
            pc_uv = np.array([(pc[0] - view.x0) * view.s, (view.y0 - pc[1]) * view.s])
            axis2 = _unit(pc_uv - uv.mean(0))
    centre2 = uv.mean(0)                                      # the axis line passes through the outline's centroid
    rows, perp, t0, t1 = _slices_2d(uv - centre2, axis2, step_mm)
    # start end
    start = START.get(kind, START["default"])
    if start == "top":
        flip = axis2[1] > 0          # start must be at the top: axis runs top -> bottom
    elif start == "bottom":
        flip = axis2[1] < 0
    else:                           # tip: the end farther from the parent's centre
        if parent is not None:
            pc = view.project(np.asarray(parent["frame"]["origin_mm"]) + _unit(parent["frame"]["axis"]) *
                              np.asarray(parent["profile"])[:, 0].mean())
            pc_uv = np.array([(pc[0] - view.x0) * view.s, (view.y0 - pc[1]) * view.s])
            e0 = centre2 + t0 * axis2
            e1 = centre2 + t1 * axis2
            flip = np.linalg.norm(e1 - pc_uv) > np.linalg.norm(e0 - pc_uv)
        else:
            flip = False
    if flip:
        axis2 = -axis2
        perp = -perp
        rows = rows[::-1].copy()
        rows[:, 0] = -rows[:, 0]
        rows[:, 2] = -rows[:, 2]
        t0, t1 = -t1, -t0
    a3 = _unit(axis2[0] * view.right + axis2[1] * view.up)
    n3 = _unit(perp[0] * view.right + perp[1] * view.up)
    front = part_front(a3)
    left = part_left(a3, front)
    k = DEPTH_RATIO.get(kind, DEPTH_RATIO["default"])
    # seen half-width w = sqrt((rx n.left)^2 + (ry n.front)^2), ry = k rx
    den = math.sqrt((n3 @ left) ** 2 + (k * (n3 @ front)) ** 2) or 1.0
    s_vals = rows[:, 0] - t0
    rx = rows[:, 1] / den
    ry = k * rx
    # slice centres: offset along the image perpendicular -> split onto left/front by projection
    cxs = rows[:, 2] * (n3 @ left)
    cys = rows[:, 2] * (n3 @ front)
    # depth of the part: from where it meets the parent; the root sits on depth 0
    start_uv = centre2 + t0 * axis2
    end_uv = centre2 + t1 * axis2
    start_xy = np.array([view.x0 + start_uv[0] / view.s, view.y0 - start_uv[1] / view.s])
    end_xy = np.array([view.x0 + end_uv[0] / view.s, view.y0 - end_uv[1] / view.s])
    depth, attach = 0.0, None
    if parent is not None:
        fop = part.get("front_of_parent", {}).get(view.id)
        in_front = fop if fop is not None else (parent_layer is None or part.get("layer", 0) < parent_layer)
        hit, miss = _parent_hit(parent, view, end_xy, in_front)
        if kind in UPRIGHT or kind == "ear":
            # stacked on the parent (a head on a body) or sewn on its rim (ears): the middle of the parent's depth
            hit = 0.5 * (_parent_hit(parent, view, end_xy, True)[0] + _parent_hit(parent, view, end_xy, False)[0])
        r_end = float(rx[-3:].mean()) if len(rx) else 0.0
        # the seam sits in the parent's surface; the part's centre line is sunk a little into it
        sink = 0.0 if (kind in UPRIGHT or kind == "ear") else 0.35 * k * r_end
        depth = hit - (sink if in_front else -sink)
        attach = view.unproject(end_xy, hit)
        if kind in ("muzzle",):      # a nose sticks straight out of the face toward the camera-ish front
            depth = hit
    origin = view.unproject(start_xy, depth) + float(rows[0, 2]) * 0  # start end of the centre line
    prof = np.stack([s_vals, rx, ry, cxs, cys], 1)
    out = {"frame": {"origin_mm": origin.tolist(), "axis": a3.tolist(), "front": front.tolist(), "left": left.tolist()},
           "profile": prof, "start": start, "method": "single_view", "views": [view.id],
           "depth_ratio_prior": k}
    if attach is not None:
        out["attach_mm"] = attach.tolist()
    if kind in FLAT:
        out["thickness_mm"] = float(2 * np.median(ry))
    return out


# ------------------------------------------------------------------------------------------------ many views
def carve(part, views, sils, voxel_mm=1.5, bbox=None):
    """Visual hull of one part: voxel centres that project inside the part in every view that has it."""
    if bbox is None:
        # coarse pass over the whole toy, then the fine grid only around what survived
        P = carve(part, views, sils, 5.0, (np.array([-160.0, -20.0, -160.0]), np.array([160.0, 280.0, 160.0])))
        if len(P) == 0:
            return P
        bbox = (P.min(0) - 7.5, P.max(0) + 7.5)
    lo, hi = bbox
    g = [np.arange(lo[i], hi[i], voxel_mm) for i in range(3)]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep = np.ones(len(P), bool)
    for vid, v in views.items():
        m = part["masks"].get(vid)
        m = m if m is not None else sils[vid]
        xy = np.round(v.project(P[keep])).astype(int)
        H, W = m.shape
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
        inside = np.zeros(len(xy), bool)
        inside[ok] = m[xy[ok, 1], xy[ok, 0]]
        idx = np.where(keep)[0]
        keep[idx[~inside]] = False
    return P[keep]


def _slice_ellipse(ql, qf, left, front, views, voxel):
    """Ellipse (rx, ry, cx, cy) of one slice of a visual hull. The hull of a slice is the intersection of the strips
    the views cut, a polygon (a rectangle for two square-on views) that is wider than the real round section
    between the views; its extent across each view's own image directions is exact. So the ellipse is fitted to
    those extents: h(d)^2 = (rx d_l)^2 + (ry d_f)^2 for every observed direction d in the slice plane."""
    A, b, Ac, bc = [], [], [], []
    for v in (views or {}).values():
        for g in (v.right, v.up):
            d = np.array([g @ left, g @ front])
            n = np.linalg.norm(d)
            if n < 0.35:
                continue
            d = d / n
            pr = ql * d[0] + qf * d[1]
            lo, hi = pr.min() - voxel / 2, pr.max() + voxel / 2
            A.append([d[0] ** 2, d[1] ** 2])
            b.append(((hi - lo) / 2) ** 2)
            Ac.append(d)
            bc.append((hi + lo) / 2)
    A, b = np.array(A), np.array(b)
    if len(A) >= 2 and np.linalg.matrix_rank(A, tol=0.05) == 2:
        r2, *_ = np.linalg.lstsq(A, b, rcond=None)
        c2, *_ = np.linalg.lstsq(np.array(Ac), np.array(bc), rcond=None)
        r2 = np.maximum(r2, (voxel / 2) ** 2)
        return float(math.sqrt(r2[0])), float(math.sqrt(r2[1])), float(c2[0]), float(c2[1])
    # a solid ellipse of half-axes (a, b) has variance a^2/4, b^2/4 along them
    return 2 * ql.std() + voxel / 4, 2 * qf.std() + voxel / 4, float(ql.mean()), float(qf.mean())


def fit_voxels(part, P, parent=None, step_mm=2.0, views=None, voxel=1.5):
    kind = part.get("kind", "default")
    c = P.mean(0)
    if kind in UPRIGHT:
        a3 = np.array([0.0, 1.0, 0.0])
    else:
        C = (P - c).T @ (P - c)
        w, V = np.linalg.eigh(C)
        a3 = V[:, -1]
        if parent is not None and (kind in TOWARD_PARENT or (w[-1] < 1.8 * w[-2] and kind not in FLAT)):
            pc = np.asarray(parent["frame"]["origin_mm"]) + _unit(parent["frame"]["axis"]) * np.asarray(parent["profile"])[:, 0].mean()
            a3 = _unit(pc - c)
    t = (P - c) @ a3
    start = START.get(kind, START["default"])
    if start == "top":
        flip = a3[1] > 0
    elif start == "bottom":
        flip = a3[1] < 0
    else:
        pc = np.asarray(parent["frame"]["origin_mm"]) if parent is not None else np.zeros(3)
        if parent is not None:
            pc = pc + _unit(parent["frame"]["axis"]) * np.asarray(parent["profile"])[:, 0].mean()
        flip = np.linalg.norm(c + t.max() * a3 - pc) > np.linalg.norm(c + t.min() * a3 - pc)
    if flip:
        a3, t = -a3, -t
    front = part_front(a3)
    left = part_left(a3, front)
    t0, t1 = t.min(), t.max()
    n = max(int(math.ceil((t1 - t0) / step_mm)), 2)
    edges = np.linspace(t0, t1, n + 1)
    rows = []
    for i in range(n):
        sel = (t >= edges[i]) & (t <= edges[i + 1])
        if sel.sum() < 4:
            continue
        Q = P[sel] - c
        ql, qf = Q @ left, Q @ front
        rows.append(((edges[i] + edges[i + 1]) / 2 - t0,) + _slice_ellipse(ql, qf, left, front, views, voxel))
    prof = np.array(rows)
    origin = c + t0 * a3
    out = {"frame": {"origin_mm": origin.tolist(), "axis": a3.tolist(), "front": front.tolist(), "left": left.tolist()},
           "profile": prof, "start": start, "method": "visual_hull", "voxels": int(len(P))}
    if parent is not None:
        out["attach_mm"] = (c + t1 * a3).tolist()
    if kind in FLAT:
        out["thickness_mm"] = float(2 * np.median(prof[:, 2]))
    return out


# ------------------------------------------------------------------------------------------------ driver
def _spread_deg(views, vids):
    az = sorted(views[v].az % 360 for v in vids)
    if len(az) < 2:
        return 0.0
    gaps = [(az[(i + 1) % len(az)] - az[i]) % 360 for i in range(len(az))]
    return 360 - max(gaps)


def _order(parts):
    by = {p["id"]: p for p in parts}
    done, out = set(), []

    def visit(p):
        if p["id"] in done:
            return
        par = p.get("parent")
        if par and par in by:
            visit(by[par])
        done.add(p["id"])
        out.append(p)
    for p in parts:
        visit(p)
    return out


def fit(views, sils, parts, step_mm=2.0, voxel_mm=1.5):
    fitted = {}
    layers = {p["id"]: p.get("layer") for p in parts}
    for p in _order(parts):
        vids = list(p["masks"])
        if not vids:
            continue
        parent = fitted.get(p.get("parent"))
        multi = len(vids) >= 2 and _spread_deg(views, vids) >= 30
        if multi:
            P = carve(p, views, sils, voxel_mm)
            if len(P) < 20:
                multi = False
        if multi:
            f = fit_voxels(p, P, parent, step_mm, views, voxel_mm)
        else:
            # the view that sees most of the part
            vid = max(vids, key=lambda v: p["visible"][v].sum())
            f = fit_single(p, views[vid], p["masks"][vid], parent, layers.get(p.get("parent")), step_mm)
        entry = {k: p.get(k) for k in ("id", "kind", "parent", "attach", "side", "pair", "colour", "layer")}
        entry.update(f)
        fitted[p["id"]] = entry
    return fitted


def score(fitted, views, sils, parts):
    """Silhouette IoU per view (union of all fitted parts vs the toy's silhouette) and per part (vs its outline)."""
    res = {"views": {}, "parts": {}}
    by = {p["id"]: p for p in parts}
    for vid, v in views.items():
        shape = sils[vid].shape
        union = np.zeros(shape, bool)
        for pid, f in fitted.items():
            m = rasterise(f, v, shape)
            union |= m
            am = by[pid]["masks"].get(vid)
            if am is not None:
                res["parts"].setdefault(pid, {})[vid] = round(iou(m, am), 4)
        res["views"][vid] = round(iou(union, sils[vid]), 4)
    return res


def to_json(fitted, height_mm, scores=None, meta=None):
    parts = []
    for f in fitted.values():
        g = dict(f)
        prof = np.asarray(g["profile"])
        g["profile"] = [[round(float(x), 2) for x in r] for r in prof]
        g["length_mm"] = round(float(prof[-1, 0] - prof[0, 0]), 2)
        g["max_rx_mm"] = round(float(prof[:, 1].max()), 2)
        g["max_ry_mm"] = round(float(prof[:, 2].max()), 2)
        g["frame"] = {k: [round(float(x), 4) for x in v] for k, v in g["frame"].items()}
        for k in ("attach_mm",):
            if k in g:
                g[k] = [round(float(x), 2) for x in g[k]]
        if "thickness_mm" in g:
            g["thickness_mm"] = round(g["thickness_mm"], 2)
        parts.append({k: v for k, v in g.items() if v is not None})
    out = {"format": FORMAT, "units": "mm", "frame": "x = toy's left, y = up, z = front; az 0 = part front, +90 = frame.left (always the toy's left side of the part)",
           "profile_columns": ["s_mm", "rx_mm", "ry_mm", "cx_mm", "cy_mm"], "height_mm": height_mm, "parts": parts}
    if scores:
        out["iou"] = scores
    if meta:
        out.update(meta)
    return out


def overlay(fitted, views, sils, parts, image_paths, out_png):
    """Reference picture with the toy's outline (red) and the fitted parts' outlines (blue) per view, side by side."""
    tiles = []
    for vid, v in views.items():
        shape = sils[vid].shape
        p = image_paths.get(vid)
        base = Image.open(p).convert("RGBA") if p else Image.new("RGBA", shape[::-1], (255, 255, 255, 255))
        bg = Image.new("RGBA", base.size, (255, 255, 255, 255))
        bg.alpha_composite(base)
        arr = np.asarray(bg.convert("RGB")).astype(float) * 0.55 + 255 * 0.45
        union = np.zeros(shape, bool)
        for f in fitted.values():
            m = rasterise(f, v, shape)
            union |= m
            e = m & ~ndimage.binary_erosion(m, iterations=2)
            arr[e] = (40, 90, 230)
        es = sils[vid] & ~ndimage.binary_erosion(sils[vid], iterations=3)
        arr[es] = (220, 30, 30)
        im = Image.fromarray(arr.astype(np.uint8))
        ImageDraw.Draw(im).text((12, 12), f"{vid}  az {v.az:.0f}  IoU {iou(union, sils[vid]):.3f}", fill=(0, 0, 0))
        tiles.append(im)
    W = sum(t.width for t in tiles)
    H = max(t.height for t in tiles)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out_png)


def _face_forward(fitted, face):
    """Turn the head's frame so the face (the eyes' midpoint) is at az 0; the turn is kept as the head's yaw_deg
    (+ = the face looks toward the toy's left). Zones and face items on the head are re-measured from it."""
    eyes = [f for f in face if f.get("type") == "safety_eye"]
    if len(eyes) != 2:
        return
    hid = eyes[0]["on"]
    h = fitted.get(hid)
    if h is None:
        return
    phi = float(np.mean([e["az_deg"] for e in eyes]))
    a = _unit(h["frame"]["axis"])
    f = _unit(h["frame"]["front"])
    l = part_left(a, f)
    r = math.radians(phi)
    f2 = math.cos(r) * f + math.sin(r) * l
    h["frame"]["front"] = _unit(f2).tolist()
    h["frame"]["left"] = part_left(a, f2).tolist()
    h["yaw_deg"] = round(phi, 1)

    def wrap(x):
        return round((x - phi + 180) % 360 - 180, 1)
    for it in face:
        if it.get("on") != hid:
            continue
        if "az_deg" in it:
            it["az_deg"] = wrap(it["az_deg"])
        if "line" in it:
            it["line"] = [[s, wrap(az)] for s, az in it["line"]]
    for z in (h.get("colour_zones") or {}).get("zones", []):
        z["shape"] = [[[s, wrap(az)] for s, az in poly] for poly in z["shape"]]
    cz = h.get("colour_zones")
    if cz and "seen_az" in cz:
        cz["seen_az"] = [wrap(x) for x in cz["seen_az"]]


def run(partmap_dir, out_dir, height_mm=200.0, step_mm=2.0, voxel_mm=1.5, zones=True):
    views, sils, parts = load_partmap(partmap_dir, height_mm)
    fitted = fit(views, sils, parts, step_mm, voxel_mm)
    sc = score(fitted, views, sils, parts)
    pm = json.loads((Path(partmap_dir) / "partmap.json").read_text(encoding="utf-8"))
    imgs = {v["id"]: v.get("image") for v in pm["views"] if v.get("image") and Path(v["image"]).exists()}
    meta = {"source": {"partmap": str(partmap_dir), "views": {vid: {"az": v.az, "el": v.el, "mm_per_px": round(v.s, 5)}
                                                               for vid, v in views.items()}}}
    if zones and imgs:
        from . import shapezones
        z = shapezones.extract(fitted, views, parts, imgs)
        for pid, zz in z.get("zones", {}).items():
            fitted[pid]["colour_zones"] = zz
        meta["face"] = z.get("face", [])
        meta["palette"] = z.get("palette", {})
        _face_forward(fitted, meta["face"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js = to_json(fitted, height_mm, sc, meta)
    (out / "shapefit.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    overlay(fitted, views, sils, parts, imgs, out / "fit_overlay.png")
    turntable(fitted, out / "turntable.png", azs=tuple(sorted({round(v.az) for v in views.values()} | {0, 90, 180, -90})),
              height_mm=height_mm, palette=meta.get("palette"))
    return js


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("partmap")
    ap.add_argument("out")
    ap.add_argument("--height-mm", type=float, default=200.0)
    ap.add_argument("--step-mm", type=float, default=2.0)
    ap.add_argument("--voxel-mm", type=float, default=1.5)
    ap.add_argument("--no-zones", action="store_true")
    a = ap.parse_args(argv)
    js = run(a.partmap, a.out, a.height_mm, a.step_mm, a.voxel_mm, zones=not a.no_zones)
    print(json.dumps(js["iou"], indent=1))



PREVIEW_RGB = {"orange": (218, 99, 55), "cream": (246, 228, 204), "brown": (78, 45, 37), "sage": (154, 160, 127)}


def turntable(fitted, out_png, azs=(0, 45, 90, 180, 270), el=3.0, size=420, height_mm=200.0, palette=None):
    """Flat-shaded quads of the fitted solids from several sides (painter's order per quad): a quick look at the
    depth the fit chose, which the one-view reference cannot show."""
    tiles = []
    for az in azs:
        s = height_mm * 1.25 / size
        v = View("tt", az, el, (size, size), s, size / 2, size * 0.92)
        quads = []
        for f in fitted.values():
            pts = surface(f, n_az=36)
            zz = f.get("colour_zones") or {}
            pal = palette or {}
            def rgb_of(name):
                h = pal.get(name)
                if h:
                    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
                return np.array(PREVIEW_RGB.get(name, (150, 150, 150)), float)
            col = rgb_of(zz.get("main_colour", f.get("colour")))
            prof = np.asarray(f["profile"], float)
            s_rows = np.interp(np.linspace(0, 1, pts.shape[0]), np.linspace(0, 1, len(prof)), prof[:, 0]) \
                if pts.shape[0] != len(prof) else prof[:, 0]
            azs_q = (np.arange(pts.shape[1]) + 0.5) * 360.0 / pts.shape[1]
            azs_q = (azs_q + 180) % 360 - 180
            zone_col = np.zeros(pts.shape[:2] + (3,))
            zone_col[:] = col
            if zz.get("zones"):
                from skimage.measure import points_in_poly
                S, A = np.meshgrid(s_rows, azs_q, indexing="ij")
                q = np.stack([S.ravel(), A.ravel()], 1)
                for z in zz["zones"]:
                    c2 = rgb_of(z["colour"])
                    for poly in z["shape"]:
                        if len(poly) >= 3:
                            inside = points_in_poly(q, np.asarray(poly)).reshape(S.shape)
                            zone_col[inside] = c2
            xy = v.project(pts)
            dd = v.depth(pts)
            ns, na = xy.shape[:2]
            for i in range(ns - 1):
                for j in range(na):
                    k = (j + 1) % na
                    q = [pts[i, j], pts[i, k], pts[i + 1, k], pts[i + 1, j]]
                    nrm = np.cross(q[2] - q[0], q[3] - q[1])
                    nn = np.linalg.norm(nrm)
                    shade = 0.55 + 0.45 * abs(nrm @ _unit(v.t + 0.4 * v.up - 0.3 * v.right)) / nn if nn > 1e-9 else 0.8
                    quads.append((float(dd[i:i + 2, [j, k]].mean()),
                                  [tuple(xy[i, j]), tuple(xy[i, k]), tuple(xy[i + 1, k]), tuple(xy[i + 1, j])],
                                  tuple(int(c) for c in np.clip(zone_col[i, j] * shade, 0, 255))))
        quads.sort(key=lambda q: q[0])
        im = Image.new("RGB", (size, size), (251, 243, 231))
        d = ImageDraw.Draw(im)
        for _, poly, c in quads:
            d.polygon(poly, fill=c)
        d.text((8, 8), f"az {az}", fill=(0, 0, 0))
        tiles.append(im)
    sheet = Image.new("RGB", (size * len(tiles), size), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * size, 0))
    sheet.save(out_png)


if __name__ == "__main__":
    main()
