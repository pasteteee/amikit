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
        self.tol_px = 0            # outline slack for a less trusted view (AI views are not exactly consistent)
        self.weight = 1.0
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


def load_partmap(d, height_mm=200.0, trust=None, slack=0.025, az_override=None):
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
        if az_override and v["id"] in az_override:
            old = views[v["id"]]
            views[v["id"]] = View(old.id, az_override[v["id"]], old.el, old.size, old.s, old.x0, old.y0, old.fov)
        if trust and v["id"] not in trust:
            views[v["id"]].tol_px = max(1, int(round(slack * (gy - ty))))
            views[v["id"]].weight = 0.35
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
            # the middle of the body's rows (its axis), not the mean pixel, which an arm or a tail pulls aside
            ys = np.where(m.any(1))[0]
            rows = ys[(ys > np.percentile(ys, 25)) & (ys < np.percentile(ys, 75))]
            mids = [(np.where(m[y])[0].min() + np.where(m[y])[0].max()) / 2 for y in rows]
            v.x0 = float(np.median(mids)) if mids else float(np.where(m)[1].mean())
    _register(views, sils, parts, pm)
    _wrap_kinds(parts)
    parts = _split_two_tone(parts, pm, d)
    return views, sils, parts


def _split_two_tone(parts, pm, d, min_de=35.0, min_frac=0.15):
    """An accessory of two clearly different yarns in two blocks (a mushroom: red cap, cream stem) is two crochet
    pieces: split by colour in every view. The more saturated block is the cap (sewn onto the stem); the stem keeps
    the accessory's parent."""
    from .shapezones import _lab, _smooth
    paths = {}
    for v in pm["views"]:
        ip = v.get("image")
        if not ip:
            continue
        for cand in (ip, str(Path(d) / ip), ip.replace("/mnt/attach/project-files", "/mnt/project-files")):
            if Path(cand).exists():
                paths[v["id"]] = cand
                break
    out = []
    for p in parts:
        if p.get("kind") != "accessory" or not p["masks"] or not paths:
            out.append(p)
            continue
        vid = max((k for k in p["visible"] if k in paths), key=lambda k: p["visible"][k].sum(), default=None)
        if vid is None:
            out.append(p)
            continue
        imgs = {}

        def lab_of(k):
            if k not in imgs:
                imgs[k] = _lab(_smooth(np.asarray(Image.open(paths[k]).convert("RGB"), float)).reshape(-1, 3)).reshape(
                    *p["visible"][k].shape, 3)
            return imgs[k]
        L = lab_of(vid)[p["visible"][vid]]
        C = L[[np.argmin(L[:, 0]), np.argmax(L[:, 0])]].copy()
        for _ in range(20):
            lab = np.argmin(((L[:, None] - C[None]) ** 2).sum(-1), 1)
            C = np.array([L[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(2)])
        frac = np.bincount(lab, minlength=2) / len(L)
        if np.linalg.norm(C[0] - C[1]) < min_de or frac.min() < min_frac:
            out.append(p)
            continue
        cap_i = int(np.argmax(np.hypot(C[:, 1], C[:, 2])))
        base = p["id"]
        cap = {k: v for k, v in p.items() if k not in ("masks", "visible", "surface_visible", "_occ", "front_of_parent")}
        named = "mushroom" in base.lower()
        cap["colour"] = None
        stem = dict(cap)
        stem.update(id=base + ("_stem" if named else "_1"), split_from=base)
        cap.update(id=base + ("_cap" if named else "_2"), parent=stem["id"], attach="sewn", split_from=base)
        if named:   # a mushroom stands upright: the cap is a dome worked from its top, the stem from its foot
            cap["_orig_kind"], cap["kind"] = cap["kind"], "head"
            stem["_orig_kind"], stem["kind"] = stem["kind"], "body"
        for q in (stem, cap):
            q["masks"], q["visible"], q["surface_visible"], q["front_of_parent"] = {}, {}, {}, {}
        for k, vm in p["visible"].items():
            if k not in paths or not vm.any():
                continue
            Lk = lab_of(k)
            dd = ((Lk[..., None, :] - C[None, None]) ** 2).sum(-1)
            is_cap = (np.argmin(dd, -1) == cap_i) & vm
            is_cap = ndimage.binary_opening(is_cap, iterations=2)
            lb, n = ndimage.label(is_cap)
            if n > 1:
                is_cap = lb == (np.argmax(np.bincount(lb.ravel())[1:]) + 1)
            is_stem = vm & ~ndimage.binary_dilation(is_cap, iterations=1)
            is_stem = ndimage.binary_opening(is_stem, iterations=2)
            lb, n = ndimage.label(is_stem)
            if n > 1:
                is_stem = lb == (np.argmax(np.bincount(lb.ravel())[1:]) + 1)
            # a stem joins the cap and is a real block, not a spot on the cap seen through
            if is_stem.sum() < 0.08 * vm.sum() or not (ndimage.binary_dilation(is_cap, iterations=4) & is_stem).any():
                is_stem = np.zeros_like(vm)
            for q, m in ((cap, is_cap), (stem, is_stem)):
                if m.sum() > 30:
                    q["masks"][k] = m
                    q["visible"][k] = m
                    q["surface_visible"][k] = m
                    q["front_of_parent"][k] = p["front_of_parent"].get(k, True)
        if len(stem["masks"]) > 1:
            # a stem seen beside a hand in a couple of views: its clearest view alone (thin parts misregister)
            best = max(stem["masks"], key=lambda k: stem["masks"][k].sum())
            for key in ("masks", "visible", "surface_visible", "front_of_parent"):
                stem[key] = {best: stem[key][best]}
        if not stem["masks"] or not cap["masks"]:
            # one block is only spots or a hand in front: not two pieces
            out.append(p)
            continue
        out += [q for q in (stem, cap) if q["masks"]]
    return out


def _mushroom_stems(fitted):
    """A mushroom whose stem the pictures never show (a paw holds it): the cap is measured, the stem is estimated
    from the cap (radius 0.4 of the cap's, length 0.6 of its width) and marked as not seen."""
    for f in fitted.values():
        fid = str(f.get("id", "")).lower()
        if "mushroom" not in fid or fid.endswith(("_cap", "_stem")):
            continue
        prof = np.asarray(f["profile"], float)
        r = float(max(prof[:, 1].max(), prof[:, 2].max()))
        f["role"] = "cap"
        f["stem_estimate"] = {"seen": False, "radius_mm": round(0.4 * r, 1), "length_mm": round(1.2 * r, 1),
                              "note": "stem hidden in every view; sewn under the cap's centre"}
    return fitted


def _wrap_kinds(parts):
    """Garments that wrap the toy are fitted like what they wrap: a costume or hoodie worn on the body as an
    upright body (start bottom, axis up), a hood as a head (start top, axis down). Small worn things (a scarf)
    stay flat pieces."""
    by = {p["id"]: p for p in parts}
    root = next((p for p in parts if not p.get("parent")), None)

    def area(p):
        return max((float(m.sum()) for m in p["masks"].values()), default=0.0)
    for p in parts:
        if p.get("kind") not in ("clothing",) or not p["masks"]:
            continue
        pid = str(p.get("id", "")).lower()
        par = by.get(p.get("parent"))
        # a garment over the head (a hood, a hat that covers it): by name or by covering much of a head parent
        if ("hood" in pid and "hoodie" not in pid) or (
                par is not None and par.get("kind") == "head" and p.get("attach") in ("worn", "sewn", None)
                and area(p) >= 0.5 * max(area(par), 1.0)):
            p["_orig_kind"], p["kind"] = p["kind"], "head"
            continue
        if par is not None and par.get("kind") != "body" and par is not root:
            continue
        body = par if par is not None else root
        if p.get("attach") == "worn" and body is not None and area(p) >= 0.35 * max(area(body), 1.0):
            p["_orig_kind"], p["kind"] = p["kind"], "body"
            _shell_masks(p, body, [q for q in parts if q.get("parent") == body["id"] and q.get("kind") == "leg"])
    for p in parts:
        if p.get("_orig_kind") and p["kind"] == "head" and p.get("_orig_kind") == "clothing":
            par = by.get(p.get("parent"))
            head = par if par is not None and par.get("kind") == "head" else next(
                (q for q in parts if q.get("kind") == "head" and q is not p), None)
            _shell_masks(p, head, [])


def _shell_masks(p, inner, legs):
    """A garment worn around a part is a shell: its outline is the garment plus what it wraps (the body or head
    under it), and where a leg hides its lower edge, the upper half of that leg (where the body goes on behind it).
    Convex hull per view, like a head or body."""
    from skimage.morphology import convex_hull_image
    for vid, m in list(p["masks"].items()):
        if m is None or not m.any():
            continue
        u = m.copy()
        im = (inner or {}).get("masks", {}).get(vid) if inner else None
        if im is not None:
            u |= im
        cols = np.where(m.any(0))[0]
        for q in legs:
            lm = q.get("visible", {}).get(vid)
            if lm is None or not lm.any():
                continue
            ys = np.where(lm.any(1))[0]
            half = lm.copy()
            half[int((ys.min() + ys.max()) / 2):] = False
            half[:, :cols.min()] = False
            half[:, cols.max() + 1:] = False
            u |= half
        p["masks"][vid] = convex_hull_image(u)
        p["_shell"] = True


def _core_mask(parts, vid):
    m = None
    for p in parts:
        if p.get("kind") in UPRIGHT:
            q = p["masks"].get(vid)
            if q is not None:
                m = q.copy() if m is None else (m | q)
    return m


def _consistency(views, sils, parts, voxel=4.0, k=4, _cache={}):
    """How well the views agree: carve head + body together from all views (strict outlines, masks at 1/k size),
    project back, mean IoU over the views."""
    key = id(parts)
    if _cache.get("key") != key:
        core = {}
        for vid in views:
            m = _core_mask(parts, vid)
            if m is None:
                core[vid] = None
                continue
            H, W = m.shape
            core[vid] = m[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean((1, 3)) > 0.5
        _cache.clear()
        _cache.update(key=key, core=core)
    core = _cache["core"]
    if any(m is None for m in core.values()):
        return 0.0
    small = {}
    for vid, v in views.items():
        sv = View(vid, v.az, v.el, v.size, v.s * k, v.x0 / k, v.y0 / k, v.fov)
        small[vid] = sv
    P = carve({"masks": core}, small, {vid: core[vid] for vid in views}, voxel,
              (np.array([-100.0, -10.0, -100.0]), np.array([100.0, 260.0, 100.0])))
    if len(P) < 20:
        return 0.0
    out = []
    for vid, v in small.items():
        m = core[vid]
        xy = np.round(v.project(P)).astype(int)
        pr = np.zeros_like(m)
        H, W = m.shape
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
        pr[xy[ok, 1], xy[ok, 0]] = True
        pr = ndimage.binary_dilation(pr, iterations=max(1, int(math.ceil(0.6 * voxel / v.s))))
        out.append(iou(pr, m))
    return float(np.mean(out))


def refine_views(views, sils, parts, trusted=(), rounds=2, max_daz=10.0):
    """AI views of one toy are not one turntable: each untrusted view's azimuth, scale and horizontal position
    are nudged (coordinate search) so that the head and body carved from all views agree with every view."""
    trusted = set(trusted or ())
    free = [vid for vid in views if vid not in trusted]
    if len(views) < 2 or not free:
        return {}
    best = _consistency(views, sils, parts)
    log = {"start": round(best, 4)}
    az0 = {vid: views[vid].az for vid in views}
    steps = [("az", [-6, -3, 3, 6]), ("x0", [-24, -12, -6, 6, 12, 24]), ("s", [0.95, 0.975, 1.025, 1.05])]
    for _ in range(rounds):
        for vid in free:
            for key, deltas in steps:
                for dlt in deltas:
                    v = views[vid]
                    old = (v.az, v.x0, v.s)
                    if key == "az" and abs(v.az + dlt - az0[vid]) > max_daz:
                        continue
                    if key == "az":
                        nv = View(v.id, v.az + dlt, v.el, v.size, v.s, v.x0, v.y0, v.fov)
                    elif key == "x0":
                        nv = View(v.id, v.az, v.el, v.size, v.s, v.x0 + dlt, v.y0, v.fov)
                    else:
                        nv = View(v.id, v.az, v.el, v.size, v.s * dlt, v.x0, v.y0, v.fov)
                    nv.tol_px, nv.weight = v.tol_px, v.weight
                    trial = dict(views)
                    trial[vid] = nv
                    sc = _consistency(trial, sils, parts)
                    if sc > best + 1e-4:
                        best = sc
                        views[vid] = nv
    log["end"] = round(best, 4)
    log["views"] = {vid: {"az": round(v.az, 1), "x0": round(v.x0, 1), "mm_per_px": round(v.s, 5)} for vid, v in views.items()}
    return log


def _register(views, sils, parts, pm):
    """One scale for all views: the toy's top line moves with the azimuth (ears seen side-on are lower), so views
    are scaled by the head's top to the ground, measured in the first view (or a view with mm_per_px)."""
    head = next((p for p in parts if p.get("kind") == "head"), None)
    if head is None or len(views) < 2:
        return
    fixed = {v["id"] for v in pm["views"] if v.get("mm_per_px")}
    tops = {}
    for vid, v in views.items():
        m = head["masks"].get(vid)
        if m is None:
            m = head["visible"].get(vid)
        if m is None or not m.any():
            continue
        tops[vid] = float(np.where(m.any(1))[0].min())
    ref = next((v for v in views if v in fixed and v in tops), next((v for v in views if v in tops), None))
    if ref is None:
        return
    H = (views[ref].y0 - tops[ref]) * views[ref].s
    for vid, v in views.items():
        if vid != ref and vid not in fixed and vid in tops:
            v.s = H / max(v.y0 - tops[vid], 1.0)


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


def _tube(sp, n_az):
    """Round tube along a curled spine (parallel-transported rings), ends closed by the first/last ring."""
    X = np.asarray(sp["points_mm"], float)
    R = np.asarray(sp["radius_mm"], float)
    T = np.gradient(X, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    ref = np.array([0.0, 1.0, 0.0]) if abs(T[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n = np.cross(T[0], ref)
    n /= np.linalg.norm(n)
    N = [n]
    for i in range(1, len(X)):
        n = N[-1] - (N[-1] @ T[i]) * T[i]
        n /= max(np.linalg.norm(n), 1e-9)
        N.append(n)
    N = np.array(N)
    B = np.cross(T, N)
    az = np.radians(np.linspace(0, 360, n_az, endpoint=False))
    # round ends: the first and last ring shrink to a point
    R = R.copy()
    R[0] *= 0.35
    R[-1] *= 0.35
    return (X[:, None] + R[:, None, None] * (np.cos(az)[None, :, None] * N[:, None] + np.sin(az)[None, :, None] * B[:, None]))


def surface(part, n_az=48, n_s=None):
    """Mesh points (n_s, n_az, 3) of a fitted part (ends closed by its first/last slice); a curled part is the
    tube along its spine."""
    sp = part.get("spine")
    if sp and sp.get("curled") and sp.get("render_tube", True) and USE_SPINE and len(sp.get("points_mm", [])) >= 3:
        return _tube(sp, n_az)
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
_DIL = {}


def _dilated(m, r):
    k = (id(m), r)
    if k not in _DIL:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        _DIL[k] = (m, ndimage.binary_dilation(m, structure=(xx * xx + yy * yy) <= r * r))
    return _DIL[k][1]


def _cover(part, views, sils, vid, skip):
    others = {k: v for k, v in views.items() if k != vid and k not in skip}
    P = carve(dict(part, _skip_views=()), others, sils, 4.0,
              (np.array([-160.0, -20.0, -160.0]), np.array([160.0, 280.0, 160.0])))
    m = part["masks"][vid]
    if len(P) < 10:
        return 0.0
    v = views[vid]
    xy = np.round(v.project(P)).astype(int)
    proj = np.zeros_like(m)
    H, W = m.shape
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    proj[xy[ok, 1], xy[ok, 0]] = True
    r = int(math.ceil(0.75 * 4.0 / v.s)) + 1         # splat each 4 mm voxel over its footprint
    proj = _dilated(proj, r)
    # the hull of the other views contains the real part, so it must cover this view's outline
    return float((proj & m).sum() / max(m.sum(), 1))


def inconsistent_views(part, views, sils, min_cover=0.6):
    """Views whose outline of this part disagrees with the others (an AI view that moved the tail to the other
    side): leave each view out, carve coarsely from the rest and project into it; the outline must be mostly
    inside that projection. The worst view goes first, then the rest are checked again, while 2+ views stay.
    Trusted views (weight 1) go last."""
    bad = []
    while len([k for k in part["masks"] if k not in bad]) >= 3:
        cov = {vid: _cover(part, views, sils, vid, bad) for vid in part["masks"] if vid not in bad}
        part["_cover"] = {k: round(c, 3) for k, c in cov.items()}
        worst = min(cov, key=lambda k: (cov[k] + 0.2 * views[k].weight))
        if cov[worst] >= min_cover:
            break
        bad.append(worst)
    return bad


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
    skip = part.get("_skip_views", ())
    for vid, v in views.items():
        if vid in skip:
            continue
        m = part["masks"].get(vid)
        m = m if m is not None else sils[vid]
        if v.tol_px:
            m = _dilated(m, v.tol_px)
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
            half = max((hi - lo) / 2 - v.tol_px * v.s * n, voxel / 2)
            w = v.weight
            A.append([w * d[0] ** 2, w * d[1] ** 2])
            b.append(w * half ** 2)
            Ac.append(w * d)
            bc.append(w * (hi + lo) / 2)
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
def _small(views, masks, k=4):
    sv, sm = {}, {}
    for vid, m in masks.items():
        v = views[vid]
        H, W = m.shape
        sm[vid] = m[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean((1, 3)) > 0.5
        sv[vid] = View(vid, v.az, v.el, v.size, v.s * k, v.x0 / k, v.y0 / k, v.fov)
        sv[vid].weight = v.weight
    return sv, sm


def _variant(f, kd, dz, tilt_deg, t_main):
    """The one-view fit changed in what its view cannot see: depth scale kd, shift dz toward the camera,
    tilt of the axis toward the camera about the part's end on the parent (length stretched so the main view's
    outline stays the same)."""
    g = dict(f)
    o = np.asarray(f["frame"]["origin_mm"], float)
    a = _unit(f["frame"]["axis"])
    prof = np.asarray(f["profile"], float).copy()
    L = prof[-1, 0]
    end = o + a * L
    th = math.radians(tilt_deg)
    a2 = _unit(math.cos(th) * a + math.sin(th) * t_main)
    stretch = 1.0 / max(abs(a2 @ _unit(a - (a @ t_main) * t_main)) if abs(a @ t_main) < 0.99 else 1.0, 0.3)
    prof[:, 0] *= stretch
    prof[:, 2] *= kd
    o2 = end - a2 * prof[-1, 0] + dz * t_main
    fr = part_front(a2)
    g["frame"] = {"origin_mm": o2.tolist(), "axis": a2.tolist(), "front": fr.tolist(), "left": part_left(a2, fr).tolist()}
    g["profile"] = prof
    if "attach_mm" in f:
        g["attach_mm"] = (np.asarray(f["attach_mm"]) + dz * t_main).tolist()
    return g


def fit_anchored(p, views, main, parent, parent_layer, step_mm):
    """Several AI views that do not agree exactly: the trusted main view fixes the outline (a one-view fit), the
    other views decide only what the main view cannot see - the depth of each slice (a scale on ry), how far the
    part sits toward or away from the camera, and how much its axis leans toward the camera."""
    f = fit_single(p, views[main], p["masks"][main], parent, parent_layer, step_mm)
    others = {vid: m for vid, m in p["masks"].items() if vid != main}
    if not others:
        return f
    sv, sm = _small(views, others)
    cover = p.get("_cover", {})
    for vid in sv:      # a view that disagrees with the rest about this part counts less
        sv[vid].weight *= float(np.clip(cover.get(vid, 1.0), 0.05, 1.0)) ** 2
    t = views[main].t

    def cost(x):
        g = _variant(f, *x, t)
        sc, ws = 0.0, 0.0
        for vid, v in sv.items():
            r = rasterise(g, v, sm[vid].shape)
            sc += v.weight * iou(r, sm[vid])
            ws += v.weight
        return sc / ws
    x = [1.0, 0.0, 0.0]
    rmax = float(np.asarray(f["profile"])[:, 1].max())
    ry0 = max(float(np.asarray(f["profile"])[:, 2].max()), 1e-3)
    kd_min = max(3.0, 0.15 * rmax) / ry0          # no piece is thinner than ~3 mm of stuffed crochet
    best = cost(x)
    scale = max(float(np.asarray(f["profile"])[:, 1].max()), 5.0)
    steps = [(0, [0.6, 0.8, 0.9, 1.1, 1.25, 1.5]), (1, [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]), (2, [-40, -20, -10, 10, 20, 40])]
    for rnd in range(3):
        shrink = 0.5 ** rnd
        for i, ds in steps:
            for d in ds:
                y = list(x)
                if i == 0:
                    y[0] = max(x[0] * (1 + (d - 1) * shrink), kd_min)
                elif i == 1:
                    y[1] = x[1] + d * scale * shrink
                else:
                    y[2] = float(np.clip(x[2] + d * shrink, -70, 70))
                if p.get("kind") in UPRIGHT and i == 2:
                    continue
                c = cost(y)
                if c > best + 1e-4:
                    best, x = c, y
    g = _variant(f, *x, t)
    if p.get("kind") in UPRIGHT:
        g, best = _refine_depth(g, sv, sm, cost_fn=lambda h: _cost_views(h, sv, sm), base=best)
    g["method"] = "anchored"
    g["views"] = [main] + list(others)
    g["anchored"] = {"main": main, "depth_scale": round(x[0], 3), "shift_mm": round(x[1], 2), "tilt_deg": round(x[2], 1),
                     "other_views_iou": round(best, 4)}
    return g


def _cost_views(g, sv, sm):
    sc, ws = 0.0, 0.0
    for vid, v in sv.items():
        sc += v.weight * iou(rasterise(g, v, sm[vid].shape), sm[vid])
        ws += v.weight
    return sc / max(ws, 1e-9)


def _refine_depth(g, sv, sm, cost_fn, base):
    """A head or body is not one ellipse scaled: per slice, the most side-on view gives its depth (ry) and how far
    its middle sits forward (cy) - a fox head is deep at the cheeks and shallow at the crown. The main view's width
    (rx, cx) stays. Kept only if the other views fit better."""
    o, a, fr, l = frame_of(g)
    vid = max(sv, key=lambda k: abs(float(sv[k].right @ fr)) * sv[k].weight ** 0.5)
    v, m = sv[vid], sm[vid]
    ca, cb = float(v.right @ l), float(v.right @ fr)
    if abs(cb) < 0.5:
        return g, base
    prof = np.asarray(g["profile"], float).copy()
    if prof.shape[1] < 5:
        prof = np.concatenate([prof, np.zeros((len(prof), 5 - prof.shape[1]))], 1)
    new = prof.copy()
    ok = np.zeros(len(prof), bool)
    for i, (sv_, rx, ry, cx, cy) in enumerate(prof):
        c3 = o + sv_ * a + cx * l + cy * fr
        x, y = v.project(c3)
        yi = int(round(y))
        if not (0 <= yi < m.shape[0]):
            continue
        xs = np.where(m[yi])[0]
        if len(xs) < 2:
            continue
        # the run of the row that holds the predicted centre (or the nearest one)
        runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
        run = min(runs, key=lambda r: 0 if r[0] <= x <= r[-1] else min(abs(r[0] - x), abs(r[-1] - x)))
        h = (run[-1] - run[0] + 1) / 2 * v.s
        uc = ((run[0] + run[-1]) / 2 - v.x0) * v.s
        du = uc - float(c3 @ v.right)
        ry2 = (h ** 2 - (rx * ca) ** 2) / cb ** 2
        if ry2 <= 0:
            continue
        new[i, 2] = float(np.clip(math.sqrt(ry2), 0.6 * ry, 1.5 * ry))
        new[i, 4] = cy + float(np.clip(du / cb, -0.3 * ry, 0.3 * ry))
        ok[i] = True
    if ok.sum() < 3:
        return g, base
    for k in (2, 4):
        new[~ok, k] = np.interp(np.where(~ok)[0], np.where(ok)[0], new[ok, k])
        new[:, k] = ndimage.uniform_filter1d(new[:, k], 3, mode="nearest")
    best_g, best = g, base
    for w in (1.0, 0.6, 0.3):
        h = dict(g)
        h["profile"] = (prof * (1 - w) + new * w).tolist()
        c = cost_fn(h)
        if c > best + 1e-4:
            best_g, best = h, c
            best_g["depth_from"] = {"view": vid, "blend": w}
    return best_g, best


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


def fit(views, sils, parts, step_mm=2.0, voxel_mm=1.5, main=None):
    fitted = {}
    layers = {p["id"]: p.get("layer") for p in parts}
    for p in _order(parts):
        vids = list(p["masks"])
        if not vids:
            continue
        parent = fitted.get(p.get("parent"))
        multi = len(vids) >= 2 and _spread_deg(views, vids) >= 30
        if multi and main and main in p["masks"]:
            bad = inconsistent_views(p, views, sils)
            if main in bad:
                bad.remove(main)
            p["masks"] = {k: m for k, m in p["masks"].items() if k not in bad}
            # the part's own main view: the trusted one, unless another view shows clearly more of it
            # (a tail half hidden behind the body from the front is whole from the side)
            def seen_mm2(k):
                return float(p["visible"][k].sum()) * views[k].s ** 2
            pm_main = main
            alt = max(p["masks"], key=seen_mm2)
            if alt != main and seen_mm2(alt) > 1.25 * seen_mm2(main) and p.get("kind") not in UPRIGHT:
                pm_main = alt
            f = fit_anchored(p, views, pm_main, parent, layers.get(p.get("parent")), step_mm)
            entry = {k: p.get(k) for k in ("id", "kind", "parent", "attach", "side", "pair", "colour", "layer")}
            entry.update(f)
            if p.get("_orig_kind"):
                entry["fit_as"], entry["kind"] = p["kind"], p["_orig_kind"]
            if bad:
                entry["views_left_out"] = bad
            fitted[p["id"]] = entry
            continue
        if multi:
            bad = inconsistent_views(p, views, sils)
            if bad:
                p["_skip_views"] = tuple(bad)
                p["masks"] = {k: m for k, m in p["masks"].items() if k not in bad}
                vids = list(p["masks"])
                multi = len(vids) >= 2 and _spread_deg(views, vids) >= 30
        if multi:
            P = carve(p, views, sils, voxel_mm)
            if len(P) < 20:
                multi = False
        if multi:
            f = fit_voxels(p, P, parent, step_mm, {k: v for k, v in views.items() if k in p["masks"]}, voxel_mm)
            f["views"] = list(p["masks"])
        else:
            # the view that sees most of the part
            vid = max(vids, key=lambda v: p["visible"][v].sum())
            f = fit_single(p, views[vid], p["masks"][vid], parent, layers.get(p.get("parent")), step_mm)
        entry = {k: p.get(k) for k in ("id", "kind", "parent", "attach", "side", "pair", "colour", "layer")}
        entry.update(f)
        if p.get("_orig_kind"):
            entry["fit_as"], entry["kind"] = p["kind"], p["_orig_kind"]
        if p.get("_skip_views"):
            entry["views_left_out"] = list(p["_skip_views"])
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


def register_to_model(fitted, views, sils, main, rounds=3, max_daz=10.0, _az0={}):
    """Put every other view on the main view's toy: shift, scale, small azimuth change and height so the fitted
    toy's silhouette matches that view's silhouette best (masks at 1/4 size)."""
    log = {}
    for vid in views:
        if vid == main:
            continue
        sv, sm = _small(views, {vid: sils[vid]})
        v, m = sv[vid], sm[vid]
        az0 = _az0.setdefault((id(views), vid), v.az)

        def score(vv):
            u = np.zeros(m.shape, bool)
            for f in fitted.values():
                u |= rasterise(f, vv, m.shape)
            return iou(u, m)
        best = score(v)
        start = best
        for rnd in range(rounds):
            sh = 0.5 ** rnd
            for key, ds in (("x0", [-20, -10, -5, 5, 10, 20]), ("y0", [-6, -3, 3, 6]), ("s", [0.92, 0.96, 1.04, 1.08]),
                            ("az", [-8, -4, 4, 8])):
                for d in ds:
                    a = dict(az=v.az, x0=v.x0, y0=v.y0, s=v.s)
                    if key == "s":
                        a["s"] = v.s * (1 + (d - 1) * sh)
                    else:
                        a[key] = a[key] + d * sh
                    if abs(a["az"] - az0) > max_daz:
                        continue
                    nv = View(vid, a["az"], v.el, v.size, a["s"], a["x0"], a["y0"], v.fov)
                    c = score(nv)
                    if c > best + 1e-4:
                        best, v = c, nv
        full = views[vid]
        k = 4
        nv = View(vid, v.az, v.el, full.size, v.s / k, v.x0 * k, v.y0 * k, full.fov)
        nv.tol_px, nv.weight = full.tol_px, full.weight
        views[vid] = nv
        log[vid] = {"iou_before": round(start, 4), "iou_after": round(best, 4), "az": round(nv.az, 1),
                    "x0": round(nv.x0, 1), "y0": round(nv.y0, 1), "mm_per_px": round(nv.s, 5)}
    return log


def _main_view(views, trust):
    """The view whose outlines are kept exactly: the first trusted one (else the first)."""
    if trust:
        for vid in views:
            if vid in trust:
                return vid
    return next(iter(views), None)


def run(partmap_dir, out_dir, height_mm=200.0, step_mm=2.0, voxel_mm=1.5, zones=True, trust=None, az_override=None):
    views, sils, parts = load_partmap(partmap_dir, height_mm, trust, az_override=az_override)
    main = _main_view(views, trust)
    if trust and len(views) > 1:
        # AI views: fit the main view alone, put the other views on that toy, fit with all, register again, refit
        only = {main: views[main]}
        p1 = [dict(p, masks={k: m for k, m in p["masks"].items() if k == main}) for p in parts]
        f0 = fit(only, sils, p1, step_mm, voxel_mm)
        reg = {"pass1": register_to_model(f0, views, sils, main)}
        f1 = fit(views, sils, [dict(p, masks=dict(p["masks"])) for p in parts], step_mm, voxel_mm, main=main)
        reg["pass2"] = register_to_model(f1, views, sils, main)
        fitted = fit(views, sils, parts, step_mm, voxel_mm, main=main)
    else:
        reg = {}
        fitted = fit(views, sils, parts, step_mm, voxel_mm)
    spines(fitted, views, parts, main)
    _mushroom_stems(fitted)
    sc = score(fitted, views, sils, parts)
    pm = json.loads((Path(partmap_dir) / "partmap.json").read_text(encoding="utf-8"))
    imgs = {}
    for v in pm["views"]:
        p = v.get("image")
        if not p:
            continue
        for cand in (p, str(Path(partmap_dir) / p), p.replace("/mnt/attach/project-files", "/mnt/project-files")):
            if Path(cand).exists():
                imgs[v["id"]] = cand
                break
    meta = {"registration": reg, "source": {"partmap": str(partmap_dir), "views": {vid: {"az": v.az, "el": v.el, "mm_per_px": round(v.s, 5)}
                                                               for vid, v in views.items()}}}
    if zones and imgs:
        from . import shapezones
        z = shapezones.extract(fitted, views, parts, imgs, prefer=main)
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
    ap.add_argument("--az", default="", help="azimuth overrides, e.g. front=18,q34=40")
    ap.add_argument("--trust", default="", help="comma-separated view ids to trust exactly; the others get slack")
    ap.add_argument("--batch", action="store_true",
                    help="partmap is a folder of part maps (<slug>/partmap.json): fit each into out/<slug>/")
    a = ap.parse_args(argv)
    if a.batch:
        summary = {}
        for sub in sorted(Path(a.partmap).iterdir()):
            if not (sub / "partmap.json").exists():
                continue
            pm = json.loads((sub / "partmap.json").read_text(encoding="utf-8"))
            ids = [v["id"] for v in pm["views"]]
            trust = set(a.trust.split(",")) if a.trust else {i for i in ids if i in ("front", "q34")} or None
            try:
                js = run(sub, Path(a.out) / sub.name, a.height_mm, a.step_mm, a.voxel_mm, zones=not a.no_zones,
                         trust=trust)
                summary[sub.name] = js["iou"]["views"]
            except Exception as e:      # one broken part map must not stop the batch
                summary[sub.name] = {"error": f"{type(e).__name__}: {e}"}
            print(sub.name, summary[sub.name], flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return
    js = run(a.partmap, a.out, a.height_mm, a.step_mm, a.voxel_mm, zones=not a.no_zones,
             trust=set(a.trust.split(",")) if a.trust else None,
             az_override={k: float(v) for k, v in (x.split("=") for x in a.az.split(",") if x)} or None)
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




# ------------------------------------------------------------------------------------------------ spines
SPINE_KINDS = {"leg", "arm", "tail", "tentacle"}
USE_SPINE = True


def _skeleton_path(mask):
    """Longest path through the outline's skeleton (pixels, ordered), with the distance to the edge at each."""
    from skimage.morphology import skeletonize
    m = ndimage.binary_closing(ndimage.binary_fill_holes(mask), iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    sk = skeletonize(m)
    dt = ndimage.distance_transform_edt(m)
    ys, xs = np.nonzero(sk)
    if len(ys) < 3:
        return None, None
    idx = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
    nb = [[idx[(y + dy, x + dx)] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
           if (dy or dx) and (y + dy, x + dx) in idx] for y, x in zip(ys, xs)]

    def bfs(s):
        from collections import deque
        dist = np.full(len(ys), -1.0)
        prev = np.full(len(ys), -1)
        dist[s] = 0
        q = deque([s])
        while q:
            i = q.popleft()
            for j in nb[i]:
                if dist[j] < 0:
                    dist[j] = dist[i] + math.hypot(ys[i] - ys[j], xs[i] - xs[j])
                    prev[j] = i
                    q.append(j)
        return dist, prev
    d0, _ = bfs(0)
    a = int(np.argmax(d0))
    da, prev = bfs(a)
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a:
        path.append(int(prev[path[-1]]))
    P = np.stack([xs[path], ys[path]], 1).astype(float)
    # the skeleton stops short of the round ends: extend each end by its radius along the end direction
    out = [P]
    for end, inner in ((0, min(5, len(P) - 1)), (-1, max(-6, -len(P)))):
        dvec = P[end] - P[inner]
        nrm = np.linalg.norm(dvec)
        if nrm > 0:
            r = dt[int(P[end, 1]), int(P[end, 0])]
            ext = P[end] + dvec / nrm * r * 0.85
            out.insert(0 if end == 0 else len(out), ext[None])
    P = np.concatenate(out)
    R = np.array([dt[min(int(round(y)), m.shape[0] - 1), min(int(round(x)), m.shape[1] - 1)] for x, y in P])
    return P, R


def _resample(P, R, step):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if seg[-1] <= 0:
        return P, R, seg
    s = np.linspace(0, seg[-1], max(3, int(seg[-1] / step) + 1))
    Q = np.stack([np.interp(s, seg, P[:, k]) for k in range(P.shape[1])], 1)
    return Q, np.interp(s, seg, R), s


def _spine_depth(f, p, views, v, n_ctrl=5):
    """The spine is traced in one view at one depth; the other views tell how it bends toward or away from that
    view's camera. Depth offsets at a few control points along the spine (smoothly interpolated) are searched to
    best cover the part's outline in the other views; the traced view does not change."""
    sp = f["spine"]
    X0 = np.asarray(sp["points_mm"], float)
    others = {k: m for k, m in p["masks"].items() if k != sp["view"] and abs(float(views[k].right @ v.t)) > 0.3}
    if not others:
        return
    sv, sm = _small(views, others)
    tpos = np.linspace(0, 1, len(X0))
    cpos = np.linspace(0, 1, n_ctrl)

    def build(c):
        dz = np.interp(tpos, cpos, c)
        return dict(sp, points_mm=(X0 + dz[:, None] * v.t).tolist(), curled=True, render_tube=True)

    def cost(c):
        g = dict(f, spine=build(c))
        return float(np.mean([iou(rasterise(g, sv[k], sm[k].shape), sm[k]) for k in sv]))
    c = np.zeros(n_ctrl)
    best = cost(c)
    for step in (24.0, 12.0, 6.0, 3.0):
        improved = True
        while improved:
            improved = False
            for i in range(1, n_ctrl):      # the attached end stays on the body
                for d in (step, -step):
                    y = c.copy()
                    y[i] += d
                    q = cost(y)
                    if q > best + 1e-4:
                        best, c, improved = q, y, True
    nb = build(c)
    sp["points_mm"] = [[round(float(x), 2) for x in r] for r in nb["points_mm"]]
    sp["depth_from_views"] = sorted(others)
    sp["other_views_iou"] = round(best, 4)


def spines(fitted, views, parts, main=None, step_mm=3.0, curl=1.2):
    """Centre line of each tube-like part (leg, arm, tail, tentacle) traced along its outline's skeleton in the view
    that shows most of it, lifted to 3D at the part's own depth. A part whose path is clearly longer than its
    chord (path / chord >= curl) is curled: the engine sweeps a tube along the spine instead of a straight
    generalized cylinder. Points run from the attached end to the tip (the crochet still starts at the tip)."""
    by = {p["id"]: p for p in parts}
    for pid, f in fitted.items():
        p = by.get(pid)
        if p is None or f.get("kind") not in SPINE_KINDS and "tentacle" not in pid:
            continue
        vis = {k: p["visible"].get(k, p["masks"][k]) for k in p["masks"]}
        if not vis:
            continue
        vid = max(vis, key=lambda k: float(vis[k].sum()) * views[k].s ** 2)
        v = views[vid]
        P, R = _skeleton_path(p["masks"][vid])
        if P is None:
            continue
        # depth: the fitted solid's mean depth in this view
        S = surface(f)
        d = float(np.mean(v.depth(S.reshape(-1, 3))))
        X = v.unproject(P, d)
        Rm = R * v.s
        # order from the attach end
        att = np.asarray(f.get("attach_mm", f["frame"]["origin_mm"]), float)
        if np.linalg.norm(X[0] - att) < np.linalg.norm(X[-1] - att):
            X, Rm = X[::-1], Rm[::-1]
        X, Rm, s = _resample(X, Rm, step_mm)
        if len(X) >= 7:   # skeleton pixels zig-zag: smooth the line, keep its ends
            Xs = ndimage.uniform_filter1d(X, 5, axis=0, mode="nearest")
            Xs[0], Xs[-1] = X[0], X[-1]
            X, Rm, s = _resample(Xs, Rm, step_mm)
        k = max(1, len(X) // 12)
        Rm = ndimage.uniform_filter1d(Rm, 2 * k + 1, mode="nearest")
        path, chord = float(s[-1]), float(np.linalg.norm(X[-1] - X[0]))
        bend = 0.0
        if len(X) >= 3:
            T = np.diff(X, axis=0)
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            bend = float(np.degrees(np.arccos(np.clip((T[1:] * T[:-1]).sum(1), -1, 1))).sum())
        f["spine"] = {"view": vid, "order": "attach_to_tip", "points_mm": [[round(float(c), 2) for c in x] for x in X],
                      "radius_mm": [round(float(r), 2) for r in Rm], "path_mm": round(path, 1),
                      "chord_mm": round(chord, 1), "turn_deg": round(bend, 1),
                      "curled": bool(chord > 0 and path >= 3.0 * float(np.median(Rm)) and (path / chord >= curl or bend >= 150))}
        if f["spine"]["curled"] and len(p["masks"]) >= 2:
            _spine_depth(f, p, views, v)
        if f["spine"]["curled"]:
            # does the tube match the pictures better than the straight profile? (mean part IoU over its views)
            def mean_iou(use):
                sp = f["spine"]
                f["spine"] = dict(sp, curled=use)
                r = [iou(rasterise(f, views[k], m.shape), m) for k, m in p["masks"].items()]
                f["spine"] = sp
                return float(np.mean(r)) if r else 0.0
            a0, a1 = mean_iou(False), mean_iou(True)
            f["spine"]["iou_straight"], f["spine"]["iou_tube"] = round(a0, 4), round(a1, 4)
            f["spine"]["render_tube"] = a1 >= a0 - 0.02
    return fitted


if __name__ == "__main__":
    main()
