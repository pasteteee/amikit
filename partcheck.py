"""Per-part acceptance check: the built toy projected back into the input view, each part's visible pixels against
the part map's mask (IoU), plus the built piece against its measured form in the world frame (no alignment).

    python -m amikit.partcheck spec.json partmap_dir [--shapefit shapefit.json] [--view q34] [--out check.png]

The camera is render.py's: direction (sin az cos el, sin el, cos az cos el) from the toy's centre, perspective with
the view's fov. The projection is placed on the picture by the whole toy's box (scale by height, centred), as the
reviewer's overlay does, so a part that is right but sits in a toy of the wrong height still scores low: fix the
toy's proportions first. Face items count to the piece they are on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _camera(V_all, az, el, fov):
    c = 0.5 * (V_all.min(0) + V_all.max(0))
    rad = float(np.linalg.norm(V_all - c, axis=1).max())
    a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    dist = rad / np.tan(np.radians(fov) / 2) * 1.05
    eye = c + fwd * dist
    right = np.cross([0, 1.0, 0], fwd); right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    f = 1 / np.tan(np.radians(fov) / 2)

    def proj(X, S):
        Q = X - eye
        zc = -(Q @ fwd)
        x = (Q @ right) * f / zc; y = (Q @ up) * f / zc
        return np.stack([(x + 1) * S / 2, (1 - y) * S / 2], 1), zc
    return proj


def _id_buffer(parts, names, az, el, fov, S, proj=None):
    """Visible part index per pixel (painter's algorithm over triangles, far first); -1 = background."""
    V_all = np.concatenate([p["V"] for p in parts])
    if proj is not None:
        return _raster(parts, names, proj, S)
    c = 0.5 * (V_all.min(0) + V_all.max(0))
    rad = float(np.linalg.norm(V_all - c, axis=1).max())
    a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    dist = rad / np.tan(np.radians(fov) / 2) * 1.05
    eye = c + fwd * dist
    right = np.cross([0, 1.0, 0], fwd); right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    f = 1 / np.tan(np.radians(fov) / 2)
    tris, depth, ids = [], [], []
    for p in parts:
        k = names.index(p["_part"])
        Q = p["V"] - eye
        zc = -(Q @ fwd)                                   # distance in front of the camera
        x = (Q @ right) * f / zc; y = (Q @ up) * f / zc
        P = np.stack([(x + 1) * S / 2, (1 - y) * S / 2], 1)
        F = p["F"]
        tris.append(P[F]); depth.append(zc[F].mean(1)); ids.append(np.full(len(F), k))
    tris = np.concatenate(tris); depth = np.concatenate(depth); ids = np.concatenate(ids)
    order = np.argsort(-depth)
    img = Image.new("I", (S, S), -1)
    d = ImageDraw.Draw(img)
    for t, k in zip(tris[order], ids[order]):
        d.polygon([tuple(v) for v in t], fill=int(k))
    return np.array(img)


def _raster(parts, names, proj, S):
    tris, depth, ids = [], [], []
    for p in parts:
        k = names.index(p["_part"])
        P, zc = proj(p["V"], S)
        F = p["F"]
        tris.append(P[F]); depth.append(zc[F].mean(1)); ids.append(np.full(len(F), k))
    tris = np.concatenate(tris); depth = np.concatenate(depth); ids = np.concatenate(ids)
    order = np.argsort(-depth)
    img = Image.new("I", (S, S), -1)
    d = ImageDraw.Draw(img)
    for t, k in zip(tris[order], ids[order]):
        d.polygon([tuple(v) for v in t], fill=int(k))
    return np.array(img)


def _target_cloud(sf):
    from .formfit import Target
    from .shapefit_build import _form
    pts = []
    for p in sf["parts"]:
        if "profile" not in p:
            continue
        fr = p["frame"]
        ax = np.asarray(fr["axis"], float); fo = np.asarray(fr["front"], float); o = np.asarray(fr["origin_mm"], float)
        loc = Target(_form(p)).dense(32)
        pts.append(o + loc[:, :1] * fo + loc[:, 1:2] * np.cross(ax, fo) + loc[:, 2:3] * ax)
    return np.concatenate(pts)


def check(spec, partmap_dir, view=None, shapefit=None, out=None):
    """Per part: the built piece rasterised alone in shapefit's own camera (orthographic, toy space, mm per pixel from
    the toy's height, centre line from the body mask) against the part's outline (amodal mask, the same one shapefit
    scores its measured solids on, ~0.98). Also the measured solid through the same path, as the check's own floor."""
    from .toy import Toy
    from . import shapefit as SF
    height = float((shapefit or {}).get("height_mm", 200.0))
    views, sils, pparts = SF.load_partmap(partmap_dir, height_mm=height)
    vid = view or next(iter(views))
    v = views[vid]
    sil = sils[vid]
    H, W = sil.shape
    toy = Toy(spec)
    built = toy.build(ku=2, kv=2)
    inst_names = list(toy.inst.keys())
    masks = {n: np.zeros((H, W), bool) for n in inst_names}
    for p in built:
        nm = p["name"]
        host = nm.split("@", 1)[1] if "@" in nm else nm
        if host not in masks:
            continue
        P = v.project(p["V"])
        im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im)
        for t in P[p["F"]]:
            d.polygon([tuple(q) for q in t], fill=255)
        masks[host] |= np.asarray(im) > 127
    meas = {}
    if shapefit:
        for p in shapefit["parts"]:
            if "profile" in p:
                meas[p["id"]] = SF.rasterise(p, v, (H, W))
    union = np.zeros((H, W), bool)
    for m in masks.values():
        union |= m
    rows = [("(whole toy)", SF.iou(union, sil), None, None)]
    for p in pparts:
        am = p["masks"].get(vid)
        if am is None or p["id"] not in masks:
            continue
        rows.append((p["id"], SF.iou(masks[p["id"]], am), SF.iou(meas[p["id"]], am) if p["id"] in meas else None,
                     SF.iou(masks[p["id"]], meas[p["id"]]) if p["id"] in meas else None))
    world = world_table(toy, shapefit) if shapefit else []
    if out:
        pal = np.random.default_rng(3).integers(60, 230, (len(inst_names), 3))
        img = np.full((H, W, 3), 250, np.uint8)
        for k, n in enumerate(inst_names):
            img[masks[n]] = (0.5 * img[masks[n]] + 0.5 * pal[k]).astype(np.uint8)
        from PIL import ImageFilter
        for p in pparts:
            am = p["masks"].get(vid)
            if am is None:
                continue
            e = np.asarray(Image.fromarray((am * 255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES)) > 0
            img[e] = (220, 0, 40)
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)
        for n, m in masks.items():
            if m.any():
                ys, xs = np.where(m); dr.text((xs.mean(), ys.mean()), n, fill=(0, 0, 160))
        for p in pparts:
            am = p["masks"].get(vid)
            if am is not None and am.any():
                ys, xs = np.where(am); dr.text((xs.mean(), ys.mean() + 12), p["id"] + "*", fill=(200, 0, 0))
        y = 10
        for n, a, b, _ in rows:
            dr.text((10, y), f"{n}: {a:.3f}" + ("" if b is None else f"  (measured {b:.3f})"), fill=(0, 0, 0)); y += 14
        im.save(out)
    return rows, world


def world_table(toy, sf):
    """Built piece vs its measured form in toy space, no alignment: length along the frame axis, half-widths along
    left / front, the axis direction, and the mean surface distance (mm)."""
    from scipy.spatial import cKDTree
    from .formfit import Target
    from .shapefit_build import _form
    out = []
    for p in sf["parts"]:
        pid = p["id"]
        if pid not in toy.inst or "profile" not in p:
            continue
        inst = toy.inst[pid]
        if not hasattr(inst.p, "M"):
            continue
        fr = p["frame"]
        ax = np.asarray(fr["axis"], float); fo = np.asarray(fr["front"], float)
        le = np.asarray(fr.get("left", np.cross(ax, fo)), float)
        o = np.asarray(fr["origin_mm"], float)
        T_, TH = np.meshgrid(np.linspace(0, inst.p.M, 50), np.linspace(0, 2 * np.pi, 64), indexing="ij")
        X = inst.base(T_, TH).reshape(-1, 3)
        try:
            tg = Target(_form(p))
            loc = tg.dense()                              # x front, y = axis x front, z axis
            Y = o + loc[:, :1] * fo + loc[:, 1:2] * np.cross(ax, fo) + loc[:, 2:3] * ax
            d1, _ = cKDTree(Y).query(X); d2, _ = cKDTree(X).query(Y)
            dist = float(np.concatenate([d1, d2]).mean())
        except Exception:
            dist = float("nan")
        s = (X - o) @ ax; l = (X - o) @ le; f = (X - o) @ fo
        prof = np.asarray(p["profile"], float)
        c = X - X.mean(0); w, vv = np.linalg.eigh(c.T @ c)
        pa = vv[:, -1]
        ang = float(np.degrees(np.arccos(min(1.0, abs(pa @ ax)))))
        out.append({"part": pid, "len": [round(float(s.max() - s.min()), 1), round(float(prof[-1, 0]), 1)],
                    "s_range": [round(float(s.min()), 1), round(float(s.max()), 1)],
                    "rx": [round(float(l.max() - l.min()) / 2, 1), round(float(prof[:, 1].max()), 1)],
                    "ry": [round(float(f.max() - f.min()) / 2, 1), round(float(prof[:, 2].max()), 1)],
                    "axis_deg": round(ang, 1), "mean_mm": round(dist, 1)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.partcheck")
    ap.add_argument("spec"); ap.add_argument("partmap")
    ap.add_argument("--shapefit"); ap.add_argument("--view"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    sf = json.loads(Path(a.shapefit).read_text()) if a.shapefit else None
    rows, world = check(spec, a.partmap, a.view, sf, a.out)
    print("reprojected IoU vs the part map:")
    print("  part         built/mask  measured/mask  built/measured")
    for n, iou, m, bm in rows:
        print(f"  {n:12s} {iou:.3f}{' ' if iou >= 0.95 else '*'}      " + ("" if m is None else f"{m:.3f}          {bm:.3f}{' ' if bm >= 0.95 else '*'}"))
    if world:
        print("built vs measured, toy space (built / target):")
        for r in world:
            print(f"  {r['part']:8s} len {r['len'][0]:6.1f}/{r['len'][1]:6.1f}  s {r['s_range']}  rx {r['rx'][0]:5.1f}/"
                  f"{r['rx'][1]:5.1f}  ry {r['ry'][0]:5.1f}/{r['ry'][1]:5.1f}  axis {r['axis_deg']:5.1f}°  "
                  f"mean {r['mean_mm']} mm")


if __name__ == "__main__":
    main()
