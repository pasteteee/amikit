"""Labels (from an AI labeler) + view images -> an amikit.partmap/1 folder.

    python -m amikit.partmap.segment labels.json out_dir [--masker sam|box]
    python -m amikit.partmap.segment --labeler gemini --views front=f.png,side_l=s.png,... out_dir

The labeler decides WHAT the parts are and what hangs on what (inventory + hierarchy + a box and a few points
per part per view). This module turns that into exact pixel masks (SAM 2.1 inside the toy silhouette), removes
overlaps, estimates hidden outlines, measures landmarks and checks that every part sits on its parent.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .format import (ATTACH, DEFAULT_AZIMUTH, KINDS, SCHEMA, SIDES, save_mask, validate)

POINTY = {"ear", "tail", "arm", "leg", "horn", "fin", "wing"}
# minimum share of a child's outline that must touch its parent (the rest touches other parts or background)
MIN_CONTACT = {"held": 0.05, "sewn": 0.12, "worn": 0.12, "part_of": 0.12, "glued": 0.12, "embroidered": 0.35, "colour_zone": 0.35}


# --------------------------------------------------------------------------------------------------------------
# silhouette
def _bg_model(rgb: np.ndarray) -> np.ndarray:
    """Smooth backdrop colour per pixel: a quadratic per channel fitted to the image border band."""
    h, w = rgb.shape[:2]
    b = max(4, int(0.03 * min(h, w)))
    yy, xx = np.mgrid[0:h, 0:w]
    band = np.zeros((h, w), bool)
    band[:b], band[-b:], band[:, :b], band[:, -b:] = True, True, True, True
    X = lambda y, x: np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1)
    yn, xn = yy / h - 0.5, xx / w - 0.5
    A = X(yn[band], xn[band])
    out = np.empty_like(rgb, dtype=np.float32)
    full = X(yn, xn)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, rgb[..., c][band].astype(np.float32), rcond=None)
        out[..., c] = full @ coef
    return out


def silhouette(rgb: np.ndarray, thresh: float = 34.0) -> np.ndarray:
    """The toy as one filled mask: differs from the backdrop and is not a soft grey contact shadow."""
    f = rgb.astype(np.float32)
    bg = _bg_model(rgb)
    diff = np.sqrt(((f - bg) ** 2).sum(-1))
    ratio = f / np.maximum(bg, 1)
    shadow = (ratio.max(-1) < 1.03) & (ratio.min(-1) > 0.55) & (ratio.std(-1) < 0.035)
    # a contact shadow lies on the floor: only the lower part of the toy's extent can be shadow
    rows = np.flatnonzero((diff > thresh).any(1))
    if len(rows):
        y0, y1 = rows[0], rows[-1]
        shadow[: int(y0 + 0.6 * (y1 - y0))] = False
    fg = (diff > thresh) & ~shadow
    fg = ndi.binary_opening(fg, iterations=2)
    lab, n = ndi.label(fg)
    if n == 0:
        return fg
    sizes = ndi.sum(fg, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.02 * sizes.max()))
    keep = ndi.binary_closing(keep, iterations=3)
    return ndi.binary_fill_holes(keep)


def read_view(path) -> tuple[np.ndarray, np.ndarray | None]:
    """RGB (cut-outs composited on the cream backdrop) and the alpha channel if the picture is a cut-out."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        a = np.asarray(im)[..., 3]
        if (a < 250).mean() > 0.01:
            bg = Image.new("RGBA", im.size, (251, 243, 231, 255))
            bg.alpha_composite(im)
            return np.asarray(bg.convert("RGB")), a
    return np.asarray(im.convert("RGB")), None


def _scale_prompts(v: dict, w: int, h: int) -> None:
    """Prompts may be written in another frame (coord_size [W, H], e.g. [1000, 1000] for normalised model
    output, or the size of a resized copy): scale them to image pixels once."""
    cs = v.pop("coord_size", None)
    if not cs or tuple(cs) == (w, h):
        return
    sx, sy = w / cs[0], h / cs[1]
    sc = lambda pts: [[x * sx, y * sy] for x, y in pts]
    for pr in v["prompts"].values():
        for k in ("box", "amodal_box"):
            if pr.get(k):
                x0, y0, x1, y1 = pr[k]
                pr[k] = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
        for k in ("pos", "neg", "poly", "amodal_poly"):
            if pr.get(k):
                pr[k] = sc(pr[k])
        if pr.get("points"):
            pr["points"] = {n: [p[0] * sx, p[1] * sy] for n, p in pr["points"].items()}


# --------------------------------------------------------------------------------------------------------------
# geometry helpers
def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _centroid(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]


def _box_mask(shape, box, pad=0.0) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    m = np.zeros(shape, bool)
    m[max(0, int(y0 - py)):min(h, int(np.ceil(y1 + py))), max(0, int(x0 - px)):min(w, int(np.ceil(x1 + px)))] = True
    return m


def _poly_mask(shape, pts) -> np.ndarray:
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=255)
    return np.asarray(im) > 0


def _ellipse_mask(shape, box) -> np.ndarray:
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).ellipse([float(v) for v in box], fill=255)
    return np.asarray(im) > 0


def _hull_mask(m: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(m)
    if len(xs) < 4:
        return m.copy()
    pts = np.stack([xs, ys], 1)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return m.copy()
    return _poly_mask(m.shape, pts[hull.vertices]) | m


def _fill_small_holes(m: np.ndarray, frac: float) -> np.ndarray:
    """Fill holes smaller than frac of the mask area; a big enclosed gap (between a cloud and a cap on a wire)
    is real background."""
    holes = ndi.binary_fill_holes(m) & ~m
    lab, n = ndi.label(holes)
    if n == 0:
        return m
    sizes = ndi.sum(holes, lab, range(1, n + 1))
    return m | np.isin(lab, 1 + np.flatnonzero(sizes < frac * m.sum()))


def area_of(pr) -> float:
    b = pr.get("box") or [0, 0, 0, 0]
    return (b[2] - b[0]) * (b[3] - b[1])


def _ring(m: np.ndarray, r: int) -> np.ndarray:
    return ndi.binary_dilation(m, iterations=r) & ~m


# --------------------------------------------------------------------------------------------------------------
# maskers: SAM 2.1 when available, else box ∩ silhouette (tests, no model)
class BoxMasker:
    def set_image(self, rgb):
        self.shape = rgb.shape[:2]

    def mask(self, box=None, pos=(), neg=()):
        return _ellipse_mask(self.shape, box), 0.0


def make_masker(name: str):
    if name == "box":
        return BoxMasker()
    from .sam import Sam
    return Sam()


# --------------------------------------------------------------------------------------------------------------
def _resolve(cands: dict[str, np.ndarray], order: list[str], sil: np.ndarray) -> dict[str, np.ndarray]:
    """Give each silhouette pixel to exactly one part: earlier in `order` wins overlaps; pixels nobody claimed
    go to the nearest claimed part."""
    lab = np.zeros(sil.shape, np.int32)
    for i, pid in enumerate(order):
        m = cands[pid] & sil & (lab == 0)
        lab[m] = i + 1
    hole = sil & (lab == 0)
    if hole.any() and (lab > 0).any():
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        lab[hole] = lab[iy[hole], ix[hole]]
    out = {}
    for i, pid in enumerate(order):
        m = lab == i + 1
        # drop specks: keep components >= 5% of the part's largest one
        cl, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, cl, range(1, n + 1))
            m = np.isin(cl, 1 + np.flatnonzero(sizes >= 0.05 * sizes.max()))
        out[pid] = m
    # pixels freed by speck removal go to the nearest part again
    lab2 = np.zeros(sil.shape, np.int32)
    for i, pid in enumerate(order):
        lab2[out[pid]] = i + 1
    hole = sil & (lab2 == 0)
    if hole.any() and (lab2 > 0).any():
        _, (iy, ix) = ndi.distance_transform_edt(lab2 == 0, return_indices=True)
        lab2[hole] = lab2[iy[hole], ix[hole]]
        out = {pid: lab2 == i + 1 for i, pid in enumerate(order)}
    return out


def _side_sign(az: float) -> int:
    """+1 if the toy's own left appears on the image right (front-ish views), -1 from behind."""
    a = (az + 180) % 360 - 180
    return 1 if abs(a) < 90 else -1


def _landmarks(p, m, parent_m, az, toy_h, given):
    lm = {"c": _centroid(m)}
    r = max(2, int(0.006 * toy_h))
    if parent_m is not None:
        contact = ndi.binary_dilation(parent_m, iterations=r) & m
        if contact.any():
            lm["base_c"] = _centroid(contact)
    if p["kind"] in POINTY:
        ys, xs = np.nonzero(m)
        ref = np.array(lm.get("base_c") or lm["c"])
        d = (xs - ref[0]) ** 2 + (ys - ref[1]) ** 2
        k = int(np.argmax(d))
        lm["tip"] = [int(xs[k]), int(ys[k])]
    if p["kind"] == "face_feature" and "mouth" in p["id"]:
        ys, xs = np.nonzero(m)
        a, b = int(np.argmin(xs)), int(np.argmax(xs))
        left_img, right_img = [int(xs[a]), int(ys[a])], [int(xs[b]), int(ys[b])]
        s = _side_sign(az)
        lm["mouth_l"], lm["mouth_r"] = (right_img, left_img) if s > 0 else (left_img, right_img)
    for k, v in (given or {}).items():
        lm[k] = [round(float(v[0]), 1), round(float(v[1]), 1)]
    return lm


def _check_contacts(parts, masks_by_view, sil_by_view, toy_h_by_view):
    checks = []
    byid = {p["id"]: p for p in parts}

    def descendants(pid):
        out, todo = set(), [pid]
        while todo:
            cur = todo.pop()
            for q in parts:
                if q.get("parent") == cur and q["id"] not in out:
                    out.add(q["id"])
                    todo.append(q["id"])
        return out

    def surface(pid):
        """The part with what is drawn or embroidered on it (its face mask, eyes, belly patch)."""
        out, todo = {pid}, [pid]
        while todo:
            cur = todo.pop()
            for q in parts:
                if q.get("parent") == cur and (q["kind"] in ("face_feature", "marking")
                                               or q["attach"] in ("colour_zone", "embroidered")):
                    out.add(q["id"])
                    todo.append(q["id"])
        return out

    for p in parts:
        par = p.get("parent")
        if par is None or p["attach"] not in MIN_CONTACT:
            continue
        need = MIN_CONTACT[p["attach"]]
        own = descendants(p["id"]) | {p["id"]}  # a part's own children say nothing about where it sits
        for vid, masks in masks_by_view.items():
            def union(ids):
                ms = [masks[q] for q in ids if masks.get(q) is not None]
                return np.logical_or.reduce(ms) if ms else None
            m = union(surface(p["id"]))
            pm = union(surface(par) - own)
            parent_seen = masks.get(par) is not None and masks[par].any()
            if m is None or not m.any() or pm is None or not pm.any() or not parent_seen:
                continue
            r = max(2, int(0.008 * toy_h_by_view[vid]))
            ring = _ring(m, r)
            touch = {}
            for qid, qm in masks.items():
                if qid not in own and qm is not None:
                    n = int((ring & qm).sum())
                    if n:
                        touch[qid] = n
            fam = surface(par) - own
            if p["kind"] == "clothing":  # a garment lies on the toy it dresses: those contacts are neutral
                touch = {q: n for q, n in touch.items() if q in fam or byid[q].get("layer", 0) >= 1}
            if p.get("layer", 0) == 0:  # a toy part may meet its parent under clothing: the clothing stands in
                fam |= {q["id"] for q in parts if q.get("layer", 0) >= 1}
            # siblings (other tentacles, the other leg) often hide a joint: they neither prove nor disprove it
            sibs = {q["id"] for q in parts if q.get("parent") == par and q["id"] not in fam}
            for q in sibs:
                for d in descendants(q) | {q}:
                    touch.pop(d, None)
            on_parent = sum(n for q, n in touch.items() if q in fam)
            total = sum(touch.values())
            if total == 0:
                checks.append({"rule": "child_on_parent", "part": p["id"], "parent": par, "view": vid, "ok": True,
                               "unverified": True, "detail": "joint hidden behind sibling parts"})
                continue  # background contact is neutral: parts at the silhouette edge are fine
            share = on_parent / total if total else 0.0
            ok = share >= need
            item = {"rule": "child_on_parent", "part": p["id"], "parent": par, "view": vid, "ok": ok,
                    "share": round(share, 3), "need": need}
            if not ok and touch:
                top = max(touch, key=touch.get)
                item["mostly_on"] = top
                item["detail"] = (f"{p['id']} ({byid[p['id']]['label']}) sits mostly on {top} "
                                  f"({touch[top] / max(1, sum(touch.values())):.0%} of its outline), expected on {par}")
            elif not ok:
                item["detail"] = f"{p['id']} does not touch {par} in {vid}"
            checks.append(item)
    return checks


def _check_pairs(parts):
    out = []
    byid = {p["id"]: p for p in parts}
    for p in parts:
        q = byid.get(p.get("pair"))
        if q is None:
            continue
        ok = q.get("pair") == p["id"] and q["kind"] == p["kind"] and {p["side"], q["side"]} == {"left", "right"}
        out.append({"rule": "pair", "part": p["id"], "pair": q["id"], "ok": ok})
    return out


# --------------------------------------------------------------------------------------------------------------
def normalise_labels(labels: dict, base: Path) -> dict:
    """Fill defaults so later code can rely on every field."""
    for p in labels["parts"]:
        p.setdefault("label", p["id"].replace("_", " "))
        p.setdefault("parent", None)
        p.setdefault("attach", "root" if p["parent"] is None else "sewn")
        p.setdefault("layer", 0)
        p.setdefault("side", "center")
        p.setdefault("pair", None)
        p.setdefault("ordinal", {"left": 0, "right": 1}.get(p["side"], 0))
        if p["kind"] not in KINDS or p["attach"] not in ATTACH or p["side"] not in SIDES:
            raise ValueError(f"bad part {p}")
    for vid, v in labels["views"].items():
        img = Path(v["image"])
        v["image_path"] = img if img.is_absolute() else (base / img)
        v.setdefault("azimuth_deg", DEFAULT_AZIMUTH.get(vid, 0))
        v.setdefault("elevation_deg", 0)
        v.setdefault("camera", {"ortho": True})
        v.setdefault("mirror_of", None)
        v.setdefault("prompts", {})
    return labels


def build(labels: dict, out: Path, masker="sam", base: Path | None = None, log=print) -> dict:
    """Make the part-map folder. Returns the partmap document."""
    base = base or Path(".")
    labels = normalise_labels(labels, base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(masker, str):
        masker = make_masker(masker)
    parts = labels["parts"]
    byid = {p["id"]: p for p in parts}
    views_doc, masks_by_view, sil_by_view, toy_h = [], {}, {}, {}
    part_views = {p["id"]: {} for p in parts}

    for vid, v in labels["views"].items():
        rgb, alpha = read_view(v["image_path"])
        h, w = rgb.shape[:2]
        sil = silhouette(rgb) if alpha is None else ndi.binary_fill_holes(alpha > 127)
        _scale_prompts(v, w, h)
        sil_by_view[vid] = sil
        tb = _bbox(sil)
        toy_h[vid] = tb[3] - tb[1]
        masker.set_image(rgb)
        cands, cands_raw, scores, prompts = {}, {}, {}, v["prompts"]
        for pid, pr in prompts.items():
            if pid not in byid:
                raise ValueError(f"view {vid}: prompt for unknown part {pid}")
            if pr.get("poly"):
                m, sc = _poly_mask((h, w), pr["poly"]), 1.0
            else:
                m, sc = masker.mask(box=pr["box"], pos=pr.get("pos", ()), neg=pr.get("neg", ()))
                m &= _box_mask((h, w), pr["box"], pad=0.06)  # SAM may leak into a neighbour of the same yarn
            cands_raw[pid] = m
            cands[pid], scores[pid] = m & sil, sc
        if alpha is None and cands:
            # the colour silhouette can include a contact shadow: keep only what lies close to some part's mask
            union = np.logical_or.reduce([cands_raw[q] for q in cands_raw])
            if not isinstance(masker, BoxMasker):
                # the whole toy as one SAM object: catches cream patches that no part mask and no colour test keeps
                bx = [pr["box"] for pr in prompts.values() if pr.get("box")]
                ub = [min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx)]
                big = sorted(prompts, key=lambda q: -area_of(prompts[q]))[:4]
                pts = [prompts[q]["pos"][0] for q in big if prompts[q].get("pos")]
                whole, _ = masker.mask(box=ub, pos=pts)
                union |= whole & _box_mask((h, w), ub, pad=0.02)
            # cream parts against a cream backdrop drop out of the colour mask: the part masks put them back
            claimed = ndi.binary_dilation(union, iterations=max(2, int(0.012 * h)))
            sil = _fill_small_holes((sil | union) & claimed, 0.005)
            sil_by_view[vid] = sil
            tb = _bbox(sil)
            toy_h[vid] = tb[3] - tb[1]
            cands = {pid: m & sil for pid, m in cands_raw.items()}
        # who wins overlaps: explicit labeler depth (0 = front-most) first, then the smaller part
        area = {pid: int(m.sum()) for pid, m in cands.items()}
        order = sorted(cands, key=lambda pid: (prompts[pid].get("depth", 99), area[pid]))
        masks = _resolve(cands, order, sil)
        masks_by_view[vid] = masks
        for pid, m in masks.items():
            if not m.any():
                continue
            save_mask(out / "masks" / vid / f"{pid}.png", m)
        save_mask(out / "masks" / vid / "_silhouette.png", sil)

        # amodal outlines, occlusion and depth
        occluders = {pid: set() for pid in masks}
        amodal = {}
        for pid in masks:
            pr = prompts[pid]
            if not (pr.get("amodal_box") or pr.get("amodal_poly")) or not masks[pid].any():
                continue
            est = _poly_mask((h, w), pr["amodal_poly"]) if pr.get("amodal_poly") else _ellipse_mask((h, w), pr["amodal_box"])
            full = _hull_mask(masks[pid] | est) & (est | masks[pid])
            others = np.zeros((h, w), bool)
            for q, qm in masks.items():
                if q != pid:
                    others |= qm
            full &= masks[pid] | others  # a hidden piece is always behind something visible
            amodal[pid] = full
            for q, qm in masks.items():
                if q != pid and (full & ~masks[pid] & qm).sum() > 0.002 * full.sum():
                    occluders[pid].add(q)
            save_mask(out / "masks" / vid / f"{pid}.amodal.png", full)
        # depth = how many parts are in front of it (0 = nothing hides it); labeler depth wins when given
        depth = {}
        for pid in masks:
            depth[pid] = prompts[pid].get("depth", len(occluders[pid]))

        for pid, m in masks.items():
            if not m.any():
                continue
            p = byid[pid]
            parent_m = masks.get(p["parent"]) if p["parent"] else None
            pv = {
                "mask": f"masks/{vid}/{pid}.png",
                "bbox": _bbox(m), "area_px": int(m.sum()),
                "visibility": "partial" if (pid in amodal or prompts[pid].get("partial")) else "full",
                "depth": int(depth[pid]),
                "occluded_by": sorted(occluders[pid]),
                "landmarks": _landmarks(p, m, parent_m, v["azimuth_deg"], toy_h[vid], prompts[pid].get("points")),
                "score": round(scores[pid], 3),
            }
            if pid in amodal:
                pv["amodal"] = f"masks/{vid}/{pid}.amodal.png"
                pv["amodal_estimated"] = True
            part_views[pid][vid] = pv
        for pid in byid:
            if pid not in masks or not masks[pid].any():
                part_views[pid][vid] = {"visibility": "hidden"}
        # face landmarks also on the part that carries the face
        for p in parts:
            if p["kind"] != "face_feature" or vid not in part_views[p["id"]] or "c" not in part_views[p["id"]][vid].get("landmarks", {}):
                continue
            host = part_views.get(p["parent"], {}).get(vid)
            if host and "landmarks" in host:
                lm = part_views[p["id"]][vid]["landmarks"]
                host["landmarks"][p["id"]] = lm["c"]
                for k in ("mouth_l", "mouth_r"):
                    if k in lm:
                        host["landmarks"][k] = lm[k]

        views_doc.append({
            "id": vid, "image": str(v["image_path"].resolve()), "size": [w, h],
            "azimuth_deg": v["azimuth_deg"], "elevation_deg": v["elevation_deg"], "camera": v["camera"],
            "mirror_of": v["mirror_of"], "silhouette": f"masks/{vid}/_silhouette.png",
            "toy_bbox": tb, "toy_height_px": tb[3] - tb[1], "top_y": tb[1], "ground_y": tb[3],
            "coverage": round(sum(int(m.sum()) for m in masks.values()) / max(1, int(sil.sum())), 4),
        })
        log(f"{vid}: {sum(1 for m in masks.values() if m.any())} parts, toy {tb[2]-tb[0]}x{tb[3]-tb[1]} px")

    doc_parts = []
    for p in parts:
        d = {k: p[k] for k in ("id", "label", "kind", "parent", "attach", "layer", "side", "ordinal", "pair")}
        for k in ("colour", "placement", "description"):
            if p.get(k):
                d[k] = p[k]
        d["views"] = part_views[p["id"]]
        doc_parts.append(d)
    checks = _check_contacts(parts, masks_by_view, sil_by_view, toy_h) + _check_pairs(parts)
    doc = {
        "schema": SCHEMA, "toy": labels.get("toy", out.name),
        "source": {"labeler": labels.get("labeler", "unknown"), "masker": type(masker).__name__,
                   "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
        "views": views_doc, "parts": doc_parts, "checks": checks,
    }
    errs = validate(doc)
    if errs:
        raise ValueError("invalid part map: " + "; ".join(errs))
    (out / "partmap.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    bad = [c for c in checks if not c["ok"]]
    for c in bad:
        log("CHECK FAIL:", c.get("detail") or c)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="?", help="labels.json from a labeler (see PARTMAP.md)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--masker", default="sam", choices=["sam", "box"])
    ap.add_argument("--labeler", choices=["gemini", "anthropic"], help="label the views with an AI model instead of a labels file")
    ap.add_argument("--views", help="with --labeler: id=path[@azimuth[,elevation]],... e.g. front=f.png,q34=q.png@30,3")
    ap.add_argument("--toy", help="with --labeler: what the toy is, e.g. 'kitten in a shark hoodie'")
    ap.add_argument("--model")
    ap.add_argument("--no-sheet", action="store_true")
    a = ap.parse_args(argv)
    if a.labeler:
        from .labelers import label_views, parse_views_arg
        labels = label_views(parse_views_arg(a.views), backend=a.labeler, toy=a.toy, model=a.model)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False))
        base = Path(".")
    else:
        labels = json.loads(Path(a.labels).read_text())
        base = Path(a.labels).parent
    doc = build(labels, a.out, masker=a.masker, base=base)
    if not a.no_sheet:
        from .viz import sheet
        sheet(a.out, a.out / "sheet.png")
    fails = sum(1 for c in doc["checks"] if not c["ok"])
    print(f"wrote {a.out}/partmap.json: {len(doc['parts'])} parts, {len(doc['views'])} views, {fails} failed checks")


if __name__ == "__main__":
    sys.exit(main())
