"""Outline shape of a part, seen the way a person sees it, and a fit of the part's rounds to it.

Silhouette overlap (IoU) hardly moves when a head turns from a ball into the broad-jawed, triangle-like head of a
chibi fox: the area is about the same. So a part is compared by the shape of its visible outline in each view:

  bands   width of the outline in 10 height bands, relative to its widest band (where it is wide or narrow)
  egg     first Fourier term of the outline radius, toward down (> 0: fuller low, a broad jaw)
  tri     third Fourier term with an apex up (> 0: a narrow crown and broad cheeks, < 0: corners at the top)
  hw      height / width of the outline

all measured on the part together with the pieces that make up its face (eyes, nose, muzzle, cheeks), on the AI
picture (part masks of an amikit.partmap/1 folder) and on our render of the same view.

`fit_rounds` then tries closed-form variants of the part's round counts that keep the start, the widest count and
the number of rounds: the crown reaching the widest count sooner or later and the bottom closing sooner or later
(a broad jaw sitting on the body closes fast; a ball closes slowly), keeps the best one by the outline score, and
only when it beats the old rounds. The variants are plain crochet (even rounds, evenly spread increases/decreases).

    from amikit.outline import fit_rounds
    spec2, report = fit_rounds(spec, "head", "/mnt/project-files/part-maps/fox")
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

FACE_MASKS = ("face", "eye", "nose", "mouth", "blush", "muzzle", "snout", "cheek")
FACE_PARTS = {"crochet_nose", "nose", "snout", "muzzle", "cheek", "cheek_L", "cheek_R", "mouth", "face",
              "face_patch"}
VIEW_AZ = {"front": 0.0, "q34": 30.0, "side_l": 90.0, "side_r": -90.0, "back": 180.0}


# ---- masks ---------------------------------------------------------------------------------------------------
def _clean(m):
    return ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))


def ai_masks(partmap_dir, view, pid):
    """(silhouette, part + face) masks of the AI picture in one view."""
    d = os.path.join(partmap_dir, "masks", view)
    load = lambda f: np.asarray(Image.open(os.path.join(d, f)).convert("L")) > 127
    sil = load("_silhouette.png")
    m = sil.copy() if pid == "_silhouette" else load(f"{pid}.png")
    if pid == "head":
        for f in os.listdir(d):
            if f.startswith(FACE_MASKS):
                m |= load(f)
    return sil, _clean(m)


def render_masks(spec, pid, az, el=3.0, fov=16.0, size=500):
    """(silhouette, visible part + face) masks of our render: drawn twice, the second time with the part flat
    magenta and everything else green, so the part's visible pixels are exact (occlusion included)."""
    from .toy import Toy
    from .render import Renderer
    parts = Toy(spec).build(ku=3, kv=3)
    r = Renderer(size=size, ssaa=1)
    if hasattr(r, "soft_look"):
        r.soft_look = False
    try:
        r.set_scene(parts, ao_dirs=8)
        a = np.asarray(r.render(az, el, fov=fov, transparent=True)).astype(float)
        for p in parts:
            nm = p["name"]
            mine = nm == pid or (nm.split("@")[-1] == pid and not nm.lower().startswith("ear")) or nm in FACE_PARTS
            p["C"] = np.tile([1.0, 0.0, 1.0] if mine else [0.0, 0.8, 0.0], (len(p["V"]), 1))
        r.set_scene(parts, ao_dirs=8)
        b = np.asarray(r.render(az, el, fov=fov, transparent=True)).astype(float)
    finally:
        r.release()
    sil = a[..., 3] > 128
    return sil, _clean(sil & (b[..., 0] > b[..., 1]) & (b[..., 2] > b[..., 1]))


def align(sil, m, H=400, W=700):
    """Both masks scaled so the whole toy is H px tall and centred on its horizontal centroid."""
    ys, xs = np.where(sil)
    s = H / (ys.max() - ys.min() + 1)
    sc = [np.asarray(Image.fromarray((q * 255).astype(np.uint8)).resize(
        (max(1, int(q.shape[1] * s)), max(1, int(q.shape[0] * s))))) > 127 for q in (sil, m)]
    ys, xs = np.where(sc[0]); oy = 20 - ys.min(); ox = W // 2 - int(round(xs.mean()))
    out = []
    for q in sc:
        C = np.zeros((H + 40, W), bool); yy, xx = np.where(q); yy = yy + oy; xx = xx + ox
        k = (yy >= 0) & (yy < H + 40) & (xx >= 0) & (xx < W); C[yy[k], xx[k]] = True; out.append(C)
    return out


# ---- features ------------------------------------------------------------------------------------------------
def features(m, nb=10, na=72):
    ys, xs = np.where(m)
    if len(ys) < 20:
        return None
    y0, y1 = ys.min(), ys.max()
    w = []
    for k in range(nb):
        a = int(y0 + (y1 - y0) * k / nb); b = int(y0 + (y1 - y0) * (k + 1) / nb)
        c = np.where(m[a:b + 1].any(0))[0]
        w.append(c.max() - c.min() + 1 if len(c) else 0)
    w = np.asarray(w, float); w /= max(w.max(), 1)
    cy, cx = ys.mean(), xs.mean()
    e = m & ~ndimage.binary_erosion(m); ey, ex = np.where(e)
    ang = np.arctan2(-(ey - cy), ex - cx); rad = np.hypot(ey - cy, ex - cx)
    b = ((ang + np.pi) / (2 * np.pi) * na).astype(int) % na
    R = np.array([rad[b == i].max() if (b == i).any() else np.nan for i in range(na)])
    R = np.where(np.isnan(R), np.nanmean(R), R)
    th = -np.pi + (np.arange(na) + 0.5) * 2 * np.pi / na
    egg = float((R * np.cos(th + np.pi / 2)).mean() * 2 / R.mean())
    tri = float((R * np.cos(3 * (th - np.pi / 2))).mean() * 2 / R.mean())
    return {"bands": w, "egg": egg, "tri": tri, "hw": float((y1 - y0 + 1) / (xs.max() - xs.min() + 1))}


def compare(fa, fo, ma, mo):
    """Outline distance (0 = same); IoU of the aligned part masks is a minor term."""
    iou = float((ma & mo).sum() / max((ma | mo).sum(), 1))
    d = (np.abs(fa["bands"] - fo["bands"]).mean() + 2 * abs(fa["egg"] - fo["egg"]) + 2 * abs(fa["tri"] - fo["tri"])
         + 0.5 * abs(fa["hw"] - fo["hw"]) + 0.5 * (1 - iou))
    return float(d), iou


def view_azimuths(spec, partmap_dir, views, steps=(-30, -15, 0, 15, 30)):
    """The azimuth of each AI view as our camera sees it: the labelled azimuth plus the turn that best matches the
    toy's whole silhouette (an AI 'front' picture is often a 3/4 view)."""
    pm = json.load(open(os.path.join(partmap_dir, "partmap.json")))
    lab = {v["id"]: float(v.get("azimuth_deg", VIEW_AZ.get(v["id"], 0.0))) for v in pm["views"]}
    out = {}
    for v in views:
        As, _ = ai_masks(partmap_dir, v, "_silhouette")
        best = None
        for d in steps:
            Ms, _ = render_masks(spec, "_none_", lab.get(v, VIEW_AZ.get(v, 0.0)) + d)
            a, m = align(As, As)[0], align(Ms, Ms)[0]
            iou = (a & m).sum() / max((a | m).sum(), 1)
            if best is None or iou > best[0]:
                best = (iou, lab.get(v, 0.0) + d)
        out[v] = best[1]
    return out


def outline_report(spec, pid, partmap_dir, views=("front", "q34"), az=None):
    """Per view: AI and our features, the distance and the IoU; plus the total."""
    rep = {"views": {}, "total": 0.0}
    az = az or {}
    for v in views:
        As, Am = ai_masks(partmap_dir, v, pid); As, Am = align(As, Am)
        Ms, Mm = render_masks(spec, pid, az.get(v, VIEW_AZ[v])); Ms, Mm = align(Ms, Mm)
        fa, fo = features(Am), features(Mm)
        if fa is None or fo is None:
            continue
        d, iou = compare(fa, fo, Am, Mm)
        rep["views"][v] = {"dist": round(d, 4), "iou": round(iou, 3),
                           "ai": {k: (np.round(x, 2).tolist() if k == "bands" else round(x, 3)) for k, x in fa.items()},
                           "ours": {k: (np.round(x, 2).tolist() if k == "bands" else round(x, 3)) for k, x in fo.items()}}
        rep["total"] += d
    rep["total"] = round(rep["total"], 4)
    return rep


# ---- round variants ------------------------------------------------------------------------------------------
def _ramp(a, b, m):
    """m counts going from a toward b (exclusive of a), even perimeter steps, legal (at most x1.5 / x0.5 a round)."""
    out = []; p = a
    for j in range(1, m + 1):
        x = a + (b - a) * j / m
        x = min(max(x, p / 2.0 + 0.5), p * 1.5)
        p = max(int(round(x)), 3); out.append(p)
    return out


def _close(cm, end, m):
    """m counts closing from the widest count cm to about `end`: a rounded edge (slow, then fast), the perimeter
    following a quarter circle, so a short close is a broad flat bottom with a soft rim, a long one a ball."""
    out = []; p = cm
    for j in range(1, m + 1):
        x = end + (cm - end) * np.cos(np.pi / 2 * j / m)
        if cm % 6 == 0 and j < m:
            x = 6 * round(x / 6)                   # whole repeats of 6: an even pattern
        x = min(max(x, p / 2.0), p)
        p = max(int(round(x)), 3); out.append(p)
    return out


def _crown(crown, k):
    """The crown reaching its widest count k rounds sooner (k > 0: drop k of its repeated rounds, the slow part
    of the increases) or later (k < 0: repeat k of its slow rounds); its increases stay as written."""
    c = list(crown)
    if k > 0:
        for _ in range(k):
            rep = [i for i in range(1, len(c)) if c[i] == c[i - 1]]
            if not rep:
                return None
            del c[rep[len(rep) // 2]]
    elif k < 0:
        for _ in range(-k):
            j = max(1, len(c) - 1 - (len(c) // 3))
            c.insert(j, c[j])
    return c


def variants(counts, crown_moves=(-2, 0, 2), close_moves=(-3, 0, 2, 4, 6)):
    """Closed piece counts: (crown_k, close_k, counts). crown_k > 0 reaches the widest count k rounds sooner,
    close_k > 0 closes k rounds faster (the widest band runs lower, the bottom is broader); the number of rounds,
    start and widest count stay."""
    c = [int(x) for x in counts]; n = len(c); cm = max(c)
    i0 = c.index(cm); i1 = n - 1 - c[::-1].index(cm)
    crown, tail = c[:i0], c[i1 + 1:]
    out = []
    for kc in crown_moves:
        cr = _crown(crown, kc)
        if cr is None:
            continue
        for kt in close_moves:
            lt = len(tail) - kt
            if lt < 3:
                continue
            tl = tail if kt == 0 else _close(cm, c[-1], lt)
            plateau = n - len(cr) - lt
            if plateau < 1:
                continue
            out.append((kc, kt, cr + [cm] * plateau + tl))
    return out


def fit_rounds(spec, pid, partmap_dir, views=("front", "q34"), min_gain=0.02, log=None):
    """Best round-count variant of a closed part by the outline score. Returns (spec, report); the spec is the
    input unchanged when nothing beats the old rounds by `min_gain` (relative)."""
    from .piece import PieceDef
    from .formfit import steps_from_counts
    part = next(p for p in spec["parts"] if p["id"] == pid)
    pd = PieceDef(pid, part, spec.get("yarn"))
    if not pd.closed or str(part["rounds"][0]).startswith("ch"):
        return spec, {"skipped": "open or chain-oval piece"}
    old = [int(x) for x in pd.counts]
    loops = [i + 1 for i, r in enumerate(pd.rounds) if getattr(r, "loop", "both") == "blo"]
    az = view_azimuths(spec, partmap_dir, views)
    if log:
        log(f"view azimuths {az}")
    base = outline_report(spec, pid, partmap_dir, views, az)
    best = (base["total"], (0, 0), spec, base)
    tried = []
    for kc, kt, v in variants(old):
        if (kc, kt) == (0, 0):
            continue
        s2 = copy.deepcopy(spec)
        p = next(q for q in s2["parts"] if q["id"] == pid)
        try:
            p["rounds"] = steps_from_counts(v, "mr", None, blo=loops)
            p["rounds"][0] = part["rounds"][0]
            rep = outline_report(s2, pid, partmap_dir, views, az)
        except Exception as e:                      # an illegal variant: skip it
            tried.append({"crown": kc, "close": kt, "error": str(e)[:80]}); continue
        tried.append({"crown": kc, "close": kt, "total": rep["total"]})
        if log:
            log(f"{pid} crown {kc:+d} close {kt:+d}: {rep['total']:.4f} (old {base['total']:.4f})")
        if rep["total"] < best[0]:
            best = (rep["total"], (kc, kt), s2, rep)
    gain = (base["total"] - best[0]) / max(base["total"], 1e-6)
    keep = gain >= min_gain
    report = {"part": pid, "azimuths": az, "old_total": base["total"], "best_total": round(best[0], 4), "gain": round(gain, 3),
              "move": {"crown": best[1][0], "close": best[1][1]}, "kept": keep, "old": base, "new": best[3],
              "tried": tried}
    return (best[2] if keep else spec), report


if __name__ == "__main__":
    import sys
    sp, pid, pm, out = sys.argv[1:5]
    spec = json.load(open(sp, encoding="utf-8-sig"))
    s2, rep = fit_rounds(spec, pid, pm, log=print)
    json.dump(s2, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("part", "old_total", "best_total", "gain", "move", "kept")}))
