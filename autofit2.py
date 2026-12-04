"""autofit v2: fit a whole toy spec to its concept pictures by shape AND placement, not only by size.

Why the old search (amigurumi engine service/autofit.py) left toys looking simplified - the root causes found while
refining the woodland fox, octopus, bee-bear and cat-frog by hand:

R1  the score was one whole-toy silhouette IoU, front x2 / side x1 / back x0.5, on masks that kept the AI picture's
    ground shadow. Parts behind the body or on the floor (tails, feet, held props) barely moved it, and the shadow
    shifted the height alignment by +-0.05 IoU.
R2  the only moves were size / length / width of a role in 0.75..1.33. A cap head stayed a cap (it cannot become a
    dome), a ball tail on the floor stayed there (no placement moves), a straight body never became a pear.
R3  a draft starting from an example inherits the example's shapes, so R2 could never undo them.

What this module does instead (generic, no toy-specific numbers):

* score  - every view the concept has (front, 3/4, side, back), equal weights; the concept mask drops the grey ground
           shadow by chroma; masks are matched by height and by the horizontal centre of their top 70 % (the feet and
           props at the bottom do not drag the alignment). Per-part IoU joins when part maps exist (`partmaps`).
* moves  - per part profile moves on the stitch counts: wider / narrower at the widest band, the widest point
           moved toward the start or the end (cap <-> dome <-> pear), each end tapered or filled, one plain round
           more or less in the widest band. Per entry placement moves: round, az, dir, sink. Every round reference
           to a reshaped part (colour zones, face items, pieces sewn on it) is moved to the same fraction of its
           height, so a reshaped head keeps its face.
* guards - a move is kept only if the mean rises by MIN_GAIN and no single view falls by more than DROP; face
           pieces (anything carrying face items except eyes on the head itself) and the eye-carrying part's
           direction are locked, because silhouette gains there cost the face (bee-bear muzzle sunk into the collar,
           woodland head turned); per-part width stays within WIDTH_LIMITS, length within LENGTH_LIMITS.

    python -m amikit.autofit2 spec.json out.json --views front.jpg:0 34.jpg:33 side.jpg:80 back.jpg:170
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MIN_GAIN = 0.002
DROP = 0.01
WIDTH_LIMITS = (0.8, 1.25)
LENGTH_LIMITS = (0.75, 1.3)
SIZE = 360


# ---------------------------------------------------------------------------------------------------------------
# concept masks
def concept_mask(img: Image.Image) -> np.ndarray:
    """The toy in a concept picture: differs from the corner colour, minus the grey ground shadow (same chroma as
    the background, a bit darker), opened, holes filled, specks dropped."""
    from scipy import ndimage
    a = np.asarray(img.convert("RGB")).astype(float)
    bg = np.median(np.concatenate([a[:8].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)]), 0)
    d = np.abs(a - bg).sum(2)
    ch = a / (a.sum(2, keepdims=True) + 1)
    bch = bg / bg.sum()
    br = a.sum(2) / bg.sum()
    shadow = (np.abs(ch - bch).sum(2) < 0.035) & (br > 0.45) & (br < 0.985)
    m = (d > 40) & ~shadow
    m = ndimage.binary_opening(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n:
        sz = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.where(sz > sz.max() * 0.02)[0])
    return m


def _frame(mask: np.ndarray, H: int = 300):
    """Where a toy mask goes on the common canvas: its box scaled to height H, centred on its top-70 % centre."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = H / (y1 - y0)
    top = ys < y0 + 0.7 * (y1 - y0)
    xc = (xs[top].mean() - x0 + 0.5) * s
    return (y0, y1, x0, x1, s, xc, H)


def _place(mask: np.ndarray, fr) -> np.ndarray:
    if fr is None:
        return np.zeros((300, 600), bool)
    H = fr[6]
    W = 2 * H
    out = np.zeros((H, W), bool)
    if not mask.any():
        return out
    y0, y1, x0, x1, s, xc, _ = fr
    m = mask[y0:y1, x0:x1]
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((max(1, int(round(m.shape[1] * s))), H))
    m = np.asarray(im) > 127
    off = int(round(W / 2 - xc))
    lo, hi = max(0, off), min(W, off + m.shape[1])
    if hi > lo:
        out[:, lo:hi] = m[:, lo - off:hi - off]
    return out


def _norm(mask: np.ndarray, H: int = 300) -> np.ndarray:
    fr = _frame(mask, H)
    return np.zeros((H, 2 * H), bool) if fr is None else _place(mask, fr)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


# spec part id -> part-map ids (roles); mirrored pieces match both sides
_ALIAS = {"leg": ("leg",), "front_leg": ("leg",), "hind_leg": ("leg",), "foot": ("leg", "foot"), "hind_foot": ("leg",),
          "arm": ("arm",), "flipper": ("arm",), "paw": ("arm",), "snout": ("muzzle",), "muzzle": ("muzzle",)}


def _roles(pid: str, pm_ids) -> list:
    base = [pid] + list(_ALIAS.get(pid, ()))
    out = []
    for b in base:
        out += [q for q in pm_ids if q == b or q in (b + "_l", b + "_r")]
    return sorted(set(out))


class Scorer:
    """Silhouette IoU per concept view, equal weights; with a part map, each view's score is half silhouette, half
    the mean IoU of the parts both sides have (a tail on the floor, hidden feet, a head of the wrong shape count)."""

    def __init__(self, views=None, size=SIZE, partmap=None, fov=16.0):
        from .render import Renderer
        self.r = Renderer(size=size, ssaa=1)
        self.size, self.fov = size, fov
        self.views, self.parts = [], []
        if partmap:
            d = Path(partmap)
            pm = json.loads((d / "partmap.json").read_text())
            for v in pm["views"]:
                sil = np.asarray(Image.open(d / v["silhouette"]).convert("L")) > 127
                fr = _frame(sil)
                self.views.append((float(v["azimuth_deg"]), float(v.get("elevation_deg", 3.0)), _place(sil, fr)))
                pv = {}
                parent = {p["id"]: p.get("parent") for p in pm["parts"]}
                for p in pm["parts"]:
                    pvv = p["views"].get(v["id"])
                    if pvv and pvv.get("mask") and (d / pvv["mask"]).is_file():
                        m = np.asarray(Image.open(d / pvv["mask"]).convert("L")) > 127
                        if m.sum() > 50:
                            pv[p["id"]] = _place(m, fr)
                self.parts.append(pv)
            self.parent = parent
        else:
            self.views = [(float(az), 3.0, _norm(concept_mask(Image.open(p)))) for p, az in views]
            self.parts = [{} for _ in self.views]
            self.parent = {}

    def _part_masks(self, toy, built, az, el):
        """Each spec part's visible pixels (face items count to the piece they are on), in the render's frame."""
        from .partcheck import _camera, _raster
        V_all = np.concatenate([p["V"] for p in built])
        proj = _camera(V_all, az, el, self.fov)
        names = []
        for p in built:
            nm = p["name"]
            host = nm.split("@", 1)[1] if "@" in nm else nm
            inst = toy.inst.get(host)
            p["_part"] = inst.p.id if inst is not None else host
            if p["_part"] not in names:
                names.append(p["_part"])
        ib = _raster(built, names, proj, self.size)
        return {n: ib == k for k, n in enumerate(names)}

    def detail(self, spec):
        from .toy import Toy
        toy = Toy(spec)
        built = toy.build(ku=1, kv=1)
        self.r.set_scene(built, ao_dirs=0)
        res = []
        for (az, el, csil), cparts in zip(self.views, self.parts):
            raw = np.asarray(self.r.render(az, el, fov=self.fov, transparent=True))[..., 3] > 128
            fr = _frame(raw)
            sil = iou(_place(raw, fr), csil)
            pious = {}
            if cparts:
                pm = self._part_masks(toy, built, az, el)
                u = np.zeros(next(iter(pm.values())).shape, bool)
                for m in pm.values():
                    u |= m
                fi = _frame(u)                       # the id buffer's own camera: its own frame
                owner = {q: [pid for pid in pm if q in _roles(pid, cparts)] for q in cparts}
                merged = {}
                for q, m in cparts.items():          # a map part the spec has no piece for joins its parent's
                    tgt, seen = q, set()
                    while not owner.get(tgt) and self.parent.get(tgt) and tgt not in seen:
                        seen.add(tgt); tgt = self.parent[tgt]
                    for pid in owner.get(tgt, []):
                        merged[pid] = merged.get(pid, np.zeros_like(csil)) | m
                for pid, c in merged.items():
                    pious[pid] = iou(_place(pm[pid], fi), c)
            res.append((sil, pious))
        return res

    def __call__(self, spec):
        try:
            det = self.detail(spec)
        except Exception:  # noqa: BLE001 - a candidate that does not build is not taken
            return None
        return [s if not p else 0.5 * s + 0.5 * float(np.mean(list(p.values()))) for s, p in det]

    def close(self):
        self.r.release()


# ---------------------------------------------------------------------------------------------------------------
# profile moves on stitch counts
_PLAIN = re.compile(r"^\s*(mr|ch|ring)?\s*\d+\s*$|^\s*(inc|dec)\s+\d+(\s+to\s+\d+)?(\s+every\s+\d+)?(\s+x\d+)?\s*$"
                    r"|^\s*even\s+\d+\s*$|^\s*(blo|flo)(\s+\d+)?\s*$")


def reshapeable(part: dict) -> bool:
    st = part.get("rounds")
    return bool(st) and isinstance(st, list) and all(isinstance(s, (int, str)) and _PLAIN.match(str(s)) for s in st)


def _expand(part):
    from .rounds import expand
    return expand(part["rounds"])


def _write(first: str, rounds, counts) -> list:
    """Steps from new counts; round 1 keeps its start step, back/front-loop rounds keep their loop."""
    out = [first]
    for i in range(1, len(counts)):
        loop = rounds[min(i, len(rounds) - 1)].loop if i < len(rounds) else "both"
        out.append(f"{loop} {counts[i]}" if loop in ("blo", "flo") else str(int(counts[i])))
    return out


def _legal(c, c0):
    """Clamp counts so each round can be worked from the previous one (x3 at most, /2 at least), first kept."""
    c = [int(c0)] + [max(3, int(round(x))) for x in c[1:]]
    for i in range(1, len(c)):
        c[i] = int(min(max(c[i], int(np.ceil(c[i - 1] / 2))), 2 * c[i - 1]))
    return c


def profile_moves(part: dict, k: float = 1.0):
    """(label, new rounds, width factor, length factor) for one reshapeable part."""
    R = _expand(part)
    n = np.array([r.n for r in R], float)
    if len(n) < 4:
        return []
    first = str(part["rounds"][0])
    out = []
    w = n / n.max()
    imax = int(np.argmax(n))
    # loops are kept by index; only moves that keep the number of rounds may keep blo/flo rounds exactly
    for f, lab in ((1 + 0.08 * k, "wider"), (1 - 0.07 * k, "narrower")):
        c = _legal(n * (1 + (f - 1) * w ** 2), n[0])
        out.append((lab, _write(first, R, c), f, 1.0))
    L = len(n)
    s = np.linspace(0, 1, L)
    for g, lab in ((0.8 ** k, "widest toward start"), (1.25 ** k, "widest toward end")):
        c = _legal(np.interp(s ** g, s, n), n[0])
        out.append((lab, _write(first, R, c), 1.0, 1.0))
    for side in ("start", "end"):
        ramp = np.clip((imax - np.arange(L)) / max(imax, 1), 0, 1) if side == "start" else \
            np.clip((np.arange(L) - imax) / max(L - 1 - imax, 1), 0, 1)
        for f, lab in ((1 - 0.12 * k, "taper"), (1 + 0.1 * k, "fill")):
            c = _legal(n * (1 - (1 - f) * ramp), n[0])
            out.append((f"{lab} {side}", _write(first, R, c), 1.0, 1.0))
    plateau = [i for i in range(1, L) if n[i] >= 0.95 * n.max()]
    if plateau:
        i = plateau[len(plateau) // 2]
        c = list(n[: i + 1]) + [n[i]] + list(n[i + 1:])
        out.append(("one round longer", _write(first, R, _legal(c, n[0])), 1.0, (L + 1) / L))
        if len(plateau) > 1:
            c = list(n[:i]) + list(n[i + 1:])
            out.append(("one round shorter", _write(first, R, _legal(c, n[0])), 1.0, (L - 1) / L))
    return out


def _height_frac(pdef):
    z = pdef.zb - pdef.zb[0]
    return z / max(float(z[-1]), 1e-9)


def _remap(r, f_old, f_new):
    if not isinstance(r, (int, float)):
        return r
    fr = float(np.interp(float(r), np.arange(len(f_old), dtype=float), f_old))
    return round(float(np.interp(fr, f_new, np.arange(len(f_new), dtype=float))), 2)


def reshape(spec: dict, pid: str, rounds: list) -> dict:
    """The spec with part `pid` worked on `rounds`; every round reference to it moved to the same height fraction."""
    from .piece import PieceDef
    spec = copy.deepcopy(spec)
    y = spec.get("yarn")
    part = next(p for p in spec["parts"] if p["id"] == pid)
    old = PieceDef(pid, part, y)
    part["rounds"] = rounds
    new = PieceDef(pid, part, y)
    fo, fn = _height_frac(old), _height_frac(new)
    if len(fo) == len(fn) and np.allclose(fo, fn, atol=1e-3):
        return spec
    rm = lambda r: _remap(r, fo, fn)  # noqa: E731
    for z in part.get("colours", []) or []:
        if isinstance(z.get("rounds"), list):
            z["rounds"] = [rm(r) for r in z["rounds"]]
        if "from" in z:
            z["from"] = rm(z["from"])
        if isinstance(z.get("ellipse"), dict) and "center" in z["ellipse"]:
            z["ellipse"]["center"][0] = rm(z["ellipse"]["center"][0])
        if isinstance(z.get("shape"), list):
            z["shape"] = [[rm(a), b] for a, b in z["shape"]]
    for f in spec.get("face", []):
        if f.get("on") == pid:
            if isinstance(f.get("at"), dict):
                f["at"]["round"] = rm(f["at"].get("round"))
            if f.get("points"):
                f["points"] = [[rm(a), b] for a, b in f["points"]]
    for e in spec.get("assembly", []):
        if e.get("on") == pid and isinstance(e.get("at"), dict):
            e["at"]["round"] = rm(e["at"].get("round"))
    return spec


# ---------------------------------------------------------------------------------------------------------------
# placement moves
def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def face_locks(spec: dict):
    """(parts whose placement is locked, parts whose direction is locked): pieces carrying face items other than
    the eye-carrying head are face pieces (muzzle, snout, face patch); the part carrying the eyes keeps its dir."""
    eyes, feats = set(), set()
    for f in spec.get("face", []):
        on = f.get("on")
        if f.get("type") in ("safety_eye", "felt_eye", "embroidered_eye") or f.get("id") == "eye":
            eyes.add(on)
        else:
            feats.add(on)
    on = {e["part"]: e.get("on") for e in spec.get("assembly", [])}
    dirs = set()
    for p in eyes:                      # the eyes' part and what carries it (a face patch on a hood) keep their tilt
        seen = set()
        while p and p not in seen and on.get(p):
            dirs.add(p); seen.add(p); p = on.get(p)
    return feats - eyes, dirs


def placement_moves(e: dict, lock_all: bool, lock_dir: bool, k: float = 1.0):
    if lock_all:
        return []
    mv = []
    at = e.get("at") or {}
    if isinstance(at.get("round"), (int, float)):
        for d in (-round(k), round(k)):
            mv.append((f"round {d:+g}", dict(e, at=dict(at, round=round(float(at["round"]) + d, 2)))))
    if isinstance(at.get("az"), (int, float)):
        for d in (-8.0 * k, 8.0 * k):
            mv.append((f"az {d:+g}", dict(e, at=dict(at, az=round(float(at["az"]) + d, 2)))))
    pole = at.get("round") in ("end", "start")         # stacked on the parent's pole (a head, a cap): stays upright
    if e.get("dir") is not None and not lock_dir and not pole:
        dv = np.asarray(e["dir"], float)
        for name, ax in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
            if abs(np.dot(dv / np.linalg.norm(dv), ax)) > 0.97:
                continue
            for d in (-10.0 * k, 10.0 * k):
                mv.append((f"dir {name}{d:+g}", dict(e, dir=[round(float(x), 4) for x in _rot(ax, d) @ dv])))
    if isinstance(e.get("sink"), (int, float)):
        for d in (-2.0 * k, 2.0 * k):
            mv.append((f"sink {d:+g}", dict(e, sink=round(max(0.0, float(e["sink"]) + d), 2))))
    return mv


# ---------------------------------------------------------------------------------------------------------------
def fit(spec: dict, views, passes: int = 2, budget: int = 400, shape=True, place=True, log=print, partmap=None):
    """Coordinate descent: parts in assembly order (root first), profile moves then placement moves per part."""
    sc = Scorer(views, partmap=partmap)
    best = copy.deepcopy(spec)
    s0 = sc(best)
    if s0 is None:
        sc.close()
        raise ValueError("the spec does not build")
    base = list(s0)
    log(f"before {['%.3f' % x for x in s0]} mean {np.mean(s0):.3f}")
    locked, dir_locked = face_locks(spec)
    wf = {p["id"]: 1.0 for p in spec["parts"]}
    lf = dict(wf)
    steps, evals = [], 1
    order = []
    for e in spec["assembly"]:
        if e["part"] not in order:
            order.append(e["part"])

    def take(cand, label, s):
        nonlocal best, s0
        best, s0 = cand, s
        steps.append(label)
        log(f"  {label} -> {['%.3f' % x for x in s]} mean {np.mean(s):.3f}")

    def better(s):
        return s is not None and np.mean(s) > np.mean(s0) + MIN_GAIN and min(np.array(s) - np.array(base)) > -DROP

    for ps in range(passes):
        k = 2.5 if ps == 0 and passes > 1 else 1.0      # coarse first: big turns / reshapes escape local optima
        n_before = len(steps)
        for pid in order:
            part = next((p for p in best["parts"] if p["id"] == pid), None)
            if part is None:
                continue
            if shape and pid not in locked and reshapeable(part):
                for _k in range(3):
                    took = False
                    for lab, rounds, fw, fl in profile_moves(part, k):
                        if evals >= budget:
                            break
                        if not (WIDTH_LIMITS[0] <= wf[pid] * fw <= WIDTH_LIMITS[1]
                                and LENGTH_LIMITS[0] <= lf[pid] * fl <= LENGTH_LIMITS[1]):
                            continue
                        try:
                            cand = reshape(best, pid, rounds)
                        except Exception:  # noqa: BLE001
                            continue
                        s = sc(cand); evals += 1
                        if better(s):
                            wf[pid] *= fw; lf[pid] *= fl
                            take(cand, f"{pid}: {lab}", s)
                            part = next(p for p in best["parts"] if p["id"] == pid)
                            took = True
                            break
                    if not took:
                        break
            if not place:
                continue
            for i, e in enumerate(best["assembly"]):
                if e["part"] != pid or "on" not in e or e.get("applique") or e.get("around"):
                    continue
                for _k in range(3):
                    e = best["assembly"][i]
                    took = False
                    for lab, ne in placement_moves(e, pid in locked, pid in dir_locked, k):
                        if evals >= budget:
                            break
                        cand = copy.deepcopy(best)
                        cand["assembly"][i] = ne
                        s = sc(cand); evals += 1
                        if better(s):
                            take(cand, f"{e.get('name', pid)}: {lab}", s)
                            took = True
                            break
                    if not took:
                        break
        if (len(steps) == n_before and k == 1.0) or evals >= budget:
            break
    sc.close()
    log(f"after {['%.3f' % x for x in s0]} mean {np.mean(s0):.3f} ({evals} builds)")
    return best, {"before": base, "after": s0, "steps": steps, "evals": evals}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.autofit2")
    ap.add_argument("spec"), ap.add_argument("out")
    ap.add_argument("--views", nargs="*", default=[], help="picture:azimuth (without --partmap)")
    ap.add_argument("--partmap", help="part-map folder: its silhouettes and part masks are the concept")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--no-shape", action="store_true")
    ap.add_argument("--no-place", action="store_true")
    a = ap.parse_args(argv)
    views = [(v.rsplit(":", 1)[0], float(v.rsplit(":", 1)[1])) for v in a.views]
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
    best, info = fit(spec, views, a.passes, a.budget, not a.no_shape, not a.no_place,
                     log=lambda m: print(m, flush=True), partmap=a.partmap)
    Path(a.out).write_text(json.dumps(best, indent=1, ensure_ascii=False))
    Path(a.out).with_suffix(".info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    sys.exit(main())
