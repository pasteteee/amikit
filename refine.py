"""Refine mode: start from a good engine model (the published spec) and nudge only where the pictures agree.

Keeps every part, its rounds, the face and the colours. Tries small changes of placement and direction (where a
piece sits on its parent: round +-1, az +-8 deg; its direction turned +-10 deg; how deep it is pressed in +-3 mm),
one at a time, greedily, and keeps a change only if the silhouette agrees better with the AI views from all the given
sides (mean IoU, and no single view worse by more than 0.01). No part is re-shaped, so the result is never further
from the baseline than a few small placement nudges, and never worse on the check than the baseline.

    python -m amikit.refine baseline.json out.json --views fox-34.jpg:33 fox-side.jpg:80 fox-back.jpg:170 [--passes 2]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .viewcheck import _fg_ai, _place, _xc_top


def _rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class Scorer:
    def __init__(self, views, size=360):
        from .render import Renderer
        self.r = Renderer(size=size, ssaa=1)
        self.views = []
        for path, az in views:
            ai = Image.open(path).convert("RGB")
            ai = ai.resize((360, int(360 * ai.height / ai.width)))
            ma = _fg_ai(ai)
            ys, xs = np.where(ma)
            self.views.append((float(az), ma, (xs.min(), ys.min(), xs.max(), ys.max())))

    def __call__(self, spec):
        from .toy import Toy
        try:
            toy = Toy(spec)
            self.r.set_scene(toy.build(ku=2, kv=2), ao_dirs=4)
        except Exception:
            return None
        out = []
        for az, ma, box in self.views:
            im = self.r.render(az, 3.0, fov=16, transparent=True)
            src = np.asarray(im)[..., 3] > 128
            mb = _place(src, box, ma.shape, _xc_top(src), _xc_top(ma))
            out.append(float((ma & mb).sum() / max((ma | mb).sum(), 1)))
        return out

    def close(self):
        self.r.release()


def _moves(e):
    """Small changes of one assembly entry (a list of (label, new entry))."""
    mv = []
    at = e.get("at") or {}
    if isinstance(at.get("round"), (int, float)):
        for d in (-1.0, 1.0):
            mv.append((f"round {d:+g}", dict(e, at=dict(at, round=round(float(at["round"]) + d, 2)))))
    if "az" in at and isinstance(at.get("az"), (int, float)):
        for d in (-8.0, 8.0):
            mv.append((f"az {d:+g}", dict(e, at=dict(at, az=round(float(at["az"]) + d, 2)))))
    if e.get("dir") is not None:
        dv = np.asarray(e["dir"], float)
        for ax_name, ax in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
            if abs(np.dot(dv / np.linalg.norm(dv), ax)) > 0.97:
                continue
            for d in (-10.0, 10.0):
                nd = _rot(ax, d) @ dv
                mv.append((f"dir {ax_name}{d:+g}", dict(e, dir=[round(float(x), 4) for x in nd])))
    if isinstance(e.get("sink"), (int, float)):
        for d in (-3.0, 3.0):
            mv.append((f"sink {d:+g}", dict(e, sink=round(max(0.0, float(e["sink"]) + d), 2))))
    return mv


def refine(spec, views, passes=2, log=print):
    sc = Scorer(views)
    best = copy.deepcopy(spec)
    s0 = sc(best)
    base = list(s0)
    log(f"baseline {['%.3f' % x for x in s0]} mean {np.mean(s0):.3f}")
    changes = []
    for ps in range(passes):
        improved = False
        for i in range(len(best["assembly"])):
            e = best["assembly"][i]
            if "on" not in e or e.get("applique") or e.get("around"):
                continue
            for _ in range(4):                       # a few accepted steps per entry, moves from the current entry
                e = best["assembly"][i]
                took = False
                for label, ne in _moves(e):
                    cand = copy.deepcopy(best)
                    cand["assembly"][i] = ne
                    s = sc(cand)
                    if s is None:
                        continue
                    if np.mean(s) > np.mean(s0) + 0.002 and min(np.array(s) - np.array(base)) > -0.01:
                        best, s0 = cand, s
                        changes.append(f"{e.get('name', e['part'])}: {label}")
                        log(f"  {e.get('name', e['part'])}: {label} -> {['%.3f' % x for x in s]} mean {np.mean(s):.3f}")
                        improved = took = True
                        break
                if not took:
                    break
        if not improved:
            break
    sc.close()
    return best, base, s0, changes


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.refine")
    ap.add_argument("baseline"); ap.add_argument("out")
    ap.add_argument("--views", nargs="+", required=True)
    ap.add_argument("--passes", type=int, default=2)
    a = ap.parse_args(argv)
    views = [(v.rsplit(":", 1)[0], float(v.rsplit(":", 1)[1])) for v in a.views]
    spec = json.loads(Path(a.baseline).read_text(encoding="utf-8-sig"))
    best, base, s, changes = refine(spec, views, a.passes)
    best.setdefault("notes", "")
    Path(a.out).write_text(json.dumps(best, indent=1, ensure_ascii=False))
    print("baseline", ["%.3f" % x for x in base], "-> refined", ["%.3f" % x for x in s])
    print("changes:", changes)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------------------------------------------
# shape transplant: one part's rounds from its measured profile, at the baseline part's size

def _height_frac(pdef):
    z = pdef.zb - pdef.zb[0]
    return z / max(float(z[-1]), 1e-9)


def _remap_round(r, f_old, f_new):
    """A round position on the old piece -> the round at the same fraction of its height on the new one."""
    if not isinstance(r, (int, float)):
        return r
    k = np.arange(len(f_old), dtype=float)              # boundary index; round r spans boundaries r-1 .. r
    fr = float(np.interp(float(r), k, f_old))
    return round(float(np.interp(fr, f_new, np.arange(len(f_new), dtype=float))), 2)


def toy_scale(spec, sf):
    """mm of the baseline toy per mm of the measured one: built height / measured height."""
    from .toy import Toy
    V = np.concatenate([p["V"] for p in Toy(spec).build(ku=1, kv=1)])
    return float(V[:, 1].max() - V[:, 1].min()) / float(sf.get("height_mm", 200.0))


def transplant(spec, sf, base_id, sf_id, yarn=None, scale=None, keep=("colour", "colours", "stuff", "name_ru", "name_en", "id",
                                                       "end", "notes")):
    """Replace the rounds of spec part `base_id` with rounds fitted to shapefit part `sf_id`, scaled so its widest
    round is the baseline part's; every round reference to the part (its colour zones, face items, pieces sewn on
    it) moves to the same fraction of its height."""
    from .piece import PieceDef
    from .formfit import fit, ellipse_perimeter
    from .shapefit_build import _form
    spec = copy.deepcopy(spec)
    y = spec.get("yarn") or yarn
    part = next(p for p in spec["parts"] if p["id"] == base_id)
    old = PieceDef(base_id, part, y)
    sp = next(p for p in sf["parts"] if p["id"] == sf_id)
    form = _form(sp)
    prof = np.asarray(form["profile"], float)
    if scale is None:
        R_sf = float((ellipse_perimeter(prof[:, 1], prof[:, 2]) / (2 * np.pi)).max())
        R_old = float(old.rb.max() + old.oval / np.pi)
        k = R_old / max(R_sf, 1e-6)
    else:
        k = float(scale)
    prof[:, :] *= k
    form["profile"] = prof.round(2).tolist()
    if form.get("thickness_mm"):
        form["thickness_mm"] = float(form["thickness_mm"]) * k
    form["end"] = "closed" if old.closed else "open"
    form["stuff"] = part.get("stuff", form.get("stuff", "firm"))
    fitted, rep = fit(form, y)
    fitted.pop("_roll", None)
    new_part = {k_: v for k_, v in part.items() if k_ in keep}
    for k_, v in fitted.items():
        if k_ not in keep:
            new_part[k_] = v
    new = PieceDef(base_id, new_part, y)
    f_old, f_new = _height_frac(old), _height_frac(new)
    rm = lambda r: _remap_round(r, f_old, f_new)
    for z in new_part.get("colours", []):
        if "rounds" in z and isinstance(z["rounds"], list):
            z["rounds"] = [rm(r) for r in z["rounds"]]
        if "from" in z:
            z["from"] = rm(z["from"])
        if "ellipse" in z and "center" in z["ellipse"]:
            z["ellipse"]["center"][0] = rm(z["ellipse"]["center"][0])
        if "shape" in z:
            z["shape"] = [[rm(a), b] for a, b in z["shape"]]
    spec["parts"] = [new_part if p["id"] == base_id else p for p in spec["parts"]]
    for f in spec.get("face", []):
        if f.get("on") == base_id:
            if isinstance(f.get("at"), dict):
                f["at"]["round"] = rm(f["at"].get("round"))
            if f.get("points"):
                f["points"] = [[rm(a), b] for a, b in f["points"]]
    for e in spec.get("assembly", []):
        if e.get("on") == base_id and isinstance(e.get("at"), dict):
            e["at"]["round"] = rm(e["at"].get("round"))
    return spec, rep, k
