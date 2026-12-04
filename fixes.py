"""Engine checks that catch the mistakes the old templates made on toys, and fix them in crochet terms.

Each check names the cause it fixes (found on the guide fox against its AI picture):

  sack_legs     a standing leg (pointing down) that narrows by over 30 % after its widest round (ch-oval foot, then "dec to half") looks like a
                bag: the decreases are turned into even rounds, so the leg is a straight boot that carries the body
  long_nose     a small closed nose sewn by its end sticks out by its whole length (a stick): the even rounds are
                dropped until it sticks out no more than ~0.7 of its width, and it is sunk by a third of its length
  buried        a side piece (a tail, an arm) placed by direction only can run inside its parent: the share of its
                surface inside the parent is measured on the built toy and its direction turned toward the
                parent's outward normal at the seam until at most `max_inside` of it is buried
  flat_ears     an ear pressed almost flat (spoon < 0.55) shows no cup: deepened to 0.6

    from amikit.fixes import fix_all
    spec2, notes = fix_all(spec)
"""
from __future__ import annotations

import copy
import re

import numpy as np

from .piece import PieceDef
from .formfit import steps_from_counts

LEG = re.compile(r"(^|_)(leg|foot|feet|boot|hind_leg)(_|$)", re.I)
NOSE = re.compile(r"nose", re.I)
SIDE = re.compile(r"tail|arm|wing", re.I)


def _loops(pd):
    return [i + 1 for i, r in enumerate(pd.rounds) if getattr(r, "loop", "both") == "blo"]


def _start(part):
    m = re.match(r"ch\s+(\d+)", str(part["rounds"][0]))
    return ("ch", int(m.group(1))) if m else ("mr", None)


def sack_legs(spec, notes):
    standing = {a["part"] for a in spec["assembly"]
                if "dir" in a and np.asarray(a["dir"], float)[1] / max(np.linalg.norm(a["dir"]), 1e-9) < -0.7}
    for part in spec["parts"]:
        if not LEG.search(part["id"]) or "rounds" not in part or part["id"] not in standing:
            continue
        pd = PieceDef(part["id"], part, spec.get("yarn"))
        c = [int(x) for x in pd.counts]; cm = max(c); i = c.index(cm)
        if min(c[i:]) >= 0.7 * cm:
            continue
        new = c[:i + 1] + [cm] * (len(c) - i - 1)
        st, ch = _start(part)
        steps = steps_from_counts(new, st, ch, blo=_loops(pd))
        steps[0] = part["rounds"][0]
        notes.append(f"sack_legs: {part['id']} narrowed {cm} -> {min(c[i:])} st after its widest round; "
                     f"now a straight boot of {cm} st")
        part["rounds"] = steps


def long_nose(spec, notes):
    ends = {a["part"] for a in spec["assembly"] if a.get("attach") == "end"}
    for part in spec["parts"]:
        if not NOSE.search(part["id"]) or "rounds" not in part or part["id"] not in ends:
            continue
        pd = PieceDef(part["id"], part, spec.get("yarn"))
        L = float(pd.z_t(pd.M) - pd.z_t(0)); W = 2 * pd.max_radius()
        if L <= 1.2 * W:
            continue
        c = [int(x) for x in pd.counts]; cm = max(c)
        new = list(c)
        while len(new) > 3 and sum(1 for x in new if x == cm) > 1:
            j = len(new) - 1 - new[::-1].index(cm); del new[j]
            p2 = dict(part, rounds=steps_from_counts(new, "mr", None)); p2["rounds"][0] = part["rounds"][0]
            if float(PieceDef(part["id"], p2, spec.get("yarn")).z_t(len(new))) <= 0.9 * W:
                break
        steps = steps_from_counts(new, "mr", None); steps[0] = part["rounds"][0]
        part["rounds"] = steps
        for a in spec["assembly"]:
            if a["part"] == part["id"]:
                a["sink"] = max(float(a.get("sink", 0)), round(L / 3, 1))
        notes.append(f"long_nose: {part['id']} stuck out {L:.0f} mm at {W:.0f} mm wide; rounds {c} -> {new}")


def flat_ears(spec, notes):
    for part in spec["parts"]:
        if re.search(r"ear", part["id"], re.I) and 0 < float(part.get("spoon", 0)) < 0.55:
            notes.append(f"flat_ears: {part['id']} spoon {part['spoon']} -> 0.6 (a cupped ear)")
            part["spoon"] = 0.6


def _inside_share(spec, entry_name, parent_name):
    from .toy import Toy
    t = Toy(spec); parts = t.build(ku=2, kv=2)
    V = [p["V"] for p in parts if p["name"] == entry_name or p["name"].startswith(entry_name + "_")]
    par = t.inst.get(parent_name)
    if not V or par is None:
        return None, None, None
    X = np.concatenate(V)
    sd, P, N = par.signed_distance(X)
    inst = next((t.inst[k] for k in t.inst if k == entry_name or k.startswith(entry_name + "_")), None)
    n = None
    if inst is not None:
        _, _, Nn = par.signed_distance(inst.origin[None]); n = Nn[0]
    return float((sd < -4.0).mean()), n, X


def buried(spec, notes, max_inside=0.12):
    for e in spec["assembly"]:
        if not SIDE.search(e["part"]) or e.get("applique") or e.get("attach") == "end" or "dir" not in e:
            continue
        if not e.get("on"):
            continue
        name = e.get("name") or e["part"]
        share, n, _ = _inside_share(spec, name, e["on"])
        if share is None or share <= max_inside or n is None:
            continue
        d0 = np.asarray(e["dir"], float); d0 = d0 / np.linalg.norm(d0)
        if e.get("mirror") and n[0] < 0:
            n = n * np.array([-1, 1, 1])
        best = (share, list(e["dir"]))
        for w in (0.3, 0.6, 1.0, 1.5, 2.5):
            d = d0 + w * n; d = d / np.linalg.norm(d)
            e["dir"] = [round(float(x), 3) for x in d]
            s2, _, _ = _inside_share(spec, name, e["on"])
            if s2 is not None and s2 < best[0]:
                best = (s2, list(e["dir"]))
            if s2 is not None and s2 <= max_inside:
                break
        e["dir"] = best[1]
        notes.append(f"buried: {name} was {share:.0%} inside {e['on']}; dir {np.round(d0, 2).tolist()} -> "
                     f"{best[1]} ({best[0]:.0%} inside)")


def fix_all(spec, checks=("sack_legs", "long_nose", "flat_ears", "buried")):
    sp = copy.deepcopy(spec); notes = []
    for c in checks:
        globals()[c](sp, notes)
    return sp, notes


if __name__ == "__main__":
    import json, sys
    s = json.load(open(sys.argv[1], encoding="utf-8-sig"))
    s2, notes = fix_all(s)
    print("\n".join(notes) or "nothing to fix")
    if len(sys.argv) > 2:
        json.dump(s2, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
