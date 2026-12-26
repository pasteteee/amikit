"""Posture: a toy with legs stands on them.

Most style classes write the designers' classic *sitting* toy: the body sits on its flat base and the legs stick out
forward from its front. A visitor who picks "my dog" expects it to stand on its paws, so `stand(spec)` re-seats the
hind legs under the body as a generic rule (never per toy):

- it applies to an upright biped toy (not an anatomical quadruped with haunches): the root body worked bottom-up (axis up), legs sewn on that body pointing forward,
  legs shorter than the body (long dangly legs ARE the longleg / jellycat style and stay);
- each leg is sewn on the body's flat base (inside its back-loop round), pointing down and a little out and forward,
  so the legs are the lowest contact and carry the body;
- a leg shorter than its own width gets even rounds until it is ~1.2 widths long (a stub cannot lift a body), and
  is stuffed firm and not flattened (it bears weight).

`clearance(spec)` measures it on the built toy: how far (mm) the lowest leg point is below the body's lowest point.
Everything is crochet: the same rounds plus even rounds, sewn elsewhere; the written pattern says so.
"""
from __future__ import annotations

import copy
import math

from . import custom
from .rounds import counts

LEG_ROLES = ("hind_leg",)
STAND_DIR = (0.15, -1.0, 0.0)   # a standing leg: straight down, a little out to its side
STAND_AZ = 55.0                 # its seam this far round from the front: under the body, not its chin
BASE_SHARE = 0.6                # ... on the base disc at this share of the base's rounds (inside its rim)
MIN_LEN_WIDTHS = 1.2            # a carrying leg is at least this many of its own widths long
MAX_LEG_SHARE = 0.9             # legs longer than this share of the body's rounds dangle by design: left alone


def _root(spec):
    return next((e for e in spec.get("assembly", []) if not e.get("on")), None)


def _upright(entry) -> bool:
    ax = (entry or {}).get("axis") or [0, 1, 0]
    n = math.sqrt(sum(float(a) ** 2 for a in ax)) or 1.0
    return float(ax[1]) / n > 0.8


def _base_rounds(rounds) -> int:
    """Rounds of the flat base: up to the first back-loop round, else up to the first round at the widest count."""
    for i, r in enumerate(rounds):
        if isinstance(r, str) and r.strip().lower().startswith("blo"):
            return max(1, len(counts(rounds[:i])))
    c = counts(rounds)
    return max(1, c.index(max(c)) + 1)


def candidates(spec) -> list[dict]:
    """The leg entries stand() would re-seat (empty: the toy has no sitting legs to stand on)."""
    root = _root(spec)
    if root is None or not _upright(root):
        return []
    body = root["part"]
    bp = next((p for p in spec["parts"] if p["id"] == body), None)
    if bp is None or "rounds" not in bp:
        return []
    if bp.get("stuff") in ("none", None) and bp.get("end") == "open":
        return []                   # an unstuffed open root is an object (a cup, a basket), not a body to carry
    nb = len(counts(bp["rounds"]))
    if "haunch" in custom.roles(spec):
        return []                   # an anatomical quadruped's sitting haunches: its own pose, not a biped's legs
    out = []
    for e in spec.get("assembly", []):
        if e.get("on") != body or custom.role_of(e["part"]) not in LEG_ROLES:
            continue
        p = next((q for q in spec["parts"] if q["id"] == e["part"]), None)
        if p is None or "rounds" not in p:
            continue
        if len(counts(p["rounds"])) > MAX_LEG_SHARE * nb:
            continue
        d = e.get("dir") or [0, 0, 1]
        if float(d[1]) < -0.7:      # already pointing down: standing
            continue
        out.append(e)
    return out


def stand(spec: dict) -> tuple[dict, list[str]]:
    """The toy re-posed to stand on its legs (a copy) and what changed; unchanged when the rule does not apply."""
    new = copy.deepcopy(spec)
    legs = candidates(new)
    if not legs:
        return new, []
    root = _root(new)
    bp = next(p for p in new["parts"] if p["id"] == root["part"])
    base = _base_rounds(bp["rounds"])
    yarn = new.get("yarn") or {}
    st_mm = float(yarn.get("stitch_mm", 3.8))
    rd_mm = float(yarn.get("round_mm", 3.4))
    log = []
    done = set()
    for e in legs:
        p = next(q for q in new["parts"] if q["id"] == e["part"])
        if p["id"] not in done:
            done.add(p["id"])
            c = counts(p["rounds"])
            width = max(c) * st_mm / math.pi
            want = math.ceil(MIN_LEN_WIDTHS * width / rd_mm)
            if len(c) < want:
                p["rounds"] = list(p["rounds"]) + [f"even {want - len(c)}"]
                log.append(f"{p['id']}: +{want - len(c)} even rounds to carry the body")
            p.pop("flatten", None)
            if p.get("stuff") in (None, "none", "light"):
                p["stuff"] = "medium"
        e["at"] = {"round": round(max(1.5, BASE_SHARE * base) * 2) / 2, "az": STAND_AZ}
        e["dir"] = list(STAND_DIR)
        for k in ("front", "seam", "seam_line", "attach", "face", "pinch", "pinch_rounds", "roll"):
            e.pop(k, None)
        if p.get("end") == "open":  # (how deep a sitting leg was pressed in is lost height here)
            e.pop("sink", None)
        log.append(f"{e.get('name', e['part'])}: sewn under the body, standing")
    new.setdefault("starter", {})["pose"] = "stand"
    return new, log


def clearance(spec: dict, parts=None) -> float | None:
    """mm the lowest hind-leg point is below the body's lowest point (> 0: the legs carry the body)."""
    import numpy as np
    from .toy import Toy
    if parts is None:
        parts = Toy(spec).build(ku=3, kv=2)
    root = _root(spec)
    if root is None:
        return None
    legs = {p["id"] for p in spec["parts"] if custom.role_of(p["id"]) in LEG_ROLES}
    ly, by = [], []
    for m in parts:
        nm = str(m.get("name", ""))
        y = float(np.min(m["V"][:, 1]))
        if any(nm == k or nm.startswith(k + "_") or nm.startswith(k + "#") for k in legs):
            ly.append(y)
        elif nm == root["part"] or nm.startswith(root["part"] + "#"):
            by.append(y)
    if not ly or not by:
        return None
    return round(min(by) - min(ly), 1)
