"""Construction presets: a few keys on a part expand into designer-style rounds and the ear/head constructions that
make a toy cute by construction. Opt-in: a spec without "preset" keys is untouched.

    {"id": "head", "preset": "cute_head", "max": 54}                    # wider-than-tall head, low full cheeks
    {"id": "head", "preset": "cute_head", "max": 54, "oval": true}      # chain-oval start: an even wider head
    {"id": "ear", "preset": "ear", "kind": "round"}                     # bear/quokka ear: a dish, ring in front
    {"id": "ear", "preset": "ear", "kind": "pointed", "max": 16}        # cat/fox/red panda: a cone pressed to a spoon
    {"id": "ear", "preset": "ear", "kind": "long", "length": 10}        # bunny: a long tube pressed to a shallow spoon
    {"id": "ear", "preset": "ear", "kind": "floppy"}                    # dog/calf: a hanging spoon
    {"id": "ear", "preset": "ear", "kind": "lop", "inner": "pink"}      # lop bunny: long soft ear over the head, hanging
    {"id": "ear", "preset": "ear", "kind": "floppy", "hang": true}      # soft dog ear that lies on the head and hangs
    {"id": "ear", "preset": "ear", "kind": "pointed", "inner": "pink"}  # + the inside in pink, shaped like the ear

Expansion happens before anything else (Toy, pattern, library audit), so the written pattern lists the plain rounds
and constructions (`spoon`, `dish`) and the reverse reader rebuilds the same toy without knowing about presets.
Explicit keys on the part win over the preset (e.g. your own "rounds" with "preset": "ear" only adds the
construction). For a `round` ear the assembly entries of that part get the dish placement defaults (stand it on its
rim: `attach: "edge"`, face forward and a little up, its lower rim pressed in ~0.55 x the dish radius) unless they
say otherwise.
"""
from __future__ import annotations
import copy

import numpy as np

PRESET_KEYS = ("preset", "kind", "max", "length", "oval", "crown", "inner", "hang", "cuff", "waist", "hem", "ruffle", "ring", "rows", "rib", "width", "pinch",
               "bodice", "straps", "buttons", "strap_colour", "button_colour", "ease")

# designers' library medians (amikit.library stats ear <kind>): widest round / head's widest round
EAR_MAX_REL = {"round": 0.36, "pointed": 0.31, "long": 0.33, "floppy": 0.35, "lop": 0.38}
# how far each ear construction is pressed (spoon / dish amount)
EAR_PRESS = {"round": ("dish", 0.5), "pointed": ("spoon", 0.35), "long": ("spoon", 0.3), "floppy": ("spoon", 0.35), "lop": ("spoon", 0.35)}
# spoon depth of an ear with a coloured inside: deep enough that the inside sits in a visible hollow
INNER_SPOON = {"pointed": 0.55, "long": 0.45, "floppy": 0.42, "lop": 0.38}
# a soft ear that hangs (bend.drape, toy.py _drape): sewn pointing out from the head's upper side, it arches gently
# off the head and drapes smoothly alongside the cheek without flaring like wings or pinching at the seam
HANG_BEND = {"drape": True, "deg": 90, "over": 3, "relax_mm": 5.5, "toward": [0.12, -1.0, 0.04]}
HANG_DIR = [0.72, -0.68, 0.02]


def _mult(x, k, lo):
    return max(lo, int(round(x / k)) * k)


def head_rounds(M, oval=False):
    """A cute head of widest round M: fast increases to M-12 (a broad crown), the last two increases every other
    round, a short straight band, then slow decreases (every other round, full low cheeks) and a quick close.
    Stuffed, its width / height is ~1.25-1.35 (measured: amikit.cute, test_engine); the visible part above the
    neck ~1.15-1.3, like the cute concepts."""
    M = _mult(M, 6, 36)
    even = max(1, int(round(M / 18)))
    if oval:
        ch = max(4, int(round(M / 9)))
        n0 = 2 * ch
        # chain-oval rounds keep +6 per round; the widest count must stay on that ladder
        top = n0 + 6 * max(2, (M - 12 - n0) // 6)
        M2 = top + 12
        r = (M2 - 12) % 6
        last = r + 6 * max(1, -(-(8 - r) // 6))           # the smallest count >= 8 on the +6 ladder: pull shut
        return [f"ch {ch}", f"inc 6 to {top}", f"inc 6 to {M2} every 2", f"even {even}",
                f"dec 6 to {M2 - 12} every 2", f"dec 6 to {last}"]
    return ["mr 6", f"inc 6 to {M - 12}", f"inc 6 to {M} every 2", f"even {even}", f"dec 6 to {M - 12} every 2",
            "dec 6 to 6"]


def round_crown_rounds(M, w=4.0, h=3.6):
    """A cute head with a round (domed, not flat-topped) crown, for big heads too: the counts follow a sphere of
    the widest round's size from the magic ring (+6 rounds only near the ring, then the increases thin out as the
    sides turn down), one or two straight rounds (fewer for a big head, so it does not get a box-like band), the
    first decreases every other round (full low cheeks), then +6 decreases to close. Opt-in: preset cute_head with
    "crown": "round"."""
    M = _mult(M, 6, 36)
    R = M * w / (2 * np.pi)
    cnt = [6]
    k = 1
    while cnt[-1] < M:
        k += 1
        want = M * np.sin(min(np.pi / 2, k * h / R))
        n = int(round(want / 6.0)) * 6
        n = min(max(n, cnt[-1]), cnt[-1] + 6, M)
        if k > 3 and n == cnt[-1] == cnt[-2] == cnt[-3] and n < M:
            n += 6                                   # never more than two straight rounds before the widest
        cnt.append(n)
        if k > 60:
            break
    even = 1 if M >= 60 else 2
    steps = ["mr 6"] + [str(n) for n in cnt[1:]] + [f"even {even}", f"dec 6 to {M - 12} every 2", "dec 6 to 6"]
    return steps


def ear_rounds(kind, M, length=None):
    if kind == "round":
        M = _mult(M, 6, 18)
        return ["mr 6", f"inc 6 to {M}", "even 1", str(M * 7 // 8), str(M * 3 // 4)]
    if kind == "pointed":
        # Soft rounded-tip almond/triangular ear (fox, cat): starts at mr 6 (never needle-sharp lynx spike),
        # with alternating even rounds in the middle so height matches ~1.05-1.15x spoon-pressed base width.
        M = max(12, 6 + 3 * int(round((M - 6) / 3)))
        steps = ["mr 6"]
        n = 6
        while n + 3 <= M:
            n += 3
            steps.append(str(n))
            if n < M and n in (12, 18, 24):
                steps.append(str(n))
        if n < M:
            steps.append(str(M))
        steps.append("even 1")
        return steps
    if kind == "long":
        M = _mult(M, 6, 12)
        L = int(length or 9)
        k = max(1, M // 6)
        return ["mr 6", f"inc 6 to {M}", f"even {L}", str(M - k), f"even 2", str(M - 2 * k)]
    if kind == "lop":
        # a soft plush lop ear: rounded tip (+3/+4 per round), widest a third down, tapering gently to the seam
        # (default 18 rounds: drapes down to chin/shoulder cleanly without crashing into arms like 26-round wings)
        M = max(14, int(round(M)))
        L = int(length or 18)
        up = [6]
        while up[-1] < M:
            up.append(min(M, up[-1] + (4 if up[-1] < 12 else 3 if up[-1] < M - 3 else 1 if M - up[-1] == 1 else 2)))
        steps = ["mr 6"] + [str(n) for n in up[1:]]
        rest = max(L - len(up), 5)
        flat = max(2, rest // 3)
        steps.append(f"even {flat}")
        n, left = M, rest - flat
        lo = max(9, int(round(M * 0.62)))
        nsteps = max(1, (M - lo) // 2)
        gap = max(1, (left - nsteps) // nsteps)
        while n - 2 >= lo and left > 0:
            n -= 2; steps.append(str(n)); left -= 1
            g = min(gap, left - (1 if n - 2 >= lo else 0))
            if g > 0:
                steps.append(f"even {g}"); left -= g
        return steps
    if kind == "floppy":
        # a dog floppy ear: soft teardrop long enough to drape down past eye level (default 5 even rounds, not 3)
        M = _mult(M, 6, 12)
        L = int(length or 5)
        k = max(1, M // 6)
        return ["mr 6", f"inc 6 to {M}", f"even {L}", str(M - k), "even 1", str(M - 2 * k), "even 1"]
    raise ValueError(f"ear preset: unknown kind {kind!r} (round, pointed, long, floppy)")


def _head_rounds(spec):
    from .rounds import counts
    for p in spec.get("parts", []):
        if p.get("id") == "head" and "rounds" in p:
            return len(counts(p["rounds"]))
    return 24


def _head_max(spec):
    from .rounds import counts
    for p in spec.get("parts", []):
        if p.get("id") == "head" and "rounds" in p:
            return max(counts(p["rounds"]))
    return 48


def beanie_rounds(M, cuff=2):
    """A cozy rounded-dome knit beanie hat (`wear: true`): never a flat pancake plate! Starts mr 6 -> gradual dome
    increases -> 4 straight wall rounds -> ribbed cuff."""
    M = _mult(M, 6, 36)
    top = max(24, M - 12)
    even = 4 if M >= 48 else 3
    steps = ["mr 6", f"inc 6 to {top}", f"inc 6 to {M} every 2", f"even {even}"]
    if int(cuff or 0) > 0:
        steps.append(f"rib {M} x{int(cuff)}")
    return steps


def skirt_rounds(waist=36, hem=72, ruffle=True, length=None):
    """A full flaring bell/pinafore skirt (`around: true`): one snug round at the waist, then +6 every third round
    (the fabric falls ~25 degrees off the body: an A-line bell; every other round stands out like a tutu, +6 every
    round lies flat as a disc), straight rounds, then the hem: a round of shells (5 dc in one stitch, skip, sc)
    makes the thick ruffle. Hem 1.4..1.7 x the waist, but a skirt is `length` rounds long before the ruffle (default
    11: mid-thigh on a standing toy, the legs show below it): a wide waist gets fewer increases, not a longer skirt
    (control run 2026-12-07: a 60-stitch waist grew a 19-round cone that hid the legs)."""
    w = _mult(waist, 6, 24)
    lo, hi = _mult(int(np.ceil(1.4 * w / 6)) * 6, 6, w + 12), _mult(int(1.7 * w), 6, w + 12)
    h = min(max(_mult(hem, 6, 24), lo), max(hi, lo))
    L = max(5, int(length or 11))
    n_inc = max(1, min((h - w) // 6, (L - 2) // 3))
    h = w + 6 * n_inc
    steps = [f"ring {w}", "even 1", f"inc 6 to {h} every 3"]
    used = 2 + 3 * n_inc - 1                   # the ring, its even round, the increase rounds and the evens between
    steps.append(f"even {max(1, L - used)}")
    if ruffle:
        steps.append("shells 5 every 4")
    return steps


def pinafore(p, entry, spec):
    """A pinafore dress, all as crocheted: a chain ring round the body at the waist; the bodice worked UP from it
    (rows that follow the body's own counts + a little ease, so it lies on the chest instead of standing off), the
    skirt worked DOWN from the other side of the chain (skirt_rounds: a bell with a shell ruffle), two flat shoulder
    straps (ch + sc rows) sewn from the top of the bodice in front over the shoulders to the back, and two buttons
    where the straps meet the bodice in front. Returns (bodice part, bodice entry, face items)."""
    from .rounds import counts
    parent = next((q for q in spec.get("parts", []) if q.get("id") == entry.get("on")), None)
    at = entry.get("at", {}) or {}
    R = at.get("round")
    if parent is None or "rounds" not in parent or not isinstance(R, (int, float)):
        raise ValueError(f"part {p.get('id')}: preset pinafore needs its assembly entry on a crocheted body with "
                         f"at.round = the waist round")
    cb = counts(parent["rounds"])
    N = len(cb)
    R = int(round(float(R)))
    R = min(max(R, 2), N - 3)
    ease = int(p.get("ease", 4))
    w = _mult(cb[R - 1] + ease, 6, 24)
    # the body above the waist: bodice rounds follow it (worked up = toward the body's last round when it was worked
    # bottom-up with the neck at the end)
    B = int(p.get("bodice", max(3, min(7, (N - R) // 3))))
    B = max(1, min(B, N - R - 2))
    bod = [f"ring {w}"]
    for k in range(1, B + 1):
        c = cb[min(R - 1 + k, N - 1)] + ease
        bod.append(str(max(12, int(round(c / 2.0)) * 2)))
    pid = p["id"]
    col = p.get("colour", "pink")
    bodice = {"id": f"{pid}_bodice", "name_en": "Pinafore bodice", "name_ru": "Лиф сарафана", "rounds": bod,
              "colour": col, "end": "open", "stuff": "none"}
    b_entry = {"part": f"{pid}_bodice", "on": entry["on"], "at": {"round": R}, "around": True, "dir": [0, 1, 0]}
    if "shift" in entry:
        b_entry["shift"] = entry["shift"]
    face = []
    top = R + B - 0.5
    if p.get("straps", True):
        sh = min(N - 1.5, top + max(3.0, (N - top) * 0.75))
        face.append({"id": f"{pid}_strap", "type": "strap", "on": entry["on"], "mirror": True,
                     "points": [[top, 24], [0.5 * (top + sh), 40], [sh, 68], [sh, 112], [0.5 * (top + sh), 140],
                                [top, 156]],
                     "colour": p.get("strap_colour", col), "thickness_mm": 2.4, "width_mm": 6.5})
    if p.get("buttons", True):
        face.append({"id": f"{pid}_button", "type": "satin", "on": entry["on"], "at": {"round": top - 0.6, "az": 24},
                     "mirror": True, "width_mm": 4.5, "height_mm": 4.5, "shape": "oval",
                     "colour": p.get("button_colour", "white" if col != "white" else "pink")})
    return w, bodice, b_entry, face


def expand(spec):
    """A copy of the spec with every part preset (and standalone `hang: true` draping) turned into plain keys
    (rounds, end, stuff, spoon/dish, flat) and placement defaults on matching assembly entries. Returns the spec
    unchanged (same content) when it uses no presets or standalone hang."""
    if not any(isinstance(p, dict) and ("preset" in p or p.get("hang")) for p in spec.get("parts", [])):
        return spec
    out = copy.deepcopy(spec)
    parts = out["parts"]
    # heads first: ear sizes follow the head
    order = sorted(range(len(parts)), key=lambda i: 0 if parts[i].get("preset") == "cute_head" else 1)
    dish_parts = {}
    hang_parts = set()
    lop_parts = set()
    wing_parts = set()
    worn_parts = set()
    around_parts = set()
    bow_parts = set()
    new_parts, new_entries = [], []
    for i in order:
        p = parts[i]
        kind = p.get("preset")
        if not kind:
            if p.get("hang") and "rounds" in p:
                # standalone `hang: true` on custom-rounds ears: attach drape bend + hanging defaults automatically
                p.setdefault("end", "open")
                p.setdefault("stuff", "light")
                if "spoon" not in p and "dish" not in p:
                    p["spoon"] = 0.38
                hang_parts.add(p["id"])
                if "bend" not in p:
                    from .rounds import expand as _exp
                    b = dict(HANG_BEND); b["at"] = len(_exp(p["rounds"]))
                    b["toward"] = list(HANG_BEND["toward"])
                    p["bend"] = b
                p.pop("hang", None)
            continue
        if kind == "cute_head":
            if p.get("crown") == "round":
                y = out.get("yarn", {})
                p.setdefault("rounds", round_crown_rounds(int(p.get("max", 54)), float(y.get("stitch_mm", 4.0)),
                                                          float(y.get("round_mm", 3.6))))
            else:
                p.setdefault("rounds", head_rounds(int(p.get("max", 54)), bool(p.get("oval"))))
            p.setdefault("stuff", "firm")
        elif kind == "ear":
            ek = p.get("kind", "round")
            M = p.get("max") or EAR_MAX_REL.get(ek, 0.33) * _head_max(out)
            L = p.get("length")
            if ek == "lop":
                # a lop bunny's ear hangs from the crown to the shoulder: ~1.1 x the head's rounds (control run
                # 2026-12-07: 18 rounds on a 30-round head stopped at the cheek and read as stubs / wings)
                # a designer's own length is kept only when longer: guessed lengths (18) stopped at the eyes
                L = int(max(int(L or 0), min(44, max(18, round(1.1 * _head_rounds(out))))))
            p.setdefault("rounds", ear_rounds(ek, float(M), L))
            p.setdefault("end", "open")
            # hanging lop/floppy ears get soft light stuffing (piece.py SPOON_PUFF["light"]) so they have cozy
            # rounded plush thickness instead of razor-thin flat ribbons, while staying soft in toy.py is_soft()
            is_hang = ek == "lop" or (ek in ("long", "floppy") and bool(p.get("hang")))
            p.setdefault("stuff", "light" if is_hang else "none")
            key, amount = EAR_PRESS[ek]
            if "spoon" not in p and "dish" not in p:
                p[key] = amount
            if p.get("inner"):
                # the inside of the ear in its own colour, shaped like the ear (toy.py _inner_mask); a coloured
                # inside reads as a hollow only when the spoon is pressed deeper (blind look 2026-10-07: 0.55)
                p.setdefault("colours", []).insert(0, {"inner": True, "colour": p["inner"]})
                if key == "spoon" and p.get("spoon") == amount:
                    p["spoon"] = INNER_SPOON.get(ek, amount)
            if is_hang:
                hang_parts.add(p["id"])
                if "bend" not in p:
                    from .rounds import expand as _exp
                    b = dict(HANG_BEND); b["at"] = len(_exp(p["rounds"]))
                    b["toward"] = list(HANG_BEND["toward"])
                    if ek == "floppy":
                        b["relax_mm"] = 6.0
                    if ek == "lop" and not p.get("inner"):
                        # half-turned: the broad side shows from the front like the concepts' lop ears, its edge
                        # still lies close to the cheek (0 flares the width out like wings, 1 shows only the edge)
                        b["twist"] = 0.5
                    p["bend"] = b
                if ek == "lop":
                    lop_parts.add(p["id"])
            if p.get("dish"):
                from .rounds import counts
                c = counts(p["rounds"])
                R = (c.index(max(c)) + 1) * float(out.get("yarn", {}).get("round_mm", 3.6))
                dish_parts[p["id"]] = round(0.55 * R, 1)     # half the lower rim sunk into the head, as sewn
        elif kind == "beanie":
            M = int(p.get("max") or (_head_max(out) + 6))
            cuff = int(p.get("cuff", 2))
            p.setdefault("rounds", beanie_rounds(M, cuff=cuff))
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            worn_parts.add(p["id"])
        elif kind in ("skirt", "dress"):
            w = int(p.get("waist", 36))
            h = int(p.get("hem", max(w + 24, 72)))
            p.setdefault("rounds", skirt_rounds(w, h, bool(p.get("ruffle", True)), p.get("length")))
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
        elif kind == "pinafore":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset pinafore has no assembly entry")
            w, bodice, b_entry, face = pinafore(p, entry, out)
            h = int(p.get("hem", int(1.5 * w)))
            p.setdefault("rounds", skirt_rounds(w, h, bool(p.get("ruffle", True)), p.get("length")))
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
            if not any(q.get("id") == bodice["id"] for q in parts):
                new_parts.append(bodice)
                new_entries.append((entry, b_entry))
                existing = {f.get("id") for f in out.get("face", [])}
                out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "bow":
            # a real crocheted plush bow worked flat in turned rows and pinched tightly in the middle
            p.setdefault("flat", {"width_st": max(6, int(p.get("width", 9))), "rows": max(3, int(p.get("rows", 5)))})
            p.setdefault("pinch", float(p.get("pinch", 0.72)))
            bow_parts.add(p["id"])
        elif kind == "collar":
            ring_n = _mult(int(p.get("ring", 36)), 2, 18)
            rows_n = max(1, int(p.get("rows", 3)))
            if p.get("rib", True):
                p.setdefault("rounds", [f"ring {ring_n}", f"rib {ring_n} x{rows_n}"])
            else:
                p.setdefault("rounds", [f"ring {ring_n}", f"even {rows_n}"])
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
        elif kind == "dragon_wing":
            rows_n = max(6, int(p.get("rows", 11)))
            p.setdefault("motif", {"kind": "half_circle", "rows": rows_n,
                                   "edging": {"kind": "point", "every": 4, "length": 5, "where": "curve"}})
            wing_parts.add(p["id"])
        else:
            raise ValueError(f"part {p.get('id')}: unknown preset {kind!r} (cute_head, ear, beanie, skirt, dress, pinafore, collar, dragon_wing, bow)")
        for k in PRESET_KEYS:
            if k == "pinch" and "flat" in p:
                continue
            p.pop(k, None)
    parts.extend(new_parts)
    for after, b_entry in new_entries:
        asm = out["assembly"]
        asm.insert(asm.index(after), b_entry)          # the bodice is listed (and placed) before its skirt
        around_parts.add(b_entry["part"])
    for e in out.get("assembly", []):
        if e.get("part") in hang_parts and not e.get("applique"):
            dv = e.get("dir")
            if isinstance(dv, (list, tuple)) and len(dv) == 3:
                n = float(np.linalg.norm(dv)) or 1.0
                if dv[1] / n > -0.25:
                    # a stale dir from an upright/sideways ear (or a guess): a hanging ear is sewn pointing out and
                    # down from the head; pointing up or straight out it stands off like a wing before it can fall
                    sx = 1.0 if float(dv[0]) >= 0 else -1.0
                    e["dir"] = [sx * HANG_DIR[0], HANG_DIR[1], HANG_DIR[2]]
            e.setdefault("dir", list(HANG_DIR))
            e.setdefault("front", [0, 0.3, 1] if e.get("part") in lop_parts else [0, -1, 0.45])
            e.setdefault("sink", 2.0)
        if e.get("part") in dish_parts and not e.get("applique"):
            e.setdefault("attach", "edge")
            e.setdefault("face", [0.1, 0.25, 1.0])
            e.setdefault("sink", dish_parts[e["part"]])
        if e.get("part") in worn_parts:
            e.setdefault("wear", True)
            e.setdefault("pad", 1.2)
            e.setdefault("dir", [0, -1, 0.08])
        if e.get("part") in around_parts:
            e.setdefault("around", True)
            e.setdefault("dir", [0, -1, 0])
        if e.get("part") in wing_parts:
            e.setdefault("attach", "edge")
            e.setdefault("dir", [0.95, 0.25, -0.20])
            e.setdefault("face", [0.10, 0.15, 0.98])
            e.setdefault("sink", 2.0)
        if e.get("part") in bow_parts:
            e.setdefault("conform", True)
            e.setdefault("lift", 1.0)
    return out
