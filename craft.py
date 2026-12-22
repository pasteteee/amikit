"""Real-crochet limits: can a person make this toy the way the pattern says, with the yarn they would buy?

A generated toy can look right and still be a toy nobody makes: six colours on a bee that real patterns knit from
three, two oranges a shop sells as one yarn, twelve small pieces to sew on a "beginner" toy, a 4-stitch tube nobody
can sew on neatly. This module reads a spec (no build, no GL) and answers with numbers:

    from amikit import craft
    rep = craft.check(spec)                   # species and level read from the spec (or passed in)
    rep["level"], rep["yarns"], rep["sewn"], rep["problems"]

    python -m amikit.craft spec.json [more.json ...] [--level 1] [--species bee] [--json]

What it counts (rules: skill/craft.json):
- yarns: the colours of the crocheted fabric (pieces, colour zones, appliques); the face's embroidery thread,
  safety eyes and blush (chalk / thread) are listed apart and do not count. Hardware (a key ring) does not count.
  Two colour names a shop would sell as one yarn (close in colour) are one yarn, and a problem: the pattern asks
  for a yarn the maker does not need.
- core yarns: the yarns of the animal itself (pieces in the "character" layer); a species may limit them
  ("bee": 3 = yellow, black, white wings) and a style may add accessory yarns (`accessory_max`).
- sewn: pieces the maker sews on (every copy of a pair; appliques too). Pieces crocheted in (`join: crochet` or a
  no-sew toy's joined pieces) are not sewn.
- changes: colour changes inside pieces (each zone band starts and ends one).
- tiny: a sewn piece whose widest round has fewer than `tiny_stitches` stitches (too small to sew on neatly).
- level: the lowest level whose limits hold (1 beginner .. 4 advanced); a declared level (`craft.level` in the spec
  or --level) below it is a problem.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

from . import nosew, rounds

DATA = Path(__file__).parent / "skill" / "craft.json"
DEFAULT_HEX = {"black": "#1d1a1a", "white": "#fbf8f2"}


@lru_cache(maxsize=1)
def rules() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


# ---- colour ---------------------------------------------------------------------------------------------------

def _lab(hexc: str) -> tuple[float, float, float]:
    h = hexc.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def delta_e(a: str, b: str) -> float:
    return math.dist(_lab(a), _lab(b))


def _hex(spec: dict, name: str) -> str | None:
    c = (spec.get("colours") or {}).get(name)
    if c is None:
        c = DEFAULT_HEX.get(name)
    return c if isinstance(c, str) and c.startswith("#") else None


def _colour_refs(node, names: set[str], out: set[str]) -> None:
    """Every colour name used anywhere inside a part (its colour, zones, motif edging, spots...)."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, str) and ("colour" in k or k in ("inner", "tip", "sock", "stripe")) and v in names:
                out.add(v)
            else:
                _colour_refs(v, names, out)
    elif isinstance(node, list):
        for v in node:
            _colour_refs(v, names, out)


def merge_yarns(spec: dict, used: list[str], close: float) -> tuple[list[list[str]], list[str]]:
    """Group colour names a shop would sell as one yarn (delta E below `close`). -> groups, problems."""
    groups: list[list[str]] = []
    for n in used:
        h = _hex(spec, n)
        for g in groups:
            gh = _hex(spec, g[0])
            if h and gh and delta_e(h, gh) < close:
                g.append(n)
                break
        else:
            groups.append([n])
    probs = [f"one yarn under {len(g)} names: {', '.join(g)} ({', '.join(_hex(spec, x) or '?' for x in g)})"
             for g in groups if len(g) > 1]
    return groups, probs


# ---- pieces ---------------------------------------------------------------------------------------------------

def _is_hardware(pid: str, part: dict, spec: dict) -> bool:
    words = rules()["hardware_words"]
    pl = pid.lower()
    return part.get("hardware") is True or any(w in pl for w in words) or part.get("colour") in ("metal",)


def _widest(part: dict) -> int | None:
    st = part.get("rounds")
    if not st or any(k in part for k in ("cord", "motif", "flat")):
        return None
    if not re.match(r"\s*(mr|magic ring)\b", str(st[0]).lower()):
        return None  # chains, rows and loops are not small balls to sew on
    try:
        return max(rounds.counts(st))
    except Exception:  # an unreadable step is the build's problem, not ours
        return None


def _joined(spec: dict, entry: dict, parts: dict, mirrored: set[str]) -> bool:
    if entry.get("join") == "crochet":
        return True
    if entry.get("join") == "sew" or spec.get("construction") != "nosew":
        return False
    pid = entry.get("part", "")
    part = parts.get(pid, {})
    parent = parts.get(entry.get("on", ""))
    return nosew.wants_join(pid) and nosew.structural(entry, part, parent, mirrored) is None


def _layer(part: dict, pid: str) -> str:
    if part.get("layer"):
        return part["layer"]
    acc = rules()["accessory_words"]
    return "accessory" if any(w in pid.lower() for w in acc) else "character"


# ---- the check ------------------------------------------------------------------------------------------------

def level_of(sewn: int, yarns: int, changes: int, tiny: int) -> int:
    for lv in sorted(rules()["levels"], key=int):
        lim = rules()["levels"][lv]
        if sewn <= lim["sewn_max"] and yarns <= lim["yarns_max"] and changes <= lim["changes_max"] \
                and tiny <= lim.get("tiny_max", 99):
            return int(lv)
    return 4


def check(spec: dict, species: str | None = None, level: int | None = None) -> dict:
    R = rules()
    meta = spec.get("craft") or {}
    species = (species or meta.get("species") or spec.get("subject") or "").strip().lower() or None
    level = level or meta.get("level")
    names = set(spec.get("colours") or {}) | set(DEFAULT_HEX)
    parts = {p["id"]: p for p in spec.get("parts", [])}

    # how many copies of each part, which are sewn
    copies: dict[str, int] = {}
    sewn_copies: dict[str, int] = {}
    mirrored = {a["part"] for a in spec.get("assembly", []) if a.get("mirror")}
    mirrored |= {a.get("name") for a in spec.get("assembly", []) if a.get("mirror") and a.get("name")}
    joined: list[str] = []
    for i, a in enumerate(spec.get("assembly", [])):
        pid = a.get("part")
        n = 2 if a.get("mirror") else 1
        copies[pid] = copies.get(pid, 0) + n
        if i == 0 or "on" not in a or _is_hardware(pid, parts.get(pid, {}), spec):
            continue
        if _joined(spec, a, parts, mirrored):
            joined.append(pid)
            continue
        sewn_copies[pid] = sewn_copies.get(pid, 0) + n

    # yarns: character vs accessory, hardware apart
    core, acc = set(), set()
    changes = 0
    tiny: list[str] = []
    for pid, p in parts.items():
        if _is_hardware(pid, p, spec) or copies.get(pid, 0) == 0:
            continue
        used: set[str] = set()
        _colour_refs(p, names, used)
        if _layer(p, pid) != "character":
            acc.update(used)
        else:   # an outfit worked into the body (overalls as colour bands) is still clothes, not the animal
            acc.update(n for n in used if _outfit_colour(n))
            core.update(n for n in used if not _outfit_colour(n))
        bands = len(p.get("colours") or [])
        changes += 2 * bands * copies[pid]
        w = _widest(p)
        if w is not None and w < R["tiny_stitches"] and sewn_copies.get(pid):
            tiny.append(f"{pid} ({w} st)")
    face_thread, face_other = set(), set()
    for f in spec.get("face", []):
        c = f.get("colour")
        if f.get("type") in ("safety_eye",):
            face_other.add(f"safety eyes {f.get('size_mm', '?')} mm")
        elif f.get("type") == "blush":
            face_other.add("blush")
        elif c:
            face_thread.add(c)

    close = R["same_yarn_delta_e"]
    all_groups, dup_probs = merge_yarns(spec, sorted(core | acc), close)
    core_groups, _ = merge_yarns(spec, sorted(core), close)
    acc_only = [g for g in all_groups if not any(n in core for n in g)]
    yarns = len(all_groups)
    sewn = sum(sewn_copies.values())
    lv = level_of(sewn, yarns, changes, len(tiny))

    problems = list(dup_probs)
    sp = (R["species"].get(species) or {}) if species else {}
    if sp.get("core_max") is not None and len(core_groups) > sp["core_max"]:
        problems.append(f"{species}: {len(core_groups)} yarns on the animal, real patterns use {sp['core_max']}"
                        f" ({', '.join(sp.get('palette', []))})")
    acc_max = meta.get("accessory_max", R["accessory_max"])
    if len(acc_only) > acc_max:
        problems.append(f"{len(acc_only)} extra yarns only for accessories (at most {acc_max})")
    if tiny:
        problems.append(f"too small to sew on neatly (< {R['tiny_stitches']} st): {', '.join(tiny)}")
    if level and lv > int(level):
        lim = R["levels"][str(level)]
        why = []
        if sewn > lim["sewn_max"]:
            why.append(f"{sewn} pieces to sew (≤ {lim['sewn_max']})")
        if yarns > lim["yarns_max"]:
            why.append(f"{yarns} yarns (≤ {lim['yarns_max']})")
        if changes > lim["changes_max"]:
            why.append(f"{changes} colour changes (≤ {lim['changes_max']})")
        if len(tiny) > lim.get("tiny_max", 99):
            why.append(f"{len(tiny)} tiny pieces")
        problems.append(f"declared {R['levels'][str(level)]['name']} but it is "
                        f"{R['levels'][str(lv)]['name']}: {'; '.join(why)}")
    return {
        "name": spec.get("name"), "species": species, "level": lv, "level_name": R["levels"][str(lv)]["name"],
        "declared_level": int(level) if level else None,
        "yarns": yarns, "yarn_groups": all_groups, "core_yarns": len(core_groups), "accessory_yarns": len(acc_only),
        "thread": sorted(face_thread), "notions": sorted(face_other),
        "pieces": sum(copies.get(p, 0) for p in parts if not _is_hardware(p, parts[p], spec)),
        "sewn": sewn, "sewn_by_part": sewn_copies, "crocheted_in": joined, "changes": changes, "tiny": tiny,
        "problems": problems, "ok": not problems,
    }


# ---- simplify: make the toy buyable -------------------------------------------------------------------------

def _rename(node, old: str, new: str):
    if isinstance(node, dict):
        for k, v in list(node.items()):
            if isinstance(v, str) and v == old and ("colour" in k or k in ("inner", "tip", "sock", "stripe")):
                node[k] = new
            else:
                _rename(v, old, new)
    elif isinstance(node, list):
        for v in node:
            _rename(v, old, new)


def _merge(spec: dict, old: str, new: str, log: list[str], why: str) -> None:
    for p in spec.get("parts", []):
        _rename(p, old, new)
    log.append(f"{old} -> {new} ({why})")


def simplify(spec: dict, species: str | None = None) -> tuple[dict, list[str]]:
    """The same toy with the yarns a maker would buy: duplicate names merged into one yarn, the animal's yarns cut
    to its species limit (the closest pair merged first), accessory-only yarns beyond the limit recoloured to the
    nearest yarn already used. Pieces, rounds and the face are untouched. -> (new spec, what changed)."""
    import copy
    spec = copy.deepcopy(spec)
    log: list[str] = []
    R = rules()
    _cheeks_to_blush(spec, log)
    for _ in range(50):
        rep = check(spec, species)
        dup = next((g for g in rep["yarn_groups"] if len(g) > 1), None)
        if dup:
            for n in dup[1:]:
                _merge(spec, n, dup[0], log, "same yarn")
            continue
        sp = R["species"].get(rep["species"] or "", {})
        if sp.get("core_max") and rep["core_yarns"] > sp["core_max"]:
            names = sorted({n for g in rep["yarn_groups"] for n in g if n in _core_names(spec)})
            a, b = min(((x, y) for i, x in enumerate(names) for y in names[i + 1:]
                        if _hex(spec, x) and _hex(spec, y)),
                       key=lambda xy: delta_e(_hex(spec, xy[0]), _hex(spec, xy[1])))
            keep, drop = (a, b) if _uses(spec, a) >= _uses(spec, b) else (b, a)
            _merge(spec, drop, keep, log, f"{rep['species']} keeps {sp['core_max']} yarns")
            continue
        acc_max = (spec.get("craft") or {}).get("accessory_max", R["accessory_max"])
        if rep["accessory_yarns"] > acc_max:
            core = _core_names(spec)
            extra = [g[0] for g in rep["yarn_groups"] if not any(n in core for n in g)]
            # keep the accessory colours used most, recolour the rest to the nearest yarn kept
            extra.sort(key=lambda n: -_uses(spec, n))
            drop = extra[acc_max]
            kept = [g[0] for g in rep["yarn_groups"] if g[0] != drop]
            near = min((k for k in kept if _hex(spec, k)), key=lambda k: delta_e(_hex(spec, k), _hex(spec, drop)))
            _merge(spec, drop, near, log, "accessory yarn limit")
            continue
        break
    return spec, log


def _cheeks_to_blush(spec: dict, log: list[str]) -> None:
    """Crocheted cheek circles cost a yarn; real patterns brush blush on or skip them."""
    parts = {p["id"]: p for p in spec.get("parts", [])}
    for a in list(spec.get("assembly", [])):
        pid = a.get("part", "")
        if not a.get("applique") or not any(w in pid.lower() for w in ("cheek", "blush")):
            continue
        part = parts.get(pid, {})
        spec["assembly"].remove(a)
        if not any(x.get("part") == pid for x in spec["assembly"]):
            spec["parts"] = [p for p in spec["parts"] if p["id"] != pid]
        colour = part.get("colour", "blush")
        if colour not in (spec.get("colours") or {}):
            spec.setdefault("colours", {})[colour] = "#ff9eb5"
        spec.setdefault("face", []).append({"type": "blush", "on": a.get("on"), "at": a.get("at"), "size_mm": 9,
                                            "colour": colour, "mirror": bool(a.get("mirror")), "strength": 0.6,
                                            "id": f"{pid}_blush"})
        log.append(f"{pid}: crocheted cheeks -> blush")


def _core_names(spec: dict) -> set[str]:
    names = set(spec.get("colours") or {}) | set(DEFAULT_HEX)
    out: set[str] = set()
    for p in spec.get("parts", []):
        if _layer(p, p["id"]) == "character" and not _is_hardware(p["id"], p, spec):
            _colour_refs(p, names, out)
    return {n for n in out if not _outfit_colour(n)}


def _outfit_colour(name: str) -> bool:
    """A yarn named for clothes or a prop (garment, scarf, hat ...), even where it is a band on the body."""
    return any(w in name.lower() for w in rules()["accessory_words"])


def _uses(spec: dict, name: str) -> int:
    """How much of the toy a colour covers, roughly: a piece's main colour counts 10, a zone or detail 1."""
    main = sum(10 for p in spec.get("parts", []) if p.get("colour") == name)
    return main + json.dumps(spec.get("parts", [])).count(f'"{name}"')


def summary(rep: dict) -> str:
    head = (f"{rep['name']}: {rep['level_name']} · {rep['yarns']} yarns ({rep['core_yarns']} animal + "
            f"{rep['accessory_yarns']} accessory) · {rep['sewn']} to sew · {rep['changes']} colour changes")
    return head + "".join(f"\n  ! {p}" for p in rep["problems"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m amikit.craft", description=__doc__.split("\n")[0])
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--level", type=int)
    ap.add_argument("--species")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--simplify", metavar="OUT_DIR", help="write each spec with the yarns a maker would buy")
    a = ap.parse_args(argv)
    bad = 0
    reps = []
    for s in a.specs:
        spec = json.loads(Path(s).read_text(encoding="utf-8"))
        if a.simplify:
            spec, log = simplify(spec, a.species)
            out = Path(a.simplify) / Path(s).name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding="utf-8")
            if not a.json:
                print(f"{out}: " + ("; ".join(log) or "unchanged"))
        rep = check(spec, a.species, a.level)
        reps.append(rep)
        bad += not rep["ok"]
        if not a.json:
            print(summary(rep))
    if a.json:
        print(json.dumps(reps, indent=1, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
