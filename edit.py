"""Edits of a toy spec: the one interface shared by an LLM (text request -> ops) and the visual editor.

An edit is a list of operations applied to a copy of the spec; the result is validated by building the toy
(stitch arithmetic, placement). Nothing is applied when any op or the validation fails.

Paths are dotted, and list items are addressed by their id, not their index:
    parts.<part id>.<field>            e.g. parts.head.rounds, parts.ear.flatten, parts.body.colours
    assembly.<entry name>.<field>      entry name = "name" if given, else its part id: assembly.arm.dir
    face.<item id>.<field>             face items get ids ("eye", "nose", "mouth", ...); index works too
    colours.<colour name>              colours.brown = "#9c5428"
    yarn.<field>                       yarn.stitch_mm
    title, name

Operations:
    {"op": "set",    "path": "assembly.ear.at.az", "value": 70}
    {"op": "add",    "path": "parts" | "assembly" | "face", "value": {...}}       append an item
    {"op": "remove", "path": "parts.tail"}            removes the part and every entry/face item using it
    {"op": "scale_part", "part": "head", "factor": 1.15}   re-grows a piece to ~factor x width (keeps its shape:
                                                           increase/decrease runs and even rounds rescaled)
    {"op": "recolour", "from": "brown", "to": "#7a7a7a"}

Customisation ops (a pet's look in words; amikit/custom.py has the full reference):
    {"op": "colour", "target": "all"|"coat"|"ears"|"tail"|"legs"|"muzzle"|"nose"|"eyes"|<part>, "colour": "#6b4a2f"}
    {"op": "spot", "near": "eye_L", "place": "under", "colour": "#3a2a20"}       a spot under the toy's left eye
    {"op": "spot", "on": "body", "where": "back", "colour": "black", "size_mm": [30, 24]}
    {"op": "marking", "kind": "blaze"|"mask"|"eye_patch"|"eyebrows"|"tan_points"|"socks"|"tail_tip"|"ear_tips"|
                      "chest"|"belly"|"saddle"|"spots"|"stripes"|"muzzle"|"inner_ears"|"half_face"|"collar"|
                      "points"|"calico"|"bicolor"|"van", "colour": C}    "amount": 0 takes a blaze, chest, belly, saddle,
                                                                         tail_tip, ear_tips or socks off (no colour)
    {"op": "marking", "kind": "tiger"|"giraffe"|"fawn"|"monkey"|"raccoon"|"red_panda"|"otter"|"wolf"|"koala"|"panda"|"sloth",
                      "colour": C}                                          the whole face of a wild animal          (wild.py)
    {"op": "marking", "kind": "bib"|"cap"|"cheek_patch"|"wrinkles", "colour": C}                       (coats.py)
    {"op": "marking", "kind": "merle"|"brindle"|"roan"|"leopard"|"cheetah", "colour": C, "amount": 0.5}
    {"op": "marking", "kind": "tortie", "colours": [C, C]}           a breed's coat pattern, worked as a maker would
    {"op": "coat", "kind": "brushed"|"boucle"|"silky", "amount": 0.8}   brushed halo / boucle curls / long silky coat
    {"op": "ears", "kind": "pointed"|"upright"|"round"|"floppy"|"long"|"folded"|"pendant"|"side"|"fan"|"cup"|"none",
                   "size": 1.1, "inner": "pink"}                                        upright = a French bulldog's
    {"op": "tail", "kind": "curled"|"straight"|"up"|"stub"|"long"|"bushy"|"tuft", "length": 1.2, "add": true}
    {"op": "animal", "kind": "horse"|"unicorn"|"sheep"|"goat"|"cow"|"pig"|"guinea_pig"|"hamster"}   another animal (farm.py)
    {"op": "shape", "target": "legs", "length": 0.8}          size / length / width factors
    {"op": "eyes", "size": 1.2, "colour": "amber"}   {"op": "nose", "colour": "pink"}
    {"op": "hold", "kind": "heart"|"ball"|"strawberry"|"carrot"|"mushroom"|"acorn"|"fish"|"coffee"|"sign"|"knife"}     held.py
"""
from __future__ import annotations
import copy
import json
import re


class EditError(ValueError):
    pass


# customisation ops in the words of a pet's owner (amikit/custom.py): colour, spot, marking, ears, tail, shape,
# eyes, nose, muzzle, coat, and those of the modules named beside them
CUSTOM_OPS = ("colour", "spot", "marking", "ears", "tail", "shape", "eyes", "nose", "muzzle", "coat",
              "beak", "bird", "crest", "comb", "wattle", "tufts", "eye_discs",   # birds.py
              "fish",                                                            # fish.py
              "shell", "spines", "frill", "horns", "snout",                      # reptiles.py
              "smile", "eye_bumps", "gills", "tentacles", "ghost", "spout", "dragon_wings",      # creatures.py
              "hold")                                                            # held.py


def _ensure_ids(spec):
    seen = set()
    for i, f in enumerate(spec.get("face", [])):
        if "id" not in f:
            base = {"safety_eye": "eye", "eye": "eye", "safety_nose": "nose", "satin": "nose",
                    "stitch": "line", "blush": "blush", "felt": "felt"}.get(f.get("type"), f.get("type", "item"))
            k, j = base, 2
            while k in seen:
                k = f"{base}{j}"; j += 1
            f["id"] = k
        seen.add(f["id"])
    return spec


def _find(lst, key, attrs):
    for a in attrs:                      # attribute order is priority: an entry's name before its part id
        for i, it in enumerate(lst):
            if str(it.get(a)) == key:
                return i
    if key.isdigit() and int(key) < len(lst):
        return int(key)
    raise EditError(f"no item {key!r}")


def _resolve(spec, path):
    """Return (container, key) for a dotted path."""
    parts = path.split(".")
    head = parts[0]
    if head in ("parts", "assembly", "face"):
        lst = spec.setdefault(head, [])
        if len(parts) == 1:
            return spec, head
        attrs = {"parts": ["id"], "assembly": ["name", "part"], "face": ["id"]}[head]
        obj = lst[_find(lst, parts[1], attrs)]
        if len(parts) == 2:
            return lst, _find(lst, parts[1], attrs)
        rest = parts[2:]
    else:
        obj, rest = spec, parts
    for k in rest[:-1]:
        if isinstance(obj, list):
            obj = obj[int(k)]
        else:
            obj = obj.setdefault(k, {})
    last = rest[-1]
    if isinstance(obj, list):
        last = int(last)
    return obj, last


def scale_steps(steps, factor):
    """Scale a piece to ~factor x its width and length while keeping its shape (the same profile of increases,
    straight rounds and decreases), written again as designer-style steps."""
    import numpy as np
    from .rounds import expand
    from .library import resize_ball, synthesize, counts_to_steps
    ball = resize_ball(steps, factor, factor)
    if ball:
        return ball
    rounds = expand(steps)
    c = [r.n for r in rounds]
    if len(c) == 1 and rounds[0].start == "mr":
        # one ring, the lining of a small ear: fewer or more stitches in it. As two rounds it was twice as wide when made smaller
        n = max(4, int(round(c[0] * factor)))
        return [f"mr {n}"] if n <= 9 else [f"mr {int(round(n / 2))}", str(2 * int(round(n / 2)))]
    if rounds[0].start == "ch":
        # chain ovals: scale the chain and keep +inc steps around the turns
        ch = max(3, int(round(rounds[0].chain * factor)))
        n0 = 2 * ch
        prof = np.array(c, float) / max(c)
        n_new = max(2, int(round(len(c) * factor)))
        M = max(n0, int(round(max(c) * factor / 6.0)) * 6 + (n0 % 6))
        new = synthesize(prof, n_new, M, start=n0, step=6)
        out = [f"ch {ch}"] + counts_to_steps(new)[1:]
    else:
        start = c[0]
        incs = [b - a for a, b in zip(c, c[1:]) if b > a]
        step = int(np.median(incs)) if incs else start
        prof = np.array(c, float) / max(c)
        n_new = max(2, int(round(len(c) * factor)))
        # the widest round must be reachable from the start in whole steps (a 5-stitch ring growing by 3 reaches
        # 8, 11, 14 - never 12): an unreachable width made synthesize pad the piece with straight rounds, a small
        # ear scaled x0.8 came out 16 rounds long
        step = max(2, step)
        M = start + max(1, int(round((max(c) * factor - start) / step))) * step
        new = synthesize(prof, n_new, M, start=start, step=step)
        out = counts_to_steps(new)
    expand(out)
    return out


def _reset_stale_placement(new, ops):
    """A part turned into a hanging ear by this edit (`preset`/`kind`/`hang` set) gets its assembly entries' old
    `dir`/`front` dropped, so the hanging defaults (presets.HANG_DIR) apply instead of an upright ear's direction
    that keeps it standing out like a wing. A `dir`/`front` set by the same edit is kept."""
    from .presets import HANG_DIR
    changed, explicit = set(), set()
    for op in ops:
        path = op.get("path", "") or ""
        segs = path.split(".")
        if op.get("op") == "set" and len(segs) == 3 and segs[0] == "parts" and segs[2] in ("preset", "kind", "hang"):
            changed.add(segs[1])
        elif op.get("op") == "set" and len(segs) == 2 and segs[0] == "parts" and isinstance(op.get("value"), dict)                 and ("preset" in op["value"] or op["value"].get("hang")):
            changed.add(segs[1])
        if len(segs) == 3 and segs[0] == "assembly" and segs[2] in ("dir", "front"):
            explicit.add((segs[1], segs[2]))
    for pid in changed:
        part = next((p for p in new.get("parts", []) if p.get("id") == pid), None)
        if part is None:
            continue
        hanging = bool(part.get("hang")) or part.get("kind") == "lop"
        if not hanging:
            continue
        for e in new.get("assembly", []):
            if e.get("part") != pid or e.get("applique"):
                continue
            name = e.get("name", e.get("part"))
            for k in ("dir", "front"):
                if (name, k) not in explicit and (pid, k) not in explicit:
                    e.pop(k, None)


def apply(spec, ops, validate=True):
    """Apply ops to a copy of spec. Returns (new_spec, report). Raises EditError on failure."""
    new = _ensure_ids(copy.deepcopy(spec))
    log = []
    for op in ops:
        kind = op.get("op")
        try:
            if kind == "set":
                obj, key = _resolve(new, op["path"])
                obj[key] = op["value"]
                # Setting a preset on an existing part via edit_toy must replace stale geometry from the previous
                # rounds/motif/flat so presets.expand() actually generates the new construction.
                if op["path"].startswith("parts."):
                    segs = op["path"].split(".")
                    if len(segs) == 3 and segs[2] == "preset" and isinstance(obj, dict):
                        for stale in ("rounds", "bend", "spoon", "dish", "motif", "flat", "pinch"):
                            obj.pop(stale, None)
                    elif len(segs) == 2 and isinstance(op["value"], dict) and "preset" in op["value"]:
                        pass  # full replacement already carries only the new keys
            elif kind == "add":
                obj, key = _resolve(new, op["path"])
                obj[key].append(op["value"])
                _ensure_ids(new)
            elif kind == "remove":
                path = op["path"]
                if path.startswith("parts.") and path.count(".") == 1:
                    pid = path.split(".")[1]
                    if pid not in {p["id"] for p in new["parts"]}:
                        raise EditError(f"no part {pid!r}")
                    # remove the part, every entry using it, and (transitively) everything sewn onto those
                    gone_parts = {pid}
                    new["parts"] = [p for p in new["parts"] if p["id"] != pid]
                    names = set()
                    changed = True
                    while changed:
                        changed = False
                        for e in list(new.get("assembly", [])):
                            nm = e.get("name", e["part"])
                            if e["part"] in gone_parts or e.get("on") in names | gone_parts:
                                if nm not in names:
                                    names.add(nm); changed = True
                        new["assembly"] = [e for e in new.get("assembly", [])
                                           if e.get("name", e["part"]) not in names]
                    new["face"] = [f for f in new.get("face", []) if f.get("on") not in names | gone_parts]
                    for e in new["assembly"]:
                        if e.get("holds") in names | gone_parts:          # (the paw that held it stays where it is)
                            del e["holds"]
                else:
                    obj, key = _resolve(new, path)
                    del obj[key]
            elif kind == "scale_part":
                from .rounds import counts
                from .presets import resize_preset
                if resize_preset(new, op["part"], float(op["factor"])):
                    # (a toy-sized preset - beanie, bow, dragon_wing: its `size` key, its rounds come at the build)
                    log.append(f"scale_part {op['part']}: preset size x{float(op['factor']):.2f}")
                    continue
                obj, key = _resolve(new, f"parts.{op['part']}.rounds")
                n_old = len(counts(obj[key]))
                obj[key] = scale_steps(obj[key], float(op["factor"]))
                k = len(counts(obj[key])) / n_old
                part = obj
                for z in part.get("colours", []):                     # colour zones follow the rounds
                    if "rounds" in z:
                        z["rounds"] = [max(1, int(round(r * k))) for r in z["rounds"]]
                    if "shape" in z:
                        z["shape"] = [[round(r * k, 1), a] for r, a in z["shape"]]
                    if "ellipse" in z:
                        (rc, ac), (rr, ar) = z["ellipse"]["center"], z["ellipse"]["radii"]
                        z["ellipse"] = {"center": [rc * k, ac], "radii": [rr * k, ar]}
                    if isinstance(z.get("stripes"), dict):
                        st = z["stripes"]
                        if "rounds" in st:
                            st["rounds"] = [max(1, int(round(r * k))) for r in st["rounds"]]
                        st["every"] = max(1, int(round(int(st.get("every", 2)) * k)))
                    if "spots" in z:
                        z["spots"] = [[round(s[0] * k, 2), s[1], round(s[2] * k, 2), s[3]] for s in z["spots"]]
                if isinstance(part.get("bend"), dict) and "at" in part["bend"]:
                    part["bend"]["at"] = round(part["bend"]["at"] * k, 1)
                # things sewn to this piece keep their relative place (rounds renumbered)
                names = {e.get("name", e["part"]) for e in new.get("assembly", []) if e["part"] == op["part"]}
                for it in new.get("assembly", []) + new.get("face", []):
                    if it.get("on") in names | {op["part"]}:
                        at = it.get("at", {})
                        if isinstance(at.get("round"), (int, float)):
                            at["round"] = round(at["round"] * k * 2) / 2
                        if "points" in it:
                            it["points"] = [[round(r * k, 2), a] for r, a in it["points"]]
            elif kind in CUSTOM_OPS:
                from . import custom
                try:
                    custom.apply_op(new, op)
                except ValueError as ex:
                    raise EditError(f"{kind}: {ex}") from ex
            elif kind == "recolour":
                src = op["from"]
                if src in new.get("colours", {}):
                    new["colours"][src] = op["to"]
                else:
                    raise EditError(f"no colour {src!r}")
            else:
                raise EditError(f"unknown op {kind!r}")
            log.append(f"ok {json.dumps(op, ensure_ascii=False)}")
        except EditError:
            raise
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as ex:
            raise EditError(f"{kind} {op}: {ex}") from ex
    if new.get("_pending_prune"):
        from . import custom
        try:
            custom.prune(new)
        except ValueError as ex:
            raise EditError(str(ex)) from ex
    _reset_stale_placement(new, ops)
    from .presets import expand as _expand_presets, KEEP_PRESETS
    if any(isinstance(p, dict) and ("preset" in p or p.get("hang")) for p in new.get("parts", [])):
        try:
            new = _expand_presets(new, keep=KEEP_PRESETS)
        except ValueError as ex:
            raise EditError(str(ex)) from ex
    report = {"log": log, "flags": []}
    if validate:
        from .toy import Toy
        try:
            toy = Toy(new)
        except Exception as ex:  # noqa: BLE001 - surface any build failure to the caller
            raise EditError(f"the edited toy does not build: {ex}") from ex
        report["flags"] = toy.flags
    return new, report


def summary(spec):
    """Compact human/LLM-readable summary of a spec (what can be addressed by edits)."""
    from .rounds import counts
    from .presets import expand as expand_presets, KEEP_PRESETS
    spec = expand_presets(spec, keep=KEEP_PRESETS)
    lines = [f"toy {spec.get('name')}: {spec.get('title', '')}"]
    lines.append("colours: " + ", ".join(f"{k}={v}" for k, v in spec.get("colours", {}).items()))
    for p in spec["parts"]:
        if "rounds" not in p and p.get("preset"):
            # a composite or toy-sized preset: its rounds are made for the toy as it is when it is built
            keys = ", ".join(f"{k}={p[k]}" for k in p if k not in ("id", "preset", "colour", "layer", "name_en",
                                                                    "name_ru", "group"))
            lines.append(f"part {p['id']}: preset {p['preset']} (sized for the toy at build; change it through its "
                         f"own keys){', ' + keys if keys else ''}, colour={p.get('colour')}")
            continue
        if "rounds" not in p:
            kind = "chain cord" if "cord" in p else ("worked flat in rows" if "flat" in p else "no rounds")
            lines.append(f"part {p['id']}: {kind} {p.get('cord') or p.get('flat') or ''}, colour={p.get('colour')}")
            continue
        c = counts(p["rounds"])
        lines.append(f"part {p['id']}: {len(c)} rounds, max {max(c)} st, end={p.get('end', 'closed')},"
                     f" stuff={p.get('stuff', 'firm' if p.get('end', 'closed') == 'closed' else 'none')},"
                     f" colour={p.get('colour')}" + (f", flatten={p['flatten']}" if p.get("flatten") else ""))
    for e in spec.get("assembly", []):
        lines.append(f"assembly {e.get('name', e['part'])}: on={e.get('on', '-')} at={e.get('at')} dir={e.get('dir')}"
                     + (" mirror" if e.get("mirror") else "") + (" applique" if e.get("applique") else ""))
    for f in _ensure_ids(copy.deepcopy(spec)).get("face", []):
        lines.append(f"face {f['id']}: {f['type']} on={f['on']} at={f.get('at')}"
                     + (f" points={f['points']}" if "points" in f else ""))
    return "\n".join(lines)
