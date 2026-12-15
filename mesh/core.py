"""One stitch graph for the hook, colour chart and Yarnify3D."""

import re
from math import isfinite


def round_ops(before, after, phase):
    """Quantile spacing on one half, reflected about the front and back."""
    n, d = min(before, after), abs(after - before)
    if n < 1 or d > n:
        raise ValueError(f"unworkable transition {before} -> {after}")
    change = "inc" if after > before else "dec"
    if d == 0:
        return ["sc"] * n
    if n % 2 or d % 2:
        slots = {int((i + 0.5) * n / d) for i in range(d)}
    else:
        # Displace by a fraction of a repeat on successive shaped rounds.
        offset = (0.28, 0.72)[phase % 2]
        slots = {int((i + offset) * n / d) for i in range(d // 2)}
        slots |= {n - 1 - i for i in slots}
    return [change if i in slots else "sc" for i in range(n)]


def paint(row, colors):
    """Both posts of an increase must have the same yarn in both exports."""
    colors = list(colors)
    j = 0
    for op in row["ops"]:
        if op == "inc":
            if j < len(colors) // 2:
                colors[j] = colors[j + 1]
            else:
                colors[j + 1] = colors[j]
            j += 1
        j += 1
    row["colors"] = colors


def piece(
    plan, name, ru, counts, color, kind="open", stuff=False, note="", group="toy"
):
    rows, phase = [], 0
    for i, n in enumerate(counts):
        if kind == "strip":
            ops = ["sc" if i else "ch"] * n
        elif not i:
            ops = ["sc"] * n
        else:
            ops = round_ops(counts[i - 1], n, phase)
            phase += int(n != counts[i - 1])
        rows.append({"ops": ops, "colors": [color] * n})
    obj = {
        "name": name,
        "ru": ru,
        "rows": rows,
        "kind": kind,
        "stuff": stuff,
        "note": note,
        "group": group,
    }
    plan["pieces"].append(obj)
    return obj


def join(plan, mode, pairs, note, preview=False):
    plan["joins"].append(
        {"mode": mode, "pairs": list(pairs), "note": note, "preview": preview}
    )


def validate(plan):
    if not all(isfinite(x) and x > 0 for x in plan["gauge"]):
        raise ValueError("invalid gauge")
    palette = plan["palette"]
    if any(not re.fullmatch("#[0-9a-fA-F]{6}", v) for v in palette.values()):
        raise ValueError("invalid yarn colour")
    sizes = {}
    for p in plan["pieces"]:
        name = p["name"]
        if (
            not p["rows"]
            or name in sizes
            or not re.fullmatch("[a-zA-Z][a-zA-Z0-9 ]*", name)
        ):
            raise ValueError(f"invalid or duplicate piece {name}")
        lengths = sizes[name] = []
        for i, row in enumerate(p["rows"]):
            ops, colors = row["ops"], row["colors"]
            where = f"{name} R{i + 1}"
            if not ops or set(colors) - palette.keys():
                raise ValueError(f"{where}: unknown yarn or empty row")
            if p["kind"] == "strip":
                if set(ops) != {"sc" if i else "ch"} or (
                    i and len(ops) != lengths[0] - 1
                ):
                    raise ValueError(f"{where}: strip width")
            elif i == 0:
                if set(ops) != {"sc"}:
                    raise ValueError(f"{where}: invalid ring")
            elif (
                set(ops) - {"sc", "inc", "dec"}
                or len(ops) + ops.count("dec") != lengths[-1]
            ):
                raise ValueError(f"{where}: previous round not fully consumed")
            if len(ops) + ops.count("inc") != len(colors):
                raise ValueError(f"{where}: wrong output count")
            k = 0
            for op in ops:
                if op == "inc" and colors[k] != colors[k + 1]:
                    raise ValueError(f"{where}: split increase")
                k += 1 + (op == "inc")
            lengths.append(k)
        if p["kind"] == "closed" and lengths[-1] > 8:
            raise ValueError(f"{name}: opening too large to cinch")

    def check(ref):
        nm, r, s = ref
        if (
            nm not in sizes
            or not 1 <= r <= len(sizes[nm])
            or not 1 <= s <= sizes[nm][r - 1]
        ):
            raise ValueError(f"stitch out of range {ref}")

    groups = {p["name"]: p["group"] for p in plan["pieces"]}
    for seam in plan["joins"]:
        if seam["mode"] not in ("GLUE", "SEW") or not seam["pairs"]:
            raise ValueError("empty or unknown seam")
        for a, b in seam["pairs"]:
            check(a)
            check(b)
            if not seam["preview"] and (groups[a[0]] == "wear") != (
                groups[b[0]] == "wear"
            ):
                raise ValueError("permanent seam through removable garment")
    for motif in plan.get("embroidery", []):
        if motif["color"] not in palette or len(motif["refs"]) < 2:
            raise ValueError("Invalid embroidery")
        for ref in motif["refs"]:
            check(ref)
    if plan.get("eyes"):
        for ref in plan["eyes"]["refs"]:
            check(ref)
    return sum(map(sum, sizes.values()))
