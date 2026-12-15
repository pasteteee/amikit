"""Print the measured, unadorned core and its attachment points on one A4 page."""

from html import escape

import numpy as np

TEAL = "#13666a"
INK = "#203445"
ORANGE = "#b74a23"


def _measurements(parts):
    levels = {}
    for name, part in parts.items():
        for i, (y, ring) in enumerate(zip(part["y"], part["surface_cm"], strict=True)):
            width, depth = np.ptp(np.asarray(ring)[:, [0, 2]], axis=0)
            label = "Голова" if name == "Head" else "Туловище"
            if "Head" not in parts:
                label = "Основа"
            if y in levels:
                label, row = levels[y][:2]
                label = "Стык шеи"
                row = f"{row} / {i + 1}"
            else:
                row = str(i + 1)
            levels[y] = label, row, width, depth
    return levels


def _marks(plan, parts):
    # Keep only actual contacts on the measured core. The simulated pose
    # of a removable garment has no permanent seam on the stuffed toy.
    names = {p["name"]: p["ru"] for p in plan["pieces"]}
    marks = {}
    for seam in plan.get("joins", []):
        if seam.get("preview"):
            continue
        for a, b in seam["pairs"]:
            if a[0] not in parts:
                a, b = b, a
            if a[0] in parts:
                marks[tuple(a)] = (TEAL if b[0] in parts else ORANGE, names[b[0]])
    for ref in (plan.get("eyes") or {}).get("refs", []):
        if ref[0] in parts:
            marks[tuple(ref)] = (INK, "Глаз")
    return marks


def chart(plan):
    """Front and right views share a scale, with dimensions always in real cm."""
    parts = {
        p["name"]: p
        for p in plan["pieces"]
        if p["name"] in ("Body", "Head") and p.get("surface_cm") is not None
    }
    levels = _measurements(parts)
    if not levels:
        raise ValueError("Need measured Body or Head courses for a stuffing chart")
    low, high = min(levels), max(levels)
    points = np.vstack([ring for p in parts.values() for ring in p["surface_cm"]])
    width, depth = np.ptp(points[:, [0, 2]], axis=0)
    # Two 9 mm margins, 10 mm between views, 140 mm of vertical clearance.
    ratio = min(1, 18.2 / (width + depth), 14 / max(high - low, 0.01))
    percent = int(np.floor(100 * ratio))
    if percent == 0:
        raise ValueError("Model too large for the A4 chart")
    mm = percent / 10
    gap = 105 + mm * (width - depth) / 2
    marks = _marks(plan, parts)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
        '<rect width="210" height="297" fill="white"/>',
        f'<g font-family="Arial, sans-serif" fill="{INK}">',
    ]

    def text(x, y, value, size=3.2, align="start", color=INK, bold=False):
        out.append(
            f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" text-anchor="{align}" '
            f'fill="{color}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def line(x1, y1, x2, y2, stroke=INK, weight=0.25):
        out.append(
            f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
            f'stroke="{stroke}" stroke-width="{weight}"/>'
        )

    def level(y):
        return 112 + ((low + high) / 2 - y) * mm

    text(9, 13, "Контроль набивки", 6.2, bold=True)
    text(9, 20, plan["title"], 3.8, color=TEAL)
    scale = "1:1" if percent == 100 else f"{percent} % от размера игрушки"
    text(9, 28, f"Масштаб {scale}", 3.7, bold=True)
    text(201, 11, "Контроль печати · 5 см", 3.2, "end", TEAL, True)
    line(151, 20, 201, 20, TEAL, 0.35)
    for i in range(51):
        tick = 4 if i % 10 == 0 else 2.5 if i % 5 == 0 else 1.3
        line(151 + i, 20, 151 + i, 20 - tick, TEAL, 0.2)
    text(201, 28, "Печатайте на А4 при 100 % без подгонки", 3, "end")
    line(9, 31, 201, 31, TEAL)

    # Pick the widest row and the neck first, then span the rest of the
    # height without overlapping registration marks.
    chosen = []
    broad = max(levels, key=lambda y: levels[y][2])
    neck = [y for y in levels if levels[y][0] == "Стык шеи"]
    for target in [*neck, broad, high, low, *np.linspace(high, low, 8)[1:-1]]:
        y = min(levels, key=lambda v: abs(v - target))
        if len(chosen) < 8 and all(abs(y - v) * mm >= 6 for v in chosen):
            chosen.append(y)
    chosen.sort(reverse=True)
    for axis, label, origin, extent in (
        (0, "Спереди", gap - 5 - width * mm / 2, width),
        (2, "Сбоку · нос влево", gap + 5 + depth * mm / 2, depth),
    ):
        centre = (points[:, axis].min() + points[:, axis].max()) / 2
        factor = mm if axis == 0 else -mm

        def project(x, origin=origin, centre=centre, factor=factor):
            return origin + (x - centre) * factor

        text(origin, 38, label, 3.6, "middle", TEAL, True)
        for p in parts.values():
            edges = []
            for y, ring in zip(p["y"], p["surface_cm"]):
                coords = np.asarray(ring)[:, axis]
                edges.append((project(coords.min()), project(coords.max()), level(y)))
            outline = [(a, y) for a, _, y in edges] + [
                (b, y) for _, b, y in reversed(edges)
            ]
            path = " ".join(f"{x:.3f},{y:.3f}" for x, y in outline)
            out.append(
                f'<polygon points="{path}" fill="#edf6f4" stroke="{TEAL}" stroke-width=".4"/>'
            )
        for y in chosen:
            left, right = origin - extent * mm / 2, origin + extent * mm / 2
            line(left, level(y), right, level(y), "#8aa9aa", 0.2)

        for (name, r, s), (color, title) in marks.items():
            part = parts[name]
            ring = np.asarray(part["surface_cm"][r - 1])
            point = ring[s - 1]
            facing = 2 - axis
            visible = (
                point[facing] >= (ring[:, facing].min() + ring[:, facing].max()) / 2
            )
            fill = color if visible else "white"
            radius = 1.1 if color == INK else 0.67
            desc = escape(f"{title} · {part['ru']}, ряд {r}, петля {s}")
            out.append(
                f'<circle cx="{project(point[axis]):.3f}" cy="{level(part["y"][r - 1]):.3f}" '
                f'r="{radius}" fill="{fill}" stroke="{color}" stroke-width=".3">'
                f"<title>{desc}</title></circle>"
            )
    for i, y in enumerate(chosen, 1):
        text(gap, level(y) + 1.1, i, 3.4, "middle", TEAL, True)

    text(9, 190, "● Шов детали", color=ORANGE, bold=True)
    if neck:
        text(48, 190, "● Стык шеи", color=TEAL, bold=True)
    text(84, 190, "● Глаз", bold=True)
    text(109, 190, "○ Пустой кружок — на дальней стороне")
    text(9, 198, "Мерки основы без ушей, лап, хвоста и одежды", 4, bold=True)
    cols = [13, 46, 81, 112, 148, 184]
    for x, title in zip(
        cols, ["№", "Деталь", "Ряд", "Высота, см", "Ширина, см", "Глубина, см"]
    ):
        text(x, 206, title, 3.2, "middle", TEAL, True)
    line(9, 208, 201, 208, TEAL)
    for i, y in enumerate(chosen, 1):
        label, r, w, d = levels[y]
        data = [i, label, r, *(f"{v:.2f}".replace(".", ",") for v in (y, w, d))]
        for x, value in zip(cols, data):
            text(x, 206 + 7 * i, value, 3.4, "middle")
        line(9, 208 + 7 * i, 201, 208 + 7 * i, "#b4ccca", 0.18)
    tip = (
        "На стыке первым указан ряд туловища, затем головы."
        if neck
        else "Ряды основы считайте от донышка до макушки."
    )
    text(9, 272, "Высоту измеряйте от опоры. " + tip, 3.2)
    text(
        9, 279, "Сравнивайте ширину и глубину на одном уровне, не сжимая полотно.", 3.2
    )
    note = (
        "Прикладывайте основу к профилям после проверки контрольной линейки."
        if percent == 100
        else "Контуры уменьшены. Пользуйтесь мерками из таблицы в натуральную величину."
    )
    text(9, 286, note, 3.2, color=TEAL, bold=True)
    return "\n".join([*out, "</g></svg>"])
