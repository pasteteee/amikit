"""Printable, one-cell-per-output-stitch chart, viewed from the front."""

from html import escape


def chart(plan):
    sections = [p for p in plan["pieces"] if "y" in p]
    step = 18
    width = max(
        830, 130 + step * max(len(row["colors"]) for p in sections for row in p["rows"])
    )
    height = 124 + sum(95 + step * len(p["rows"]) for p in sections)
    nodes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fffdf9"/>',
        '<g font-family="Segoe UI, sans-serif" fill="#332823">',
    ]

    def text(x, y, s, size=12, align="middle"):
        nodes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    text(30, 36, plan["title"], 23, "start")
    text(
        30,
        62,
        "Карта цветов • одна клетка соответствует одной готовой петле. Края сходятся на спинке.",
        15,
        "start",
    )
    text(
        30,
        85,
        ("Чёрный кружок отмечает глазок. " if plan.get("eyes") else "")
        + "Числа в клетках — номера петель по ходу вязания.",
        15,
        "start",
    )
    top = 110
    eyes = {tuple(ref) for ref in (plan.get("eyes") or {}).get("refs", [])}
    for p in reversed(sections):
        bottom_up = p["y"][0] < p["y"][-1]
        flow = (
            "от донышка вверх, справа налево"
            if bottom_up
            else "от макушки вниз, слева направо"
        )
        text(30, top + 22, p["ru"] + "  ·  " + flow, 17, "start")
        top += 55
        text(30, top - 6, "Ряд")
        text(width - 36, top - 6, "Итого")
        rows = list(enumerate(p["rows"], 1))
        if bottom_up:
            rows.reverse()
        for r, row in rows:
            n = len(row["colors"])
            x0 = (width - step * n) / 2
            text(30, top + 13, r)
            text(width - 36, top + 13, n)
            for s, key in enumerate(row["colors"], 1):
                x = x0 + (n - s if bottom_up else s - 1) * step
                col = plan["palette"][key]
                nodes.append(
                    f'<rect x="{x}" y="{top}" width="18" height="18" fill="{col}" stroke="#fffdf9" stroke-width=".65"/>'
                )
                if (p["name"], r, s) in eyes:
                    nodes.append(
                        f'<circle cx="{x + 9}" cy="{top + 9}" r="7" stroke="white" stroke-width="2" fill="#171415"/>'
                    )
                elif s in (1, n) or not s % 5:
                    ink = "#fff" if int(col[3:5], 16) < 120 else "#423120"
                    nodes.append(
                        f'<text x="{x + 9}" y="{top + 13}" font-size="10" fill="{ink}" text-anchor="middle">{s}</text>'
                    )
            top += step
        top += 40
    return "\n".join([*nodes, "</g></svg>"])
