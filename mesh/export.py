"""Render one immutable stitch plan for Yarnify3D and for a crocheter."""

from collections import Counter
from itertools import groupby

_RU = {"sc": "сбн", "inc": "пр", "dec": "уб", "ch": "вп"}
_GROUP = {"toy": "Игрушка", "wear": "Съёмная одежда", "prop": "Предметы"}
_SWATCHES = {
    "ffffff": "белый",
    "fff0cf": "кремовый",
    "c9a47d": "бежевый",
    "ffa642": "золотистый",
    "dc7433": "рыжий",
    "aa452c": "кирпичный",
    "793d28": "каштановый",
    "422924": "тёмно-коричневый",
    "17161a": "чёрный",
    "a29b9b": "серый",
    "f096a0": "розовый",
    "cc283e": "красный",
    "e6cb46": "жёлтый",
    "5c8744": "зелёный",
    "72bcb7": "бирюзовый",
    "8bc6a0": "мятный",
    "4683c4": "синий",
    "a470c7": "сиреневый",
}


def _nearest_color(value):
    rgb = bytes.fromhex(value.lstrip("#"))

    def distance(hexcode):
        return sum((a - b) ** 2 for a, b in zip(rgb, bytes.fromhex(hexcode)))

    return _SWATCHES[min(_SWATCHES, key=distance)]


def _runs(row):
    """Keep an increase atomic. Never silently discard its second color."""
    colors = row["colors"]
    j = 0
    runs = []
    for op in row["ops"]:
        width = 2 if op == "inc" else 1
        if j + width > len(colors):
            raise ValueError("Not enough stitch colors for this row")
        color = colors[j]
        if width == 2 and colors[j + 1] != color:
            raise ValueError("Both stitches of a Yarnify increase need the same color")
        if runs and runs[-1][:2] == (op, color):
            runs[-1] = op, color, runs[-1][2] + 1
        else:
            runs.append((op, color, 1))
        j += width
    if j != len(colors):
        raise ValueError("Extra stitch colors in this row")
    return runs


def _repeat(tokens, ru):
    for k in range(1, len(tokens) // 2 + 1):
        n, rem = divmod(len(tokens), k)
        if not rem and tokens[:k] * n == tokens:
            body = ", ".join(tokens[:k])
            return f"({body}) × {n}" if ru else f"[{body}] rep {n} times"
    return ", ".join(tokens)


def _ru_segment(ops):
    """Try one repeat per mirrored half, including a split run at the front."""

    def phrase(seq):
        tokens = [f"{len(list(run))} {_RU[op]}" for op, run in groupby(seq)]
        return _repeat(tokens, True)

    plain = phrase(ops)
    half = len(ops) // 2
    if len(ops) % 2 or half < 4 or ops[:half] != ops[half:][::-1]:
        return plain
    halves = []
    for half_ops in (ops[:half], ops[half:]):
        for k in range(2, half // 2 + 1):
            n, rem = divmod(half, k)
            if not rem and half_ops[:k] * n == half_ops:
                halves.append(f"({phrase(half_ops[:k])}) × {n}")
                break
        else:
            return plain
    return min(plain, ", ".join(halves), key=len)


def _row(piece, number, row, palette, ru):
    runs = _runs(row)
    n = len(row["colors"])
    strip = piece["kind"] == "strip"
    mono = len(set(row["colors"])) == 1
    color = palette[row["colors"][0]] if mono else None
    if number == 1:
        if not mono:
            raise ValueError("Use one color for the foundation or magic ring")
        if strip:
            return color, f"{n} вп" if ru else f"{n} ch"
        body = f"{n} сбн в КА" if ru else f"{n} sc in mc"
    elif strip and number == 2:
        if not mono or row["ops"] != ["sc"] * n:
            raise ValueError("The first worked strip row must be plain single crochet")
        body = "1 сбн во вторую вп от крючка" if ru else "1 sc in 2nd ch from hook"
        if n > 1:
            body += f", {n - 1} сбн" if ru else f", {n - 1} sc"
    else:
        tokens = []
        if ru:
            for key, region in groupby(runs, lambda x: x[1]):
                ops = [op for op, _, count in region for _ in range(count)]
                token = _ru_segment(ops)
                tokens.append(token if mono else f"[{palette[key]}] {token}")
            body = ", ".join(tokens)
        else:
            for op, key, count in runs:
                token = f"{count} {op}"
                if row.get("blo"):
                    token += " in BLO"
                if not mono:
                    token += f" [{palette[key]}]"
                tokens.append(token)
            body = _repeat(tokens, False) if mono else ", ".join(tokens)
        if ru and row.get("blo"):
            body = "за задние полупетли — " + body
        if strip:
            body = ("1 вп, повернуть, " if ru else "1 ch, ") + body
    return color, f"{body} ({n})"


def _stuff_after(piece):
    if not piece.get("stuff") or piece["kind"] in ("flat", "strip"):
        return None
    rows = piece["rows"]
    if piece["kind"] == "open":
        return len(rows)
    counts = [len(row["colors"]) for row in rows]
    peak = max(counts)
    return next(
        (
            r
            for r in range(counts.index(peak) + 2, len(rows))
            if counts[r - 1] <= peak * 0.75
        ),
        max(1, len(rows) - 1),
    )


def _rows(piece, palette, ru, stops):
    """Fold consecutive rounds without moving a stuffing or eye instruction."""
    lines = [_row(piece, i, row, palette, ru) for i, row in enumerate(piece["rows"], 1)]
    start = 1
    for end, (color, body) in enumerate(lines, 1):
        if end not in stops and end < len(lines) and lines[end] == (color, body):
            continue
        label = str(start)
        if end != start:
            label += ("–" if ru else "-") + str(end)
        if color:
            label += f" [{color}]"
        yield end, (f"- **{label}** — {body}" if ru else f"{label}: {body}")
        start = end + 1


def _ref(ref):
    name, row, stitch = ref
    return f"#{name}:{row}:{stitch}"


def yarnify(plan):
    out = []
    eyes = plan.get("eyes")
    for p in plan["pieces"]:
        out.append("# " + p["name"])
        stuff = _stuff_after(p)
        for r, line in _rows(p, plan["palette"], False, {stuff}):
            out.append(line)
            if r == stuff:
                out.append(f"stuff {p.get('stuff_pct', 80)}%")
        # Yarnify draws a circular edge closed with fo. The other pieces
        # need their edge for sewing, fitting the garment or laying flat.
        if p["kind"] == "closed":
            out.append("fo")
        if eyes and eyes["refs"][0][0] == p["name"]:
            # In the editor 'back' is the outside of fabric worked in rounds.
            out.append(
                f"add eye[{eyes['mm']}] back at " + ", ".join(map(_ref, eyes["refs"]))
            )
        out.append("")
    for motif in plan.get("embroidery", []):
        path = " -> ".join(map(_ref, motif["refs"]))
        out.append(f"// {motif['ru']} [{plan['palette'][motif['color']]}] {path}")
    for join in plan.get("joins", []):
        pairs = [f"{_ref(a)} -> {_ref(b)}" for a, b in join["pairs"]]
        if pairs:
            if join.get("preview"):
                out.append("// Preview pose only. Keep the garment removable.")
            out.append(join["mode"] + ": " + ", ".join(pairs))
    return "\n".join(out).rstrip() + "\n"


def _num(value):
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def _address(ref, last=None):
    _, r, s = ref
    end = f"–{last[2]}" if last is not None else ""
    return f"р. {r}, п. {s}{end}"


def _seam_ranges(pairs):
    """Compress only adjacent pairs advancing by one stitch on both pieces."""
    i = 0
    while i < len(pairs):
        a, b = pairs[i]
        j = i + 1
        while j < len(pairs):
            c, d = pairs[j]
            if c[:2] != a[:2] or d[:2] != b[:2]:
                break
            if j == i + 1:
                da, db = c[2] - a[2], d[2] - b[2]
            if abs(da) != 1 or abs(db) != 1:
                break
            if c[2] != a[2] + da * (j - i) or d[2] != b[2] + db * (j - i):
                break
            j += 1
        x, y = pairs[j - 1] if j > i + 1 else (None, None)
        yield f"{_address(a, x)} → {_address(b, y)}"
        i = j


def _assembly(plan, names):
    out = []
    for join in plan.get("joins", []):
        if join.get("preview") or not join["pairs"]:
            continue
        for (a, b), group in groupby(
            join["pairs"], lambda pair: (pair[0][0], pair[1][0])
        ):
            verb = "Пришить" if join["mode"] == "SEW" else "Прихватить стежками"
            out.extend(
                [
                    f"### {names[a]} → {names[b]}",
                    "",
                    verb + " по указанным парам петель.",
                ]
            )
            if join.get("note"):
                out.append(join["note"])
            out.append("")
            out.extend("- " + line for line in _seam_ranges(list(group)))
            out.append("")
    if out:
        return [
            "## Сборка",
            "",
            (
                "Сначала приколите детали и проверьте симметрию спереди и сбоку. "
                "Слева от стрелки указаны петли первой детали, справа — второй. "
                "Сопоставляйте диапазоны по порядку, в том числе от большего номера к меньшему."
            ),
            "",
            *out,
        ]
    return []


def russian(plan):
    pieces = plan["pieces"]
    palette = plan["palette"]
    names = {p["name"]: p["ru"] for p in pieces}
    w, h = plan["gauge"]
    eyes = plan.get("eyes")
    totals = Counter(c for p in pieces for row in p["rows"] for c in row["colors"])
    embroidery = plan.get("embroidery", [])
    thread = list(dict.fromkeys(motif["color"] for motif in embroidery))
    colors = {
        key: plan.get("color_names", {}).get(key) or _nearest_color(palette[key])
        for key in [*totals, *thread]
    }
    # The materials list has its own RGB field. Keep the disambiguated
    # labels for the instructions, where that field isn't present.
    material_names = colors.copy()
    common = Counter(colors.values())
    for key, label in colors.items():
        if common[label] > 1:
            colors[key] = f"{label} {palette[key]}"
    out = ["# " + plan["title"], "", "## Материалы и плотность", ""]
    if plan.get("size"):
        out.extend([f"Расчётная высота игрушки — {_num(plan['size'])} см.", ""])
    out.extend(
        [
            (
                "Подберите крючок по плотности. При лёгком растяжении полотна наполнитель "
                "не должен просвечивать. Понадобятся маркер, игла с тупым концом, булавки и наполнитель."
            ),
            "",
            (
                f"Контрольный образец из 10 сбн и 10 рядов должен получиться "
                f"{_num(w * 10)} × {_num(h * 10)} см. Проверьте его до начала работы."
            ),
            "",
        ]
    )
    if eyes:
        out.extend(
            [
                f"Два глазка на креплении по {eyes['mm']} мм или нить для вышивки глаз.",
                "",
            ]
        )
    if thread:
        out.extend(
            ["Для вышивки возьмите тонкую нить или мулине следующих оттенков.", ""]
        )
        out.extend(f"- {material_names[key]} ({palette[key]})" for key in thread)
        out.append("")
    out.extend(
        ["| Цвет пряжи | Образец RGB | Петель по схеме |", "| --- | --- | ---: |"]
    )
    for key, count in totals.most_common():
        out.append(f"| {material_names[key]} | {palette[key]} | {count} |")
    out.extend(
        [
            "",
            "## Как читать схему",
            "",
            "- КА — кольцо амигуруми, сбн — столбик без накида, вп — воздушная петля.",
            "- пр — 2 сбн в одну петлю, уб — провязать 2 петли вместе за передние полупетли.",
            "- Скобки перед знаком × обозначают повтор. Число в конце строки — итог за один ряд.",
            (
                "- Круговые детали вяжите по спирали. Отмечайте первую петлю каждого ряда. "
                "Петли считайте от 1 по ходу вязания. На туловище и голове начало ряда ориентируйте к спинке."
            ),
            (
                "- Цвет в квадратных скобках действует до следующей смены. "
                "Последнюю протяжку предыдущего столбика выполните уже новой нитью."
            ),
            "",
        ]
    )
    last_group = None
    for p in pieces:
        group = p.get("group", "toy")
        if group != last_group:
            out.extend(["## " + _GROUP[group], ""])
            last_group = group
        out.extend(["### " + p["ru"], ""])
        if p.get("note"):
            out.extend([p["note"], ""])
        if p["kind"] == "strip":
            out.extend(
                [
                    (
                        "Вяжите поворотными рядами. Начальная цепочка считается первым рядом схемы. "
                        "Вп подъёма в число сбн не входит."
                    ),
                    "",
                ]
            )
        stuff = _stuff_after(p)
        eye_row = None
        if eyes and eyes["refs"][0][0] == p["name"]:
            eye_row = min(len(p["rows"]), max(r for _, r, _ in eyes["refs"]) + 1)
        for r, line in _rows(p, colors, True, {stuff, eye_row}):
            out.append(line)
            if r == eye_row:
                refs = " и ".join(map(_address, eyes["refs"]))
                out.append(
                    f"- **Глаза.** Отметьте точки {refs}. Установите глазки "
                    f"диаметром {eyes['mm']} мм между указанным рядом и следующим. "
                    "Проверьте положение, затем закрепите шайбы изнутри. "
                    "Для вышитых глаз оставьте метки."
                )
            if r == stuff:
                pct = p.get("stuff_pct", 80)
                how = "слегка" if pct <= 50 else "плотно" if pct >= 90 else "равномерно"
                out.append(
                    f"- **Набивка.** Набейте {how}, сохраняя форму."
                    + (
                        " Добавляйте наполнитель по мере сужения."
                        if r < len(p["rows"])
                        else ""
                    )
                )
        out.append("")
        if p["kind"] == "closed":
            out.append(
                "Обрежьте нить. Протяните конец через передние полупетли последнего "
                "ряда, стяните отверстие и закрепите нить."
            )
        elif p["kind"] == "open":
            out.append(
                "Закрепите нить, оставьте край открытым и длинный конец для отделки."
            )
        else:
            out.append("Закрепите нить. Деталь оставьте без набивки.")
        out.append("")
    out.extend(_assembly(plan, names))
    if embroidery:
        out.extend(
            [
                "## Вышивка",
                "",
                (
                    "Разметьте точки булавками. Вышивайте по стрелкам тонкой нитью, "
                    "сохраняя объём полотна. Закрепите и спрячьте концы."
                ),
                "",
            ]
        )
        for motif in embroidery:
            path = " → ".join(
                f"{names[ref[0]]} ({_address(ref)})" for ref in motif["refs"]
            )
            out.append(f"- **{motif['ru']}** [{colors[motif['color']]}] — {path}")
        out.append("")
    if plan.get("finish"):
        out.extend(["## Оформление и примерка", ""])
        out.extend(f"{i}. {line}" for i, line in enumerate(plan["finish"], 1))
    return "\n".join(out).rstrip() + "\n"
