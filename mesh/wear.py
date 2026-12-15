"""Removable accessories for the two labelled meshes, in centimetres."""

from math import ceil, pi, sin

import numpy as np

if __package__:
    from .core import join, piece
else:
    from core import join, piece


def _row_at(part, y):
    return int(np.argmin(np.abs(np.asarray(part["y"]) - y))) + 1


def _count(part, r):
    return len(part["rows"][r - 1]["colors"])


def _cm(length):
    return f"{length:.1f}".replace(".", ",")


def _point(part, r, turn):
    """Turn zero is the back seam, halfway around is the face."""
    n = _count(part, r)
    return [part["name"], r, int((turn % 1) * n) + 1]


def _scarf(plan, body, cloth):
    w, h = plan["gauge"]
    x, y, z = cloth.T
    # Estimate the slope from front to back without the hanging ends.
    front = y[(z >= np.quantile(z, 0.8)) & (x < np.median(x))]
    if not len(front):
        front = y[z >= np.quantile(z, 0.8)]
    back = y[z <= np.quantile(z, 0.2)]
    front_y, back_y = (float(np.median(v)) for v in (front, back))
    centre = (front_y + back_y) / 2
    neck = _row_at(body, centre)
    band_height = float(np.ptp(np.quantile(back, [0.05, 0.95])))
    # The turn adds a bottom edge and the knot eats part of each end.
    # Measure the mid-side as well as the narrower nape.
    sidewall = y[(z > np.quantile(z, 0.66)) & (x < np.quantile(x, 0.23))]
    if len(sidewall) > 10:
        band_height = 0.5 * (
            band_height + float(np.ptp(np.quantile(sidewall, [0.08, 0.92])))
        )
    rows = max(3, round(band_height / h))
    width = rows * h
    # The scarf travels half a stitch outside the stuffed toy. Give each
    # end extra length for the knot, in addition to its visible drop.
    wrap = _count(body, neck) + ceil(pi)
    low = y <= np.quantile(y, 0.04)
    side = 1 if np.median(x[low]) > np.median(x) else -1
    side_ru = "справа" if side > 0 else "слева"
    drop = max(1.5 * width, centre - float(np.median(y[low])))
    long_end = ceil((drop + 2 * width) / w)
    short_end = ceil((drop / 2 + 2 * width) / w)
    length = wrap + long_end + short_end
    from .collar import measure

    plan["collar"] = measure(cloth, side, back_y, front_y, width)
    plan["palette"]["mint"] = "#8bc6a0"
    piece(
        plan,
        "Scarf",
        "Мятный шарф",
        [length + 1] + [length] * rows,
        "mint",
        kind="strip",
        group="wear",
        note=f"Вязать вдоль. Размер около {_cm(length * w)} × {_cm(width)} см. "
        "Набирать цепочку свободно, чтобы длинный край не стягивался.",
    )
    # These anchors only pose the fabric in the simulator. Anchor both
    # edges and reverse the stitch index after each turn of the strip.
    pairs = []
    samples = wrap
    for i in range(samples):
        t = i / samples
        angle = (0.5 - side * 0.112 + t) % 1
        level = back_y + (front_y - back_y) * sin(pi * angle) ** 2
        position = long_end + 1 + round(t * wrap)
        for r, dy in ((2, -1), (rows + 1, 1)):
            s = position if r % 2 == 0 else length + 1 - position
            br = _row_at(body, level + dy * (width - h) / 2)
            pairs.append([["Scarf", r, s], _point(body, br, angle)])
    # Pose the two loose ends as well. These stay free in the written pattern.
    arm = next(
        (p for p in plan["pieces"] if p["name"] == ("Arm R" if side > 0 else "Arm L")),
        None,
    )
    if arm:
        mid = 2 + rows // 2
        long_tip = 1 if mid % 2 == 0 else length
        # Hold both folds below the cheeks. A single point at each tip
        # lets the loose middle of the fabric swing up over an eye.
        for dist, end, turn, depth in (
            (long_end, 0, 0.16, 0.58),
            (short_end, 1, 0.22, 0.30),
        ):
            for t in (0.32, 0.66):
                pos = round(dist * (1 - t))
                col = length - pos if end else 1 + pos
                s = col if mid % 2 == 0 else length + 1 - col
                target = _row_at(body, front_y - depth * t * drop)
                pairs.append(
                    [["Scarf", mid, s], _point(body, target, 0.5 - side * turn)]
                )
        pairs.append([["Scarf", mid, long_tip], _point(arm, 3, 0.50)])
        pairs.append(
            [
                ["Scarf", mid, length + 1 - long_tip],
                _point(body, neck, 0.5 - side * 0.26),
            ]
        )
    join(plan, "GLUE", pairs, "Примерка шарфа в редакторе.", preview=True)
    plan["finish"].append(
        f"Проденьте полосу за свободный верх семечка. Проложите над лапками под щёчками. Сзади совместите середину полосы с {_row_at(body, back_y)}-м рядом, спереди с {_row_at(body, front_y)}-м. "
        f"Если смотреть на мордочку, завяжите один свободный узел {side_ru}. "
        "Длинный конец опустите по внешнему краю лапки. Короткий подверните за полосу, расправьте кромки и проверьте, что шарф не оттопыривается. "
        "Оставьте шарф съёмным."
    )


def _seeds(hat, rows):
    """Keep each yellow seed on a single sc, away from leaf tips."""
    for i, r in enumerate(rows):
        row = hat["rows"][r - 1]
        n = len(row["colors"])
        slots = []
        j = 0
        for op in row["ops"]:
            if op == "sc":
                slots.append(j)
            j += 2 if op == "inc" else 1
        count = max(1, round(n / 6))
        for k in range(count):
            target = (k + (0.75 if i % 2 else 0.25)) * n / count
            if slots:
                best = min(slots, key=lambda j: abs(j - target))
                row["colors"][best] = "pip"
                slots = [s for s in slots if min(abs(s - best), n - abs(s - best)) > 1]


def _calyx(plan, hat, crown_rows, green):
    w, h = plan["gauge"]
    if len(green):
        spans = np.ptp(np.quantile(green, [0.02, 0.98], axis=0), axis=0)
        reach = round(float(spans[0] + spans[2]) / (4 * h))
        stem_rows = round(float(spans[1]) * 0.65 / h)
    else:
        reach, stem_rows = round(crown_rows * 0.55), 3
    reach = min(max(3, reach), crown_rows - 1)
    # Five small tubes flattened into pointed leaves. Only their tips and
    # bases are secured so the sides can lift away from the crown.
    mid = max(4, 2 * round(0.55 * reach * h / w))
    leaf_counts = (
        [4] + [min(mid, 4 + 2 * min(i, reach - i)) for i in range(1, reach)] + [4]
    )
    for i in range(5):
        angle = (i / 5 + 0.1) % 1
        name = f"Leaf {i + 1}"
        leaf = piece(
            plan,
            name,
            f"Чашелистик {i + 1}",
            leaf_counts,
            "calyx",
            group="wear",
            note="Начните от кончика. Сложите без набивки пополам по ширине.",
        )
        base = len(leaf["rows"])
        pairs = [
            [[name, base, 1], _point(hat, 2, angle - 0.05)],
            [[name, base, 2], _point(hat, 2, angle + 0.05)],
            [[name, 1, 1], _point(hat, reach + 1, angle)],
        ]
        join(
            plan,
            "SEW",
            pairs,
            "Прошейте основание через оба слоя, кончик прихватите одним стежком.",
        )
    stem_rows = max(2, min(stem_rows, reach))
    piece(
        plan,
        "Stem",
        "Черенок клубники",
        [4] * stem_rows,
        "calyx",
        group="wear",
        note="Вязать от верхушки к основанию, оставить открытый край для пришивания.",
    )
    join(
        plan,
        "SEW",
        [[["Stem", stem_rows, i + 1], _point(hat, 1, i / 4)] for i in range(4)],
        "Пришейте основание черенка в центре между чашелистиками.",
    )
    return reach + 1


def _beret(plan, head, cloth, green):
    w, h = plan["gauge"]
    # The projected ellipse gives the circumference of the widest round.
    # Ignore isolated triangles on either side of the labelled boundary.
    x, y, z = cloth.T
    dx, dz = (float(np.ptp(np.quantile(v, [0.01, 0.99]))) for v in (x, z))
    perimeter = pi * (3 * (dx + dz) - ((3 * dx + dz) * (dx + 3 * dz)) ** 0.5) / 2
    step = min(7, max(5, round(2 * pi * h / w)))
    crown_rows = max(4, round(perimeter / (step * w)))
    crown = crown_rows * step
    # Fit at a real head round, leaving the band smaller than the crown.
    # This cap sits above the ears, it need not pass over the whole head.
    target_y = float(np.quantile(y, 0.12))
    top = range(1, max(1, len(head["rows"]) // 2) + 1)
    band_r = min(
        top,
        key=lambda r: (
            abs(head["y"][r - 1] - target_y) / h
            + abs(_count(head, r) - 0.82 * crown) / step
        ),
    )
    band = min(crown - step, max(round(crown * 0.65), _count(head, band_r)))
    # Part of the measured drop is already supplied by the curved crown
    # and the decrease rounds. A full-height wall balloons above the ears.
    depth = float(np.quantile(y, 0.92)) - target_y
    side_rows = max(1, round(0.35 * depth / h))
    counts = list(range(step, crown + 1, step)) + [crown] * side_rows
    while counts[-1] > band:
        counts.append(max(band, counts[-1] - step))
    counts.append(band)
    plan["palette"].update(berry="#cd2631", calyx="#65913a", pip="#ffcf4a")
    hat = piece(
        plan,
        "Beret",
        "Берет-клубника",
        counts,
        "berry",
        group="wear",
        note=f"Открытый край около {_cm(band * w)} см. До последнего ряда примерьте "
        "берет между ушками. Край оставьте свободным, купол без набивки. "
        "Светлые петли — семечки. Вместо смены цвета можно вышить их "
        "короткими стежками поверх красных сбн в тех же местах.",
    )
    tip_row = _calyx(plan, hat, crown_rows, green)
    wall = crown_rows + side_rows
    _seeds(hat, sorted(range(wall, tip_row, -2)))
    # Tilt the opening toward the lower side of the original cap.
    left = y[x < np.median(x)]
    right = y[x >= np.median(x)]
    tilt = 0 if not len(left) else float(np.median(left) - np.median(right))
    slope = max(-2, min(2, round(tilt / h)))
    pairs = []
    for i in range(12):
        turn = i / 12
        r = max(1, min(len(head["rows"]), band_r - round(slope * sin(2 * pi * turn))))
        pairs.append([_point(hat, len(counts), turn), _point(head, r, turn)])
    join(plan, "GLUE", pairs, "Примерка берета в редакторе.", preview=True)
    tilt_ru = "слегка вправо" if slope > 0 else "слегка влево" if slope < 0 else "ровно"
    plan["finish"].append(
        f"Уложите берет между ушками {tilt_ru}, если смотреть на мордочку. "
        f"Совместите середину переднего края с {band_r}-м рядом головы. "
        "Берет снимается, к голове его не пришивайте."
    )


def add_wear(plan, xyz, labels, panda):
    """Build only the accessories present in this labelled mesh."""
    cloth = xyz[labels == 200]
    if not len(cloth):
        return
    name = "Head" if panda else "Body"
    base = next(p for p in plan["pieces"] if p["name"] == name)
    if panda:
        _beret(plan, base, cloth, xyz[labels == 201])
    else:
        _scarf(plan, base, cloth)
