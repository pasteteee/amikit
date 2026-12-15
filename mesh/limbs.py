"""Paired cups, hanging paws, seed and curled tail for the two segment layouts."""

from math import pi, radians

import numpy as np

from .core import join, paint, piece
from .sewing import at, count, level, rim, stitch
from .trace import edge_count


def even(x):
    return max(4, 2 * round(float(x) / 2))


def taper(peak, end, length):
    profile = list(range(6, peak, 6)) + [peak]
    finish = list(range(end, peak, 4))[::-1]
    return profile + [peak] * max(1, length - len(profile) - len(finish)) + finish


def ear_pair(plan, head, xyz, lab, panda, lines):
    w, h = plan["gauge"]
    ids = (101, 186) if panda else (100, 155)
    ears = [xyz[lab == k] for k in ids]
    span = np.mean([np.ptp(np.quantile(e[:, 0], [0.06, 0.94])) for e in ears])
    height = np.mean([np.ptp(np.quantile(e[:, 1], [0.04, 0.96])) for e in ears])
    peak = max(10, even(span * 2.45 / w))
    length = max(5, round(height / h))
    if panda:
        ns = [4] + [even(v) for v in np.linspace(6, peak, length - 1)]
    else:
        ns = taper(max(14, peak), max(10, peak - 2), length)
    # At each temple, the seam follows a meridian so the lining faces front.
    y = np.mean([np.quantile(e[:, 1], 0.35) for e in ears])
    r = level(head, y)
    direction = -1 if panda else 1
    for side, suffix, label in [(-1, "L", "слева"), (1, "R", "справа")]:
        outline = lines.get("Ear " + suffix)
        if outline is not None:
            end = edge_count(outline, w)
            if panda:
                ns = [4] + [
                    even(v)
                    for v in np.linspace(6, end, max(length + 1, (end - 4 + 5) // 6))
                ]
            else:
                ns = taper(max(peak, end), end, length)
            for j in range(1, len(ns)):
                ns[j] = min(ns[j], 2 * ns[j - 1])
        ear = piece(
            plan,
            "Ear " + suffix,
            "Ушко " + label,
            ns,
            "cream" if panda else "fur",
            kind="open" if outline is not None else "flat",
            note="Вяжите от кончика. Оставьте ушко полым и открытым. Разверните подкладкой вперёд."
            if outline is not None
            else "Начните с кончика. Сложите открытый край вдвое, подкладкой вперёд.",
        )
        if panda and outline is not None:
            ear.update(
                stuff=True,
                stuff_pct=25,
                note="Вяжите от светлого кончика. Слегка наполните, оставляя неглубокую впадину в центре ушка.",
            )
        if not panda:
            source = ears[int(side > 0)]
            ear["outer_cm"] = np.array([source.min(0), source.max(0)]).round(4).tolist()
        for row in ear["rows"][1:]:
            half = len(row["colors"]) // 2
            front = ["cream"] * half
            if panda and half > 2:
                front[1:] = ["fur"] * (half - 1)
            if not panda and half > 2:
                front[0] = front[-1] = "fur"
            paint(row, ["fur"] * half + front)
        pairs = []
        half = ns[-1] // 2
        for j in range(half):
            dr = round((j - (half - 1) / 2) * 0.72) * side
            rr = r + direction * dr
            for s, gap in [(j + 1, -1), (ns[-1] - j, 1)]:
                dest = at(head, rr, side * radians(82 + gap * 6))
                pairs.append([stitch(ear, len(ns), s), dest])
        join(plan, "SEW", pairs, "Слегка соберите основание, сохраняя углубление ушка.")


def paws(plan, body, xyz, lab, panda, lines):
    w, h = plan["gauge"]
    size = plan["size"]
    if panda:
        # Label 100 also includes the base plane and parts of the tail.
        feet = xyz[
            (lab == 100)
            & (xyz[:, 1] > 0.04 * size)
            & (xyz[:, 2] > 0.1 * size)
            & (abs(xyz[:, 0]) > 0.225 * size)
        ]
        arms = xyz[
            (lab == 100) & (xyz[:, 2] > 0.13 * size) & (abs(xyz[:, 0]) < 0.215 * size)
        ]
    else:
        feet = xyz[np.isin(lab, [104, 149])]
        arms = xyz[lab == 105]
    foot_width = np.ptp(np.quantile(abs(feet[:, 0]), [0.02, 0.98]))
    foot_len = np.ptp(np.quantile(feet[:, 2], [0.02, 0.98]))
    arm_len = np.ptp(np.quantile(arms[:, 1], [0.02, 0.98]))
    shoulder = float(np.quantile(arms[:, 1], 0.95))
    n = max(10, even(foot_width * pi / w * (1.25 if panda else 1)))
    foot_counts = taper(n, max(8, n - 4), round(foot_len / h) + (2 if panda else 1))
    peak = max(
        10,
        even(
            min(0.15 * size, np.ptp(np.quantile(abs(arms[:, 0]), [0.06, 0.94])))
            * pi
            / w
        ),
    )
    if panda:
        # Include the turn over the toes and the rise to the shoulder.
        arc = max(
            (np.max(a[:, 1]) for k, a in lines.items() if k.startswith("Arm ")),
            default=shoulder,
        )
        arm_len = max(arm_len, np.hypot(arc - size * 0.064, size * 0.204))
    arm_counts = taper(peak, max(8, peak - 4), round(arm_len / h) + (1 if panda else 2))
    if panda:
        # Taper to a narrow fold. Keep the last two courses unstuffed so
        # their two layers can disappear into the neck joining round.
        tail = min(4, len(arm_counts) - arm_counts.index(peak) - 1)
        for k in range(tail):
            arm_counts[k - tail] = max(8, peak - 2 * (k + 1))
    for side, suffix, label in [(-1, "L", "слева"), (1, "R", "справа")]:
        outline = lines.get("Foot " + suffix)
        if outline is not None:
            end = edge_count(outline, w)
            foot_counts = taper(max(n, end), end, round(foot_len / h) + 1)
        foot = piece(
            plan,
            "Foot " + suffix,
            "Задняя лапка " + label,
            foot_counts,
            "dark" if panda else "fur",
            stuff=True,
            note="Начните от подошвы.",
        )
        for row in foot["rows"][
            (len(foot_counts) if panda else max(2, len(foot_counts) // 4)) :
        ]:
            paint(row, ["fur"] * len(row["colors"]))
        foot["rows"][foot_counts.index(max(foot_counts)) + 1]["blo"] = True
        r = level(body, size * (0.093 if panda else 0.056))
        rim(
            plan,
            foot,
            body,
            r,
            side * radians(74 if panda else 42),
            "Направьте подошву вперёд. Проверьте опору на ровной поверхности.",
            0.70,
        )
        arm = piece(
            plan,
            "Arm " + suffix,
            "Передняя лапка " + label,
            arm_counts,
            "dark" if panda else "fur",
            stuff=True,
            note="Начните от пальчиков. Плечо оставьте мягким.",
        )
        arm["stuff_pct"] = 50
        for row in arm["rows"][
            max(2, round(len(arm_counts) * (0.43 if panda else 0.23))) :
        ]:
            paint(row, ["fur"] * len(row["colors"]))
        # Flat shoulder seam, then a second anchor near the wrist to hold the pose.
        r = min(level(body, shoulder), len(body["rows"]) - 1)
        last = len(arm_counts)
        pairs = []
        for j in range(arm_counts[-1] // 2):
            dest = at(body, r, side * radians(54), j - (arm_counts[-1] // 2 - 1) / 2)
            for k in (j + 1, arm_counts[-1] - j):
                pairs.append([stitch(arm, last, k), dest])
        join(plan, "SEW", pairs, "Сложите плечо пополам, пришейте через оба слоя.")
        wrist = level(body, size * (0.073 if panda else 0.255))
        join(
            plan,
            "GLUE",
            [
                [
                    stitch(arm, 3, s),
                    at(body, wrist, side * radians(24 if panda else 31), s - 1),
                ]
                for s in (1, 2)
            ],
            "Поверните пальчики вперёд и прихватите запястье к туловищу.",
        )
        for p in (arm, foot):
            if panda:
                for s in (1, 3, 5, 7):
                    plan["embroidery"].append(
                        {
                            "ru": "Светлый коготок, два коротких стежка вплотную",
                            "color": "cream",
                            "refs": [stitch(p, 2, s), stitch(p, 2, s + 1)],
                        }
                    )
            else:
                for s in (2, 5):
                    plan["embroidery"].append(
                        {
                            "ru": "Утяжка между пальчиками",
                            "color": "fur",
                            "refs": [
                                stitch(p, 1, s),
                                stitch(p, 2, round(s * count(p, 2) / 6)),
                            ],
                        }
                    )


def seed(plan, body, xyz, lab):
    w, h = plan["gauge"]
    v = xyz[
        (lab == 201)
        & (np.abs(xyz[:, 0]) < 0.12 * plan["size"])
        & (xyz[:, 2] > 0.2 * plan["size"])
    ]
    low, high = np.quantile(v[:, 1], [0.025, 0.975])
    diameter = np.ptp(np.quantile(v[:, 0], [0.08, 0.92]))
    peak = max(8, even(0.71 * pi * diameter / w))
    # Preserve clearance below the smile even when the prop tilts up.
    high = min(high, plan["landmarks"]["smile_y"] - 1.4 * h)
    length = max(7, 1 + round((high - low) / (1.04 * h)))
    ns = [
        max(4, even(peak * np.sin(pi * t) ** 0.56))
        for t in np.linspace(0.05, 0.92, length)
    ]
    ns[0], ns[-1] = 4, 6
    for i in range(1, length):
        ns[i] = min(ns[i], 2 * ns[i - 1])
    for i in reversed(range(length - 1)):
        ns[i] = min(ns[i], 2 * ns[i + 1])
    plan["palette"]["husk"] = "#996438"
    plan["color_names"]["husk"] = "ореховый"
    prop = piece(
        plan,
        "Seed",
        "Семечко",
        ns,
        "husk",
        "closed",
        True,
        "Начните с острого конца. После набивки слегка сплющите семечко.",
        "prop",
    )
    prop["stuff_pct"] = 50
    for fraction in (0.18, 0.38, 0.62, 0.82):
        plan["embroidery"].append(
            {
                "ru": "Продольная бороздка на семечке",
                "color": "dark",
                "refs": [
                    stitch(prop, i + 1, int(n * fraction) + 1)
                    for i, n in enumerate(ns)
                    if i % 2 == 0
                ],
            }
        )
    pairs = []
    for i in range(length // 2, length - 1, 2):
        rr = level(body, high - (high - low) * i / (length - 1))
        pairs.append([stitch(prop, i + 1, 1), at(body, rr, 0, (length / 2 - i) * 0.2)])
    join(
        plan,
        "GLUE",
        pairs,
        "Прихватите только нижнюю половину к животику. Наклоните острый конец чуть вправо, если смотреть на мордочку. Между ним и шеей оставьте проход для шарфа.",
    )
    for side, name in [(-1, "Arm L"), (1, "Arm R")]:
        r = length // 2 + 1
        join(
            plan,
            "GLUE",
            [[[name, 1, 3], stitch(prop, r, round(ns[r - 1] * (0.5 + side * 0.25)))]],
            "Прихватите ладошку к боку семечка.",
        )


def tail(plan, body, xyz, lab):
    w, h = plan["gauge"]
    size = plan["size"]
    back = xyz[(lab < 200) & (xyz[:, 2] < -0.2 * size) & (xyz[:, 1] < 0.32 * size)]
    dx, dy, _ = np.ptp(np.quantile(back, [0.04, 0.96], axis=0), axis=0)
    n = max(10, even(0.62 * dy * pi / w))
    ns = taper(n, 6, max(10, round(1.15 * dx / h)))
    tail = piece(
        plan,
        "Tail",
        "Полосатый хвост",
        ns,
        "fur",
        "closed",
        True,
        "Вяжите от рыжего кончика. Уложите дугой вокруг спинки.",
    )
    tail["stuff_pct"] = 45
    for i, row in enumerate(tail["rows"]):
        if int(6 * i / len(ns)) % 2:
            paint(row, ["cream"] * ns[i])
    pairs = []
    # The attachment is measured at the upper edge of the low curled tail.
    # A seam at the base displaces the feet when the tube is stuffed.
    r = level(body, 0.19 * size)
    for i in range(1, len(ns), 2):
        phi = pi + (i / (len(ns) - 1) - 0.5) * radians(151)
        pairs.append([stitch(tail, i + 1, 1), at(body, r, phi)])
    join(plan, "GLUE", pairs, "Закрепите вдоль спинки, сохранив полосы вертикальными.")
