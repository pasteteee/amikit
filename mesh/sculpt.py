"""Continuous cheek shaping, worked from the feet up on the body spiral."""

import numpy as np

from .core import paint
from .sewing import level, stitch


def _span(m):
    return max(0.075 * m["height"], m["eye_y"] - m["cheek_y"], m["cheek_width"])


def allowance(rings, m, corrected, target):
    """Retain local circumference instead of smoothing the jowls into the neck.

    Estimate how much of the bulge stands proud of the straight line from the
    neck to the temples. No extra ease is added to a flat or tapered profile.
    """
    ys = np.array([r[0, 1] for r in rings])
    span = _span(m)
    widths = np.array([np.ptp(r[:, 0]) for r in rings])
    centre = m["cheek_y"]
    ends = centre + np.array([-1.15, 1.15]) * span
    baseline = np.interp(ys, ends, np.interp(ends, ys, widths))
    peak = np.clip((widths - baseline) / (0.04 * m["height"]), 0, 1)
    weight = peak * np.clip(1.5 - abs(ys - centre) / span, 0, 1)
    return corrected + weight * np.maximum(0, target - corrected)


def _side(ring):
    """Fold the two sides together in the working direction, nape to front."""
    n = len(ring) // 2
    x, z = (ring[:, [0, 2]] - ring[:, [0, 2]].mean(axis=0)).T
    return (abs(x[:n]) + abs(x[::-1][:n])) / 2, (z[:n] + z[::-1][:n]) / 2


def cheek_ops(previous, current, ops, m, phase):
    """Concentrate changes on the front slopes, straddling each cheek apex.

    Evaluate local radial expansion over corresponding angular sectors.
    Changing the working positions, not adding an applique, creates the volume.
    """
    delta = len(current) - len(previous)
    n = min(len(previous), len(current))
    if not delta or n < 12 or delta % 2 or n % 2:
        return ops
    y = 0.5 * (previous[0, 1] + current[0, 1])
    distance = (y - m["cheek_y"]) / _span(m)
    if abs(distance) > 1.18 or delta * distance > 0.25 * abs(delta):
        return ops
    narrow, wide = (previous, current) if delta > 0 else (current, previous)
    x, z = _side(narrow)
    xx, zz = _side(wide)
    angle = np.arctan2(x, z)
    angles = np.arctan2(xx, zz)
    order = np.argsort(angles)
    growth = np.maximum(
        0, np.interp(angle, angles[order], np.hypot(xx, zz)[order]) - np.hypot(x, z)
    )
    focus = np.exp(-0.5 * ((x - m["cheek_x"]) / (0.64 * _span(m))) ** 2) * (z > 0)
    if not focus.any():
        return ops
    weight = focus * (0.55 + np.minimum(1, growth / (0.02 * m["height"])))
    middle = int(np.argmax(weight))
    # Centre-to-centre pitch is at least two posts for these small bulges.
    half = n // 2
    count = abs(delta) // 2
    desired = (
        middle + 2 * (np.arange(count) - (count - 1) / 2) + (phase % 2 - 0.5) * 0.9
    )
    start = max(0, min(round(desired[0]), half - 1 - 2 * (count - 1)))
    slots = set(range(start, start + 2 * count, 2))
    if max(slots) >= half:
        return ops
    slots.update(n - 1 - s for s in list(slots))
    return [("inc" if delta > 0 else "dec") if i in slots else "sc" for i in range(n)]


def blush(host, rings, m, gauge):
    """Crochet both peach patches into the cheek fabric. Avoid split increases."""
    w, h = gauge
    peak = level(host, m["cheek_y"]) - 1
    radius = max(0.5 * m["cheek_width"], 0.60 * h)
    for j, (row, ring) in enumerate(zip(host["rows"], rings, strict=True)):
        if not j:
            continue
        dy = abs(ring[0, 1] - m["cheek_y"]) / radius
        if dy >= 1 and j != peak:
            continue
        x, z = _side(ring)
        valid = np.flatnonzero((z > 0) & (x > 0.07 * m["height"]))
        if not len(valid):
            continue
        centre = int(valid[np.argmin(abs(x[valid] - m["cheek_x"]))])
        count = min(
            len(x) - 1, max(2, round(2 * radius * np.sqrt(max(0.1, 1 - dy * dy)) / w))
        )
        a = max(0, min(centre - count // 2, len(x) - count - 1))
        chosen = set(range(a, a + count))
        colors = row["colors"].copy()
        # Colours follow entire output groups of a single increase.
        k = 0
        for op in row["ops"]:
            end = k + 1 + int(op == "inc")
            if any(min(t, len(colors) - 1 - t) in chosen for t in range(k, end)):
                colors[k:end] = ["blush"] * (end - k)
            k = end
        paint(row, colors)


def tucks(plan, host, m, eyes):
    """Plan two hidden tightening loops through the nape and lower eye rims."""
    r = level(host, m["cheek_y"] - 1.3 * _span(m))
    peak = level(host, m["cheek_y"])
    n = len(host["rows"][r - 1]["colors"])
    width = np.ptp(np.array(host["surface_cm"][peak - 1])[:, 0])
    measurement = f"{width:.1f}".replace(".", ",")
    host["note"] += (
        f" Щёки вывязываются вместе с головой. В районе ряда {peak} направляйте "
        "прибавки под глаза, сохраняя метку спинки. Румянец вяжите персиковой нитью. "
        "После установки глаз и до сужения макушки вложите в обе щёки по несколько "
        "маленьких порций наполнителя. Разведите их пальцами к бокам и вперёд. "
        f"Проверьте ширину на уровне щёк около {measurement} см. "
        "Не растягивайте петли до просветов. Оставьте под глазами немного податливого полотна."
    )
    plan["sculpting"] = []
    instructions = []
    for sign, label, eye in zip((1, -1), ("слева", "справа"), eyes, strict=True):
        anchor = 1 + max(1, round(n * 0.065))
        s = anchor if sign > 0 else n + 1 - anchor
        _, er, es = eye
        refs = [
            stitch(host, r, s),
            stitch(host, er, es),
            stitch(host, er, es + sign),
            stitch(host, r, s + sign),
        ]
        plan["sculpting"].append(
            {"side": label, "refs": refs, "kind": "lower_eye_to_nape"}
        )
        instructions.append(
            f"{label} " + " → ".join(f"р. {rr}, п. {ss}" for _, rr, ss in refs)
        )
    host["note"] += (
        "\n\n**Утяжка после набивки**. До вышивки и примерки шарфа проложите две отдельные "
        "нити в тон шерсти длинной тупой иглой. Введите иглу на затылке, выведите "
        "под глазом, обогните один столбик по нижнему краю глаза и вернитесь сквозь "
        "наполнитель к затылку. Не прокалывайте шайбу. Порядок точек — "
        + " и ".join(instructions)
        + ". Поочерёдно подтягивайте концы до лёгкого углубления "
        "под каждым глазом. Проверьте высоту глаз и выпуклость щёк спереди и сбоку. "
        "При складках ослабьте натяжение. Свяжите концы попарно и спрячьте узелки внутри."
    )


def tension(plan, ids, targets):
    """Paired internal thread pulls in the blocking solver's centimetre frame.

    Two legs of one thread share the load at the eye. Apply equal opposing
    pulls to their nape anchors so the thread never translates the entire toy.
    The solver spreads the pull to the surrounding fabric via its edge terms.
    """
    loads = np.zeros_like(targets, dtype=float)
    for tuck in plan.get("sculpting", ()):
        if tuck.get("kind") != "lower_eye_to_nape":
            continue
        start, inside, outside, end = (ids[tuple(ref)] for ref in tuck["refs"])
        for nape, eye in ((start, inside), (end, outside)):
            direction = targets[nape] - targets[eye]
            distance = np.linalg.norm(direction)
            if distance < 1.0e-8:
                continue
            # The attachment is compliant. Keep the requested displacement
            # below a stitch width, and cap it for very small heads.
            depth = min(0.34 * plan["gauge"][0], 0.025 * distance)
            pull = 1.8 * depth * direction / distance
            loads[eye] += pull
            loads[nape] -= pull
    return loads
