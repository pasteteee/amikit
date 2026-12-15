"""A removable fox scarf with an elliptic neckband and a striped front tab."""

import numpy as np

from .core import join, piece


def _swatch(image, box, fallback):
    h, w = image.shape[:2]
    x, y, X, Y = np.rint(np.array(box) * [w, h, w, h] / 1254).astype(int)
    area = image[y:Y, x:X, :3]
    if not area.size:
        return fallback
    rgb = np.median(area.reshape(-1, 3), axis=0)
    return "#" + "".join(f"{round(v):02x}" for v in rgb)


def _strip(plan, name, label, cols, count, note):
    return piece(
        plan,
        name,
        label,
        [cols + 1] + [cols] * (count - 1),
        "teal",
        kind="strip",
        group="wear",
        note=note,
    )


def _record(part, j, xyz):
    # Store in hook order. frames() and binding() undo this alternating
    # direction when connecting adjacent rows in a common surface frame.
    row = xyz[::-1] if j % 2 else xyz
    part.setdefault("surface_cm", []).append(row.round(5).tolist())


def _band(plan, scale):
    w, h = plan["gauge"]
    rx, rz = 4.16 * scale, 3.35 * scale
    cols = max(3, round(1.45 * scale / w))
    # Equal lengths on the ellipse prevent tight turns at the shoulders.
    a = np.linspace(-np.pi, np.pi, 2049)
    arc = np.r_[
        0, np.cumsum(np.hypot(rx * np.diff(np.sin(a)), rz * np.diff(np.cos(a))))
    ]
    count = max(12, round(arc[-1] / h))
    angles = np.interp((np.arange(count) + 0.5) * arc[-1] / count, arc, a)
    band = _strip(
        plan,
        "Fox Band",
        "Бирюзовый шарф",
        cols,
        count,
        "Вяжите поперёк от затылка поворотными рядами. Наборный край оставьте эластичным. "
        "Оберните полосу вокруг шеи, опустив передний край под подбородок. "
        "Сзади соедините короткие края встык двумя парами завязок из пряжи. "
        "Для снятия развяжите их. К игрушке шарф не пришивайте.",
    )
    for j, angle in enumerate(angles):
        n = len(band["rows"][j]["colors"])
        v = np.linspace(0.5, -0.5, n)
        # Rounded cross section, slightly lower at the throat.
        roll = scale * (0.09 - 0.34 * v**2)
        x = (rx + roll) * np.sin(angle)
        z = (rz + roll) * np.cos(angle)
        y = scale * (
            6.72 - 0.13 * np.cos(angle) + 0.15 * np.sin(angle) ** 2
        ) + v * w * (cols - 1)
        _record(band, j, np.column_stack((x, y, z)))
    return band


def _stripes(image):
    # Measure the two horizontal stripes along the centre of the tab.
    h, w = image.shape[:2]
    y, x = np.rint(np.array([663, 395]) * [h, w] / 1254).astype(int)
    Y, X = np.rint(np.array([951, 442]) * [h, w] / 1254).astype(int)
    data = image[y:Y, x:X, :3]
    if data.size:
        r, g, b = np.median(data, axis=1).T
        yellow = (r > 190) & (g > 140) & (b < 0.74 * g)
        marks = np.flatnonzero(np.diff(np.r_[0, yellow, 0]))
        runs = [(a, b) for a, b in marks.reshape(-1, 2) if b - a >= 0.04 * len(r)]
        if len(runs) == 2:
            return [(1 - (a + b) / (2 * len(r)), (b - a) / len(r)) for a, b in runs]
    return [(0.24, 0.11), (0.45, 0.11)]


def add(plan, image):
    """Add the scarf and its visible front fold, independently of the toy."""
    image = np.asarray(image)
    scale = plan["size"] / 16
    w, h = plan["gauge"]
    plan["palette"].update(
        teal=_swatch(image, (556, 708, 735, 756), "#04aba0"),
        yellow=_swatch(image, (363, 813, 478, 831), "#ffdf67"),
    )
    plan.setdefault("color_names", {}).update(teal="бирюзовый", yellow="жёлтый")
    band = _band(plan, scale)
    cols = max(3, round(1.89 * scale / w))
    count = max(6, round(3.68 * scale / h))
    end = _strip(
        plan,
        "Fox End",
        "Полосатый конец шарфа",
        cols,
        count,
        "Начните снизу. При смене цвета завершите последний столбик предыдущего "
        "ряда новой нитью. Расправьте полоски и спрячьте концы с изнанки. "
        "Слегка сузьте верхний край при пришивании.",
    )
    stripes = sorted(_stripes(image))
    last = 0
    for i, (position, fraction) in enumerate(stripes):
        length = max(1, round(fraction * count))
        start = max(last + 1, round(position * count - 0.5 * length))
        start = min(start, count - length - (3 if i == 0 else 1))
        for row in end["rows"][start : start + length]:
            row["colors"] = ["yellow"] * cols
        last = start + length
    for j, row in enumerate(end["rows"]):
        t = j / (count - 1)
        v = np.linspace(-0.5, 0.5, len(row["colors"]))
        centre = -2.80 + 0.44 * t**1.65
        x = scale * centre + v * w * (cols - 1) * (1.07 - 0.19 * t**2)
        y = scale * (3.80 + 3.52 * t + 0.12 * v**2 - 0.08 * v) + h * 0.4 * (1 - t)
        neck = 3.35 * np.sqrt(np.clip(1 - (x / (4.16 * scale)) ** 2, 0, 1)) * scale
        fold = np.clip((t - 0.34) / 0.66, 0, 1)
        fold = fold * fold * (3 - 2 * fold)
        z = (
            (1 - fold) * scale * (4.24 + 0.18 * v)
            + fold * (neck + 0.94 * w)
            + 0.14 * scale * (1 - 4 * v * v)
        )
        _record(end, j, np.column_stack((x, y, z)))
    # Match the two garment edges only. The order of the last tab row
    # depends on its parity, and the band top alternates between 1 and N.
    targets = np.asarray(
        [row[-1 if i % 2 else 0] for i, row in enumerate(band["surface_cm"])]
    )
    top = np.asarray(end["surface_cm"][-1])
    front = np.flatnonzero(targets[:, 2] > 0)
    pairs = []
    for s, point in enumerate(top, 1):
        k = int(np.argmin(np.linalg.norm(targets[front] - point, axis=1)))
        i = int(front[k])
        pairs.append(
            [
                ["Fox End", count, s],
                ["Fox Band", i + 1, len(band["surface_cm"][i]) if i % 2 else 1],
            ]
        )
        front = np.delete(front, k)
    join(
        plan,
        "SEW",
        pairs,
        "Пришейте верхний край полосатого конца к верхней кромке шарфа слева, "
        "если смотреть на лису спереди. Нижний конец оставьте свободным.",
    )

    body = next((p for p in plan["pieces"] if p["name"] == "Body"), None)
    head = next((p for p in plan["pieces"] if p["name"] == "Head"), None)
    if not body or not head:
        return
    # Distributed temporary pins keep the open strip wrapped in the editor.
    # They are excluded from both the garment pattern and assembly seams.
    for parent, top_edge in [(body, True), (body, False)]:
        ring_id = min(
            range(len(parent["y"])),
            key=lambda j: abs(parent["y"][j] - (6.45 if top_edge else 5.45) * scale),
        )
        rim = np.asarray(parent["surface_cm"][ring_id])
        guides = []
        for j in np.unique(np.r_[np.arange(1, len(targets), 2), len(targets) - 1]):
            strip = np.asarray(band["surface_cm"][j])
            k = int(np.argmax(strip[:, 1]) if top_edge else np.argmin(strip[:, 1]))
            # Leave both selvages free outside the temporary attachment.
            k = 1 if k == 0 else len(strip) - 2
            index = int(np.argmin(np.linalg.norm(rim - strip[k], axis=1)))
            guides.append(
                [
                    ["Fox Band", int(j) + 1, k + 1],
                    [parent["name"], ring_id + 1, index + 1],
                ]
            )
        join(plan, "GLUE", guides, "Только для примерки.", preview=True)
    # Stop the flap from twisting around the back of the neck.
    ring_id = min(range(len(body["y"])), key=lambda j: abs(body["y"][j] - 3.65 * scale))
    rim = np.asarray(body["surface_cm"][ring_id])
    point = np.asarray(end["surface_cm"][1])[cols // 2]
    index = int(np.argmin(np.linalg.norm(rim - point, axis=1)))
    join(
        plan,
        "GLUE",
        [[["Fox End", 2, cols // 2 + 1], ["Body", ring_id + 1, index + 1]]],
        "Только для примерки.",
        preview=True,
    )
