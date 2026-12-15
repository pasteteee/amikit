"""Measured lofts and projected stitch colours for the frontal fox portrait."""

import numpy as np

from .core import paint


def _refs(piece, points):
    posts = [
        (i, j, p)
        for i, ring in enumerate(piece["surface_cm"], 1)
        for j, p in enumerate(ring, 1)
        if p[2] > 0
    ]
    xyz = np.array([p for _, _, p in posts])
    refs = []
    for target in points:
        distance = ((xyz[:, :2] - target) ** 2).sum(1)
        i, j, _ = posts[np.argmin(distance)]
        refs.append([piece["name"], i, j])
    return refs


def _project(piece, image, scale, ear=False):
    for row, ring in zip(piece["rows"], piece["surface_cm"]):
        x, y, z = np.asarray(ring).T
        u = np.rint(627 + x / scale).astype(int)
        v = np.rint(1240 - y / scale).astype(int)
        r, g, b = image[v, u, :3].astype(float).T
        if ear:
            # At the seam the face hides the lower part of the ear lining.
            cream = (g > 156) & (b > 100) & (b < 250) & (z > z.mean())
            colors = np.where(cream, "cream", "fur")
        else:
            # The orange coat has almost no blue pigment. Continue the
            # lighter mask underneath the separately fixed eyes and muzzle.
            mask = (b > 72) & (b < 245) & (g > 85) & (r > 110)
            mask &= (v >= 299) & (v < 680) & (z > 0)
            # Extend mask beneath the scarf, without transferring its yarn.
            mask |= (abs(u - 627) < 218) & (v >= 402) & (v < 693) & (z > 0)
            blush = mask & (r - g > 51) & (b - g > -12) & (v > 480) & (v < 590)
            colors = np.where(blush, "blush", np.where(mask, "cream", "fur"))
        paint(row, colors.tolist())


def _ear(side, head, image, scale, loft, attach):
    # Pixel coordinates of paired outer/inner edges. The seam climbs
    # towards the crown, so the rows tilt progressively towards the skull.
    contour = np.array(
        [
            [309, 15, 309, 15, 0],
            [273, 24, 351, 25, 21],
            [249, 53, 389, 42, 40],
            [228, 100, 420, 63, 56],
            [211, 156, 450, 87, 67],
            [201, 226, 478, 115, 74],
            [203, 301, 499, 143, 77],
            [229, 390, 518, 164, 73],
        ],
        dtype=float,
    )
    outer, low, inner, high, depth = contour.T
    mid = (low + high) / 2
    profile = (
        np.column_stack(
            [
                side * (627 - (outer + inner) / 2),
                mid - 15,
                -24 + 0 * mid,
                (inner - outer) / 2,
                depth,
            ]
        )
        * scale
    )
    ear = loft(
        "Ear " + ("L" if side < 0 else "R"),
        "Левое ухо" if side < 0 else "Правое ухо",
        profile.tolist(),
        "fur",
        closed=False,
        stuff=20,
        note="Вяжите от кончика вниз. Оставьте светлый треугольник спереди, расправьте края и слегка вдавите середину.",
    )
    levels = []
    for i, row in enumerate(ear["surface_cm"]):
        ring = np.array(row, dtype=float)
        d = 15 + ring[:, 1].mean() / scale
        tilt = np.interp(d, mid, (low - high) / np.maximum(inner - outer, 1))
        ring[:, 1] = (1240 - d) * scale - side * tilt * (ring[:, 0] - ring[:, 0].mean())
        levels.append(round(float(ring[:, 1].mean()), 5))
        ear["surface_cm"][i] = ring.round(5).tolist()
    if "y" in ear:
        ear["y"] = levels
    _project(ear, image, scale, ear=True)
    attach(
        ear,
        head,
        "Закрепите внутренний угол у макушки, наружный ниже, у виска. Пришейте обе стороны по наклонной линии.",
    )


def add(plan, image, loft, attach):
    s = plan["size"] / 1225

    def xy(u, v):
        return [(u - 627) * s, (1240 - v) * s]

    # Half-widths from the exposed cheek and forehead outlines. Below
    # the scarf the neck is inferred, as is the sagittal depth.
    outline = [
        (742.34375, 0, 0),
        (729, 149, 111),
        (700, 257, 188),
        (668, 320, 236),
        (630, 372, 269),
        (575, 409, 291),
        (520, 427, 301),
        (480, 431, 302),
        (428, 424, 300),
        (375, 404, 290),
        (310, 357, 268),
        (250, 295, 230),
        (200, 231, 186),
        (162, 163, 137),
        (143, 118, 100),
        (130, 60, 53),
        (125, 0, 0),
    ]
    profile = [[0, (1240 - v) * s, 0, w * s, d * s] for v, w, d in outline]
    head = loft(
        "Head",
        "Голова",
        profile,
        "fur",
        stuff=83,
        note="Начните снизу, маркер на затылке. Набивайте щёки шире лба, не растягивая светлую маску.",
    )
    _project(head, image, s)
    eyes = [xy(468, 449), xy(786, 449)]
    plan["eyes"] = {"mm": round(920 * s), "refs": _refs(head, eyes), "xy_cm": eyes}
    for side in (-1, 1):
        _ear(side, head, image, s, loft, attach)

    def patch(name, label, color, rows, fill, note):
        shape = [[*xy(627, v), depth * s, rx * s, ry * s] for v, depth, rx, ry in rows]
        return loft(
            name, label, shape, color, axis="z", closed=False, stuff=fill, note=note
        )

    muzzle = patch(
        "Muzzle",
        "Мордочка",
        "cream",
        [
            (553, 378, 0, 0),
            (553, 371, 55, 44),
            (553, 351, 99, 78),
            (553, 321, 130, 103),
            (553, 274, 145, 116),
        ],
        58,
        "Наберите кольцо по центру мордочки. Слегка набейте деталь и сохраните горизонтальный овал.",
    )
    # Conform the oval opening to the actual sloped cheeks instead of
    # leaving the chin suspended in front of the head.
    _, levels, _, rx, rz = np.asarray(profile).T
    for i, row in enumerate(muzzle["surface_cm"]):
        ring = np.array(row, dtype=float)
        x, y, z = ring.T
        depth = np.interp(y, levels, rz) * np.sqrt(
            np.maximum(0, 1 - (x / np.interp(y, levels, rx)) ** 2)
        )
        z += (depth - 274 * s) * np.clip((355 * s - z) / (81 * s), 0, 1) ** 2
        muzzle["surface_cm"][i] = ring.round(5).tolist()
    attach(
        muzzle,
        head,
        "Совместите центр с серединой маски. Пришейте по овалу, опуская нижний край к подбородку.",
    )
    nose = patch(
        "Nose",
        "Нос",
        "dark",
        [(481, 400, 0, 0), (482, 393, 27, 22), (487, 358, 40, 33)],
        32,
        "Придайте носу форму треугольника с округлыми углами, сузив нижний край.",
    )
    for i, row in enumerate(nose["surface_cm"]):
        ring = np.array(row, dtype=float)
        ring[:, 0] *= 0.95 + 0.36 * (ring[:, 1] - xy(627, 487)[1]) / (33 * s)
        ring[:, 2] -= 0.46 * (ring[:, 1] - xy(627, 487)[1])
        nose["surface_cm"][i] = ring.round(5).tolist()
    attach(
        nose,
        muzzle,
        "Пришейте широким краем вверх по центру верхней половины мордочки.",
    )
    # Two curves share the raised centre, with a distinct cusp there.
    for side in (-1, 1):
        path = [
            xy(628 + side * x, v)
            for x, v in [(0, 538), (12, 559), (36, 568), (58, 560), (68, 539)]
        ]
        plan["embroidery"].append(
            {
                "feature": "portrait_smile",
                "color": "dark",
                "xy_cm": path,
                "refs": _refs(muzzle, path),
                "ru": "Вышейте левую дугу улыбки от центра под носом стебельчатым швом."
                if side < 0
                else "Из той же точки вышейте правую дугу, поднимая наружный уголок.",
            }
        )
    return head
