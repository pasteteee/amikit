"""Build the two seated-animal patterns from measurements and sewing constraints."""

from math import pi

import numpy as np

from . import colorfield, ears, face, held, relief, sculpt, shape, surface, trace
from .core import join, paint, piece, validate
from .limbs import ear_pair, paws, seed, tail
from .sewing import angle, at, count, level, rim, stitch
from .wear import add_wear


def base(plan, xyz, lab, panda, m, sections=None):
    parts = []
    for i, data in enumerate(surface.profile(xyz, lab, plan["gauge"], panda)):
        rings = shape.fit(
            xyz,
            lab,
            plan["gauge"],
            panda,
            data,
            "Head" if i else "Body",
            sections=sections,
            landmarks=m,
        )
        p = piece(
            plan,
            "Head" if i else "Body",
            ("Голова" if i else "Туловище") if panda else "Туловище и голова",
            data["counts"],
            "fur",
            "open" if panda else "closed",
            True,
            "Вяжите от макушки к шее."
            if i
            else "Начните от донышка. Отметьте середину спинки.",
        )
        p.update(y=data["y"], target_counts=data["target"], stuff_pct=90)
        p["surface_cm"] = [ring.round(4).tolist() for ring in rings]
        for j in range(1, len(rings)):
            before, after = len(rings[j - 1]), len(rings[j])
            row = p["rows"][j]
            row["ops"] = shape.shape_ops(
                rings[j - 1 if before < after else j], before, after, row["ops"]
            )
            if not panda:
                row["ops"] = sculpt.cheek_ops(rings[j - 1], rings[j], row["ops"], m, j)
            pts = rings[j].copy()
            pts[:, 0] -= pts[:, 0].mean()
            paint(row, face.colours(pts, m, panda))
        if not panda:
            sculpt.blush(p, rings, m, plan["gauge"])
        parts.append(p)
    if panda:
        b, h = parts
        rb, rh = len(b["rows"]), len(h["rows"])
        n = count(b, rb)
        join(
            plan,
            "SEW",
            [[stitch(b, rb, j), stitch(h, rh, n + 1 - j)] for j in range(1, n + 1)],
            "Совместите метки спинки и середины переда. Сшейте открытые края по кругу. "
            "Перед последними стежками добавьте наполнитель в шею.",
        )
    return parts[0], parts[-1]


def features(plan, host, m, panda, contour=None):
    w, h = plan["gauge"]

    def mark(x, y):
        r = level(host, y)
        if host.get("surface_cm"):
            ring = np.asarray(host["surface_cm"][r - 1])
            # The stuffed profile is rarely circular. Use the actual front
            # arc instead of predicting an angle from circumference.
            dist = abs(ring[:, 0] - ring[:, 0].mean() - x)
            dist[ring[:, 2] < ring[:, 2].mean()] = np.inf
            return stitch(host, r, int(dist.argmin()) + 1)
        return at(host, r, angle(host, r, x, w))

    def sew(label, refs):
        plan["embroidery"].append({"ru": label, "refs": refs, "color": "ink"})

    eyes = [mark(side * m["eye_x"], m["eye_y"]) for side in (-1, 1)]
    plan["eyes"] = {"mm": int(m["eye_mm"]), "refs": eyes}
    for side, label in [(-1, "слева"), (1, "справа")]:
        x, y = m["brow_x"], m["brow_y"]
        half = max(w, m["brow_width"] / 2)
        sew(
            "Бровь " + label + ". Слегка приподнимите внутренний край",
            [
                mark(side * (x - half), y),
                mark(side * x, y + m["brow_arch"]),
                mark(side * (x + half), y - m["brow_drop"]),
            ],
        )
        plan["embroidery"][-1].update(
            feature="brow", arch_cm=m["brow_arch"], drop_cm=m["brow_drop"]
        )
        plan["embroidery"][-1]["ru"] += (
            f". Выгните дугу на {max(1, round(10 * m['brow_arch']))} мм, внешний конец опустите на {max(1, round(10 * m['brow_drop']))} мм"
        )
    if not panda:
        sculpt.tucks(plan, host, m, eyes)

    if panda:
        n = max(12, 2 * round(m["smile_width"] * 1.45 * pi / (2 * w)))
        if contour is not None:
            n = max(12, trace.edge_count(np.vstack([contour, contour[0]]), w))
        muzzle = piece(
            plan,
            "Muzzle",
            "Мордочка",
            list(range(6, n, 6)) + [n],
            "cream",
            stuff=True,
            note="Отметьте верх носика и нижнюю середину. Распределите две небольшие порции наполнителя по сторонам от середины, верх оставьте пологим.",
        )
        muzzle["stuff_pct"] = 25
        r = level(host, (m["nose_y"] + m["smile_y"]) / 2)
        rim(
            plan,
            muzzle,
            host,
            r,
            0,
            "Совместите середину с выступом под глазами. Верхний край расположите между глазками.",
            0.8,
        )
        if contour is not None:
            # Match the seam to the measured lip, without circular phase drift.
            guide = relief.sample(contour, n)
            plan["joins"][-1]["relief_cm"] = guide.round(4).tolist()
            muzzle["note"] += (
                f" Ширина по булавкам {np.ptp(guide[:, 0]):.1f} см, высота {np.ptp(guide[:, 1]):.1f} см. Сначала закрепите низ, боковые точки и переносицу, затем пройдите по всем меткам шва."
            )
        # The rim maps stitch 1 to the lower edge on a top-down head.
        ring = min(len(muzzle["rows"]) - 1, max(2, round(m["smile_width"] / (2 * w))))
        width = count(muzzle, ring)
        nose_refs = [stitch(muzzle, ring, width // 2 + s) for s in (-1, 0, 1, 2)]
        centre = stitch(muzzle, 1, 1)
        mouth = (
            [stitch(muzzle, ring, round(width * f)) for f in (0.76, 0.91)]
            + [centre]
            + [stitch(muzzle, ring, round(width * f)) for f in (0.17, 0.31)]
        )
    else:
        r = level(host, m["nose_y"])
        nose_refs = [at(host, r, 0, dx) for dx in (-1.5, -0.5, 0.5, 1.5)]
        x, y = max(2 * w, m["smile_width"] / 2), m["smile_y"]
        # Anchor both arcs below the smile line even when the measured
        # curve is shallower than a row. Keep the vertical on one column.
        mid = min(r - 1, level(host, y))
        low = min(mid - 1, level(host, y - max(h * 0.65, m["smile_depth"])))
        centre = at(host, mid, 0, -0.5)
        mouth = (
            [
                at(host, rr, angle(host, rr, k * x, w))
                for k, rr in [(-1, mid), (-0.5, low)]
            ]
            + [centre]
            + [
                at(host, rr, angle(host, rr, k * x, w))
                for k, rr in [(0.5, low), (1, mid)]
            ]
        )

    nose_size = max(5, round(m["nose_width"] * 2 / w))
    nose = piece(
        plan,
        "Nose",
        "Носик",
        list(range(6, nose_size, 6)) + [nose_size] * 2,
        "ink",
        note="Сформируйте мягкий треугольник с вершиной вниз.",
    )
    last = len(nose["rows"])
    n = count(nose, last)
    join(
        plan,
        "GLUE",
        [
            [stitch(nose, last, j + 1), ref]
            for j, ref in zip(
                (0, n // 4, n // 2, 3 * n // 4), [nose_refs[i] for i in (0, 1, 3, 2)]
            )
        ],
        "Прихватите носик по краю, слегка сожмите нижний угол.",
    )
    # Needlework is finer than the crochet grid. The central puncture is
    # between posts on an even course, or in the middle of the magic ring.
    position = (
        "центр кольца мордочки"
        if panda
        else "промежуток между двумя средними петлями ряда"
    )
    sew(
        f"От нижней кромки носика проложите вертикальный стежок в {position}",
        [nose_refs[1], centre],
    )
    plan["embroidery"][-1]["feature"] = "philtrum"
    sew(
        "Улыбка. Середина совпадает с концом вертикального стежка. "
        "Поднимите уголки на половину высоты ряда, каждую дугу прихватите внизу",
        mouth,
    )
    plan["embroidery"][-1]["feature"] = "smile"
    if "nose_peak_cm" in m:
        spacing = round(2 * m["eye_x"] * 10)
        drop = round((m["eye_y"] - m["nose_y"]) * 10)
        wraps = max(5, round(4 * m["nose_width"] / w))
        plan["nose_wraps"] = wraps
        if m.get("eye_peaks_cm"):
            plan["finish"].append(
                "Для глаз подберите тёмно-карие полусферы с почти чёрным зрачком. При вышивке обведите зрачок узким карим ободком, оставляя светлую точку сверху слева. Совместите центры с выпуклостями под бровями."
            )
        plan["finish"].extend(
            [
                f"Проверьте мордочку спереди до фиксации глаз. Между центрами глаз по прямой около {spacing} мм. Центр носа ниже линии глаз на {drop} мм. Сверяйте эти размеры после набивки, поправляя посадку между столбиками.",
                f"Уложите поверх вязаного носика {wraps} стежков гладью шоколадной нитью. Начните от центра, закройте основу параллельными стежками сверху вниз. Снизу сведите их к середине. Слегка подтяните нижнюю точку.",
                "Каждую бровь закрепите мелким поперечным стежком на вершине дуги, концы уведите под полотно.",
            ]
        )
        if panda:
            plan["finish"].append(
                "Оставьте под мордочкой немного свободного места при набивке головы. Прижмите основу, закрепите нижнюю середину, затем поочерёдно пройдите левую и правую стороны. Край не должен свисать под подбородком."
            )
    plan["finish"].append(
        "Для вышитых глаз добавьте по одному маленькому белому блику сверху слева."
    )


def build(
    xyz,
    rgb,
    labels,
    concept,
    panda,
    gauge=(0.5, 0.445),
    boundaries=None,
    *,
    sections=None,
):
    size = float(np.ptp(xyz[:, 1]))
    m = face.measure(xyz, rgb, labels, concept, panda)
    colorfield.register_face(m, xyz, rgb, labels, panda)
    contour = relief.register(m, xyz, labels, panda, rgb)
    plan = {
        "title": "Малая панда в клубничном берете"
        if panda
        else "Хомяк в шарфе с семечком",
        "gauge": list(gauge),
        "size": round(size, 2),
        "bounds_cm": [xyz.min(0).tolist(), xyz.max(0).tolist()],
        "landmarks": m,
        "pieces": [],
        "joins": [],
        "finish": [],
        "embroidery": [],
        "palette": {
            "fur": "#ae5029" if panda else "#e9ac53",
            "cream": "#ffe5be",
            "blush": "#f59f77",
            "dark": "#553125",
            "ink": "#301c19",
            "paw": "#f6bf83",
        },
        "color_names": {
            "fur": "рыжий" if panda else "медовый",
            "cream": "сливочный",
            "blush": "персиковый",
            "dark": "каштановый",
            "ink": "шоколадный",
            "paw": "песочный",
        },
    }
    body, head = base(plan, xyz, labels, panda, m, sections)
    features(plan, head, m, panda, contour)

    lines = trace.outlines(boundaries or {}, gauge[0], panda)
    ear_pair(plan, head, xyz, labels, panda, lines)
    paws(plan, body, xyz, labels, panda, lines)
    if panda:
        from .panda_fit import measure as measure_panda

        plan["panda_measurements"] = measure_panda(xyz, labels, size)
        tail(plan, body, xyz, labels)
    else:
        seed(plan, body, xyz, labels)
        plan["held_cm"] = held.measure(xyz, labels, size)
    add_wear(plan, xyz, labels, panda)
    if lines or contour is not None:
        trace.register(plan, panda, lines)
    colorfield.apply(plan, xyz, rgb, labels, panda)
    ears.register(plan, sections, labels, rgb, panda)
    from .contact import secure

    secure(plan, body, panda, lines)
    validate(plan)
    return plan
