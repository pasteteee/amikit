"""Compile a measured 1254px front fox portrait into a multi-part pattern.
The shape profiles are hand-traced guides for this particular reference.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from . import api, fox_face, fox_wear, loft, model
from .core import paint, validate


def _pad(plan, foot, x, y, rx, ry):
    points = np.vstack(foot["surface_cm"])
    ids = [
        [foot["name"], j, k]
        for j, ring in enumerate(foot["surface_cm"], 1)
        for k in range(1, len(ring) + 1)
    ]
    refs = []
    for u, v in [(x - rx, y), (x, y + ry), (x + rx, y), (x, y - ry)]:
        idx = np.argmin(
            np.sum((points[:, :2] - [u, v]) ** 2, axis=1)
            + np.where(points[:, 2] > points[:, 2].max() * 0.77, 0, np.inf)
        )
        refs.append(ids[idx])
    count = max(6, round(2 * rx / (0.23 * plan["gauge"][0])))
    plan["embroidery"].append(
        {
            "refs": refs,
            "feature": "satin_pad",
            "color": "cream",
            "oval_cm": [x, y, rx, ry],
            "passes": count,
            "ru": f"Отметьте границы подушечки {round(rx * 20)} × {round(ry * 20)} мм, начиная слева. Вышейте овал гладью снизу вверх. Число параллельных стежков — {count}.",
        }
    )


def build(path, size=16.0, gauge=(0.38, 0.34)):
    image = np.array(Image.open(path).convert("RGB").resize((1254, 1254)))
    scale = size / 16.0
    plan = {
        "title": "Лисёнок в полосатом шарфе",
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "size": size,
        "gauge": list(gauge),
        "lofted": True,
        "pieces": [],
        "joins": [],
        "eyes": None,
        "embroidery": [],
        "palette": {
            "fur": "#f37924",
            "cream": "#ffebce",
            "blush": "#ff9383",
            "dark": "#693521",
            "ink": "#211817",
            "teal": "#0eaca4",
            "yellow": "#ffdc75",
        },
        "color_names": {
            "fur": "рыжий",
            "cream": "сливочный",
            "blush": "коралловый",
            "dark": "шоколадный",
            "ink": "чёрный",
            "teal": "бирюзовый",
            "yellow": "жёлтый",
        },
        "finish": [
            "Расправьте уши и проверьте симметрию подушечек на обеих стопах.",
            "Оберните шарф вокруг шеи, заправьте свободный край сзади. Не пришивайте его к игрушке.",
        ],
    }
    make = partial(loft.make, plan)
    attach = partial(loft.attach, plan)

    def part(name, ru, profile, color, **kwargs):
        return make(name, ru, np.array(profile) * scale, color, **kwargs)

    body = part(
        "Body",
        "Туловище",
        [
            [0, 0.15, 0, 0, 0],
            [0, 0.38, 0, 2.6, 2.2],
            [0, 1, 0, 3.75, 3.03],
            [0, 2.6, 0, 4.2, 3.43],
            [0, 4.2, 0, 4.04, 3.2],
            [0, 5.6, 0, 3.86, 3.13],
            [0, 6.75, 0, 3.44, 2.81],
            [0, 7.35, 0, 2.7, 2.22],
            [0, 7.6, 0, 0, 0],
        ],
        "fur",
        note="Начните снизу по центру. Маркер проходит по спинке.",
    )
    for row, r in zip(body["rows"], body["surface_cm"]):
        x, y, z = np.array(r).T / scale
        paint(
            row,
            np.where(
                ((x / 2.36) ** 2 + ((y - 3.32) / 2.75) ** 2 < 1) & (z > 0),
                "cream",
                "fur",
            ),
        )
    head = fox_face.add(plan, image, make, attach)
    # Two closed pieces overlap at their caps. Bind the nearest matching
    # latitude at the throat, leaving the garment independent.
    lat = min(range(len(body["rows"])), key=lambda i: abs(body["y"][i] - 6.98 * scale))
    attach(
        body,
        head,
        "Совместите середину светлого животика с носом. Прошейте окружность шеи, сохраняя наклон головы.",
        source=lat,
        mode="GLUE",
    )
    for s, key, side in [(-1, "L", "слева"), (1, "R", "справа")]:
        arm = part(
            "Arm " + key,
            "Передняя лапа " + side,
            [
                [4.57 * s, 3.7, 1.85, 0, 0],
                [4.65 * s, 3.88, 1.82, 0.58, 0.65],
                [4.70 * s, 4.42, 1.64, 0.9, 1.04],
                [4.51 * s, 5.22, 1.23, 0.97, 1.14],
                [4.05 * s, 5.94, 0.98, 0.85, 1.02],
                [3.50 * s, 6.39, 0.76, 0.54, 0.8],
            ],
            "fur",
            closed=False,
            stuff=45,
            note="Слегка наполните кисть, оставьте верхние ряды мягкими.",
        )
        for y, row in zip(arm["y"], arm["rows"]):
            if y < 4.91 * scale:
                paint(row, ["dark"] * len(row["colors"]))
        attach(
            arm,
            body,
            "Утопите край под шарфом. Пройдите по контуру плеча потайным швом.",
        )
        j = len(arm["rows"]) // 2
        points = np.asarray(arm["surface_cm"][j])
        attach(
            arm,
            body,
            "Прихватите внутреннюю часть лапы у бока, оставляя кисть свободной.",
            source=j,
            mode="GLUE",
            indices=np.argsort(s * points[:, 0])[:3],
        )
        foot = part(
            "Foot " + key,
            "Стопа " + side,
            [
                [3.48 * s, 1.94, 4.8, 0, 0],
                [3.48 * s, 1.94, 4.68, 0.94, 1.10],
                [3.48 * s, 1.94, 4.34, 1.55, 1.67],
                [3.48 * s, 1.98, 3.8, 1.78, 1.89],
                [3.48 * s, 2.10, 2.91, 1.84, 1.95],
                [3.37 * s, 2.14, 1.91, 1.68, 1.76],
                [3.08 * s, 2.26, 1.33, 1.22, 1.34],
            ],
            "dark",
            axis="z",
            closed=False,
            note="Начните с середины подошвы. Маркер ставьте снизу, светлые пальчики направьте вверх.",
        )
        for row, r in zip(foot["rows"], foot["surface_cm"]):
            x, y, z = np.array(r).T / scale
            paint(row, np.where(z < 3.71, "fur", "dark"))
        for dx, y, rx, ry in [
            (0, 1.32, 0.91, 0.76),
            (-0.81, 2.52, 0.32, 0.38),
            (0, 2.87, 0.32, 0.38),
            (0.81, 2.52, 0.32, 0.38),
        ]:
            _pad(plan, foot, (3.48 * s + dx) * scale, y * scale, rx * scale, ry * scale)
        attach(
            foot,
            body,
            "Приколите верх, низ и боковые точки стопы. Проверьте опору обеих лап на столе перед окончательным швом.",
        )
    fox_wear.add(plan, image)
    for part in plan["pieces"]:
        first = part["rows"][0]
        colors = first["colors"]
        paint(first, [max(colors, key=colors.count)] * len(colors))
    validate(plan)
    return plan


def generate(path, folder):
    start = perf_counter()
    plan = build(path)
    api.write(plan, folder)
    loft.proxy(plan, folder / "surface.glb")
    mid = perf_counter()
    model.generate(folder, None, folder / "formed.glb", form_to_mesh=True)
    end = perf_counter()
    timings = {
        "parts": len(plan["pieces"]),
        "stitches": validate(plan),
        "pattern_s": round(mid - start, 3),
        "yarn_s": round(end - mid, 3),
        "total_s": round(end - start, 3),
    }
    (folder / "timing.json").write_text(json.dumps(timings, indent=2), encoding="utf8")
    print(timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    generate(args.image, args.folder)
