"""Compare four orthographic envelopes at physical scale, including accessories."""

import json
import struct
from itertools import pairwise
from pathlib import Path

import numpy as np

from . import surface

STEP = 0.05  # centimetres
ANGLES = (0, 90, 45, 135)


def _assembled(path):
    """Read the baked, untransformed POSITION accessors emitted by model.py."""
    data = path.read_bytes()
    magic, version, total, n, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected a GLB 2.0 assembly")
    meta = json.loads(data[20 : 20 + n])
    length, tag = struct.unpack_from("<I4s", data, 20 + n)
    if length != len(data) - 28 - n or tag != b"BIN\0":
        raise ValueError("Expected a single binary buffer")
    if any(
        set(node) & {"matrix", "translation", "rotation", "scale"}
        for node in meta["nodes"]
    ):
        raise ValueError("Expected a baked assembly in metres")
    arrays = []
    for mesh in meta["meshes"]:
        for prim in mesh["primitives"]:
            a = meta["accessors"][prim["attributes"]["POSITION"]]
            view = meta["bufferViews"][a["bufferView"]]
            stride = view.get("byteStride", 12)
            offset = a.get("byteOffset", 0)
            if (
                a["type"] != "VEC3"
                or a["componentType"] != 5126
                or "sparse" in a
                or view["buffer"] != 0
                or stride < 12
                or offset < 0
                or offset + (a["count"] - 1) * stride + 12 > view["byteLength"]
            ):
                raise ValueError("Invalid assembly positions")
            arrays.append(
                np.ndarray(
                    (a["count"], 3),
                    "<f4",
                    data,
                    offset=28 + n + view.get("byteOffset", 0) + offset,
                    strides=(stride, 4),
                )
            )
    return np.vstack(arrays).astype(float) * 100


def _profiles(xyz):
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite vertex")
    low, high = xyz.min(0), xyz.max(0)
    size = high - low
    if np.any(size <= 0):
        raise ValueError("Expected a solid model with positive dimensions")
    n = max(1, round(size[1] / STEP))
    rows = np.clip(np.floor((xyz[:, 1] - low[1]) / STEP + 1e-5).astype(int), 0, n - 1)
    profiles = []
    # Project X cos(a) + Z sin(a) about one shared vertical centreline.
    # Recentring each diagonal separately would hide asymmetric features.
    u = xyz[:, 0] - (low[0] + high[0]) / 2
    v = xyz[:, 2] - (low[2] + high[2]) / 2
    for x in (u, v, (u + v) / np.sqrt(2), (v - u) / np.sqrt(2)):
        bounds = np.full((n, 2), (np.inf, -np.inf))
        np.minimum.at(bounds[:, 0], rows, x)
        np.maximum.at(bounds[:, 1], rows, x)
        # Sparse rings can leave an empty scan line between populated ones.
        valid = np.flatnonzero(np.isfinite(bounds[:, 0]))
        for column in bounds.T:
            column[:] = np.interp(np.arange(n), valid, column[valid])
        profiles.append(bounds)
    return dict(
        zip(("width_cm", "height_cm", "depth_cm"), size.round(4).tolist())
    ), profiles


def _areas(a, b):
    n = min(len(a), len(b))
    overlap = np.minimum(a[:n, 1], b[:n, 1]) - np.maximum(a[:n, 0], b[:n, 0])
    common = np.maximum(overlap, 0).sum() * STEP
    missing = np.diff(a, axis=1).sum() * STEP - common
    extra = np.diff(b, axis=1).sum() * STEP - common
    union = common + missing + extra
    return {
        "iou": round(float(common / union), 5) if union else 0.0,
        "missing_cm2": round(float(missing), 5),
        "extra_cm2": round(float(extra), 5),
    }


def _iou(a, b):
    return _areas(a, b)["iou"]


def _zones(source, model):
    """Compare four equal bands of source height plus any excess at the top."""
    n = len(source[0])
    cuts = [round(n * i / 4) for i in range(5)]
    if len(model[0]) > n:
        cuts.append(len(model[0]))
    zones = []
    for start, end in pairwise(cuts):
        if start == end:
            continue
        views = {
            str(angle): _areas(a[start:end], b[start:end])
            for angle, a, b in zip(ANGLES, source, model)
        }
        errors = [v["missing_cm2"] + v["extra_cm2"] for v in views.values()]
        zones.append(
            {
                "from_cm": round(start * STEP, 3),
                "to_cm": round(end * STEP, 3),
                "views_deg": views,
                "mean_difference_cm2": round(sum(errors) / len(errors), 5),
                "worst_angle_deg": ANGLES[np.argmax(errors)] if max(errors) else None,
            }
        )
    return zones


def _svg(report, source, model):
    height = max(report[k]["height_cm"] for k in ("source", "model"))
    half = max(np.max(abs(p)) for p in source[:2] + model[:2])
    scale = min(435 / height, 211 / half)
    floor = 599
    ink, teal, rust = "#203044", "#007D78", "#B74522"
    out = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="754" '
            'viewBox="0 0 1100 754" font-family="Segoe UI,Arial,sans-serif">'
        ),
        "<title>Сравнение контуров исходной модели и вязаной сборки</title>",
        '<rect width="1100" height="754" fill="#FAF9F5"/>',
    ]

    def text(x, y, label, size=16, color=ink, weight=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{label}</text>'
        )

    def line(x, y, u, v, color="#DEE3E5", weight=1, dash="none"):
        out.append(
            f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="{color}" '
            f'stroke-width="{weight}" stroke-dasharray="{dash}"/>'
        )

    text(40, 47, "Сравнение силуэтов", 30, weight=650)
    text(
        40, 78, "Общий масштаб в сантиметрах. Совмещены опора и середина габарита.", 16
    )
    line(643, 38, 689, 38, teal, 3, "7 4")
    text(700, 44, "Исходная модель", 17, teal, 600)
    line(870, 38, 916, 38, rust, 3)
    text(927, 44, "Сборка", 17, rust, 600)
    for j, (cx, title, metric) in enumerate(
        ((283, "Спереди", "front_iou"), (816, "Сбоку", "side_iou"))
    ):
        text(cx - 229, 131, title, 21, weight=600)
        score = f"{100 * report[metric]:.1f}".replace(".", ",")
        text(cx + 228, 131, f"IoU   {score} %", 19, weight=600, align="end")
        for cm in range(0, int(height) + 1, 2 if height <= 22 else 5):
            y = floor - cm * scale
            line(cx - 208, y, cx + 219, y)
            text(cx - 218, y + 5, cm, 13, "#526276", align="end")
        line(cx, 155, cx, floor, "#A8B6BE", 1, "4 5")
        line(cx - 208, floor, cx + 219, floor, "#879DA7", 1.5)
        for bounds, color, dash in [(source[j], teal, "7 4"), (model[j], rust, "none")]:
            y = floor - (np.arange(len(bounds)) + 0.5) * STEP * scale
            edges = np.r_[bounds[:, 0], bounds[::-1, 1]]
            coords = zip(cx + edges * scale, np.r_[y, y[::-1]])
            path = " ".join(f"{x:.2f},{v:.2f}" for x, v in coords)
            out.append(
                f'<polygon points="{path}" stroke="{color}" fill="{color}" '
                f'fill-opacity=".13" stroke-width="2.3" stroke-dasharray="{dash}" '
                'stroke-linejoin="round"/>'
            )
    for key, x, label, color in [
        ("source", 54, "Исходная модель", teal),
        ("model", 587, "Сборка", rust),
    ]:
        values = report[key]
        dims = " × ".join(
            f"{values[k]:.2f}".replace(".", ",")
            for k in ("width_cm", "height_cm", "depth_cm")
        )
        text(x, 645, label, 17, color, 600)
        text(x + 450, 645, dims + " см", 19, color, 600, "end")
    text(
        54,
        688,
        "Размеры указаны в порядке ширина × высота × глубина. В сборку входят одежда и аксессуары.",
        15,
    )
    text(
        54,
        716,
        "IoU измеряет перекрытие внешних контуров по горизонтальным полосам 0,5 мм. Промежутки внутри полос заполнены.",
        15,
    )
    out.append("</svg>")
    return "\n".join(out)


def _sample_edges(xyz, faces):
    """Sample all crossed scan lines, even for a coarse polygonal source.

    Projection extrema on a plane through a triangle lie on its edges.
    Accumulate the extremal points for each strip, bounding memory by the
    number of strips even for long skinny triangles.
    """
    edges = np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    pairs = xyz[edges]
    low = np.min(pairs[:, :, 1], 1)
    high = np.max(pairs[:, :, 1], 1)
    ref = [xyz]
    for level in np.arange(xyz[:, 1].min() + STEP * 0.5, xyz[:, 1].max(), STEP):
        select = (low <= level) & (high > level)
        if not np.any(select):
            continue
        a, b = pairs[select].transpose(1, 0, 2)
        d = (level - a[:, 1]) / (b[:, 1] - a[:, 1])
        v = a + (b - a) * d[:, None]
        projection = v[:, [0, 2]] @ np.array([[1, 0, 1, -1], [0, 1, 1, 1]])
        ref.append(v[np.r_[projection.argmax(0), projection.argmin(0)]])
    return np.vstack(ref)


def compare(config, folder, *, formed=False):
    """Plot the main views and report all four without resizing the assembly."""
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8-sig"))
    if Path(config).suffix.lower() == ".glb":
        from .shell import load

        xyz, mesh = load(config, plan["size"])
        xyz = _sample_edges(xyz, mesh.faces)
    else:
        xyz, _, _ = surface.load(config, size=plan["size"])
    source_size, source = _profiles(xyz)
    prefix = "formed" if formed else "silhouette"
    model_size, model = _profiles(
        _assembled(folder / ("formed.glb" if formed else "model.glb"))
    )
    zones = _zones(source, model)
    worst = max(zones, key=lambda z: z["mean_difference_cm2"])
    report = {
        "source": source_size,
        "model": model_size,
        "step_cm": STEP,
        "front_iou": _iou(source[0], model[0]),
        "side_iou": _iou(source[1], model[1]),
        "angle_45_iou": _iou(source[2], model[2]),
        "angle_135_iou": _iou(source[3], model[3]),
        "height_zones": zones,
        "worst_zone_cm": [worst["from_cm"], worst["to_cm"]]
        if worst["mean_difference_cm2"]
        else None,
    }
    (folder / (prefix + ".svg")).write_text(
        _svg(report, source, model).replace("Сборка", "По выкройке")
        if formed
        else _svg(report, source, model),
        encoding="utf-8",
    )
    (folder / (prefix + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
