"""Measure an upright, single-lobed toy portrait and loft a closed Y-up GLB.

The supported photographs have a white backdrop, a blue coat with a cream
bib or a green body with a brown stem. Depth is a modelling assumption.
Only measured regions are projected. The input file is never rewritten.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _regions(mask, min_area):
    labels, n = ndi.label(mask)
    areas = np.bincount(labels.ravel())
    order = np.argsort(-areas[1:])[: min(n, 8)] + 1
    return [labels == i for i in order if areas[i] >= min_area]


def _yarn(rgb, mask):
    if not mask.any():
        raise ValueError("A required colour region was not detected")
    return np.rint(np.median(rgb[mask], axis=0)).astype(np.uint8)


def _measure(mask, rgb, mid, base, scale, curve=False):
    y, x = np.nonzero(mask)
    x0, x1 = x.min(), x.max()
    y0, y1 = y.min(), y.max()

    def cm(px):
        return round(float(px * scale), 4)

    feature = {
        "x": cm((x0 + x1) / 2 - mid),
        "y": cm(base - (y0 + y1) / 2),
        "width": cm(x1 - x0 + 1),
        "height": cm(y1 - y0 + 1),
        "color": "#" + _yarn(rgb, mask).tobytes().hex(),
    }
    if curve:
        columns = np.unique(x)
        idx = np.rint(np.linspace(0, len(columns) - 1, 9)).astype(int)
        feature["points"] = [
            [cm(u - mid), cm(base - np.median(y[x == u]))] for u in columns[idx]
        ]
    return feature


def _loft(y, center, radius, depth, count=192):
    """Positive winding around the same phase at every horizontal station."""
    a = np.arange(count) * 2 * np.pi / count
    x = center[:, None] + radius[:, None] * np.sin(a)
    z = radius[:, None] * depth * np.cos(a)
    xyz = np.stack([x, np.broadcast_to(y[:, None], x.shape), z], axis=-1)
    rings = xyz.reshape(-1, 3)
    vertices = np.vstack([rings, [center[0], 0, 0], [center[-1], 1, 0]])
    ids = np.arange(len(rings)).reshape(len(y), count)
    adjacent = np.roll(ids, -1, axis=1)
    i, j = ids[:-1].ravel(), adjacent[:-1].ravel()
    faces = np.vstack(
        [
            np.c_[i, j, i + count],
            np.c_[j, j + count, i + count],
            np.c_[np.full(count, len(rings)), adjacent[0], ids[0]],
            np.c_[np.full(count, len(rings) + 1), ids[-1], adjacent[-1]],
        ]
    )
    return vertices, faces


def reconstruct(path, size=14.0, depth=0.85):
    """Return a mesh in metres and a landmark mapping in centimetres."""
    import trimesh

    if not (9 <= size <= 35 and 0.25 <= depth <= 1.5):
        raise ValueError("Check portrait dimensions")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    regions = _regions(rgb.min(2) < 230, rgb.shape[0] * rgb.shape[1] * 0.02)
    if not regions:
        raise ValueError("No connected silhouette on white")
    solid = ndi.binary_fill_holes(regions[0])
    yy, xx = np.nonzero(solid)
    top, bottom = yy.min(), yy.max()
    mid = (xx.min() + xx.max()) / 2
    height = bottom - top + 1
    scale = size / height
    base = bottom + 0.5
    rows = solid[top : bottom + 1]
    left = rows.argmax(1) - 0.5
    right = rows.shape[1] - rows[:, ::-1].argmax(1) - 0.5
    # Denoise the measured section endpoints. Use cosine spacing to
    # preserve a flat base and a rounded crown without duplicate poles.
    sigma = max(0.6, height * 0.0017)
    q = np.linspace(0.0, np.pi, 225)[1:-1]
    t = (1.0 - np.cos(q)) * 0.5

    def profile(values):
        levels = ndi.gaussian_filter1d(values[::-1], sigma, mode="nearest")
        return np.interp(t * height - 0.5, np.arange(height), levels) * scale

    center = profile((left + right) / 2 - mid)
    radius = profile((right - left) / 2)
    vertices, faces = _loft(t, center, radius, depth)
    vertices[:, 1] *= size
    # Match shell.load's horizontal origin exactly.
    shift = 0.5 * (vertices[:, 0].max() + vertices[:, 0].min())
    mid += shift / scale
    vertices[:, 0] -= shift
    x, y, z = vertices.T
    u = np.rint(mid + x / scale).astype(int).clip(0, rgb.shape[1] - 1)
    v = np.rint(base - y / scale).astype(int).clip(0, rgb.shape[0] - 1)
    front = z > 0
    dark = (r < 85) & (g < 80) & (b < 74) & (abs(r - b) < 40)
    coral = (r > 160) & (r - g > 50) & (b > 53) & (g - b < 48)
    orange = (r > 175) & (g > 90) & (g - b > 75) & (r - g > 25)
    blue = solid & (b - g > 25) & (b - r > 10)
    green = solid & (g > 100) & (g - b > 65) & (r - g < 25)
    if max(blue.sum(), green.sum()) < 0.15 * solid.sum():
        raise ValueError("Expected a blue or green body")
    has_bib = blue.sum() > green.sum()
    coat = _yarn(rgb, blue if has_bib else green)
    colors = np.tile(coat, (len(vertices), 1))
    band = (np.arange(len(solid))[:, None] - top) / height
    face = solid & (band > 0.18) & (band < 0.72)
    minimum = height**2 * 0.00025

    def mark(mask, curve=False):
        return _measure(mask, rgb, mid, base, scale, curve)

    info = {
        "height_cm": float(size),
        "width_cm": round(float(np.ptp(x)), 4),
        "depth_cm": round(float(np.ptp(z)), 4),
        "depth_ratio": float(depth),
        "eyes": [],
        "cheeks": [],
        "beak": None,
        "smile": None,
    }
    if has_bib:
        cream = (
            solid
            & (r - b > 16)
            & (g - b > 10)
            & (r > 150)
            & (g > 135)
            & (b > 90)
            & (r - g < 45)
        )
        regions = _regions(cream, minimum)
        if regions:
            # Fill occluded portions of the bib behind the eyes and beak.
            bib = ndi.binary_fill_holes(regions[0])
            colors[front & bib[v, u]] = _yarn(rgb, regions[0])
    else:
        stem = solid & (band < 0.2) & (r - g > 18) & (r < 175) & (b < 100)
        stems = _regions(stem, minimum)
        if stems:
            stem = stems[0]
            level = np.flatnonzero(stem.any(axis=1))[-1]
            colors[(v <= level) & (v < np.flatnonzero(green.any(1))[0])] = _yarn(
                rgb, stem
            )
            colors[front & stem[v, u]] = _yarn(rgb, stem)
    for area in _regions(face & dark, minimum):
        obj = mark(area)
        if 0.62 < obj["width"] / obj["height"] < 1.5:
            info["eyes"].append(obj)
        elif abs(obj["x"]) < size * 0.06 and obj["width"] > 1.6 * obj["height"]:
            info["smile"] = mark(area, True)
    cheeks = _regions(face & coral, minimum)[:2]
    if cheeks:
        pigment = _yarn(rgb, np.logical_or.reduce(cheeks))
        for area in cheeks:
            info["cheeks"].append(mark(area))
            colors[front & area[v, u]] = pigment
    beaks = _regions(face & orange, minimum)
    if beaks:
        info["beak"] = mark(beaks[0])
        colors[front & beaks[0][v, u]] = _yarn(rgb, beaks[0])
    for key in ("eyes", "cheeks"):
        info[key].sort(key=lambda item: item["x"])
    mesh = trimesh.Trimesh(
        vertices=vertices / 100.0, faces=faces, vertex_colors=colors, process=False
    )
    if not mesh.is_volume or mesh.euler_number != 2:
        raise ValueError("Invalid loft topology")
    return mesh, info


def generate(path, size=14.0, depth=0.85):
    path = Path(path)
    mesh, info = reconstruct(path, size, depth)
    path.with_suffix(".glb").write_bytes(mesh.export(file_type="glb"))
    path.with_suffix(".portrait.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", nargs="+", type=Path)
    parser.add_argument("--size", type=float, default=14.0)
    parser.add_argument("--depth", type=float, default=0.85)
    opts = parser.parse_args()
    for portrait in opts.portraits:
        print(portrait, generate(portrait, opts.size, opts.depth))
