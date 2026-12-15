"""Landmarks and stitch colours for the hamster and red panda front views.

Coordinates are centimetres, measured from the floor with +Z toward the
viewer. The two sides are folded together to give a reproducible mirrored
placement for paired pieces. Only eye diameter is in millimetres.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _blobs(mask, min_area):
    labels, count = ndi.label(mask)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    for i, (rows, cols) in enumerate(ndi.find_objects(labels), 1):
        if areas[i] >= min_area:
            yield (cols.start, rows.start, cols.stop, rows.stop)


def _cream_mask(rgb, centre, eye_row, bottom, h, scale):
    """Collapse cream pixels to a small half-mask [height, inner, outer].

    Removing thin bridges separates the head from the ears. Fill the space
    covered by the embroidered nose and smile, leaving a notch between eyes.
    """
    r, g, b = rgb
    cream = (
        (r > 151)
        & (g >= 0.74 * r)
        & (b >= 0.58 * r)
        & (g - b < 60)
        & (r - b > 14)
        & (r > g)
    )
    cream[: max(0, round(eye_row - 0.19 * h))] = False
    cream[round(eye_row + 0.23 * h) :] = False
    mask = ndi.binary_opening(cream, iterations=max(1, round(h / 180)))
    labels, n = ndi.label(mask)
    if not n:
        return []
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    ys, xs = np.where(labels == largest)
    if xs.size < 0.015 * h * h or not (xs.min() < centre < xs.max()):
        return []
    rows = []
    step = max(1, round(h / 64))
    for y in range(ys.max(), ys.min() - 1, -step):
        outside = np.abs(xs[np.abs(ys - y) <= step // 2] - centre)
        if len(outside) < step:
            continue
        inner, outer = np.percentile(outside, [2, 98])
        if y > eye_row + 0.05 * h or inner < 0.028 * h:
            inner = 0
        rows.append([round(float(a) * scale, 3) for a in (bottom - y, inner, outer)])
    # A gap closed above the nose cannot open again below it. Isolated gaps
    # there are occlusion by a darker nose, not knitted stripes.
    for i in range(len(rows) - 2, -1, -1):
        rows[i][1] = min(rows[i][1], rows[i + 1][1])
    return rows


def _portrait(path, height):
    """Recover details usually lost by reconstruction, even at the vertex level."""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((1200, 1200))
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
    r, g, b = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)
    subject = (r - b > 20) | (g - r > 12) | (r + g + b < 500)
    bounds = max(_blobs(subject, 20), key=lambda a: a[3] - a[1], default=None)
    if bounds is None:
        return {}
    left, top, right, bottom = bounds
    h = bottom - top
    mid = (left + right) / 2
    scale = height / h
    dark = ndi.binary_closing(
        (r < 115) & (g < 85) & (b < 85), iterations=max(1, round(h / 450))
    )
    blobs = list(_blobs(dark, 0.00015 * h * h))

    def pair(boxes, ymin, ymax, xmin, xmax, wmin, wmax, ratio):
        candidates = []
        for x, y, u, v in boxes:
            cx, cy = (x + u) / 2, (y + v) / 2
            if (
                ymin < (cy - top) / h < ymax
                and xmin < abs(cx - mid) / h < xmax
                and wmin < (u - x) / h < wmax
                and ratio[0] < (v - y) / (u - x) < ratio[1]
            ):
                candidates.append((cx, cy, u - x, v - y))
        pairs = [
            (a, b)
            for a in candidates
            for b in candidates
            if a[0] < mid < b[0] and abs(a[1] - b[1]) < 0.03 * h
        ]
        if not pairs:
            return None
        a, b = max(pairs, key=lambda p: min(p[0][2], p[1][2]))
        return (
            (b[0] - a[0]) / 2,
            (a[1] + b[1]) / 2,
            (a[2] + b[2]) / 2,
            (a[3] + b[3]) / 2,
        )

    eyes = pair(blobs, 0.20, 0.52, 0.06, 0.19, 0.035, 0.125, (0.72, 1.45))
    if eyes is None:
        return {}
    dx, ey, w, d = eyes
    info = {
        "eye_x": dx * scale,
        "eye_y": (bottom - ey) * scale,
        "eye_mm": round(5 * (w + d) * scale),
    }
    level = (ey - top) / h
    brows = pair(
        blobs, level - 0.16, level - 0.04, 0.06, 0.19, 0.025, 0.09, (0.15, 0.8)
    )
    if brows:
        x, y, w, d = brows
        info.update(
            brow_x=x * scale,
            brow_y=(bottom - y) * scale,
            brow_width=w * scale,
            brow_drop=0.7 * d * scale,
            brow_arch=0.23 * d * scale,
        )

    # The nose, philtrum and both curves of the smile usually touch. Separate
    # the wide nose by the first narrow row below its widest dark stroke.
    for x, y, u, v in blobs:
        if not (x < mid < u and 0 < y - ey < 0.12 * h and 0.05 * h < v - y < 0.16 * h):
            continue
        widths = dark[y:v, x:u].sum(axis=1)
        core = np.flatnonzero(widths > widths.max() * 0.27)
        thin = np.flatnonzero(widths[core[0] :] <= widths.max() * 0.27)
        if not len(thin):
            continue
        nose = core[0] + thin[0]
        centre = (x + u) // 2
        stem = np.flatnonzero(dark[y:v, centre - 1 : centre + 2].any(axis=1))
        join = y + stem[-1] if len(stem) else v - 0.01 * h
        info.update(
            nose_y=(bottom - y - nose / 2) * scale,
            nose_width=widths.max() * scale,
            nose_height=nose * scale,
            smile_y=(bottom - join) * scale,
            smile_width=(u - x) * scale,
            smile_depth=(v - join) * scale,
        )
        break
    peach = (r > 206) & (r > 1.31 * g) & (g - b < 53) & (b > 91) & (b < 185)
    cheeks = pair(
        _blobs(ndi.binary_closing(peach, iterations=2), 0.0006 * h * h),
        level + 0.02,
        level + 0.15,
        0.13,
        0.28,
        0.035,
        0.135,
        (0.55, 1.45),
    )
    if cheeks:
        x, y, w, d = cheeks
        info.update(
            cheek_x=x * scale, cheek_y=(bottom - y) * scale, cheek_width=w * scale
        )
    info["mask"] = _cream_mask((r, g, b), mid, ey, bottom, h, scale)
    return info


def measure(xyz, rgb, labels, concept: Path | None, panda: bool) -> dict:
    """Measure a 3D palette and use a white/transparent concept for fine features."""
    x, y, z = np.asarray(xyz, dtype=float).T
    height = float(np.ptp(y))
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Expected a non-flat model with finite coordinates")
    front = (np.asarray(labels) == 1) & (z > 0.04 * height)
    r, g, b = np.asarray(rgb, dtype=float)[:, :3].T
    cream = front & (r > 175) & (g > 0.77 * r) & (b > 0.63 * r)

    # Estimate actual face and belly spans. Exclude ear tips, paws, the flat
    # base and sparse texture streaks coming from occluded parts.
    def span(mask, fallback):
        xs = np.abs(x[cream & mask])
        return np.percentile(xs, 97) if len(xs) >= 20 else height * fallback

    face = span((y > 0.55 * height) & (y < 0.67 * height), 0.29)
    chest = span(
        (y > 0.16 * height)
        & (y < 0.33 * height)
        & (np.abs(x) < (0.135 if panda else 0.21) * height),
        0.10 if panda else 0.18,
    )
    detected = _portrait(concept, height) if concept and Path(concept).is_file() else {}
    # In the mesh both toys have round cheek islands but the panda's colour
    # gets mapped to its coat. Isolate them below the eyes and above the chin.
    cheek = (
        ((r > 120) & (g < 90)) if panda else ((r > 215) & (g < 0.73 * r) & (b > 100))
    )
    cheek &= (
        front
        & (z > 0.14 * height)
        & (np.abs(x) > 0.14 * height)
        & (y > 0.53 * height)
        & (y < 0.68 * height)
    )
    if cheek.sum() > 30:
        cx, cy = np.median(np.abs(x[cheek])), np.median(y[cheek])
        width = np.diff(np.percentile(y[cheek], [3, 97]))[0]
    else:
        cx, cy, width = 0.68 * face, (0.52 if panda else 0.62) * height, 0.08 * height
    info = {
        "height": height,
        "face_span": face,
        "chest_span": chest,
        "mask": [],
        "cheek_x": cx,
        "cheek_y": cy,
        "cheek_width": width,
        "eye_x": face * 0.45,
        "eye_y": cy + 0.085 * height,
        "eye_mm": round(0.8 * height),
        "nose_y": cy + 0.018 * height,
        "nose_width": 0.073 * height,
        "nose_height": 0.045 * height,
        "expression": "smile",
        "source": "concept+mesh" if detected else "mesh+priors",
    }
    info.update(detected)
    info.setdefault("brow_x", info["eye_x"])
    info.setdefault("brow_y", info["eye_y"] + 0.091 * height)
    info.setdefault("brow_width", 0.05 * height)
    info.setdefault("brow_drop", 0.02 * height)
    info.setdefault("brow_arch", 0.006 * height)
    info.setdefault("smile_y", info["nose_y"] - 0.06 * height)
    info.setdefault("smile_width", 0.14 * height)
    info.setdefault("smile_depth", 0.016 * height)
    return {
        k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v
        for k, v in info.items()
    }


def colours(points, info, panda: bool) -> list[str]:
    """Sample contiguous front-only yarn patches at actual stitch centres."""
    if not len(points):
        return []
    x, y, z = np.asarray(points, dtype=float).T
    x = np.abs(x)
    h, eyes, cheeks = info["height"], info["eye_y"], info["cheek_y"]
    front = z > (z.min() + z.max()) / 2

    # A broad snout joins the two eye surrounds. Hamster's cream cheeks start
    # just under the eyes, while panda's mask extends beyond both eyebrows.
    def oval(cx, cy, rx, ry):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1

    span = info["face_span"]
    if info["mask"]:
        levels, inner, outer = np.array(info["mask"]).T
        cream = (x >= np.interp(y, levels, inner)) & (
            x <= np.interp(y, levels, outer, left=-1, right=-1)
        )
    elif panda:
        top = info["brow_y"] + 0.04 * h
        cream = oval(0, cheeks, span, 0.109 * h)
        cream |= oval(info["eye_x"], (top + cheeks) / 2, 0.092 * h, (top - cheeks) / 2)
        cream |= oval(0, info["nose_y"] - 0.018 * h, 0.135 * h, 0.077 * h)
    else:
        cream = oval(0, cheeks, span, 0.102 * h)
        cream |= oval(0.57 * span, cheeks, 0.45 * span, 0.069 * h)
        cream &= y < eyes - 0.018 * h
    cream |= oval(
        0,
        h * (0.25 if panda else 0.243),
        info["chest_span"],
        h * (0.153 if panda else 0.201),
    )
    result = np.where(front & cream, "cream", "fur")
    if panda:
        radius = info["cheek_width"] / 2
        blush = oval(info["cheek_x"], cheeks, radius, radius)
        result[front & blush] = "blush"
    # Avoid an isolated change for a single stitch. Very small markings
    # belong in the embroidery instructions.
    single = (result != np.roll(result, 1)) & (result != np.roll(result, -1))
    both = np.roll(result, 1) == np.roll(result, -1)
    result[single & both] = np.roll(result, 1)[single & both]
    return result.tolist()
