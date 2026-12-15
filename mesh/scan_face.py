"""Register facial marks from a front photograph to reconstructed stitch posts."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _marks(rgba, bounds):
    """Find paired opaque dark discs and narrow strokes within the projected skull."""
    (left, top), (right, bottom) = bounds
    w, h = right - left, bottom - top
    cx = (left + right) / 2
    r, g, b, a = rgba.transpose(2, 0, 1)
    dark = (a > 128) & (r < 112) & (g < 84) & (b < 85)
    labels, n = ndi.label(dark, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    blobs, candidates = [], []
    for i, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        dx, dy = xs.stop - xs.start, ys.stop - ys.start
        x, y = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
        if not (left < x < right and top < y < bottom):
            continue
        if areas[i] < 0.00025 * w * h:
            continue
        blob = (x, y, dx, dy, i)
        blobs.append(blob)
        if (
            0.05 * w < dx < 0.22 * w
            and 0.7 < dy / dx < 1.5
            and 0.25 * h < y - top < 0.80 * h
            and areas[i] > 0.49 * dx * dy
        ):
            candidates.append(blob)
    pairs = [
        (l, r)
        for l in candidates
        for r in candidates
        if l[0] < cx < r[0]
        and 0.20 * w < r[0] - l[0] < 0.72 * w
        and abs(l[0] + r[0] - 2 * cx) < 0.14 * w
        and abs(l[1] - r[1]) < 0.07 * h
        and 0.65 < l[2] / r[2] < 1.55
    ]
    if not pairs:
        return None
    eyes = max(pairs, key=lambda pair: min(areas[e[-1]] for e in pair))
    strokes = []
    for x, y, dx, dy, _ in eyes:
        choices = [
            blob
            for blob in blobs
            if abs(blob[0] - x) < dx
            and 0.65 * dy < y - blob[1] < 0.33 * h
            and 0.35 * dx < blob[2] < 1.8 * dx
            and blob[3] < 0.81 * blob[2]
        ]
        if choices:
            brow = min(choices, key=lambda b: abs(b[0] - x) + 0.5 * (y - b[1]))
            v, u = np.where(labels == brow[-1])
            path = _midline(u, v)
            side = "слева" if x < cx else "справа"
            strokes.append(("Head", path, f"Вышейте бровь {side} по изгибу лба."))
    mid, level = np.mean([eye[:2] for eye in eyes], axis=0)
    span = eyes[1][0] - eyes[0][0]
    for x, y, dx, dy, i in blobs:
        if (
            abs(x - mid) > 0.12 * span
            or not level < y < level + 0.55 * span
            or not 0.18 * span < dx < 0.75 * span
        ):
            continue
        v, u = np.where(labels == i)
        strokes.extend(_mouth(u, v, span))
    return eyes, strokes


def _midline(u, v):
    """Trace a thread by its column medians, retaining the actual curvature."""
    x, y = zip(*[(x, np.median(v[u == x])) for x in np.unique(u)])
    points = np.linspace(x[0], x[-1], 5)
    return np.column_stack((points, np.interp(points, x, y)))


def _mouth(u, v, span):
    # A connected nose is much wider than the vertical thread under it.
    widths = np.bincount(v)
    peak = np.argmax(widths)
    stem = np.flatnonzero(widths[peak:] < 0.24 * widths[peak])
    if not len(stem):
        return
    start = peak + stem[0]
    if v.max() - start < 0.055 * span:
        return
    mid = np.median(u[v == start])
    center = (abs(u - mid) < 0.018 * span) & (v >= start)
    joint = v[center].max()
    if joint - start < 0.035 * span:
        return
    yield (
        "Muzzle",
        [[mid, start], [mid, joint]],
        "Проведите нить от носа к середине улыбки.",
    )
    for sign in (-1, 1):
        mask = (sign * (u - mid) > 0.017 * span) & (v >= start)
        if not mask.any() or np.ptp(u[mask]) < 0.07 * span:
            continue
        path = _midline(u[mask], v[mask])[::sign]
        path[0] = mid, joint
        side = "влево" if sign < 0 else "вправо"
        yield "Muzzle", path, f"Вышейте дугу улыбки от центра {side}."


def _register(piece, project, path, gauge):
    """Cast points onto visible posts. Penalize a back face even at equal UV."""
    xyz = np.vstack(piece["surface_cm"])
    uv = np.asarray(project(xyz))
    addresses = [
        [piece["name"], i, j]
        for i, row in enumerate(piece["surface_cm"], 1)
        for j in range(1, len(row) + 1)
    ]
    mapping = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], xyz[:, :2], rcond=None)[0]
    targets = np.c_[path, np.ones(len(path))] @ mapping
    refs = []
    pitch = max(gauge)
    for point in targets:
        d2 = np.sum((xyz[:, :2] - point) ** 2, axis=1)
        visible = np.argmax(xyz[:, 2] - d2 / (0.35 * pitch))
        if d2[visible] > (1.7 * pitch) ** 2:
            return None
        refs.append(addresses[visible])
    # Two guide samples may hit the same post. Keep one puncture per post,
    # preserving the endpoints shared with other strokes.
    keep = []
    for index, ref in enumerate(refs):
        if not keep or ref != refs[keep[-1]]:
            keep.append(index)
        elif index == len(refs) - 1:
            keep[-1] = index
    return [refs[i] for i in keep], targets[keep].round(5).tolist()


def apply(plan, image_path, project):
    """Add visible eyes and embroidery, leaving the shape and stitch counts intact."""
    pieces = {p["name"]: p for p in plan["pieces"]}
    head = pieces.get("Head")
    if not head or not image_path:
        return False
    with Image.open(image_path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    xyz = np.vstack(head["surface_cm"])
    uv = np.asarray(project(xyz))
    found = _marks(rgba, (uv.min(0), uv.max(0)))
    if not found:
        return False
    eyes, strokes = found
    pair = _register(head, project, [eye[:2] for eye in eyes], plan["gauge"])
    if not pair or len(pair[0]) != 2:
        return False
    ratio = np.ptp(xyz[:, :2], axis=0) / np.ptp(uv, axis=0)
    mm = max(1, round(10 * np.mean([ratio * eye[2:4] for eye in eyes])))
    plan["eyes"] = {"refs": pair[0], "xy_cm": pair[1], "mm": mm}
    color = next((k for k in ("dark", "ink") if k in plan["palette"]), None)
    if not color:
        return True
    for name, path, note in strokes:
        if name not in pieces:
            continue
        result = _register(pieces[name], project, path, plan["gauge"])
        if result and len(result[0]) > 1:
            refs, xy = result
            plan.setdefault("embroidery", []).append(
                {
                    "feature": "portrait_smile",
                    "color": color,
                    "refs": refs,
                    "xy_cm": xy,
                    "ru": note,
                }
            )
    return True
