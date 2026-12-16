"""Visibility-aware comparison of yarn markings on two registered assemblies.

The yarn assigned to each post is held fixed. Only its projected position
and visibility can change. This does not measure the source photograph,
the editor's lighting, hardware or manual embroidery.
"""

import numpy as np

_VIEWS = (0, 45, 90, 135, 180, 225, 270, 315, "top", "bottom")
_MAX_SIDE = 1800
_MIN_SHARE = 0.01


def _basis(view):
    """Match scan_feedback._views, with the last coordinate toward the camera."""
    if view == "top":
        return np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    if view == "bottom":
        return np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]])
    angle = np.radians(view)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _raster(points, colour, lo, shape):
    """Paint discs in depth order, resolving actual overlap across all pieces.

    Each post gets the same 3.1-pixel radius used for the silhouette score.
    The raster stores the largest depth rank at each pixel, not a separate
    mask per shade. Untouched pixels stay background, including actual gaps.
    """
    order = np.argsort(points[:, 2], kind="stable")
    xy = np.rint(points[order, :2] - lo).astype(np.int32)
    stride = int(shape[1])
    center = xy[:, 0] * stride + xy[:, 1]
    u, v = np.mgrid[-3:4, -3:4]
    offsets = (u * stride + v)[u * u + v * v <= 3.1**2].astype(np.int32)
    rank = np.zeros(int(shape[0]) * stride, np.int32)
    # Chunk by post count so even a large fine-gauge toy has bounded scratch.
    for start in range(0, len(center), 8192):
        indices = center[start : start + 8192, None] + offsets
        values = np.arange(start + 1, start + 1 + len(indices), dtype=np.int32)
        np.maximum.at(rank, indices, values[:, None])
    return np.r_[np.int32(0), colour[order]][rank]


def _score(a, b, shades):
    # Zero denotes the background. A colour vanishing from one view still
    # counts when its visible area on the other surface is large enough.
    n = len(shades) + 1
    left = np.bincount(a, minlength=n)[1:]
    right = np.bincount(b, minlength=n)[1:]
    shared = np.bincount(a[a == b], minlength=n)[1:]
    major = (left >= left.sum() * _MIN_SHARE) | (right >= right.sum() * _MIN_SHARE)
    union = left + right - shared
    active = np.flatnonzero(major & (union > 0))
    if not len(active):
        # Highly variegated designs may have no dominant yarn.
        active = np.flatnonzero(union > 0)
    scores = shared[active] / union[active]
    return round(float(scores.mean()), 4), {
        shades[i]: round(float(score), 4)
        for i, score in zip(active, scores, strict=True)
    }


def measure_colours(plan, goal, site, pitch):
    """Compare post colours by piece, round and post in scan_feedback's frame.

    Missing material data means the diagnostic is unavailable. Mismatched
    rows are rejected rather than silently shifting the colours of later posts.
    """
    pieces = plan["pieces"]
    if not pieces or any("rows" not in p for p in pieces):
        return {}
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Invalid stitch pitch")
    labels = {}
    ids = []
    target = []
    actual = []
    for part in pieces:
        name = part["name"]
        for row, a, b in zip(part["rows"], goal[name], site[name], strict=True):
            if "colors" not in row:
                return {}
            expected = (len(row["colors"]), 3)
            if np.shape(a) != expected or np.shape(b) != expected:
                raise ValueError(f"Colour / stitch count mismatch in {name}")
            target.append(a)
            actual.append(b)
            for key in row["colors"]:
                shade = plan.get("palette", {}).get(key, key).lower()
                ids.append(labels.setdefault(shade, len(labels) + 1))
    if not ids:
        return {}
    colours = np.array(ids, dtype=np.int32)
    clouds = (np.vstack(target) * (4 / pitch), np.vstack(actual) * (4 / pitch))
    shades = list(labels)
    views = {}
    result = {}
    for view in _VIEWS:
        basis = _basis(view)
        a, b = (cloud @ basis.T for cloud in clouds)
        lo = np.floor(np.minimum(a[:, :2].min(0), b[:, :2].min(0))) - 5
        shape = np.ceil(np.maximum(a[:, :2].max(0), b[:, :2].max(0)) - lo + 6)
        if not np.isfinite(shape).all() or shape.max() > _MAX_SIDE:
            raise ValueError("Out-of-range stitch coordinates")
        score, per_dye = _score(
            _raster(a, colours, lo, shape), _raster(b, colours, lo, shape), shades
        )
        views[str(view)] = score
        if view == 0:
            result["front_by_colour"] = per_dye
    result.update(
        front_iou=views["0"],
        view_iou=views,
        definition="Mean IoU per visible yarn colour covering >=1% of either projected toy; frontmost post wins. Excludes embroidery and hardware.",
    )
    return result
