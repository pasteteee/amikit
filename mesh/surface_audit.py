"""Measure actual triangle coverage by a dense sampling of yarn centre lines.

No fitting, centring or rescaling is applied. A point is covered when it lies
within a thread radius of at least one centre. Keep trajectory sampling finer
than that radius. Connecting consecutive samples would create false bridges
between separate pieces. All input lengths are centimetres.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def _xyz(data, name):
    v = np.asarray(data, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError(f"Expected finite, nonempty {name} with shape (N, 3)")
    return v


def _sample(v, f, count=65536):
    # Stratify by cumulative area so mesh refinement alone cannot make a
    # densely triangulated feature dominate the measured error.
    area = np.empty(len(f))
    for start in range(0, len(f), 32768):
        block = f[start : start + 32768]
        a, b, c = v[block.T]
        area[start : start + len(block)] = 0.5 * np.linalg.norm(
            np.cross(b - a, c - a), axis=1
        )
    valid = area > 0
    f = f[valid]
    if not len(f):
        raise ValueError("Mesh has zero surface area")
    cdf = np.cumsum(area[valid])
    rng = np.random.default_rng(0)
    ids = np.searchsorted(
        cdf, (np.arange(count) + rng.random(count)) * (cdf[-1] / count)
    )
    a, b, c = v[f[ids].T]
    u, t = rng.random((2, count, 1))
    samples = a + np.sqrt(u) * ((1 - t) * (b - a) + t * (c - a))
    return f, float(cdf[-1]), samples


def _projected_iou(mesh, f, yarn, radius):
    # A binary orthographic silhouette is precisely the set of rays with
    # a first hit. Union rasterization counts hidden triangles only once,
    # retaining actual gaps between pieces and through holes in their fabric.
    low = np.minimum(mesh.min(0), yarn.min(0) - radius)
    high = np.maximum(mesh.max(0), yarn.max(0) + radius)
    size = np.max(high - low)
    step = max(size / 640, min(radius / 4, size / 192))
    dims = np.ceil((high - low) / step).astype(int) + 5
    coords = np.rint((mesh - low) / step + 2).astype(np.int32)
    img = Image.new("L", tuple(map(int, dims)))
    draw = ImageDraw.Draw(img)
    for start in range(0, len(f), 8192):
        block = f[start : start + 8192]
        # An edge-on triangle has zero projected area. Pillow would paint
        # a line one pixel wide if passed three collinear points.
        a, b, c = mesh[block.T]
        u, v = (b - a).T
        w, z = (c - a).T
        visible = block[np.abs(u * z - v * w) > np.finfo(float).eps * size**2]
        for tri in coords[visible].reshape(-1, 6).tolist():
            draw.polygon(tri, fill=1)
    target = np.asarray(img).astype(bool)
    vacant = np.ones(target.shape, bool)
    x, y = np.rint((yarn - low) / step + 2).astype(int).T
    vacant[y, x] = False
    fabric = distance_transform_edt(vacant) <= radius / step
    overlap = np.count_nonzero(target & fabric)
    return round(overlap / np.count_nonzero(target | fabric), 6), step


def _silhouettes(v, f, yarn, radius):
    scores = {}
    steps = []
    # Opposite viewing directions have reflected masks and identical IoU.
    for angle in (0, 45, 90, 135, "top"):
        if angle == "top":
            basis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).T
            opposite = "bottom"
        else:
            theta = np.deg2rad(angle)
            basis = np.array([[np.cos(theta), 0.0, -np.sin(theta)], [0.0, 1.0, 0.0]]).T
            opposite = str(angle + 180)
        iou, step = _projected_iou(v @ basis, f, yarn @ basis, radius)
        scores[str(angle)] = scores[opposite] = iou
        steps.append(step)
    return scores, round(float(max(steps) * 10), 5)


def _summary(values):
    return {
        k: round(float(val) * 10, 5)
        for k, val in (
            ("mean", values.mean()),
            ("p95", np.quantile(values, 0.95)),
            ("max", values.max()),
        )
    }


def audit_surface(vertices, faces, yarn_xyz, radius_cm):
    """Return a JSON-ready report in the common input frame.

    coverage is the fraction of sampled surface in the thread volume. The
    gap is the uncovered distance after accounting for yarn thickness. Bounds
    delta is yarn minus mesh, XYZ. Opposite views have equal orthographic IoU.
    """
    v = _xyz(vertices, "vertices")
    yarn = _xyz(yarn_xyz, "yarn centres")
    radius = float(radius_cm)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite yarn radius")
    f = np.asarray(faces)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.issubdtype(f.dtype, np.integer)
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Expected valid triangle indices")
    f, area, samples = _sample(v, f)
    # Unreferenced vertices and zero-area faces do not define the surface.
    used = np.zeros(len(v), bool)
    used[f] = True
    if not used.all():
        f = (np.cumsum(used) - 1)[f]
        v = v[used]
    distances = cKDTree(yarn).query(samples)[0]
    mesh_size = np.ptp(v, axis=0)
    yarn_size = np.ptp(yarn, axis=0) + 2 * radius
    bounds = {
        "mesh": mesh_size,
        "yarn": yarn_size,
        "delta": yarn_size - mesh_size,
        "min_delta": yarn.min(0) - radius - v.min(0),
        "max_delta": yarn.max(0) + radius - v.max(0),
    }
    silhouettes, step = _silhouettes(v, f, yarn, radius)
    return {
        "sample_count": len(samples),
        "surface_area_cm2": area,
        "radius_cm": radius,
        "coverage": float(np.mean(distances <= radius)),
        "center_distance_mm": _summary(distances),
        "surface_gap_mm": _summary(np.maximum(0.0, distances - radius)),
        "bounds_mm": {k: (value * 10).round(5).tolist() for k, value in bounds.items()},
        "silhouette_iou": silhouettes,
        "max_pixel_mm": step,
    }
