"""Direct comparison of yarn reference and external editor stitch centres.

The target already has the original GLB orientation and physical dimensions.
Only the editor is rotated into the torso frame. A single translation per
assembly aligns the 3D bounding boxes before any projections are computed.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .scan_feedback import _frame
from .verify import numbering


def _target(folder, source):
    report = json.loads((folder / "target.json").read_text("utf8"))
    if not source or report.get("source_sha256") != source:
        raise ValueError("Target and pattern source hashes do not match")
    with np.load(folder / "target.npz", allow_pickle=False) as data:
        key = "yarn_xyz" if "yarn_xyz" in data.files else "centers"
        yarn = np.asarray(data[key], dtype=float)
        radius = float(data["radius_cm"].item())
    if (
        yarn.ndim != 2
        or yarn.shape[1] != 3
        or not len(yarn)
        or not np.isfinite(yarn).all()
    ):
        raise ValueError("Invalid reference yarn centres")
    if (
        not np.isfinite(radius)
        or radius <= 0
        or not np.isclose(radius, report.get("radius_cm", radius))
    ):
        raise ValueError("Invalid or inconsistent reference radius")
    return yarn, radius


def _editor(plan, points):
    ids = numbering(plan)
    expected = {str(i) for rows in ids.values() for row in rows for i in row}
    if set(points) != expected:
        raise ValueError("Editor stitch IDs do not match the pattern")
    coords = np.asarray(list(points.values()), dtype=float)
    if coords.shape != (len(expected), 3) or not np.isfinite(coords).all():
        raise ValueError("Invalid editor coordinates")
    pitch, step = plan["gauge"]
    if not np.isfinite([pitch, step]).all() or min(pitch, step) <= 0:
        raise ValueError("Invalid stitch gauge")
    if not {"Body", "Foot L", "Foot R"} <= ids.keys():
        raise ValueError("Expected a seated scan with a torso and both feet")
    scale = pitch / (0.5 * 1.305)
    parts = {}
    for part in plan["pieces"]:
        name = part["name"]
        # Turning chains have numbered IDs but do not introduce new posts.
        parts[name] = [
            np.asarray([points[str(i)] for i in row[-len(course["colors"]) :]]) * scale
            for row, course in zip(ids[name], part["rows"], strict=True)
        ]
    oriented = _frame(parts)
    cloud = np.vstack([np.vstack(rows) for rows in oriented.values()])
    # The editor returns post anchors, not individual thread paths. A disk
    # reaching to the corners of a stitch cell approximates its footprint.
    return cloud, float(np.hypot(pitch, step) * 0.5)


def _view(a, b, ra, rb, pixel):
    lo = np.minimum(a.min(0) - ra, b.min(0) - rb)
    hi = np.maximum(a.max(0) + ra, b.max(0) + rb)
    shape = np.ceil((hi - lo) / pixel).astype(int) + 5

    def mask(xy, r):
        free = np.ones(shape, bool)
        free[tuple(np.rint((xy - lo) / pixel + 2).astype(int).T)] = False
        return distance_transform_edt(free) <= r / pixel

    target, site = mask(a, ra), mask(b, rb)
    union = np.count_nonzero(target | site)
    intersection = np.count_nonzero(target & site)
    return {
        "iou": round(intersection / union, 6),
        "intersection_px": intersection,
        "union_px": union,
        "target_px": np.count_nonzero(target),
        "editor_px": np.count_nonzero(site),
    }


def compare_editor(folder, points_path):
    """Return a JSON-ready report. Inputs use a common centimetre scale."""
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text("utf8"))
    target, ra = _target(folder, plan.get("source_sha256"))
    points = json.loads(Path(points_path).read_text("utf8"))
    site, rb = _editor(plan, points)

    def center(cloud):
        return cloud - 0.5 * (cloud.max(0) + cloud.min(0))

    target, site = center(target), center(site)
    ta = np.ptp(target, axis=0) + 2 * ra
    tb = np.ptp(site, axis=0) + 2 * rb
    # One pixel pitch for every pair and direction. Never scale either
    # cloud to the other's size, independently move a part, or fill gaps.
    pixel = max(np.max([ta, tb]) / 640, min(ra, rb) / 4)
    views = {}
    for angle in (0, 45, 90, 135, "top"):
        if angle == "top":
            basis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).T
            opposite = "bottom"
        else:
            theta = np.deg2rad(angle)
            basis = np.array([[np.cos(theta), 0.0, -np.sin(theta)], [0.0, 1.0, 0.0]]).T
            opposite = str(angle + 180)
        view = _view(target @ basis, site @ basis, ra, rb, pixel)
        views[str(angle)] = view
        # Opposite orthographic masks are mirrored, with equal area counts.
        views[opposite] = dict(view)
    iou = {k: v["iou"] for k, v in views.items()}
    return {
        "source_sha256": plan["source_sha256"],
        "target_radius_cm": ra,
        "editor_post_radius_cm": rb,
        "pixel_mm": float(pixel * 10),
        "bounds_mm": {
            "target": (ta * 10).round(4).tolist(),
            "editor": (tb * 10).round(4).tolist(),
            "delta": ((tb - ta) * 10).round(4).tolist(),
        },
        "views": views,
        "silhouette_iou": iou,
        "mean_iou": round(float(np.mean(list(iou.values()))), 6),
        "min_iou": min(iou.values()),
    }
