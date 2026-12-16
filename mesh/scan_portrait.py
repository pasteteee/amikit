"""Reconstruct a small front relief, in the 16-unit frame of a seated scan.

The true cheek and chin belong to the skull. Muzzle and nose layers conform
to the compiled courses beneath them, instead of extending under the chin
until an ellipsoid intersects the back of a steep scan.
"""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def prepare(plan, patches, scale, v, rgb, labels):
    """Estimate the visible nasal patch from the painted near surface only."""
    if not {"Head", "Muzzle", "Nose"} <= patches.keys():
        return
    nose = patches["Nose"]
    head = patches["Head"]
    info = plan["scan"]["portrait"] = {
        "head_width": float(head.r[0] * 2),
        "nose": nose.c.tolist(),
        "nose_wh": (2 * nose.r[:2]).tolist(),
    }
    if rgb is None:
        return
    w = info["head_width"]
    x, y, z = v.T
    central = (
        (abs(x - nose.c[0]) < 0.14 * w)
        & (abs(y - nose.c[1]) < 0.19 * w)
        & (z > nose.c[2] - 0.075 * w)
        & (labels >= 0)
    )
    dark = v[central & (rgb.max(1) < 104)]
    if len(dark) < 45:
        return
    # The broad vertical oval can extend well outside the visible 3D bump.
    # Eliminate any thin embroidered stem below it by checking row widths.
    lo, hi = np.quantile(dark, [0.015, 0.985], axis=0)
    width, height = (hi - lo)[:2]
    if width < 0.15 * w or height < 0.18 * w:
        return
    bands = np.linspace(lo[1], hi[1], 15)
    main = []
    for a, b in itertools.pairwise(bands):
        col = dark[(dark[:, 1] >= a) & (dark[:, 1] < b), 0]
        if len(col) >= 4 and np.ptp(col) >= 0.43 * width:
            main.append((a, b))
    if len(main) < 9:
        return
    height = main[-1][1] - main[0][0]
    if height > width:
        info["nose"][:2] = [
            float((lo[0] + hi[0]) / 2),
            float((main[0][0] + main[-1][1]) / 2),
        ]
        info["nose_wh"] = [float(width), float(height)]
        info["vertical"] = True


def _front(points, xy, pitch):
    """Smooth depth of the visible fabric near a set of projected XY points."""
    front = points[points[:, 2] > np.median(points[:, 2])]
    if len(front) < 8:
        front = points
    distances, ids = cKDTree(front[:, :2]).query(xy, k=min(14, len(front)))
    z = front[ids, 2]
    weight = np.exp(-(distances**2 - distances[..., :1] ** 2) / (0.96 * pitch) ** 2)
    return (weight * z).sum(-1) / weight.sum(-1)


def _cap(plan, name, info, xyz, scale):
    is_nose = name == "Nose"
    host = "Muzzle" if is_nose else "Head"
    piece = next(part for part in plan["pieces"] if part["name"] == host)
    pts = np.vstack(piece["surface_cm"]) / scale
    pitch = max(plan["gauge"]) / scale
    center = np.array(info["nose"][:2])
    w = info["head_width"]
    nw, nh = info["nose_wh"]
    if is_nose:
        rx = np.clip(nw * 0.50 - 0.14 * pitch, 0.96 * pitch, 0.123 * w)
        ry = np.clip(nh * 0.50 - 0.14 * pitch, 0.80 * pitch, 0.145 * w)
        depth = np.clip(np.ptp(xyz[..., 2]), 0.92 * pitch, 1.46 * pitch)
        if info.get("vertical"):
            # Use the measured tall patch rather than clipping its long axis
            # to the short-nose limit. A shallow dome rounds to a flat 6/12/18
            # disk; allow meridian length for relief after the centre closes.
            ry = np.clip(nh * 0.50 - 0.14 * pitch, 0.80 * pitch, 0.18 * w)
            depth = max(depth, min(2.25 * pitch, 0.95 * rx))
        center[1] += info.get("seat_lift", 0.0)
        center[1] = min(center[1], pts[:, 1].max() - ry * 0.88)
    else:
        rx = np.clip(np.ptp(xyz[..., 0]) * 0.50, 0.146 * w, 0.205 * w)
        ry = np.clip(np.ptp(xyz[..., 1]) * 0.50, 0.66 * rx, 0.88 * rx)
        if info.get("vertical"):
            rx = max(rx, 0.68 * nw)
            ry = max(ry, 0.71 * nh)
        center[1] -= (0.17 if info.get("vertical") else 0.29) * ry
        # Do not let the contour wrap under the jaw, where the measured
        # surface turns away and the cap would otherwise hang unsupported.
        floor = np.quantile(pts[:, 1], 0.025) + 0.55 * pitch
        center[1] = max(center[1], floor + ry)
        # On a sloping chin the normal to the sewing rim points down.
        # A protruding cap then rotates below its intended nose position.
        # Estimate the tilt from the two lips of the actual host fabric,
        # shortening the part of the rim that reaches under the chin.
        bottom, top = _front(pts, center + np.array([[0, -ry], [0, ry]]), pitch)
        slope = (top - bottom) / (2 * ry)
        tilt = np.clip((slope - 0.38) / 0.75, 0, 1)
        lift = tilt * min(1.23 * pitch, 0.56 * ry)
        center[1] += lift
        ry -= 0.22 * lift
        info["seat_lift"] = float(lift)
        depth = np.clip(
            np.quantile(xyz[..., 2], 0.98) - _front(pts, center, pitch),
            0.78 * pitch,
            0.79 * rx,
        )
    # From a central magic circle to a continuous, gently eased sewing rim.
    a = np.linspace(0, 2 * np.pi, xyz.shape[1], endpoint=False)
    phi = np.linspace(0, np.pi / 2, len(xyz))[:, None]
    side = np.column_stack((rx * np.sin(a), -ry * np.cos(a)))
    xy = center + np.sin(phi)[..., None] * side
    rim = gaussian_filter1d(_front(pts, xy[-1], pitch), 2, mode="wrap")
    z0 = _front(pts, center, pitch)
    z = z0 + (rim - z0) * np.sin(phi) ** 2 + depth * np.cos(phi)
    return np.dstack((xy, z))


def shape(plan, patch, xyz, scale):
    """Called before measuring the circumference and choosing stitch counts."""
    info = plan.get("scan", {}).get("portrait")
    if not info:
        return xyz
    if patch.name in ("Muzzle", "Nose"):
        return _cap(plan, patch.name, info, xyz, scale)
    pitch = max(plan["gauge"]) / scale
    if patch.name.startswith("Ear "):
        # Fold the middle of the forward wall, avoiding both the tip and
        # the attachment. Preserve space between front and rear layers.
        z = xyz[..., 2]
        back = z.min(1, keepdims=True)
        span = np.ptp(z, axis=1, keepdims=True)
        fraction = (z - back) / np.maximum(span, 1e-8)
        t = np.linspace(0, 1, len(xyz))[:, None]
        dent = np.sin(np.pi * t) ** 2 * np.maximum(0, 2 * fraction - 1) ** 4
        z -= dent * np.clip(span - 1.10 * pitch, 0, 0.95 * pitch)
    if patch.name == "Head":
        # A pair of soft cheek slopes on either side of the snout. The
        # measured outline is kept intact outside the visible facial area.
        x, y, z = xyz.transpose(2, 0, 1)
        cx, cy, _ = info["nose"]
        w = info["head_width"]
        h = np.exp(-(((y - cy + 0.026 * w) / (0.125 * w)) ** 2))
        side = np.exp(-(((abs(x - cx) - 0.23 * w) / (0.132 * w)) ** 2))
        front = np.clip((z - patch.c[2]) / (0.24 * w), 0, 1)
        relief = h * side * front * min(0.46 * pitch, 0.02 * w)
        z += relief
        x += relief * 0.43 * np.sign(x - cx)
    return xyz
