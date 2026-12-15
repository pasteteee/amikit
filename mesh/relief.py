"""Detect fine facial relief independently of vertex paint, in cm."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.spatial import cKDTree


def _panda_eyes(m, x, y, z, gap, relief, size):
    if "eye_y" not in m or "eye_x" not in m or "nose_y" not in m:
        return
    ey = m["eye_y"] / size
    ex = m["eye_x"] / size
    peaks = []
    local_max = maximum_filter(relief, 7) == relief
    for s in (-1, 1):
        inside = (
            local_max
            & (abs(s * x - ex) < 0.031)
            & (y > max(m["nose_y"] / size + 0.012, ey - 0.082))
            & (y < ey + 0.016)
            & (gap < 0.009)
        )
        if not inside.any():
            return
        i = np.argmax(np.where(inside, relief, -np.inf))
        strength = relief.flat[i]
        if strength < 0.0028:
            return
        # Reject slopes and the ridge of the central snout.
        local = (x - x.flat[i]) ** 2 + (y - y.flat[i]) ** 2 < 0.014**2
        if relief[local].max() > strength + 1.0e-6:
            return
        patch = local & (gap < 0.009) & (relief > strength * 0.60)
        peaks.append([np.average(a[patch], weights=relief[patch]) for a in (x, y, z)])
    a, b = np.asarray(peaks)
    if abs(a[1] - b[1]) > 0.013 or abs(a[0] + b[0]) > 0.027 or abs(a[2] - b[2]) > 0.024:
        return
    y0 = (a[1] + b[1]) * size / 2
    x0 = (b[0] - a[0]) * size / 2
    diameter = int(
        np.clip(
            m.get("portrait_eye_mm", round(0.74 * size)), 4, max(4, round(x0 * 6.35))
        )
    )
    m.update(
        paint_centres_cm=[m["eye_x"], m["eye_y"]],
        eye_x=round(float(x0), 3),
        eye_y=round(float(y0), 3),
        eye_mm=diameter,
        brow_x=round(float(x0 + 0.007 * size), 3),
        brow_y=round(
            float(y0 + max(0.082 * size, m.get("portrait_brow_offset", 0))), 3
        ),
        brow_arch=round(0.011 * size, 3),
        brow_drop=round(0.012 * size, 3),
        face_registration="paired shallow relief",
        eye_peaks_cm=(np.array(peaks) * size).round(3).tolist(),
    )


def register(m, xyz, lab, panda, rgb=None):
    """Subtract local head curvature, then require two consistent eye peaks."""
    size = m["height"]
    x, y, z = xyz.T / size
    front = (
        xyz[(lab == 1) & (z > 0.045) & (y > 0.42) & (y < 0.87) & (abs(x) < 0.31)] / size
    )
    if len(front) < 150:
        return None
    tree = cKDTree(front[:, :2])

    def depth(xy):
        d, idx = tree.query(xy, k=9)
        weight = np.exp(-((d / 0.008) ** 2))
        return np.sum(weight * front[idx, 2], axis=-1) / np.maximum(
            weight.sum(axis=-1), 1e-12
        ), d[..., 0]

    X, Y = np.meshgrid(np.arange(-0.27, 0.271, 0.004), np.arange(0.435, 0.85, 0.004))
    Z, gap = depth(np.stack([X, Y], axis=-1))
    smooth = gaussian_filter(Z, 1.4)
    relief = smooth - gaussian_filter(smooth, 7.2)

    def peak(region):
        valid = region & (gap < 0.009) & (relief > 0.006)
        if not valid.any():
            return None
        i = np.argmax(np.where(valid, relief, -np.inf))
        patch = (
            valid
            & ((X - X.flat[i]) ** 2 + (Y - Y.flat[i]) ** 2 < 0.031**2)
            & (relief > relief.flat[i] * 0.58)
        )
        return np.array(
            [np.average(a[patch], weights=relief[patch]) for a in (X, Y, Z)]
        )

    if not panda:
        eyes = [
            peak((s * X > 0.075) & (s * X < 0.19) & (Y > 0.66) & (Y < 0.795))
            for s in (-1, 1)
        ]
        if any(a is None for a in eyes):
            return None
        left, right = eyes
        if (
            abs(left[1] - right[1]) > 0.024
            or abs(left[0] + right[0]) > 0.048
            or abs(left[2] - right[2]) > 0.03
        ):
            return None
        ex = (right[0] - left[0]) / 2
        ey = (left[1] + right[1]) / 2
        tip = peak((abs(X) < 0.045) & (Y < ey - 0.028) & (Y > ey - 0.109))
        if tip is None:
            return None
        m.update(
            eye_x=round(float(size * ex), 3),
            eye_y=round(float(size * ey), 3),
            brow_x=round(float(size * ex), 3),
            brow_y=round(float(size * (ey + 0.065)), 3),
            nose_y=round(float(size * tip[1]), 3),
            smile_y=round(float(size * (tip[1] - 0.053)), 3),
            face_registration="paired relief peaks",
            eye_peaks_cm=(np.array(eyes) * size).round(3).tolist(),
            nose_peak_cm=(tip * size).round(3).tolist(),
        )
        return None
    # A projected texture may put a pupil above the moulded eye. Search
    # both sides of the nose in *depth*, independently of the albedo.
    _panda_eyes(m, X, Y, Z, gap, relief, size)
    # Follow the lip of the raised snout. Each radial section terminates
    # where half the local protrusion is lost. The resulting path can have
    # a centre dip and two lower lobes; no ellipse is fitted.
    tip = peak((abs(X) < 0.047) & (Y > 0.51) & (Y < 0.608))
    if tip is None or not m.get("face_registration"):
        return None
    centre = np.array([0.0, tip[1] - 0.031])
    phases = np.arange(128) * np.pi / 64
    direction = np.column_stack((np.sin(phases), -np.cos(phases)))
    radii = np.arange(0.012, 0.146, 0.002)
    pts = centre + direction[:, None, :] * radii[:, None]
    z, gap = depth(pts)
    if np.mean(gap > 0.011) > 0.09:
        return None
    z = gaussian_filter1d(z, 2, axis=1)
    high = np.median(z[:, :10])
    low = np.median(z[:, -9:], axis=1)
    if high - np.median(low) < 0.025:
        return None
    cut = high - 0.48 * np.maximum(0.035, high - low)
    below = z < cut[:, None]
    radius = np.where(below.any(axis=1), radii[below.argmax(axis=1)], 0.11)
    radius = gaussian_filter1d(radius, 3, mode="wrap")
    radius = 0.5 * (radius + np.roll(radius[::-1], 1))
    rim = centre + radius[:, None] * direction
    if rgb is not None:
        # The lower seam must turn inward at the edge of the cream chin,
        # even when the underside of the chin remains proud in depth.
        r, g, b = rgb.astype(float).T
        chin = (
            (lab == 1)
            & (abs(x) < 0.115)
            & (xyz[:, 2] > 0.18 * size)
            & (y > 0.448)
            & (y < centre[1])
            & (r > 150)
            & (g > 0.81 * r)
            & (b > 0.64 * r)
        )
        if chin.sum() > 25:
            bins = np.linspace(-0.11, 0.11, 29)
            floor = [
                np.quantile(y[chin & (abs(x - q) < 0.012)], 0.035)
                if np.any(chin & (abs(x - q) < 0.012))
                else np.nan
                for q in bins
            ]
            ok = np.isfinite(floor)
            if ok.sum() > 5:
                limit = np.interp(rim[:, 0], bins[ok], np.array(floor)[ok])
                rim[:, 1] = gaussian_filter1d(
                    np.maximum(rim[:, 1], limit + 0.004), 2, mode="wrap"
                )
    height = depth(rim)[0]
    contour = np.column_stack((rim, height)) * size
    m.update(
        nose_peak_cm=(tip * size).round(3).tolist(),
        nose_y=round(float(tip[1] * size), 3),
        smile_y=round(float(centre[1] * size), 3),
    )
    return contour


def sample(contour, n):
    loop = np.vstack([contour, contour[0]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    s = (np.arange(n) + 0.5) * length[-1] / n
    return np.stack([np.interp(s, length, q) for q in loop.T], axis=1)


def block(plan, rows, units):
    """Seat the actual yarn courses on the relief after pinning the head.

    The outer courses follow the measured seam. Make room under the cap by
    compressing the backing fabric, instead of stacking two solid snouts.
    """
    m = plan.get("landmarks", {})
    if "nose_peak_cm" not in m or "Nose" not in rows:
        return
    w, _h = plan["gauge"]
    host = "Head" if "Head" in rows else "Body"
    seam = next((s for s in plan.get("joins", []) if "relief_cm" in s), None)
    side = (
        np.mean([rows[k][i - 1][j - 1, 0] for k, i, j in plan["eyes"]["refs"]]) / units
    )
    nose_y = m["nose_y"]
    face = np.vstack(rows[host]) / units
    if seam is not None:
        guide = np.array(seam["relief_cm"])
        centre = np.array([0, m["smile_y"]])
        cap = rows["Muzzle"]
        backing = next(q for q in plan["pieces"] if q["name"] == host)
        source = np.vstack(backing["surface_cm"])
        # Local surface interpolation tracks both lobes of the snout.
        surface = source[
            (source[:, 2] > 0) & (abs(source[:, 1] - centre[1]) < 0.18 * m["height"])
        ]
        tree = cKDTree(surface[:, :2])
        for i, ring in enumerate(cap):
            fraction = (i + 0.72) / (len(cap) - 0.28)
            border = sample(guide, len(ring))
            xy = centre + (border[:, :2] - centre) * fraction
            dist, ids = tree.query(xy, k=min(5, len(surface)))
            weights = np.exp(-((dist / (w * 0.85)) ** 2))
            z = np.average(surface[ids, 2], axis=1, weights=weights + 1e-14)
            z -= w * (0.10 + 0.23 * fraction**3)
            ring[:] = np.column_stack((xy, z)) * units
        # Interpolate the polar outline to taper the recess to zero at the rim.
        delta = guide[:, :2] - centre
        theta = np.arctan2(delta[:, 1], delta[:, 0])
        rho = np.linalg.norm(delta, axis=1)
        for ring in rows[host]:
            d = ring[:, :2] / units - centre
            radius = np.interp(
                np.arctan2(d[:, 1], d[:, 0]), theta, rho, period=2 * np.pi
            )
            t = np.linalg.norm(d, axis=1) / np.maximum(radius, 0.001)
            ring[:, 2] -= (
                units * w * 0.78 * np.clip((1.15 - t) * 2, 0, 1) * (ring[:, 2] > 0)
            )
        side = 0.0
        face = np.vstack(cap) / units
    # Compress the bottom of the small crocheted nose into a soft point.
    # Keep the back edge in the fabric, never behind the face.
    d2 = (face[:, 0] - side) ** 2 + (face[:, 1] - nose_y) ** 2
    base = np.max(face[:, 2] - d2 / (3 * w))
    rings = rows["Nose"]
    for i, ring in enumerate(rings):
        f = (i + 0.65) / (len(rings) - 0.35)
        theta = np.arange(len(ring)) * 2 * np.pi / len(ring)
        x = -np.cos(theta) * (1 + 0.28 * np.sin(theta)) * m["nose_width"] * 0.41 * f
        y = np.sin(theta) * m["nose_height"] * 0.39 * f
        z = base + w * (0.37 + 0.58 * (1 - f))
        ring[:] = np.column_stack((side + x, nose_y + y, np.full(len(x), z))) * units


def cup(rings, lo, hi, width):
    """Block a hollow ear from its sewn edge to the measured outer tip."""
    seam = rings[-1].copy()
    centre = seam.mean(0)
    side = np.sign(centre[0])
    if side == 0 or len(rings) < 3:
        return
    axis = np.array([side * 0.74, 0.67, 0.0])
    across = np.array([-side * 0.67, 0.74, 0.0])
    # Keep seam winding while easing out collapsed first rounds.
    phase = np.arange(len(seam)) * 2 * np.pi / len(seam)
    coefficients = np.column_stack((np.cos(phase), np.sin(phase)))
    harmonics = np.linalg.lstsq(coefficients, seam - centre, rcond=None)[0]
    offset = np.arctan2(*(harmonics @ across)[::-1])
    depth = np.array([0.0, 0.0, 1.0])
    extent = np.ptp(seam @ across) * 0.49
    span = (hi - lo) * 0.5 - width * 0.47
    mid = (hi + lo) * 0.5
    for i, r in enumerate(rings[:-1]):
        t = (i + 0.56) / (len(rings) - 0.44)
        angle = (np.arange(len(r)) + 0.5) * 2 * np.pi / len(r) - offset
        # Fold the hollow cup slightly along the pale lining.
        radius = np.sin(t * np.pi * 0.67)
        a = extent * np.cos(angle) * radius
        b = -span[2] * np.sin(angle) * radius * 0.84
        b -= 0.32 * width * np.maximum(0, -np.sin(angle)) ** 4
        path = mid + axis * float(np.mean(span[:2])) * np.cos(t * np.pi * 0.66)
        target = path + np.outer(a, across) + np.outer(b, depth)
        target = np.clip(target, lo + width * 0.4, hi - width * 0.4)
        r[:] = target * (1 - t**5) + r * t**5
