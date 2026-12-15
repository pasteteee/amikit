"""Stitch centres sampled at equal arc lengths along labelled cross sections."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _ellipse(points):
    """Robust axis-aligned fit, including sections missing an entire sector."""
    lo, hi = np.quantile(points, [0.02, 0.98], axis=0)
    centre = (lo + hi) / 2
    axes = (hi - lo) / 2
    if min(axes) <= 1e-8:
        return None
    uv = (points - centre) / axes
    uv = uv[np.linalg.norm(uv, axis=1) < 2]
    if len(uv) >= 8:
        a = np.column_stack((uv**2, uv))
        weights = np.ones(len(a))
        for _ in range(3):
            coef = np.linalg.lstsq(a * weights[:, None], weights, rcond=None)[0]
            weights = 1 / np.hypot(0.06, a @ coef - 1)
        if min(coef[:2]) > 0:
            shift = -coef[2:] / (2 * coef[:2])
            scale = np.sqrt((1 + coef[:2] @ (shift**2)) / coef[:2])
            if max(abs(shift)) < 0.8 and max(scale) < 1.8:
                centre += shift * axes
                axes *= scale
    return np.r_[centre, axes]


def _ring(points, frame, y, count, direction, tail):
    centre, axes = frame[:2], frame[2:]
    # Interpolate the departure from the ellipse, not the radius itself.
    # This preserves the round ends even when the sides are hidden by paws.
    bins = 96
    angle = np.arange(bins + 1) * (2 * np.pi / bins)
    uv = (points - centre) / axes
    radius = np.linalg.norm(uv, axis=1)
    sector = (
        np.rint(np.arctan2(uv[:, 0], uv[:, 1]) * bins / (2 * np.pi)).astype(int) % bins
    )
    valid = (radius > 0.75) & (radius < (1.09 if tail else 1.25))
    index = np.unique(sector[valid])
    profile = np.ones(len(angle))
    if len(index) >= 6:
        values = [np.median(radius[valid & (sector == i)]) for i in index]
        # A fragment of the crown should not inflate its unseen side.
        occupied = np.zeros(bins)
        occupied[index] = 1
        support = gaussian_filter1d(occupied, 4.0, mode="wrap")
        residual = np.interp(np.arange(bins), index, values, period=bins) - 1
        profile[:-1] += gaussian_filter1d(support * residual, 1.25, mode="wrap")
        profile[-1] = profile[0]
    curve = centre + np.c_[np.sin(angle), np.cos(angle)] * profile[:, None] * axes
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    # Zero distance is the centre front. A pair of adjacent stitch centres
    # straddles this line on even rounds. Reverse only the bottom-up piece.
    s = (direction * ((np.arange(count) + 0.5) / count - 0.5) % 1) * arc[-1]
    return np.c_[
        np.interp(s, arc, curve[:, 0]),
        np.full(count, y),
        np.interp(s, arc, curve[:, 1]),
    ]


def courses(xyz, labels, part, panda):
    """Return one array of XYZ centres per round, in working order (cm)."""
    body = xyz[labels == 1]
    if not len(body):
        raise ValueError("No base surface with label 1")
    size = np.ptp(xyz[:, 1])
    ys = np.asarray(part["y"])
    counts = np.array([len(row["colors"]) for row in part["rows"]])
    target = np.asarray(part.get("target_counts", counts))
    bands = []
    frames = np.full((len(ys), 4), np.nan)
    for i, y in enumerate(ys):
        band = body[np.abs(body[:, 1] - y) <= size * 0.008][:, [0, 2]]
        bands.append(band)
        fit = _ellipse(band) if len(band) >= 6 else None
        if fit is not None:
            frames[i] = fit

    # The panda's tilted hat leaves only a small off-centre patch at the
    # crown. Continue the last reliable centre and scale by the fitted
    # meridian, which also resolves the almost horizontal seat of both toys.
    reliable = np.isfinite(frames[:, 0])
    if panda and np.any(reliable & (ys < size * 0.72)):
        reliable &= ys < size * 0.72
    if not reliable.any():
        raise ValueError("Insufficient labelled cross sections")
    scale = np.median(frames[reliable, 2:].mean(axis=1) / target[reliable])
    good = np.flatnonzero(reliable)
    good = good[np.argsort(ys[good])]
    for j in range(4):
        frames[:, j] = np.interp(ys, ys[good], frames[good, j])

    result = []
    for i, (band, y, n) in enumerate(zip(bands, ys, counts, strict=True)):
        frame = frames[i]
        tail = panda and y < size * 0.37
        if tail:
            frame[2] = min(frame[2], 1.06 * frame[3])
        if not reliable[i] or (size and (y < size * 0.025 or y > size * 0.94)):
            frame[2:] *= target[i] * scale / frame[2:].mean()
        direction = 1 if part["name"] == "Head" else -1
        result.append(_ring(band, frame, y, n, direction, tail))
    return result
