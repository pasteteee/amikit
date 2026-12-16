"""Align the frontal silhouette of a registered, painted GLB to a cutout.

Work on the normalised copy, retaining face indices and depth. A smoothed,
positive scale along X cannot fold triangles over at a given latitude.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, label, median_filter


def _edges(x, y, n):
    idx = np.clip(np.floor(y * n / 16).astype(int), 0, n - 1)
    left = np.full(n, np.inf)
    right = np.full(n, -np.inf)
    np.minimum.at(left, idx, x)
    np.maximum.at(right, idx, x)
    return np.column_stack((left, right))


def register(v, normals, concept):
    """Return fitted coordinates, inverse-transformed normals and fit diagnostics."""
    with Image.open(concept) as im:
        if "A" not in im.getbands():
            return v, normals, None
        alpha = np.asarray(im.getchannel("A"))
    mask = alpha >= 128
    if mask.all() or mask.sum() < 2048:
        return v, normals, None
    cc, _ = label(mask)
    counts = np.bincount(cc.ravel())[1:]
    if counts.max() < 0.93 * mask.sum():
        return v, normals, None
    y, x = np.nonzero(cc == (1 + counts.argmax()))
    top, bottom = np.quantile(y, [0.001, 0.999])
    if bottom - top < 160:
        return v, normals, None
    mag = 16 / (bottom - top)
    x0 = np.mean(np.quantile(x, [0.001, 0.999]))
    n = 128
    levels = (np.arange(n) + 0.5) * 16 / n
    target = _edges((x - x0) * mag, (bottom - y) * mag, n)
    base = _edges(v[:, 0], v[:, 1], n)
    valid = (
        np.isfinite(base).all(1)
        & np.isfinite(target).all(1)
        & (levels > 0.46)
        & (levels < 15.72)
        & (np.ptp(base, axis=1) > 2)
        & (np.ptp(target, axis=1) > 2)
    )
    if valid.sum() < 0.78 * n:
        return v, normals, None
    a = base[valid]
    b = target[valid]
    scale = np.ptp(b, axis=1) / np.ptp(a, axis=1)
    if np.median(abs(scale - 1)) > 0.20 or np.median(abs(b.mean(1) - a.mean(1))) > 0.65:
        return v, normals, None

    def smooth(value):
        return gaussian_filter1d(
            np.interp(levels, levels[valid], median_filter(value, 5, mode="nearest")),
            3.6,
            mode="nearest",
        )

    stretch = smooth(np.clip(scale, 0.84, 1.13))
    shift = smooth(np.clip(b.mean(1) - a.mean(1) * stretch[valid], -0.30, 0.30))

    def sample(values):
        return np.interp(v[:, 1], levels, values)

    fitted = v.copy()
    fitted[:, 0] = v[:, 0] * sample(stretch) + sample(shift)
    final = _edges(fitted[:, 0], fitted[:, 1], n)[valid]
    before = float(np.mean(abs(a - b)))
    after = float(np.mean(abs(final - b)))
    if after >= before - 0.015:
        return v, normals, None
    new = np.array(normals, float, copy=True)
    new[:, 0] /= sample(stretch)
    slope = v[:, 0] * sample(np.gradient(stretch, 16 / n)) + sample(
        np.gradient(shift, 16 / n)
    )
    new[:, 1] -= new[:, 0] * slope
    new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
    return (
        fitted,
        new,
        {
            "bands": int(valid.sum()),
            "before_fraction": before / 16,
            "after_fraction": after / 16,
            "bounds_x": [float(stretch.min()), float(stretch.max())],
        },
    )
