"""Fit round counts and shape-changing stitches to measured non-circular sections."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import sculpt
from .contour import courses
from .surface import optimize


def fit(xyz, labels, gauge, panda, data, name, *, sections=None, landmarks=None):
    # The first fitted profile fixes the topology and neck connection.
    # Re-measure lengths around the actual uneven cross sections, rejecting
    # obstructed rings whose circumference is inconsistent with the meridian.
    w, h = gauge
    section = {
        "name": name,
        "rows": [{"colors": range(n)} for n in data["counts"]],
        "y": data["y"],
        "target_counts": data["target"],
    }

    def sample():
        rings = courses(xyz, labels, section, panda)
        if sections is not None:
            rings = sections.refine(rings, name)
        return rings

    rings = sample()
    lengths = np.array(
        [np.linalg.norm(np.roll(r, 1, axis=0) - r, axis=1).sum() for r in rings]
    )
    nominal = np.asarray(data["target"])
    perimeter = np.clip(lengths / w, 0.88 * nominal, 1.12 * nominal)
    blend = np.clip((nominal - 10) / 12, 0, 1)
    target = nominal + (perimeter - nominal) * blend
    # A stuffed SC round expands under radial pressure. The simulated top
    # of a decrease is carried one row above its two parent stitches. Advance
    # the narrower contour to compensate, retaining both endpoints.
    i = np.arange(len(target))
    shrink = np.clip(-np.gradient(gaussian_filter1d(target, 1)), 0, 1)
    desired = np.interp(i + 0.58 * shrink, i, target)
    stretch = np.interp(
        i / max(1, len(i) - 1), [0, 0.3, 0.6, 0.85, 1], [1, 1.01, 1.06, 1.06, 1]
    )
    step = max(4, 2 * round(np.pi * h / w))
    corrected = desired / stretch
    if not panda and landmarks is not None:
        corrected = sculpt.allowance(rings, landmarks, corrected, target)
    ns = optimize(corrected, step, data["counts"][-1])
    data.update(counts=ns, target=target.round(2).tolist())
    section.update(
        rows=[{"colors": range(n)} for n in ns], target_counts=data["target"]
    )
    return sample()


def shape_ops(ring, before, after, ops):
    """Bias the mirrored increases or decreases towards high curvature ends."""
    n = min(before, after)
    d = abs(after - before)
    if n < 10 or not d or n % 2 or d % 2 or n != len(ring):
        return ops
    xz = ring[:, [0, 2]]
    centred = xz - xz.mean(axis=0)
    # Include orientation, so the long axis can also point front to back.
    cov = centred.T @ centred
    vals, axes = np.linalg.eigh(cov)
    ratio = np.sqrt(vals[-1] / max(1e-8, vals[0]))
    if ratio < 1.065:
        return ops
    u = centred @ axes[:, -1]
    cos2 = (u / max(abs(u).max(), 1e-6)) ** 2
    weights = 1 + min(1.4, 3 * (ratio - 1)) * cos2
    half = n // 2
    cdf = np.cumsum((weights[:half] + weights[::-1][:half]) / 2)
    cdf /= cdf[-1]
    wanted = (np.arange(d // 2) + 0.5) / (d // 2)
    indices = np.searchsorted(cdf, wanted)
    if len(set(indices)) != d // 2:
        return ops
    chosen = set(indices) | set(n - 1 - indices)
    return [
        ("inc" if after > before else "dec") if i in chosen else "sc" for i in range(n)
    ]
