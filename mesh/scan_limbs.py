"""Use both sides of a seated scan to bound limb size in stitch space."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates


def _sole_edges(concept, span, centres):
    """Seek paired outer edges, downweighting the internal pad and floor."""
    with Image.open(concept) as image:
        raw = np.asarray(image.convert("RGBA"))
    inside = raw[:, :, 3] > 128
    if inside.all():
        inside = raw[:, :, :3].min(2) < 228
    y, x = np.where(inside)
    if not len(y):
        return None
    top, bottom = np.quantile(y, [0.001, 0.999])
    pitch = (bottom - top) / 16
    if pitch < 5:
        return None
    mid = np.mean(np.quantile(x, [0.001, 0.999]))
    rgb = raw[:, :, :3].astype(float)
    rgb[~inside] = 255
    smooth = gaussian_filter(rgb, (pitch * 0.078, pitch * 0.078, 0))
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    offsets = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    sizes = []
    for cx, cy in centres:
        side = 1 if cx > 0 else -1
        xx, yy, rr = np.meshgrid(
            np.arange(-0.72, 0.73, 0.12) + cx,
            np.arange(-0.48, 0.65, 0.12) + cy,
            np.linspace(0.36 * span, 0.61 * span, 18),
        )
        params = np.stack([xx.ravel(), yy.ravel(), rr.ravel()])
        c = params[:2, :, None]

        def sample(diff, c=c, params=params):
            u, h = c + (params[2, :, None] + diff) * offsets[:, None, :]
            q = [bottom - h * pitch, mid + u * pitch]
            return np.stack(
                [
                    map_coordinates(rgb, q, order=1, mode="nearest")
                    for rgb in smooth.transpose(2, 0, 1)
                ],
                axis=2,
            )

        contrast = np.linalg.norm(sample(0.12) - sample(-0.12), axis=2)
        support = np.clip(contrast / 65, 0, 1)
        score = support.mean(1) + 0.15 * support[:, side * offsets[0] > 0.5].mean(1)
        score -= (
            0.10 * np.abs(params[0] - cx)
            + 0.10 * np.abs(params[1] - cy)
            + 0.12 * abs(params[2] - span / 2)
        )
        j = score.argmax()
        if score[j] < 0.40:
            return None
        sizes.append(2 * params[2, j])
    if min(sizes) < 0.78 * max(sizes):
        return None
    return np.mean(sizes)


def limits(patches, concept=None):
    """Use a paired estimate only for the cross section, retaining the pose."""
    feet = [patches["Foot " + s] for s in "LR"]
    arms = [patches["Arm " + s] for s in "LR"]
    width = 2 * np.median([np.sqrt(f.r[0] * f.r[1]) for f in feet])
    if concept:
        measured = _sole_edges(concept, width, [p.c[:2] for p in feet])
        if measured is not None:
            width = measured
    # On a fused scan the proximal half of an arm often includes the
    # belly. The smaller axis measures the visible width at the wrist.
    arm = 2 * np.median([min(p.r[:2]) for p in arms])
    skull = 2 * patches["Head"].r[0]
    return {"Arm": float(min(arm, 0.225 * skull, 0.60 * width)), "Foot": float(width)}


def shape(xyz, role, width, pitch):
    """Limit a flared contact rim, especially where an arm meets the chest."""
    center = gaussian_filter1d(xyz.mean(axis=1), 2, axis=0, mode="nearest")
    n = len(center)
    fraction = np.linspace(0, 1, n)
    diameter = max(2.2 * pitch, width - 0.62 * pitch)
    if role == "Foot":
        # Preserve toe position and remove only surplus depth behind the heel.
        depth = np.ptp(center[:, 2])
        if depth > 1.42 * width:
            high = center[:, 2].max()
            center[:, 2] = high + (center[:, 2] - high) * 1.42 * width / depth
    else:
        diameter = diameter * (1 - 0.28 * fraction**4)
        length = np.linalg.norm(np.diff(center, axis=0), axis=1).sum()
        center = center[-1] + (center - center[-1]) * min(
            1, 1.95 * width / max(length, 0.01)
        )
    radius = xyz - xyz.mean(axis=1, keepdims=True)
    # Remove local corrugations in occluded walls, maintaining the outline.
    radius = gaussian_filter(radius, (1.3, 2, 0), mode=("nearest", "wrap", "nearest"))
    perimeter = np.linalg.norm(np.roll(radius, -1, axis=1) - radius, axis=2).sum(axis=1)
    ratio = np.minimum(1, np.pi * diameter / np.maximum(0.001, perimeter))
    ratio = gaussian_filter1d(ratio, 1.6, mode="nearest")
    return center[:, None, :] + radius * ratio[:, None, None]


def wrist_arc(concept, scale, centre, radius, arc_radius):
    """Look for paired downward-facing wrist contours above the soles."""
    with Image.open(concept) as image:
        rgba = np.asarray(image.convert("RGBA"))
    inside = rgba[:, :, 3] > 128
    if inside.all():
        return None
    y, x = np.where(inside)
    if not len(x):
        return None
    top, bottom = np.quantile(y, [0.001, 0.999])
    pixel = (bottom - top) / scale
    if pixel * radius < 6:
        return None
    mid = np.mean(np.quantile(x, [0.001, 0.999]))
    rgba = rgba[::2, ::2]
    rgb = rgba[:, :, :3].astype(float)
    rgb[rgba[:, :, 3] < 128] = 255
    smooth = gaussian_filter(rgb, (pixel * 0.037, pixel * 0.037, 0))
    angles = np.linspace(-0.20, np.pi + 0.20, 19)
    xx, yy, rr = np.meshgrid(
        np.linspace(centre[0] - radius * 1.20, centre[0] + radius * 0.80, 32),
        np.linspace(centre[1] + radius * 0.78, centre[1] + radius * 1.78, 22),
        np.linspace(arc_radius * 0.75, arc_radius * 1.35, 7),
    )
    xx, yy, rr = [t.flatten()[:, None] for t in (xx, yy, rr)]
    scores = []
    for side in (-1, 1):

        def sample(factor, side=side):
            x = mid + side * pixel * (xx + np.cos(angles) * rr * factor)
            y = bottom - pixel * (yy - np.sin(angles) * rr * factor)
            return np.stack(
                [
                    map_coordinates(channel, [y / 2, x / 2], order=1, mode="nearest")
                    for channel in smooth.transpose(2, 0, 1)
                ],
                axis=2,
            )

        outer, inner = sample(1.15), sample(0.85)
        delta = np.linalg.norm(outer - inner, axis=2)
        contrast = np.clip(delta / (18 + 0.21 * inner.mean(axis=2)), 0, 1)
        # A raised tip occludes the belly. Its lower border tends to be
        # darker than the yarn directly above, unlike the top of the sole.
        lower = np.clip((inner - outer).mean(axis=2) / 24, 0, 1)
        score = contrast.mean(axis=1) + 0.36 * lower[:, 5:14].mean(axis=1)
        # Keep a small unsaturated term so adjacent samples on either side
        # of a high-contrast edge do not become indistinguishable.
        score += 0.15 * np.minimum(1.0, delta / 200).mean(axis=1)
        # A contour in the empty crescent between a wrist and a foot
        # otherwise looks like a dark paw on a pale body.
        support = map_coordinates(
            rgba[:, :, 3],
            [(bottom - pixel * yy) / 2, (mid + side * pixel * xx) / 2],
            order=0,
        )
        score[support[:, 0] < 128] = -1
        scores.append(score)
    score = np.minimum(*scores) * 0.72 + np.maximum(*scores) * 0.28
    score -= 0.085 * np.abs((yy[:, 0] - centre[1]) / radius - 1.15)
    score -= 0.08 * np.abs(rr[:, 0] / arc_radius - 1)
    peak = int(score.argmax())
    if score[peak] < 0.47:
        return None
    return float(xx[peak, 0]), float(yy[peak, 0]), float(score[peak])
