"""Fit separate crochet surfaces to a fused, upright scan of a seated animal.

The body plan supplies semantic search regions, not rounds. Fit local frames
against the scan, partition its samples by distance and normal, then integrate
the measured meridians and perimeters at the requested stitch gauge.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import loft, shell
from .core import join, paint, piece
from .surface import optimize


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-9)


class Patch:
    """A local spherical coordinate system and a measured radial field."""

    def __init__(self, name, centre, span, pole=(0, -1, 0)):
        self.name = name
        axis = unit(np.array(pole, float))
        b = unit(np.cross(axis, [1, 0, 0]))
        self.frame = np.stack([np.cross(b, axis), b, axis], axis=1)
        self.c = np.asarray(centre, float)
        self.r = np.asarray(span, float)
        self.prior = np.r_[self.c, self.r]

    def local(self, points):
        return (points - self.c) @ self.frame / self.r

    def cost(self, points, normals):
        q = self.local(points)
        d = (norm(q) - 1) / np.maximum(norm(unit(q) / self.r), 0.01)
        # Preserve the visible side of a protrusion at a fused junction.
        alignment = np.sum(unit(q / self.r) * (normals @ self.frame), axis=1)
        return abs(d) + 0.25 * (1 - alignment) + 0.12 * abs(norm(q) - 1)

    def fit(self, points):
        if len(points) < 35:
            return
        p = points[:: max(1, len(points) // 2300)]
        delta = np.r_[np.abs(self.frame) @ self.prior[3:] * 0.29, self.prior[3:] * 0.34]

        def loss(v):
            q = (p - v[:3]) @ self.frame / v[3:]
            err = (norm(q) - 1) * np.min(v[3:])
            return np.r_[err, (v - self.prior) / delta * (0.032 * np.sqrt(len(p)))]

        sol = least_squares(
            loss,
            np.r_[self.c, self.r],
            bounds=(self.prior - delta, self.prior + delta),
            loss="soft_l1",
            f_scale=0.15,
            max_nfev=14,
        )
        self.c, self.r = sol.x[:3], sol.x[3:]

    def measure(self, points):
        q = self.local(points)
        keep = (norm(q) > 0.45) & (norm(q) < 1.6)
        self.samples = q[keep]
        if len(self.samples) < 24:
            raise ValueError(f"Not enough 3D support for {self.name}")
        self.tree = cKDTree(unit(self.samples))
        self.dist = norm(self.samples)

    def radius(self, ray):
        # Weight angular neighbours rather than world-space neighbours. The
        # unseen wall of each piece continues smoothly under its seam.
        d, k = self.tree.query(ray, k=min(18, len(self.samples)))
        weights = np.exp(-(((d - d[..., :1]) / 0.095) ** 2))
        radial = np.sum(weights * self.dist[k], axis=-1) / np.sum(weights, axis=-1)
        return 1 + (radial - 1) * np.exp(-((d[..., 0] / 0.31) ** 2))

    def signed(self, points):
        q = self.local(points)
        return (norm(q) - self.radius(unit(q))) * self.r.min()

    def surface(self, host, inset):
        a = np.linspace(0, 2 * np.pi, 112, endpoint=False)
        phi = np.linspace(0, np.pi, 97)
        ray = np.stack(
            np.broadcast_arrays(
                np.sin(a) * np.sin(phi[:, None]),
                -np.cos(a) * np.sin(phi[:, None]),
                np.cos(phi[:, None]),
            ),
            axis=-1,
        )
        field = gaussian_filter(self.radius(ray), (1.45, 1.3), mode=("nearest", "wrap"))
        # The yarn extends outside the stitch centres.
        xyz = (
            self.c
            + (
                (ray * self.r) * field[..., None]
                - ray * np.minimum(inset, 0.16 * self.r)
            )
            @ self.frame.T
        )
        if host is None:
            return xyz
        distance = host.signed(xyz)
        hit = distance < inset * 0.25
        cut = np.where(hit.any(0), hit.argmax(0), np.argmin(distance, axis=0))
        cut = gaussian_filter1d(np.clip(cut, 21, 87).astype(float), 2, mode="wrap")
        # Distribute the attachment over the rear section. This allows a
        # shoulder to meet a curved belly along an oblique seam.
        at = np.linspace(0, 1, 73)[:, None] * cut
        lo = at.astype(int)
        j = np.arange(len(a))
        patch = xyz[lo, j] + (xyz[lo + 1, j] - xyz[lo, j]) * (at - lo)[..., None]
        edge = patch[-1]
        q = host.local(edge)
        contact = (
            host.c + (unit(q) * host.r * host.radius(unit(q))[:, None]) @ host.frame.T
        )
        shift = gaussian_filter1d(contact - edge, 2, axis=0, mode="wrap")
        patch += np.linspace(0, 1, len(patch))[:, None, None] ** 4 * shift
        return patch


def _seeds(v):
    """Locate the throat and crown, then seed bilateral regions in a 16-unit frame."""
    y = v[:, 1]
    mid = v[abs(v[:, 0]) < 0.55]
    if len(mid) < 80 or any(
        np.sum(abs(y - h) < 0.12) < 8 for h in np.linspace(5.65, 8.9, 40)
    ):
        raise ValueError("Insufficient scan density near the neck")
    crown = np.quantile(mid[:, 1], 0.999)
    edges = np.linspace(5.65, 8.9, 40)
    spans = np.array([np.quantile(abs(v[abs(y - h) < 0.12, 0]), 0.993) for h in edges])
    smooth = gaussian_filter1d(spans, 1.4)
    throat = edges[smooth.argmin()]
    # Round ears sit beside the crown instead of above it, so the midline can
    # reach the top of the scan. The neck must still narrow below the head.
    if not (10.2 < crown <= 16.01 and smooth.min() < 0.92 * np.max(smooth)):
        raise ValueError(
            "Expected a seated animal with a narrower neck below the head"
        )
    head = v[(y > throat + 0.9) & (y < crown - 2)]
    if len(head) < 100:
        raise ValueError("Not enough head samples")
    head_w = np.quantile(abs(head[:, 0]), 0.90)
    bz = np.quantile(head[:, 2], 0.005)
    hz = np.quantile(head[:, 2], 0.995)
    zc = bz + 0.9 * head_w
    hy = (throat + crown) / 2
    lower = v[(y < 0.43 * throat) & (y > 0.4)]
    if len(lower) < 100:
        raise ValueError("Not enough foot samples")
    foot_w = np.quantile(abs(lower[:, 0]), 0.995)
    foot_z = np.quantile(lower[:, 2], 0.997)
    neck_w = smooth.min()
    if min(head_w, foot_w, neck_w) < 1:
        raise ValueError("Unrecognised seated body plan")
    patches = [
        Patch(
            "Body", [0, throat * 0.49, 0], [neck_w * 1.10, neck_w * 1.08, throat * 0.51]
        ),
        Patch("Head", [0, hy, zc], [head_w, -bz + zc, (crown - throat) * 0.52]),
        Patch(
            "Muzzle",
            [0, throat + 0.23 * (crown - throat), hz - 0.94],
            [0.37 * head_w, 0.29 * head_w, 1.02],
            [0, 0, 1],
        ),
        Patch(
            "Nose",
            [0, throat + 0.30 * (crown - throat), hz - 0.22],
            [0.175 * head_w, 0.14 * head_w, 0.43],
            [0, 0, 1],
        ),
    ]
    for sign, key in [(-1, "L"), (1, "R")]:
        # Measure each ear from the top of its own side of the head: a raised
        # ear tops the crown, a round one sits lower at the temple.
        side = v[(y > throat + 0.5 * (crown - throat)) & (sign * v[:, 0] > 0.52 * head_w)]
        if len(side) < 80:
            raise ValueError("Could not resolve both ear tips")
        top = np.quantile(side[:, 1], 0.995)
        ear = side[side[:, 1] > min(crown, top) - 0.4]
        if len(ear) < 80:
            ear = side[side[:, 1] > top - 0.9]
        if len(ear) < 80 and crown > 15:
            ear = v[(y > crown - 2.1) & (sign * v[:, 0] > head_w)]
        if len(ear) < 80:
            raise ValueError("Could not resolve both ear tips")
        ex = np.median(ear[:, 0])
        ez = np.median(ear[:, 2])
        patches.extend(
            [
                Patch(
                    "Ear " + key,
                    [ex * 0.92, min(crown, top) - 0.74, ez - 0.15],
                    [1.35, 0.62, 2.28],
                    [sign * 0.72, 1, 0.16],
                ),
                Patch(
                    "Foot " + key,
                    [sign * foot_w * 0.63, 0.205 * throat, foot_z - 2.95],
                    [0.35 * foot_w, 0.23 * throat, 3.1],
                    [sign * 0.10, 0, 1],
                ),
                Patch(
                    "Arm " + key,
                    [sign * neck_w, 0.66 * throat, foot_z - 2.5],
                    [0.34 * neck_w, 0.32 * neck_w, 2.8],
                    [sign * 0.025, -0.62, 1],
                ),
            ]
        )
    rear = v[(y > 0.8) & (y < 0.45 * throat) & (abs(v[:, 0]) < 1)]
    if not len(rear):
        raise ValueError("Missing lower back")
    end = np.quantile(rear[:, 2], 0.003)
    if end < -neck_w * 1.13:
        tip = rear[rear[:, 2] < end + 0.36]
        patches.append(
            Patch(
                "Tail",
                [np.median(tip[:, 0]), np.median(tip[:, 1]) - 0.32, end + 0.82],
                [0.96, 1, 1.16],
                [0, 0.5, -1],
            )
        )
    return patches, throat


def _uncovered(v, patches, throat):
    """Estimate proportions from visible surfaces when there is no collar.

    The neck can be much narrower than the hips. Measure from the midline
    of the trunk and the outside of the arm instead of scaling to the neck.
    """
    y = v[:, 1]
    x = abs(v[:, 0])
    head = patches[1]
    chest = v[(x < 0.6) & (y > throat * 0.37) & (y < throat * 0.63)]
    if len(chest) < 40:
        raise ValueError("Cannot locate the chest")
    back, front = np.quantile(chest[:, 2], [0.01, 0.99])
    mid = (front + back) / 2
    depth = (front - back) / 2
    if depth < 1:
        raise ValueError("No distinct torso")
    arms = v[(y > throat * 0.49) & (y < throat * 0.77) & (x > depth * 0.75)]
    if len(arms) < 50:
        raise ValueError("Expected lateral forepaws")
    reach = np.quantile(abs(arms[:, 0]), 0.985)
    elbow = np.quantile(arms[:, 2], 0.98)
    width = reach - 0.92
    lead = v[(x < 0.46 * head.r[0]) & (y > throat + 0.35) & (y < head.c[1] + 0.5)]
    if len(lead) < 50:
        raise ValueError("No muzzle region")
    peak = np.quantile(lead[:, 2], 0.995)
    tip = lead[lead[:, 2] > peak - 0.13]
    nose = np.median(tip, axis=0)
    result = [
        Patch("Body", [0, 0.48 * throat, mid], [width, depth, 0.527 * throat]),
        head,
        Patch(
            "Muzzle",
            [nose[0], nose[1] - 0.52, peak - 1.16],
            [0.365 * head.r[0], 0.34 * head.r[0], 1.2],
            [0, 0, 1],
        ),
        Patch("Nose", nose - [0, 0, 0.25], [0.16 * head.r[0], 0.46, 0.37], [0, 0, 1]),
    ]
    for s, key in [(-1, "L"), (1, "R")]:
        ear = v[(y > head.c[1] + 0.48 * head.r[-1]) & (v[:, 0] * s > head.r[0] * 0.8)]
        if len(ear) < 45:
            raise ValueError("Insufficient ear surface")
        top = np.quantile(ear[:, 1], 0.997)
        ex = np.quantile(abs(ear[:, 0]), 0.996)
        a, b = np.quantile(ear[:, 2], [0.03, 0.97])
        r = np.clip(ex - 0.88 * head.r[0], 0.9, 1.96)
        crown = head.c[1] + head.r[-1] / 1.04
        if top - crown > 2.8:
            # Fit long upright ears to the free part above the skull.
            free = v[(y > crown + 0.12) & (s * v[:, 0] > 0.1)]
            if len(free) < 45:
                raise ValueError("Insufficient ear surface")
            centre = np.median(free, axis=0)
            height = top - crown + 1.15
            lo, hi = np.quantile(free, [0.025, 0.975], axis=0)
            low = free[free[:, 1] < crown + 1.0]
            high = free[free[:, 1] > top - 0.85]
            axis = [0, 1, 0]
            if min(len(low), len(high)) > 5:
                axis = np.median(high, axis=0) - np.median(low, axis=0)
            result.append(
                Patch(
                    "Ear " + key,
                    [centre[0], top - height / 2, centre[2]],
                    [(hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2, height / 2],
                    axis,
                )
            )
        else:
            result.append(
                Patch(
                    "Ear " + key,
                    [s * (ex - r), top - r, (a + b) / 2],
                    [r, (b - a) / 2, r * 1.12],
                    [s * 0.96, 1, 0.05],
                )
            )
        result.append(next(p for p in patches if p.name == "Foot " + key))
        result.append(
            Patch(
                "Arm " + key,
                [s * (reach - 1.22), 0.68 * throat, (elbow + mid) / 2],
                [1.17, 1.2, 2.8],
                [0, -0.85, 1],
            )
        )
    return result


def _tail_rise(v, throat):
    """A tail needs a measurable rear bulge relative to both flanks."""
    rises = []
    for level in np.linspace(0.15 * throat, 0.44 * throat, 11):
        slab = v[abs(v[:, 1] - level) < 0.14]
        centre = slab[abs(slab[:, 0]) < 0.45, 2]
        sides = slab[(abs(slab[:, 0]) > 1.12) & (abs(slab[:, 0]) < 1.52), 2]
        if min(len(centre), len(sides)) > 8:
            rises.append(np.quantile(sides, 0.04) - np.quantile(centre, 0.04))
    return len(rises) >= 3 and np.quantile(rises, 0.8) > 0.5


def _clothing(v, throat, neck):
    y = v[:, 1]
    collar = (
        (y > throat - 0.48 * neck) & (y < throat + 0.08) & (abs(v[:, 0]) < 1.075 * neck)
    )
    zone = collar & (abs(v[:, 0]) < 0.65 * neck) & (v[:, 2] > 0)
    left = v[zone & (v[:, 0] < -0.22 * neck), 2]
    right = v[zone & (v[:, 0] > 0.22 * neck), 2]
    if min(len(left), len(right)) < 25:
        return None
    peaks = np.quantile(left, 0.9), np.quantile(right, 0.9)
    if abs(peaks[0] - peaks[1]) < 0.06 * neck:
        return None
    side = -1 if peaks[0] > peaks[1] else 1
    tab = (
        (side * v[:, 0] < 0.76 * neck)
        & (side * v[:, 0] > 0.12 * neck)
        & (y > throat - 1.36 * neck)
        & (y < throat + 0.1)
        & (v[:, 2] > np.mean(peaks))
    )
    if np.sum(tab & (y < throat - 0.8 * neck)) < 25:
        return None
    return collar, tab


def _scarf_dye(v, rgb, clothes, head, neck):
    """Find a recurring dye shared by the front band and its hanging end.

    Normalised RGB suppresses shading: a deep fold in the chest can
    otherwise look like the raised edge of a contrasting garment.
    """
    collar, tab = clothes
    face = (
        (abs(v[:, 1] - head.c[1] - 0.5 * head.r[-1]) < 0.28)
        & (abs(v[:, 0]) < 0.6 * neck)
        & (v[:, 2] > 0)
    )
    band = collar & (abs(v[:, 0]) < 0.65 * neck) & (v[:, 2] > 0)
    if min(face.sum(), band.sum(), tab.sum()) < 20:
        return None
    tones = rgb.astype(float)
    hues = unit(tones)
    fur = np.median(hues[face], axis=0)
    contrast = (norm(hues - fur) > 0.32) & (tones.max(1) > 45)
    candidates = tones[band & contrast]
    if len(candidates) < 0.18 * band.sum():
        return None
    # Check the same dye on the flap, not merely a white bib on the neck.
    bins, freq = np.unique(candidates.astype(int) // 24, axis=0, return_counts=True)
    for i in np.argsort(-freq)[:6]:
        colour = np.median(
            candidates[(candidates.astype(int) // 24 == bins[i]).all(1)], axis=0
        )
        shared = contrast & (norm(hues - unit(colour)) < 0.17)
        if shared[band].mean() >= 0.18 and shared[tab].mean() >= 0.23:
            return colour
    return None


def segment(v, normals, *, require_scarf=False, rgb=None):
    patches, throat = _seeds(v)
    clothes = _clothing(v, throat, patches[0].r[0] / 1.1)
    if (
        clothes is not None
        and not require_scarf
        and rgb is not None
        and _scarf_dye(v, rgb, clothes, patches[1], patches[0].r[0] / 1.1) is None
    ):
        clothes = None
    tail = next((p for p in patches if p.name == "Tail"), None)
    if clothes is None:
        if require_scarf:
            raise ValueError("No distinct scarf end on the neck")
        patches = _uncovered(v, patches, throat)
        collar = tab = np.zeros(len(v), bool)
    else:
        collar, tab = clothes
    patches = [p for p in patches if p.name != "Tail"]
    if tail is not None and _tail_rise(v, throat):
        patches.append(tail)
    mask = (v[:, 1] > 0.18) & ~collar & ~tab
    for step in [5, 3, 1]:
        ids = np.flatnonzero(mask)[::step]
        p = v[ids]
        score = np.stack([s.cost(p, normals[ids]) for s in patches], axis=1)
        winners = score.argmin(1)
        if step > 1:
            for i, s in enumerate(patches):
                s.fit(p[(winners == i) & (score[:, i] < 0.85)])
    labels = np.full(len(v), -1, dtype=np.int16)
    labels[ids] = winners
    labels[collar] = -2
    labels[tab] = -3
    for i, s in enumerate(patches):
        s.measure(v[labels == i])
    return {s.name: s for s in patches}, labels, throat


LABELS = {
    "Body": (
        "Туловище",
        "fur",
        78,
        "Начните от основания. Выровняйте низ и проверьте устойчивость перед закрытием.",
    ),
    "Head": (
        "Голова",
        "fur",
        82,
        "Начните от шеи. Маркер сзади. Уложите небольшие порции наполнителя в обе щёки.",
    ),
    "Muzzle": (
        "Мордочка",
        "cream",
        45,
        "Начните от центра. Оставьте край открытым для пришивания к голове.",
    ),
    "Nose": (
        "Носик",
        "dark",
        35,
        "Начните от выступающей точки. Слегка наполните носик.",
    ),
    "Ear": (
        "Ухо",
        "fur",
        12,
        "Вяжите от кончика. Придайте форму пальцами, слегка вдавите внутреннюю сторону.",
    ),
    "Arm": (
        "Передняя лапка",
        "fur",
        50,
        "Начните с кисти. Оставьте два последних ряда плеча мягкими.",
    ),
    "Foot": (
        "Задняя лапка",
        "fur",
        76,
        "Вяжите от середины подошвы. При набивке расправьте плоскую переднюю часть.",
    ),
    "Tail": ("Хвост", "fur", 60, "Вяжите от кончика к основанию."),
}


def resample(row, n):
    pts = np.vstack([row, row[0]])
    s = np.r_[0, np.cumsum(norm(np.diff(pts, axis=0)))]
    return np.stack(
        [np.interp((np.arange(n) + 0.5) * s[-1] / n, s, x) for x in pts.T], axis=1
    )


def courses(plan, patch, parent, scale, throat, *, widths=None):
    w, h = plan["gauge"]
    name = patch.name
    role = name.split()[0]
    label, color, fill, note = LABELS[role]
    if name != role:
        label += " слева" if name.endswith(" L") else " справа"
    closed = parent is None or role == "Foot"
    xyz = patch.surface(None if closed else parent, 0.36 * w / scale)
    if role == "Foot":
        # Ease the hidden inner heel onto the belly, maintaining a closed
        # heel and a forward-facing sole instead of opening it sideways.
        q = parent.local(xyz)
        reach = parent.radius(unit(q))
        shift = np.maximum(0, reach - norm(q))
        xyz += ((unit(q) * parent.r) * shift[..., None]) @ parent.frame.T
        xyz = gaussian_filter(xyz, (1.5, 1.8, 0), mode=("nearest", "wrap", "nearest"))
    if role == "Arm":
        # The two paws are fused in a seated scan. Keep the moving wrist
        # above the contacting part of the sole, not deep inside its volume.
        foot = next(q for q in plan["pieces"] if q["name"] == "Foot " + name[-1])
        sole = np.vstack(foot["surface_cm"]) / scale
        d, k = cKDTree(sole[:, [0, 2]]).query(xyz[:, :, [0, 2]], k=12)
        top = np.max(sole[k, 1] - d * d / (2 * w / scale), axis=2)
        lift = np.maximum(0, top - xyz[:, :, 1])
        if np.quantile(lift, 0.95) > 0.36 * w / scale:
            # Blend to zero at the shoulder, whose seam is already pinned.
            xyz[:, :, 1] += gaussian_filter(lift, (3, 2), mode=("nearest", "wrap")) * (
                1 - np.linspace(0, 1, len(xyz))[:, None] ** 6
            )
    if role == "Head":
        # Flatten the hidden underside against the neckband.
        xyz[:, :, 1] = np.maximum(
            xyz[:, :, 1], throat - 0.43 + 0.048 * norm(xyz[:, :, [0, 2]]) ** 2
        )
    if role == "Body":
        # Keep the centre of the neck seated under the jaw.
        xyz[:, :, 1] += np.maximum(xyz[:, :, 1] - (throat - 1.4), 0) * 0.27
    if role in ("Body", "Foot"):
        xyz[:, :, 1] = np.maximum(xyz[:, :, 1], 0.14)
    if widths and role in widths:
        from .scan_limbs import shape

        xyz = shape(xyz, role, widths[role], w / scale)
    if role in ("Head", "Muzzle", "Nose", "Ear"):
        from . import scan_portrait

        xyz = scan_portrait.shape(plan, patch, xyz, scale)
    xyz *= scale
    # Integrate fabric length along the actual caudal-to-apical paths.
    arc = np.r_[0, np.cumsum(np.mean(norm(np.diff(xyz, axis=0)), axis=1))]
    n = max(3 if role == "Nose" else 2, round(arc[-1] / h) - int(closed))
    perimeter = norm(np.roll(xyz, -1, axis=1) - xyz).sum(axis=1)
    last = 6 if closed else max(6, 2 * round(perimeter[-1] / w / 2))
    step = max(4, 2 * round(np.pi * h / w))
    n = max(n, 1 + int(np.ceil((last - 6) / step)))
    while True:
        levels = np.linspace(0, arc[-1], n + 1 + int(closed))[1 : n + 1]
        target = np.interp(levels, arc, perimeter) / w
        counts = optimize(target, step, last)
        if max(target - np.asarray(counts)) < 4.5 or n >= arc[-1] / h * 1.25:
            break
        n += 1
    p = piece(
        plan, name, label, counts, color, "closed" if closed else "open", True, note
    )
    rings = []
    for t, k in zip(levels, counts, strict=True):
        j = np.clip(np.searchsorted(arc, t) - 1, 0, len(arc) - 2)
        f = (t - arc[j]) / max(arc[j + 1] - arc[j], 1e-9)
        ring = resample(xyz[j] * (1 - f) + xyz[j + 1] * f, k)
        rings.append(ring.round(5).tolist())
    if name == "Tail":
        for row in p["rows"][: max(1, n // 3)]:
            paint(row, ["cream"] * len(row["colors"]))
    p.update(
        surface_cm=rings,
        y=[float(np.mean(np.asarray(r)[:, 1])) for r in rings],
        stuff_pct=fill,
        target_counts=target.round(3).tolist(),
    )
    if role == "Foot":
        _heel_seam(plan, p, plan["pieces"][0])
    if not closed:
        host = next(a for a in plan["pieces"] if a["name"] == parent.name)
        msg = {
            "Ear": "Совместите нижний край с наклоном головы и пришейте обе стороны.",
            "Arm": "Закрепите верхнюю петлю у плеча и обшейте край по контуру.",
            "Tail": "Пришейте основание сзади, направив кончик вверх.",
            "Muzzle": "Приколите под глазами. Пришейте по всему контуру.",
            "Nose": "Совместите с верхней частью мордочки и пришейте.",
        }[role]
        loft.attach(plan, p, host, msg)
    return p


def _heel_seam(plan, foot, body, *, seat=True):
    """Use the actual contact patch along the inner thigh of a closed leg."""
    tree = cKDTree(np.vstack(body["surface_cm"]))
    pairs = []
    taken = set()
    targets = [
        [body["name"], i, j]
        for i, row in enumerate(body["surface_cm"], 1)
        for j in range(1, len(row) + 1)
    ]
    for i, row in enumerate(foot["surface_cm"], 1):
        d, idx = tree.query(row)
        hits = np.flatnonzero(d < 1.30 * plan["gauge"][0])
        if not len(hits):
            continue
        # Two longitudinal seams along the upper and lower contact edges.
        for k in (
            hits[np.argmin(np.asarray(row)[hits, 1])],
            hits[np.argmax(np.asarray(row)[hits, 1])],
        ):
            if idx[k] in taken:
                continue
            taken.add(idx[k])
            pairs.append([[foot["name"], i, int(k) + 1], targets[idx[k]]])
    if len(pairs) < 3 and seat:
        # A shorter measured heel can lose contact. Seat the entire foot,
        # keeping row lengths intact and never bridging a gap with a long seam.
        rows = [np.asarray(r) for r in foot["surface_cm"]]
        for _ in range(4):
            heel = np.vstack(rows[len(rows) // 2 :])
            distance, nearest = tree.query(heel)
            order = distance.argsort()[: max(6, len(heel) // 25)]
            delta = np.median(tree.data[nearest[order]] - heel[order], axis=0)
            reach = norm(delta)
            if reach > 4 * plan["gauge"][0] or reach < 1.0e-6:
                break
            rows = [r + delta * 0.72 for r in rows]
            if np.sum(distance[order] < plan["gauge"][0]) >= 6:
                break
        foot["surface_cm"] = [row.round(5).tolist() for row in rows]
        foot["y"] = [float(row[:, 1].mean()) for row in rows]
        return _heel_seam(plan, foot, body, seat=False)
    if len(pairs) < 3:
        raise ValueError("Insufficient contact at the hip")
    join(
        plan,
        "GLUE",
        pairs,
        "Разверните подошву вперёд. Приколите бедро к боку и прихватите верхнюю и нижнюю кромки потайными стежками.",
    )


def _scarf(plan, band, tab, scale):
    from .fox_wear import _record, _strip

    w, h = plan["gauge"]
    low, high = np.quantile(band[:, 1], [0.025, 0.982])
    samples = band[(band[:, 1] > low + 0.18) & (band[:, 1] < high - 0.13)]
    ang = np.arctan2(samples[:, 0], samples[:, 2])
    phase = np.linspace(-np.pi, np.pi, 180, endpoint=False)
    idx = np.floor((ang + np.pi) * len(phase) / (2 * np.pi)).astype(int) % len(phase)
    radial = norm(samples[:, [0, 2]])
    rad = np.array(
        [
            np.median(radial[idx == j]) if np.any(idx == j) else np.nan
            for j in range(len(phase))
        ]
    )
    ok = np.isfinite(rad)
    if ok.sum() < len(phase) // 3:
        raise ValueError("Insufficient circumference samples on the scarf")
    rad = gaussian_filter1d(
        np.interp(phase, phase[ok], rad[ok], period=2 * np.pi), 3, mode="wrap"
    )
    rad = rad * scale - 0.22 * w
    # Keep the whole strip outside the neck. A scan can contain the
    # fused coat beneath the band, especially at the back and centre front.
    # Account for the clearance *before* choosing the chain length.
    supports = np.vstack(
        [
            np.vstack(p["surface_cm"])
            for p in plan["pieces"]
            if p["name"] in ("Body", "Head")
        ]
    )
    centre_y = (low + high) * scale * 0.5
    belt = supports[
        np.abs(supports[:, 1] - centre_y) <= max(h, (high - low) * scale * 0.43)
    ]
    if len(belt) >= 12:
        lateral = belt[:, [0, 2]]
        directions = np.c_[np.sin(phase), np.cos(phase)]
        alignment = directions @ lateral.T
        across = directions[:, ::-1] @ (lateral * [1, -1]).T
        support = np.max(alignment - across**2 / (3 * w), axis=1)
        required = gaussian_filter1d(support, 2.5, mode="wrap") + 1.05 * w
        # The edge on the visible chest can be more than two stitches
        # in front of a scanned stripe. Use its actual support radius.
        rad = np.maximum(rad, required)
    path = rad[:, None] * np.c_[np.sin(phase), np.cos(phase)]
    length = norm(path - np.roll(path, 1, axis=0)).sum()
    cols = max(12, round(length / w))
    count = 1 + max(3, round((high - low) * scale / h))
    wrap = _strip(
        plan,
        "Scarf",
        "Съёмный шарф",
        cols,
        count,
        "Наберите цепочку по длине шарфа. Вяжите от нижнего края поворотными рядами. На коротких краях закрепите по две завязки из основной нити и завяжите их на затылке. К игрушке не пришивайте.",
    )
    for i, row in enumerate(wrap["rows"]):
        v = max(0, i - 1) / (count - 2) - 0.5
        x, z = resample(path, len(row["colors"])).T * (1 + 0.035 * (1 - 4 * v * v))
        _record(
            wrap,
            i,
            np.c_[
                x,
                np.full(
                    len(x),
                    (low + high) * 0.5 * scale
                    + v * h * (count - 2)
                    + (-0.25 * h if not i else 0),
                ),
                z,
            ],
        )
    left, right = np.quantile(tab[:, 0], [0.02, 0.98])
    bottom = np.quantile(tab[:, 1], 0.02)
    cols = max(3, round((right - left) * scale / w))
    count = max(4, round((high - bottom) * scale / h))
    flap = _strip(
        plan,
        "Scarf End",
        "Конец шарфа",
        cols,
        count,
        "Начните со свободного конца. При смене цвета закончите последний столбик ряда новой нитью.",
    )
    # Smooth sparse depth samples along the tab. Follow the chest
    # below the collar and keep the outermost edge free.
    body = np.vstack(plan["pieces"][0]["surface_cm"])
    for i, y in enumerate(np.linspace(bottom + 0.13, high - 0.16, count)):
        section = tab[abs(tab[:, 1] - y) < 0.28]
        x, z = (
            np.median(section[:, [0, 2]], axis=0)
            if len(section)
            else np.median(tab[:, [0, 2]], axis=0)
        )
        u = np.linspace(-0.5, 0.5, len(flap["rows"][i]["colors"]))
        xx = x * scale + u * (cols - 1) * w
        free = z * scale - 0.28 * w * u**2
        support = body[abs(body[:, 1] - y * scale) < 0.65 * w]
        if len(support) and y < low:
            depth = (
                np.max(
                    support[:, 2, None] - ((support[:, 0, None] - xx) ** 2) / (3 * w),
                    axis=0,
                )
                + w
            )
            free = np.maximum(
                depth,
                free
                + np.clip((low - y) * scale / (3 * h), 0, 1)
                * np.clip(depth - free, -1.25 * w, 0),
            )
        if y >= low:
            collar = path[path[:, 1] > 0]
            if len(collar):
                front = np.max(
                    collar[:, 1, None] - (collar[:, 0, None] - xx) ** 2 / (3 * w),
                    axis=0,
                )
                free = np.maximum(free, front + 0.86 * w)
        _record(flap, i, np.c_[xx, np.full(len(u), y * scale), free])
    loft.attach(
        plan,
        flap,
        wrap,
        "Вшейте верхний край конца шарфа в верхнюю кромку полосы. Оставьте низ свободным.",
    )
    # Temporary pins are editor guides only, excluded from wearable instructions.
    host, head = plan["pieces"][:2]
    # Guide both selvages. Attach to the corresponding latitude so that
    # the strip cannot roll into the recess between the body and head.
    for i, parent in [(1, host), (-1, head)]:
        row = np.asarray(wrap["surface_cm"][i])
        candidates = np.arange(1, len(row) - 1, 3)
        loft.attach(
            plan,
            wrap,
            parent,
            "Только для примерки.",
            source=i,
            mode="GLUE",
            indices=candidates,
        )
        plan["joins"][-1]["preview"] = True
    for i in (1, len(flap["rows"]) // 2):
        loft.attach(
            plan,
            flap,
            host,
            "Только для примерки.",
            source=i,
            mode="GLUE",
            indices=[len(flap["surface_cm"][i]) // 2],
        )
        plan["joins"][-1]["preview"] = True


def _stay(plan, part, host, fraction, note):
    """Anchor only contact patches within two pitches of the receiving wall."""
    j = round(fraction * (len(part["rows"]) - 1))
    ring = np.asarray(part["surface_cm"][j])
    d, _ = cKDTree(np.vstack(host["surface_cm"])).query(ring)
    k = int(d.argmin())
    if d[k] < 2 * plan["gauge"][0]:
        loft.attach(plan, part, host, note, source=j, indices=[k], mode="GLUE")


def projection(path, v, *, registered=False):
    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    mask = rgba[:, :, 3] > 127
    if mask.all():
        mask = rgba[:, :, :3].min(2) < 228
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("No subject in front image")
    u0, u1 = np.quantile(x, [0.001, 0.999])
    v0, v1 = np.quantile(y, [0.001, 0.999])
    width = np.ptp(v[:, 0])
    height = np.ptp(v[:, 1])
    if registered:
        # Registration has already compensated for anisotropic reconstruction.
        # Use the same camera even if the scan contains a protruding floor.
        width = height * (u1 - u0) / (v1 - v0)

    def project(pts):
        return np.c_[
            (pts[:, 0] / width + 0.5) * (u1 - u0) + u0,
            v1 - (pts[:, 1] / height) * (v1 - v0),
        ]

    return project


def build(path, size, gauge, concept=None, *, require_scarf=False):
    v, m = shell.load(path, 16)
    scale = size / 16
    if len(v) < 3000:
        raise ValueError("Use a dense upright mesh for the seated-scarf preset")
    if not 9 <= size <= 35:
        raise ValueError("Expected a height of 9–35 cm")
    from . import scan_rgb

    rgb = scan_rgb._colours(m)
    original = v
    normals = m.vertex_normals
    registration = None
    if concept and rgb is not None:
        from .scan_fit import register

        v, normals, registration = register(v, normals, concept)
    # A narrowed silhouette can merge a wrist into the torso. Keep the
    # original GLB as the fallback rather than fabricating missing pieces.
    try:
        patches, labels, throat = segment(
            v, normals, require_scarf=require_scarf, rgb=rgb
        )
    except ValueError:
        if registration is None:
            raise
        patches, labels, throat = segment(
            original, m.vertex_normals, require_scarf=require_scarf, rgb=rgb
        )
        v, registration = original, None
    scarf = bool(np.any(labels == -2))
    plan = {
        "title": "Сидящий зверёк в шарфе" if scarf else "Сидящий зверёк",
        "lofted": True,
        "size": size,
        "gauge": list(gauge),
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "scan": {
            "method": "seated-scarf" if scarf else "seated",
            "vertices": len(v),
            "triangles": len(m.faces),
            "throat_cm": float(throat * scale),
            "vertex_labels": {str(i): key for i, key in enumerate(patches)}
            | {"-1": "floor"}
            | ({"-2": "Scarf", "-3": "Scarf End"} if scarf else {}),
            "surface_samples": {p.name: len(p.samples) for p in patches.values()},
        },
        "pieces": [],
        "joins": [],
        "eyes": None,
        "embroidery": [],
        "finish": [
            "Распределите наполнитель по контрольным сечениям на выкройке. Проверьте симметрию и положение лап на ровной опоре.",
        ],
        "palette": {
            "fur": "#ea7a31",
            "dark": "#60341e",
            "cream": "#ffe9cc",
            "teal": "#137f80",
            "yellow": "#ffda74",
            "ink": "#211817",
            "blush": "#fc9489",
        },
        "color_names": {
            "fur": "рыжий",
            "dark": "тёмно-коричневый",
            "cream": "сливочный",
            "teal": "бирюзовый",
            "yellow": "светло-жёлтый",
            "ink": "чёрный",
            "blush": "розовый",
        },
    }
    from . import scan_portrait
    from .scan_limbs import limits

    if registration is not None:
        plan["scan"]["silhouette_fit"] = registration
    scan_portrait.prepare(plan, patches, scale, v, rgb, labels)

    widths = limits(patches, concept if rgb is not None else None)
    plan["scan"]["limb_widths_cm"] = {k: v * scale for k, v in widths.items()}
    for name, patch in patches.items():
        role = name.split()[0]
        parent = {
            "Ear": "Head",
            "Muzzle": "Head",
            "Nose": "Muzzle",
            "Arm": "Body",
            "Foot": "Body",
            "Tail": "Body",
        }.get(role)
        courses(plan, patch, patches.get(parent), scale, throat, widths=widths)
    body, head = plan["pieces"][:2]
    rim = int(np.argmin(abs(np.array(body["y"]) - (throat - 0.7) * scale)))
    loft.attach(
        plan,
        body,
        head,
        "Совместите центры и маркеры сзади. Пришейте голову по кругу.",
        source=rim,
        mode="GLUE",
    )
    if scarf and ((labels == -3).sum() < 30 or (labels == -2).sum() < 80):
        raise ValueError("The seated-scarf preset needs a collar and a hanging end")
    parts = {obj["name"]: obj for obj in plan["pieces"]}
    for side in ("L", "R"):
        arm, foot = parts["Arm " + side], parts["Foot " + side]
        _stay(
            plan,
            foot,
            body,
            0.63,
            "Прихватите внутреннюю часть бедра потайным стежком.",
        )
        _stay(
            plan,
            arm,
            body,
            0.5,
            "Уложите лапку вдоль бока. Скрытым стежком закрепите локоть.",
        )
        _stay(
            plan,
            foot,
            body,
            0.36,
            "Прихватите внутренний край лапки у животика, направив подошву вперёд.",
        )
        _stay(plan, arm, body, 0.68, "Прихватите внутренний край плеча.")
        _stay(
            plan,
            arm,
            foot,
            0.40,
            "Прикрепите низ передней лапки к бедру, не стягивая объём.",
        )
        _stay(
            plan,
            arm,
            foot,
            0.17,
            "Закрепите кисть на верхней части задней лапки одним потайным стежком.",
        )
    if scarf:
        _scarf(plan, v[labels == -2], v[labels == -3], scale)
        plan["finish"].append(
            "Закройте шарф завязками на затылке. Для снятия развяжите их."
        )
    if scarf and rgb is not None:
        # Cloth is a separate layer. Its hidden back cannot inherit colours
        # projected from the underlying toy or be darkened by its shadow.
        seeds, _ = _seeds(v)
        neck = seeds[0].r[0] / 1.1
        dye = _scarf_dye(v, rgb, (labels == -2, labels == -3), seeds[1], neck)
        if dye is not None:
            rgb = rgb.copy()
            rgb[labels == -2] = dye
            flap = labels == -3
            tint = unit(rgb[flap].astype(float))
            # Preserve a second contrasting stripe only where it crosses
            # most of the flap. Thin side shadows belong to the same yarn.
            heights = np.rint(v[flap, 1] * scale / gauge[1]).astype(int)
            other = (norm(tint - unit(dye)) > 0.32) & (rgb[flap].max(1) > 150)
            fraction = np.bincount(heights, weights=other) / np.maximum(
                np.bincount(heights), 1
            )
            rgb[np.flatnonzero(flap)[fraction[heights] < 0.72]] = dye
    embedded = scan_rgb.apply(plan, v * scale, m, labels, rgb=rgb)
    if concept:
        from . import scan_face, scan_paint

        project = projection(concept, v * scale, registered=registration is not None)
        if embedded and len(np.unique(rgb, axis=0)) <= 10:
            scan_rgb.clean_projection(plan)
        if not embedded:
            scan_paint.apply(plan, concept, project)
            plan["scan"]["colour_source"] = "concept"
        scan_face.apply(plan, concept, project)
        from . import scan_motif

        scan_motif.apply(plan, concept)
        plan["scan"]["colour_reference_sha256"] = hashlib.sha256(
            Path(concept).read_bytes()
        ).hexdigest()
    from .scan_joints import refine

    return refine(plan, concept=concept if rgb is not None else None), labels
