"""Infer a seated toy's visible yarn markings from an aligned front cutout.

Measure each region in the photograph. Keep the back of each part in its
dominant yarn unless a round continues around an edge (e.g. a cuff).
"""

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from .core import paint


def _swatch(rgb, q=0.5):
    """Choose an observed colour near a luminance quantile, never an RGB mean."""
    rgb = np.asarray(rgb).reshape(-1, 3)
    ranks = np.argsort(rgb.mean(1))
    mid = int(q * len(rgb))
    step = max(1, round(len(rgb) * 0.10))
    return np.median(rgb[ranks[max(0, mid - step) : mid + step + 1]], axis=0)


def _contrast(a, b):
    # Discount shading along a single pigment ray while retaining real tonal bands.
    b = np.asarray(b, float)
    gain = np.clip((a @ b) / max(b @ b, 1), 0.57, 1.38)
    return np.linalg.norm(a - np.asarray(gain)[..., None] * b, axis=-1)


def _match(pixels, dyes):
    a = np.asarray(pixels, float)
    d = np.asarray(dyes, float)
    gain = np.clip((a @ d.T) / np.maximum((d * d).sum(1), 1), 0.61, 1.17)
    diff = np.linalg.norm(a[..., None, :] - gain[..., None] * d, axis=-1)
    return np.argmin(diff + np.abs(1 - gain) * 22, axis=-1)


def _geometry(piece):
    return np.vstack(piece["surface_cm"])


class _Photo:
    def __init__(self, image, head, size):
        mask = image[:, :, 3] > 128
        y, x = np.where(mask)
        top, bottom = np.quantile(y, [0.001, 0.999])
        height = bottom - top
        xy = np.vstack(head["surface_cm"])
        self.lo, self.hi = xy.min(0), xy.max(0)
        self.mid = (self.lo + self.hi) / 2
        self.width, self.height = np.ptp(xy[:, :2], axis=0)
        self.s = height / size
        self.bottom = bottom
        # Estimate the skull axis from this latitude, ignoring asymmetrical tails.
        cheek = x[
            np.abs(y - (bottom - self.s * self.mid[1])) < self.height * self.s * 0.08
        ]
        self.cx = np.mean(np.quantile(cheek if len(cheek) > 10 else x, [0.008, 0.992]))
        self.sx = self.s
        if len(cheek) > 10:
            self.sx = np.clip(
                np.ptp(np.quantile(cheek, [0.008, 0.992])) / self.width,
                0.89 * self.s,
                1.11 * self.s,
            )
        self.mask = nd.binary_erosion(mask, iterations=max(1, int(height * 0.006)))
        # An alpha-normalized filter prevents edge threads picking up a white fringe.
        sig = max(0.7, height * 0.0038)
        mass = nd.gaussian_filter(mask.astype("f"), sig)
        self.rgb = nd.gaussian_filter(
            image[:, :, :3].astype("f") * mask[..., None], (sig, sig, 0)
        ) / np.maximum(mass[..., None], 0.001)
        self.pitch = size / 16

    def sample(self, x, y):
        u, v = np.broadcast_arrays(
            self.cx + (np.asarray(x) - self.mid[0]) * self.sx,
            self.bottom - np.asarray(y) * self.s,
        )
        r = np.rint(v).astype(int).clip(0, self.mask.shape[0] - 1)
        c = np.rint(u).astype(int).clip(0, self.mask.shape[1] - 1)
        return self.rgb[r, c].astype(float), self.mask[r, c]

    def patch(self, x, y, w, h, n=17):
        u, v = np.meshgrid(x + np.linspace(-w, w, n), y + np.linspace(-h, h, n))
        px, ok = self.sample(u, v)
        return px[ok]

    def footprint(self, xyz, gauge):
        # Nine samples per stitch, weighted toward the centre, sampled in photo space.
        a, b = np.meshgrid(
            np.array([-0.30, 0, 0.30]) * gauge[0], np.array([-0.30, 0, 0.30]) * gauge[1]
        )
        px, ok = self.sample(xyz[:, 0, None] + a.ravel(), xyz[:, 1, None] + b.ravel())
        w = ok * np.array([1, 2, 1, 2, 4, 2, 1, 2, 1])
        return (px * w[..., None]).sum(1) / np.maximum(w.sum(1)[:, None], 1), w.sum(
            1
        ) >= 8

    def base(self):
        # Off-centre brow samples leave the blaze and the face hardware out.
        w, h = self.width, self.height
        v = np.vstack(
            [
                self.patch(
                    self.mid[0] + sign * 0.19 * w,
                    self.mid[1] + 0.22 * h,
                    0.10 * w,
                    0.095 * h,
                )
                for sign in (-1, 1)
            ]
        )
        if len(v) < 30:
            return None
        return _swatch(v, 0.69)


def _visible(points, pitch):
    """Discrete front depth buffer, using post centres with half-pitch support."""
    all_points = np.vstack(list(points.values()))
    xy = all_points[:, :2]
    ij = np.rint((xy - xy.min(0)) / (pitch * 0.36)).astype(int)
    depth = np.full(ij.max(0) + 1, -np.inf)
    np.maximum.at(depth, tuple(ij.T), all_points[:, 2])
    depth = nd.maximum_filter(depth, 5)
    ok = depth[tuple(ij.T)] - all_points[:, 2] < 1.35 * pitch
    return dict(
        zip(
            points,
            np.split(ok, np.cumsum(list(map(len, points.values())))[:-1]),
            strict=True,
        )
    )


def _write(piece, ids, keys):
    start = 0
    opening = 2 if piece["kind"] == "strip" else 1
    count = sum(len(r["colors"]) for r in piece["rows"][:opening])
    ids[:count] = np.bincount(ids[:count]).argmax()
    for row in piece["rows"]:
        stop = start + len(row["colors"])
        paint(row, [keys[c] for c in ids[start:stop]])
        start = stop


def _clean_cheeks(ids, rows, xyz, photo, gauge, muzzle, dyes, visible):
    """Resolve single-post conflicts at a light muzzle before pairing increases."""
    courses = np.split(ids, np.cumsum(list(map(len, rows)))[:-1])
    left = np.concatenate([np.roll(r, 1) for r in courses])
    right = np.concatenate([np.roll(r, -1) for r in courses])
    # Only the fur / muzzle boundary below the brow. Other yarns (including
    # narrow contrasting stripes), whole runs and intact spots are preserved.
    candidate = (left == right) & (xyz[:, 1] < photo.mid[1] + 0.08 * photo.height)
    fleck = (ids == muzzle) & (left == 0)
    gap = (ids == 0) & (left == muzzle) & ~visible
    ref = dyes[muzzle]
    for i in np.flatnonzero(candidate & (fleck | gap)):
        x, y = xyz[i, :2]
        samples = photo.patch(x, y, 0.4 * gauge[0], 0.4 * gauge[1], n=5)
        if not len(samples):
            continue
        # Vote across the footprint. A bead glint, a dark shadow remapped
        # at the chin or an antialiased silhouette can bias the mean RGB.
        supported = (_match(samples, [dyes[0], ref]) == 1) & (
            samples.mean(1) >= 0.58 * ref.mean()
        )
        if fleck[i] and supported.sum() <= 8 and supported.mean() < 0.5:
            ids[i] = 0
        elif gap[i] and supported.sum() >= 20:
            ids[i] = muzzle


def _brow_lines(photo, xyz, visible, ids, add):
    """Preserve narrow, separated darker forehead stripes over a similar dye."""
    x, y = np.meshgrid(np.linspace(-0.22, 0.22, 89), np.linspace(0.125, 0.505, 77))
    px, valid = photo.sample(
        photo.mid[0] + x * photo.width, photo.mid[1] + y * photo.height
    )
    luma = px.mean(2)
    local = np.median(luma, axis=1, keepdims=True)
    labels, _ = nd.label(valid & (luma < local * 0.82))
    stripes = []
    for i, (r, c) in enumerate(nd.find_objects(labels), 1):
        width = c.stop - c.start
        height = r.stop - r.start
        if (
            3 <= width <= 18
            and height > max(20, 2 * width)
            and c.start > 0
            and c.stop < 89
        ):
            stripes.append(i)
    if len(stripes) < 2:
        return
    motif = np.isin(labels, stripes)
    col = add(_swatch(px[motif], 0.38))
    u, v, z = (xyz - photo.mid).T
    ix = np.rint(200 * (u / photo.width + 0.22)).astype(int)
    iy = np.rint(200 * (v / photo.height - 0.125)).astype(int)
    take = visible & (z > 0) & (ix >= 0) & (ix < 89) & (iy >= 0) & (iy < 77)
    selected = np.where(take)[0]
    ids[selected[motif[iy[take], ix[take]]]] = col


def _pad_spots(photo, piece, ground, spot, labels, toe, gauge, stitches):
    """Resolve separate markings in the sole before quantising to a stitch ring."""
    rows = piece["surface_cm"]
    if len(rows) < 11:
        return False
    cx, cy = np.mean(rows[0], axis=0)[:2]
    radius = np.ptp(_geometry(piece)[:, 1]) * 0.79
    x, y = np.meshgrid(*([np.linspace(-radius, radius, 129)] * 2))
    rgb, valid = photo.sample(cx + x, cy + y)
    dark = (rgb.mean(2) < 0.24 * ground.mean() + 0.76 * spot.mean()) & valid
    cc, _ = nd.label(nd.binary_opening(dark, iterations=2))
    marks = []
    for i, (v, u) in enumerate(nd.find_objects(cc), 1):
        width, height = u.stop - u.start, v.stop - v.start
        if min(u.start, v.start) < 4 or max(u.stop, v.stop) >= 125:
            continue
        if min(width, height) < 7 or min(width, height) < 0.56 * max(width, height):
            continue
        mask = cc == i
        if mask.sum() > 0.42 * width * height:
            marks.append((x[mask].mean(), y[mask].mean(), mask.sum()))
    # Touching toe spots merge into the central pad after low-pass filtering.
    # Recover local centres only when they have a plausible pad / toe geometry.
    if marks and len(marks) < 5:
        depth = nd.distance_transform_edt(cc > 0)
        peaks, n = nd.label(
            (depth == nd.maximum_filter(depth, size=11)) & (depth > 3.5)
        )
        found = []
        for a, b in nd.center_of_mass(depth, peaks, list(range(1, n + 1))) if n else ():
            r, c = round(a), round(b)
            if min(r, c) > 6 and max(r, c) < 122:
                found.append((x[r, c], y[r, c], depth[r, c]))
        if found:
            pad = max(marks, key=lambda m: m[2])
            centre = min(found, key=lambda m: np.hypot(m[0] - pad[0], m[1] - pad[1]))
            reach = centre[2] * radius / 64
            candidates = []
            for a, b, width in sorted(found, key=lambda m: -m[2]):
                if not (
                    0.21 * centre[2] <= width <= 0.58 * centre[2] and b > centre[1]
                ):
                    continue
                if (
                    not 1.12 * reach
                    < np.hypot(a - centre[0], b - centre[1])
                    < 2.2 * reach
                ):
                    continue
                if all(np.hypot(a - i, b - j) > 0.58 * reach for i, j, _ in candidates):
                    candidates.append((a, b, np.pi * width * width))
            if 2 <= len(candidates) <= 5:
                marks = [(*centre[:2], np.pi * centre[2] ** 2), *candidates]
    if not 3 <= len(marks) <= 10:
        return False
    marks = np.array(marks)
    big = np.argmax(marks[:, 2])
    if marks[big, 2] > 2.55 * np.median(marks[:, 2]):
        # A paw print has one large pad below a row of toe dots.
        delta = marks[:, :2] - marks[big, :2]
        dots = delta[delta[:, 1] > 0]
        if len(dots) < 2:
            return False
        labels[: len(rows[0])] = toe
    else:
        # For a ring of similarly sized spots, preserve the light centre.
        delta = marks[:, :2] - marks[:, :2].mean(0)
        norm = np.linalg.norm(delta, axis=1)
        dots = delta[norm > 0.5 * np.median(norm)]
    # The intervening rows stay pale to keep the dots visually separate.
    ring = min(len(rows) - 1, max(3, int(0.20 * (len(rows) - 1))))
    row = np.array(rows[ring])[:, :2]
    radial = row - row.mean(0)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    start = sum(map(len, rows[:ring]))
    size = np.sqrt(np.median(marks[:, 2]) / np.pi) * radius / 64
    occupied = set()
    # A fitted sole may be tilted, which compresses consecutive marks into
    # the same projected stitches. Keep a pale stitch between dots if possible.
    separation = 2 if len(row) >= 2 * len(dots) else 1
    for vec in dots:
        ranked = np.argsort(-(radial @ vec))
        free = [
            int(k)
            for k in ranked
            if all(
                min(abs(k - j), len(row) - abs(k - j)) >= separation for j in occupied
            )
        ]
        if not free:
            continue
        index = free[0]
        occupied.add(index)
        # One-stitch dots can disappear at an increase or join a neighbouring
        # spot. Supply the actual needle points and a measured diameter instead.
        if 2 * size < gauge[0] * 1.85:
            # Keep the whole oval inside the light field. Use the measured
            # angle but allow the needle to enter between adjacent stitches.
            center = row.mean(0)
            x, y = center + 0.85 * (row[index] - center)
            r = min(size, 0.60 * gauge[0])
            passes = max(4, round(2 * r / (0.23 * gauge[0])))
            refs = [
                [piece["name"], ring + 1, 1 + (index + i) % len(row)]
                for i in (-1, 0, 1)
            ]
            stitches.append(
                {
                    "refs": refs,
                    "feature": "satin_pad",
                    "source": "visible-photo",
                    "color": f"photo{toe}",
                    "oval_cm": [float(x), float(y), float(r), float(r)],
                    "passes": passes,
                    "ru": f"На подошве между метками вышейте кружок диаметром {round(20 * r)} мм. Центр находится у средней метки. Выполните {passes} параллельных стежков гладью.",
                }
            )
        else:
            labels[start + index] = toe
    return True


def _paint(plan, photo):
    pieces = {p["name"]: p for p in plan["pieces"]}
    points = {k: _geometry(p) for k, p in pieces.items()}
    mid = photo.mid
    w, h = photo.width, photo.height
    f = photo.pitch
    gauge = plan["gauge"]
    visible = _visible(points, max(gauge))
    fur = photo.base()
    if fur is None:
        return False
    dyes = [fur]

    def add(col):
        dist = np.linalg.norm(np.array(dyes) - col, axis=1)
        if dist.min() < 20:
            return int(dist.argmin())
        dyes.append(col)
        return len(dyes) - 1

    def patch(x, y, dx, dy):
        px = photo.patch(x, y, dx, dy)
        return px if len(px) > 8 else np.array([fur])

    # Sample the central button, avoiding the lighter yarn immediately around it.
    _, ny = points.get("Nose", points["Head"]).mean(0)[:2]
    nose = patch(mid[0], ny, 0.05 * w, 0.085 * h)
    button = _swatch(nose, 0.23)
    if button.mean() > fur.mean() * 0.88:
        button = _swatch(nose, 0.55)
    nose_id = add(button)
    # Select light yarn from both cheek flanks, where there is no nose.
    cheek = np.vstack(
        [
            patch(mid[0] + s * w * 0.14, ny - 0.055 * h, w * 0.073, h * 0.069)
            for s in [-1, 1]
        ]
    )
    pale = _swatch(cheek, 0.78)
    bib = patch(mid[0], 0.28 * plan["size"], 0.06 * w, 0.065 * plan["size"])
    chest = _swatch(bib, 0.67)
    bib_id = (
        add(chest)
        if _contrast(chest, fur) > 17 and chest.mean() > fur.mean() + 10
        else 0
    )
    muzzle = (
        add(pale)
        if (_contrast(pale, fur) > 15 and pale.mean() > fur.mean() + 10)
        or pale.mean() > fur.mean() + 45
        else 0
    )
    # A dark dye must be supported beyond the metal/glass eyes.
    face = patch(mid[0], mid[1], w * 0.45, h * 0.42)
    dark = (
        _swatch(face[face.mean(1) < fur.mean() * 0.59], 0.58)
        if np.mean(face.mean(1) < fur.mean() * 0.59) > 0.025
        else button
    )
    if dark.mean() < 45 and button.mean() < 46:
        dark = button
    ink = add(dark)
    accents = [0, muzzle, ink]
    cheekband = np.vstack(
        [patch(mid[0] + s * w * 0.26, ny, w * 0.072, h * 0.054) for s in [-1, 1]]
    )
    blush = cheekband[
        (cheekband[:, 0] - cheekband[:, 1] > max(25, fur[0] - fur[1] + 22))
        & (cheekband[:, 2] > cheekband[:, 1] * 0.86)
    ]
    blush_id = None
    if len(blush) > len(cheekband) * 0.2:
        candidate = add(_swatch(blush, 0.64))
        if candidate not in accents:
            blush_id = candidate
            accents.append(blush_id)

    scarf = None
    if "Scarf" in points:
        center = points["Scarf"].mean(0)
        cloth = patch(mid[0], center[1] + 0.30 * f, 0.10 * w, 0.31 * f)
        scarf = add(_swatch(cloth, 0.55))
    # A broad collar reaching the arms can be yarn of the torso itself.
    collar = patch(mid[0], photo.lo[1] - 0.50 * f, 0.13 * w, 0.26 * f)
    collar_col = _swatch(collar)
    shoulder = None
    if (
        scarf is None
        and collar_col.mean() < 0.38 * fur.mean()
        and _contrast(collar_col, fur) > 43
    ):
        shoulder = add(collar_col)

    # Front-facing ear lining and tip material are inferred jointly for the pair.
    def region(role, lo, hi, radius):
        samples = []
        for name, part in pieces.items():
            if name.split()[0] != role:
                continue
            rows = part["surface_cm"]
            for j in np.unique(
                np.rint(np.linspace(lo, hi, 5) * (len(rows) - 1)).astype(int)
            ):
                x, y = np.mean(rows[j], axis=0)[:2]
                samples.extend(photo.patch(x, y, radius * f, radius * f, 9))
        return np.asarray(samples) if len(samples) > 12 else np.array([fur])

    ear_samples = region("Ear", 0.3, 0.68, 0.28)
    ear = _swatch(ear_samples, 0.59)
    if _contrast(ear, fur) < 12:
        ear = _swatch(ear_samples, 0.89)
    tip = _swatch(region("Ear", 0.03, 0.20, 0.22), 0.53)
    inside = add(ear) if _contrast(ear, fur) > 13 else 0
    cap = (
        add(tip)
        if _contrast(tip, fur) > 29
        and tip.mean() < 0.70 * fur.mean()
        and ear.mean() > tip.mean() * 0.85
        else 0
    )
    if cap and inside and _contrast(ear, fur) < 24:
        inside = 0
    if shoulder is not None and ear.mean() < fur.mean() * 0.35:
        cap = inside = shoulder
    # Measure the sole interior rather than extending its colour to the heel.
    sole = region("Foot", 0, 0.12, 0.95)
    light = _swatch(sole, 0.83)
    # A large dark centre can occupy nearly the entire first course. Seek
    # the surrounding pale yarn on a broader area of both soles before
    # deciding that no pad is present. Reject dark shadows without a rim.
    if np.mean(sole.mean(1) < fur.mean() * 0.42) > 0.15 and shoulder is None:
        rim = region("Foot", 0, 0.10, 1.25)
        bright = _swatch(rim, 0.92)
        if bright.mean() > fur.mean() + 38 and bright.mean() > light.mean():
            light = bright
    pad = (
        add(light)
        if _contrast(light, fur) > 13
        or shoulder is not None
        or light.mean() > fur.mean() + 40
        else 0
    )
    deep = sole[sole.mean(1) < light.mean() * 0.43]
    toe = (
        add(_swatch(deep))
        if pad and shoulder is None and len(deep) > len(sole) * 0.12
        else None
    )
    arm = region("Arm", 0, 0.23, 0.39)
    cuff = arm[(arm.mean(1) < 0.55 * fur.mean()) & (_contrast(arm, fur) > 26)]
    glove = (
        add(_swatch(cuff, 0.65)) if len(cuff) > 0.25 * len(arm) and not scarf else None
    )

    # When the hand was fused with the forearm, the centre of its first
    # row may fall on the outline. Also inspect the contact just above each foot.
    if glove is None and toe is not None:
        wrists = []
        for k, part in pieces.items():
            if k.startswith("Foot "):
                x = np.mean(part["surface_cm"][0], axis=0)[0]
                y = points[k][:, 1].max()
                rgb = patch(
                    mid[0] + 0.72 * (x - mid[0]), y + 0.57 * f, 0.6 * f, 0.58 * f
                )
                wrists.append(np.mean(_match(rgb, [fur, dyes[toe], light]) == 1))
        if wrists and np.mean(wrists) > 0.33:
            glove = toe

    output = {}
    stitches = []
    for name, part in pieces.items():
        role = name.split()[0]
        xyz = points[name]
        x, y, _ = xyz.T
        low, high = xyz.min(0), xyz.max(0)
        u, v, depth = ((xyz - low) / np.maximum(high - low, 0.001)).T
        rows = part["surface_cm"]
        frac = np.repeat(np.linspace(0, 1, len(rows)), list(map(len, rows)))
        ids = np.zeros(len(x), int)
        px, valid = photo.footprint(xyz, gauge)
        front = valid & visible[name] & (depth > 0.47)
        if role == "Nose":
            ids.fill(nose_id)
        elif role == "Muzzle":
            ids.fill(muzzle)
            # A broad flat button can settle into the fabric under tension.
            # Carry its yarn through the covered area, inside the measured rim.
            if "Nose" in points and plan["scan"].get("portrait", {}).get("vertical"):
                shape = points["Nose"][:, :2]
                center = (shape.min(0) + shape.max(0)) / 2
                radius = np.maximum(0.44 * np.ptp(shape, axis=0), 0.5 * gauge[0])
                under = np.linalg.norm((xyz[:, :2] - center) / radius, axis=1) < 1
                ids[under] = nose_id
        elif role == "Head":
            labels = np.array(accents)[_match(px, [dyes[i] for i in accents])]
            use = front & (v > 0.084) & (v < 0.988)
            ids[use] = labels[use]
            # Extend the light area beneath the muzzle, avoiding accidental dark
            # transfer from the nose, embroidery, or garment at the chin.
            chin = (depth > 0.5) & (v < 0.46) & (v > 0.08) & (np.abs(u - 0.5) < 0.21)
            ids[chin & (ids == ink)] = muzzle
            masks = []
            for ex, ey in (plan.get("eyes") or {}).get("xy_cm", []):
                near = np.hypot(x - ex, y - ey)
                r = plan["eyes"]["mm"] * 0.080
                if blush_id is not None:
                    # The bead extends beyond its anchor. Retain a strip of
                    # plain yarn between its rim and the cheek accent.
                    ids[(ids == blush_id) & (near < r + 0.33 * gauge[1])] = 0
                annulus = (near > r) & (near < r * 1.95) & front
                if ink and annulus.any() and np.mean(ids[annulus] == ink) > 0.26:
                    masks.append((near <= r) & (depth > 0.5))
                    ids[(near <= r) & (depth > 0.5)] = ink
                else:
                    ids[(near <= r) & (depth > 0.5) & (ids == ink)] = 0
            if ink and ink != muzzle:
                # Dark regions must have support beyond bead eyes and
                # contact shadows, particularly along the bottom of the chin.
                ids[(ids == ink) & (v < 0.22)] = 0
                if dyes[ink].mean() >= fur.mean() * 0.78 or np.sum(
                    ids == ink
                ) < 0.008 * len(ids):
                    ids[ids == ink] = 0
            if ink and ink != muzzle and ink != blush_id:
                central = (np.abs(u - 0.5) < 0.145) & (v < 0.64)
                ids[central & (ids == ink)] = 0
            if muzzle:
                # Cover the join to an inset muzzle with the surrounding
                # cheek yarn only if the photograph supports the same colour.
                bridge = (
                    (depth > 0.67)
                    & (v > 0.15)
                    & (v < 0.5)
                    & (abs(u - 0.5) < 0.24)
                    & (labels == muzzle)
                )
                ids[bridge] = muzzle
            if muzzle and np.sum(ids == muzzle) < 0.013 * len(ids):
                ids[ids == muzzle] = 0
            if muzzle:
                # A few bright posts on the crown are usually glare or
                # transparency, not a continuation of a facial blaze.
                top = (v > 0.80) & (ids == muzzle)
                connected = np.sum((v > 0.68) & (v <= 0.80) & (ids == muzzle))
                if np.sum(top) < 0.006 * len(ids) and connected < 0.004 * len(ids):
                    ids[top] = 0
                _clean_cheeks(ids, rows, xyz, photo, gauge, muzzle, dyes, visible[name])
            _brow_lines(photo, xyz, visible[name], ids, add)
            if len(masks) == 2 and np.sum(ids == ink) > 0.012 * len(ids):
                ids[masks[0] | masks[1]] = ink
        elif role == "Body":
            if bib_id:
                contrast = _match(px, [fur, dyes[bib_id]]) == 1
                ids[
                    front
                    & contrast
                    & (abs(u - 0.5) < 0.285)
                    & (v > 0.12)
                    & (y < photo.lo[1] + 0.28 * f)
                ] = bib_id
            if shoulder is not None:
                band = (y > photo.lo[1] - 1.58 * f) & (y < photo.lo[1] + 0.42 * f)
                match = _match(px, [fur, dyes[shoulder]]) == 1
                ids[band & (match | (depth < 0.61))] = shoulder
        elif role == "Scarf" and scarf is not None:
            ids.fill(scarf)
        elif role == "Ear":
            if inside:
                if cap == inside:
                    ids.fill(inside)
                else:
                    votes = _match(px, [fur, dyes[inside]]) == 1
                    ids[front & votes & (frac > 0.055) & (frac < 0.9)] = inside
            if cap:
                # Wrap the tip around the visible summit, including oblique rows.
                tip_height = np.percentile(y[frac < 0.25], 25)
                ids[(frac < 0.25) | (y > tip_height)] = cap
        elif role == "Arm":
            if shoulder is not None:
                ids.fill(shoulder)
            elif glove is not None and glove != scarf:
                ids[frac < 0.28] = glove
        elif role == "Foot":
            if shoulder is not None:
                ids.fill(shoulder)
            if pad:
                ids[frac <= 0.265] = pad
                if toe is not None:
                    if not _pad_spots(
                        photo, part, dyes[pad], dyes[toe], ids, toe, gauge, stitches
                    ):
                        ids[frac < 0.085] = toe
                        dark_px = _match(px, [dyes[pad], dyes[toe]]) == 1
                        ids[(frac >= 0.15) & (frac < 0.28) & front & dark_px] = toe
                elif (
                    _contrast(_swatch(sole, 0.17), fur) < 12
                    and _contrast(_swatch(sole, 0.40), fur) < 12
                    and _contrast(light, fur) > 14
                ):
                    ids[frac < 0.135] = 0
        output[name] = ids
    keys = [f"photo{i}" for i in range(len(dyes))]
    plan["palette"].update(
        {
            key: "#" + bytes(np.clip(np.rint(c), 0, 255).astype("uint8")).hex()
            for key, c in zip(keys, dyes, strict=True)
        }
    )
    for name, part in pieces.items():
        _write(part, output[name], keys)
    plan["embroidery"] = [
        s for s in plan.get("embroidery", []) if s.get("source") != "visible-photo"
    ] + stitches
    plan["scan"]["colour_source"] = "visible-photo"
    return True


def apply(plan, concept):
    """Apply to upright, seated, registered scans. Reject unmasked/empty photos."""
    head = next((p for p in plan["pieces"] if p["name"] == "Head"), None)
    if head is None or not concept:
        return False
    with Image.open(concept) as im:
        if "A" not in im.getbands():
            return False
        im.thumbnail((544, 544))
        src = np.asarray(im.convert("RGBA"))
    mask = src[:, :, 3] > 128
    if mask.all() or mask.sum() < 1024 or np.ptp(np.where(mask)[0]) < 80:
        return False
    return _paint(plan, _Photo(src, head, plan["size"]))
