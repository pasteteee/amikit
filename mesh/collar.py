"""Sample the collar above the hanging ends on the labelled garment."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def measure(cloth, side, back, front, width):
    theta = np.arctan2(cloth[:, 0], cloth[:, 2])
    radius = np.linalg.norm(cloth[:, [0, 2]], axis=1)
    samples = []
    for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        y = front + (back - front) * 0.5 * (1 - np.cos(a))
        window = abs(np.angle(np.exp(1j * (theta - a)))) < 0.125
        mask = window & (abs(cloth[:, 1] - y) < 0.76 * width)
        if np.count_nonzero(mask) < 6:
            samples.append([y, np.nan])
            continue
        low, high = np.quantile(cloth[mask, 1], [0.08, 0.92])
        samples.append([0.5 * y + 0.25 * (low + high), np.quantile(radius[mask], 0.65)])
    data = np.array(samples)
    index = np.arange(len(data))
    ok = np.isfinite(data[:, 1])
    if not ok.any():
        return {}
    data[:, 1] = np.interp(index, index[ok], data[ok, 1], period=len(data))
    result = gaussian_filter1d(data, 1.4, axis=0, mode="wrap")
    return {"samples_cm": result.round(4).tolist(), "side": side}


def fitted(plan, rows, width, height, first, wrap, last):
    """Route the strip behind the held seed on the actual segmented collar.

    Each edge has an independent radius, with a soft allowance for
    compressing adjacent stuffed stitches under the tensioned fabric.
    """
    samples = np.asarray(plan["collar"]["samples_cm"])
    sign = plan["collar"]["side"]
    units = width / plan["gauge"][0]
    scarf = rows["Scarf"]

    def sample(a):
        return (
            np.array(
                [
                    np.interp(
                        a,
                        np.arange(len(samples)) * 2 * np.pi / len(samples),
                        q,
                        period=2 * np.pi,
                    )
                    for q in samples.T
                ]
            )
            * units
        )

    # Compression beneath a tied scarf is localized to the band. Remove
    # only the allowance for the two contacting layers, not the cheeks.
    for row in rows["Body"]:
        a = np.arctan2(row[:, 0], row[:, 2])
        y, r = sample(a)
        d = np.linalg.norm(row[:, [0, 2]], axis=1)
        amount = np.clip(d - r + width * 1.21, 0, width * 0.78)
        weight = np.exp(
            -0.5 * ((row[:, 1] - y) / ((len(scarf) - 1) * height * 0.52)) ** 2
        )
        row[:, [0, 2]] *= 1 - (amount * weight / np.maximum(d, width))[:, None]
    if "Seed" in rows and plan.get("held_cm"):
        from .held import seat

        seat(plan, rows, width, height, units)
    body = np.vstack(rows["Body"])
    theta = np.arctan2(body[:, 0], body[:, 2])
    r = np.linalg.norm(body[:, [0, 2]], axis=1)

    def band(a, dy):
        y, rad = sample(a)
        # Shift the edges together through the crossing at the right cheek.
        sep = abs(np.angle(np.exp(1j * (a - sign * 0.68))))
        tuck = np.exp(-0.5 * (sep / 0.19) ** 2)
        y += dy * height * (0.89 - 0.38 * tuck)
        delta = abs(np.angle(np.exp(1j * (a[:, None] - theta))))
        # Nearby body posts are the contact surface. Pull the free edges
        # inward by a fraction of a stitch to follow the shoulder slope.
        dist = (delta * rad[:, None]) ** 2 + (y[:, None] - body[:, 1]) ** 2
        outer = np.max(r - dist / (2.5 * width), axis=1)
        distance = np.maximum(
            outer + 0.78 * width, np.minimum(rad - 0.34 * width, outer + 1.07 * width)
        )
        distance = gaussian_filter1d(distance, 0.78, mode="wrap")
        return np.c_[np.sin(a) * distance, y, np.cos(a) * distance]

    # Use equal lengths on a densely sampled reference curve even though
    # points are not equally spaced in angle on the original toy.
    start = sign * 0.68
    theta0 = start - np.linspace(0, 2 * np.pi, wrap * 4, endpoint=False)
    guide = band(theta0, 0.0)
    arc = np.r_[
        0,
        np.cumsum(
            np.linalg.norm(np.diff(np.vstack([guide, guide[0]]), axis=0), axis=1)
        ),
    ]
    a = np.interp(
        np.arange(wrap) * arc[-1] / wrap, arc, np.r_[theta0, start - 2 * np.pi]
    )
    spine = band(a, 0.0)
    outward = np.array([np.sin(start), 0, np.cos(start)])
    tangent = sign * np.cross([0, 1, 0], outward)
    vertical = np.array([0, 1, 0])

    def end(root, long, count):
        # First end turns through the knot before hanging down the outside
        # of the paw. The return fold travels along the underside of the band.
        controls = (
            [
                [0, 0, 0],
                [0.95, 0.44, 0.65],
                [1.28, 1.08, 1.18],
                [0.53, 1.44, 1.45],
                [-0.52, 1.04, 1.32],
                [-0.73, 0.08, 1.51],
                [-0.28, -0.93, 1.78],
                [0.58, -2.14, 1.98],
                [1.58, -3.46, 1.72],
                [2.03, -4.64, 1.16],
                [2.28, -5.18, 0.65],
            ]
            if long
            else [
                [0, 0, 0],
                [-1.02, -0.48, 0.65],
                [-1.2, -0.87, 1.54],
                [-0.47, -0.56, 2.06],
                [0.51, 0.14, 2.03],
                [1.34, 0.5, 1.55],
                [1.59, 0.33, 0.69],
                [1.99, 0.01, -0.11],
                [3.27, -0.18, -0.97],
            ]
        )
        controls = np.array(controls)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(controls, axis=0), axis=1))]
        curve = CubicSpline(arc / arc[-1], controls, bc_type="natural")
        t = np.linspace(0, 1, count + 1)[1:]
        offsets = curve(t) * count * width / arc[-1]
        offsets[:, 2] *= 0.79
        offsets[:, 0] *= 0.82
        pos = root + offsets @ np.stack([tangent, vertical, outward])
        velocity = curve(t, 1)
        side = np.c_[-velocity[:, 1], velocity[:, 0]] * (1 if long else -1)
        side /= np.maximum(np.linalg.norm(side, axis=1)[:, None], 1.0e-8)
        pitch = np.interp(
            t, [0, 0.32, 0.57, 1], [0.52, 0.40, 0.48, 0.78 if long else 0.48]
        )
        return pos, (side @ np.stack([tangent, vertical])) * (pitch * height)[:, None]

    l, dl = end(spine[0], sign > 0, first)
    b, db = end(spine[-1], sign < 0, last)
    # Bend the trailing end over the outer paw instead of allowing a
    # cuff to poke through. Check both ends of each cross-section.
    arm = rows.get("Arm R" if sign > 0 else "Arm L")
    if arm:
        cloud = np.vstack(arm)
        path, across = (l, dl) if sign > 0 else (b, db)
        correction = np.zeros(len(path))
        for k in (-1.35, 0, 1.35):
            d = path[:, None, :] + k * across[:, None, :] - cloud[None, :, :]
            push = (
                -d[:, :, 2] + width * 0.72 - (d[:, :, :2] ** 2).sum(2) / (1.55 * width)
            )
            correction = np.maximum(correction, push.max(axis=1))
        path[:, 2] += gaussian_filter1d(
            np.minimum(correction, 0.65 * width), 0.85
        ) * np.minimum(1, np.arange(len(path)) * 0.35)
    result = []
    for i in range(len(scarf)):
        dy = (i - 1 if i else -0.6) - (len(scarf) - 2) * 0.5
        line = np.vstack([(l + dl * dy)[::-1], band(a, dy), b + db * dy])
        if not i:
            line = CubicSpline(np.arange(len(line)), line)(
                np.arange(len(line) + 1) - 0.5
            )
        result.append(line if i % 2 else line[::-1])
    return result
