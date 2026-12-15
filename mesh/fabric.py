"""Continuous fabric surfaces and a removable scarf fitted to the assembled neck."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def _join(a, b, loop):
    """Walk a pair of adjacent courses, advancing one hook interval per triangle."""
    m, n = len(a) - int(not loop), len(b) - int(not loop)
    i = j = 0
    while i < m or j < n:
        x, y = a[i % len(a)], b[j % len(b)]
        if j == n or (i < m and (i + 1) * n <= (j + 1) * m):
            i += 1
            yield x, a[i % len(a)], y
        else:
            j += 1
            yield x, b[j % len(b)], y


def binding(frame, yarn, width, strip=False, closed=False):
    """Join neighbouring yarn cores with a recessed web of the same stitch colours.

    The foundation and turning rows of a strip have opposite working directions.
    Only the first round and drawn-shut tips receive a centre fan. Garment
    openings, flat hems and seams are left available to the needle.
    """
    p, _, _, normal = (np.vstack(items) for items in zip(*frame))
    vertices = list(p - 0.12 * width * normal)
    normals = list(normal)
    colours = list(0.52 * yarn)
    cuts = np.cumsum([len(row[0]) for row in frame])
    idx = np.split(np.arange(len(p)), cuts[:-1])
    if strip:
        idx = [row[::-1] if i % 2 else row for i, row in enumerate(idx)]
    faces = []
    for i in range(1, len(idx)):
        faces.extend(_join(idx[i - 1], idx[i], not strip))
    if not strip:
        for row in [idx[0], idx[-1]] if closed and len(idx) > 1 else [idx[0]]:
            centre = len(vertices)
            vertices.append(np.mean([vertices[j] for j in row], 0))
            normals.append(normal[row].mean(0))
            colours.append(0.52 * yarn[row].mean(0))
            faces.extend((x, y, centre) for x, y in zip(row, np.roll(row, 1)))
    v, n, c = np.asarray(vertices), np.asarray(normals), np.asarray(colours)
    n /= np.maximum(1.0e-8, np.linalg.norm(n, axis=1, keepdims=True))
    tris = np.asarray(faces, dtype=int).reshape(-1, 3)
    _orient(v, n, tris)
    return v, n, c, tris


def _orient(vertices, normals, triangles):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * normals[triangles].sum(1)).sum(1) < 0
    triangles[flip] = triangles[flip, ::-1]


def seam_binding(start, stop, normal, colours):
    """Carry the fabric between paired open neck rims, under the whip stitches."""
    idx = np.arange(len(start))
    tri = np.asarray(list(_join(idx, idx + len(idx), True)))
    v, n = np.vstack([start, stop]), np.vstack([normal, normal])
    _orient(v, n, tri)
    return v, n, np.vstack(colours) * 0.52, tri


def _radial(angle):
    return np.stack([np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=-1)


def _envelope(cloud, origin, angle, y, w):
    # The scarf is in contact with the outside of the body. Measure the
    # support of neighbouring stitches, limiting the scan to this neck band.
    delta = cloud - origin
    rays = _radial(angle)
    tangent = np.cross([0.0, 1.0, 0.0], rays)
    # Reject a shoulder off to the side when tracing a front-facing ray.
    radius = rays @ delta.T - (tangent @ delta.T) ** 2 / (6.5 * w)
    dh = np.abs(y[:, None] - cloud[:, 1])
    profile = np.max(radius - np.maximum(dh - 0.5 * w, 0) * 1.15, axis=1)
    return gaussian_filter1d(profile, 1.1, mode="wrap") + 0.91 * w


def _end(base, outward, tangent, width, height, count, tail):
    """Trace one folded end from the knot, with a taper through the crossing."""
    vertical = np.array([0.0, 1.0, 0.0])
    if tail:
        path = np.array(
            [
                [0, 0, 0],
                [1.15, 0.6, 0.85],
                [1.35, 1.65, 1.4],
                [0.45, 2.2, 1.65],
                [-0.8, 1.85, 1.6],
                [-1.1, 0.7, 1.4],
                [-0.65, -0.3, 1.65],
                [0.25, -1.5, 1.85],
                [0.65, -3.45, 1.75],
            ]
        )
    else:
        path = np.array(
            [
                [0, 0, 0],
                [-1.25, -0.45, 0.8],
                [-1.15, -0.8, 1.8],
                [-0.45, -0.72, 2.4],
                [0.55, -0.25, 2.2],
                [1.5, -0.15, 1.6],
                [2.4, -0.8, 1.65],
                [3.2, -1.9, 1.3],
            ]
        )
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    knots = CubicSpline(dist / dist[-1], path, bc_type="natural")
    t = np.linspace(0, 1, count + 1)[1:]
    c = knots(t) * count * width / dist[-1]
    # The two folds compress against one another in the knot.
    c[:, 0] *= 0.76
    c[:, 1] = np.where(c[:, 1] > 0, c[:, 1] * 0.70, c[:, 1])
    c[:, 2] *= 0.72
    world = base + c @ np.stack([tangent, vertical, outward])
    slope = knots(t, 1)
    # The two ends turn in opposite directions through the same crossing.
    cross = np.stack([-slope[:, 1], slope[:, 0]], axis=1) * (1 if tail else -1)
    cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1.0e-8)
    side = cross @ np.stack([tangent, vertical])
    return world, side * height * np.interp(
        t, [0, 0.28, 0.52, 1], [0.55, 0.34, 0.43, 0.94]
    )[:, None]


def drape_scarf(plan, rows, width, height, *, formed=False):
    """Fit all original chain and post indices to a continuous scarf.

    The editor places pins at the centres of the body stitches, which can
    bury an entire row. Use their heights and angular order to reconstruct
    the worn pose, accounting for thickness and the two unpinned ends.
    """
    pins = [
        (a, b)
        for seam in plan["joins"]
        if seam["preview"]
        for a, b in seam["pairs"]
        if a[:2] == ["Scarf", 2] and b[0] == "Body"
    ]
    if not pins or "Body" not in rows:
        return rows["Scarf"]
    pins.sort(key=lambda pair: pair[0][2])
    body = rows["Body"]
    scarf = rows["Scarf"]
    first = pins[0][0][2] - 1
    wrap = len(pins)
    last = len(scarf[1]) - first - wrap
    if first < 2 or last < 2 or wrap < 8:
        return scarf
    if formed and plan.get("collar"):
        from .collar import fitted

        return fitted(plan, rows, width, height, first, wrap, last)
    angles = np.array(
        [2 * np.pi * (0.5 - (s - 0.5) / len(body[r - 1])) for _, (_, r, s) in pins]
    )
    sign = 1 if angles[0] >= 0 else -1
    y = np.array([np.median(body[r - 1][:, 1]) for _, (_, r, _) in pins])
    y = (
        gaussian_filter1d(y, max(1.0, wrap * 0.04), mode="wrap")
        + (len(scarf) - 2) * height * 0.5
    )
    centre = np.median(
        np.vstack([body[r - 1] for r in {b[1] for _, b in pins}]), axis=0
    )
    cloud = np.vstack(body)
    # Use even arc fractions around the body. Position the two roots
    # together at the crossing, slightly above and below one another.
    angle = angles[0] * 0.64 - 2 * np.pi * np.arange(wrap) / wrap
    radial = _radial(angle)
    up = np.array([0.0, 1.0, 0.0])
    xz = centre * [1, 0, 1]
    near_front = np.clip(radial[:, 2], 0, 1)
    # Give the top of the held seed room below the band. Raise the
    # middle of the strip gradually, stopping before the lip line.
    if "Seed" in rows:
        seed = np.vstack(rows["Seed"])
        dx = np.abs(
            xz[0]
            + radial[:, 0] * np.linalg.norm(np.median(seed, axis=0) - centre)
            - np.median(seed[:, 0])
        )
        lift = np.clip(seed[:, 1].max() + height * 2.3 - y, 0, 1.35 * height)
        y += lift * np.exp(-0.5 * (dx / (3 * width)) ** 2) * near_front
    smile = next(
        (m["refs"][2] for m in plan["embroidery"] if m.get("feature") == "smile"), None
    )
    if smile and smile[0] == "Body":
        line = body[smile[1] - 1][smile[2] - 1, 1]
        y -= (
            np.maximum(0, y - line + height * (0.5 * len(scarf) + 0.30)) * near_front**3
        )
    # The arms are sewn before dressing. Use their upper surface as an
    # obstacle, especially where a wrist is tilted above its shoulder.
    # Clear the top of a held object even at the lower edge of the band.
    arms = [np.vstack(limb) for name, limb in rows.items() if name.startswith("Arm ")]
    distance = _envelope(cloud, xz, angle, y, width)
    if "Seed" in rows:
        distance = np.maximum(
            distance,
            _envelope(seed, xz, angle, y - 1.64 * height, width) + 0.24 * width,
        )
    if arms:
        shoulders = np.vstack(arms)
        visible = np.maximum(
            _envelope(shoulders, xz, angle, y - height * 0.9, width),
            _envelope(shoulders, xz, angle, y, width),
        )
        distance = np.maximum(distance, visible)
    upper = _envelope(cloud, xz, angle, y + 1.5 * height, width)
    tuck = np.clip(distance - upper, 0, 1.15 * width)

    c = xz + radial * distance[:, None] + up * y[:, None]
    rel = np.minimum(np.arange(wrap), wrap - np.arange(wrap))
    size = np.interp(rel, [0, 3], [0.55, 0.87])
    across = size[:, None] * up * height
    c[:, 1] -= 0.42 * height * np.exp(-(rel**2) / 10)
    across -= (tuck * size * size)[:, None] * radial / (len(scarf) - 2)
    tangent = sign * np.cross(up, radial[0])
    left = _end(c[0], radial[0], tangent, width, height, first, sign > 0)
    right = _end(c[-1], radial[0], tangent, width, height, last, sign < 0)
    path = np.vstack([left[0][::-1], c, right[0]])
    offsets = np.vstack([left[1][::-1], across, right[1]])
    result = []
    for i, r in enumerate(scarf):
        # A foundation chain lies just below the feet of the first posts.
        dy = (i - 1 if i else -0.55) - (len(scarf) - 2) * 0.5
        line = path + dy * offsets
        if i == 0:
            line = CubicSpline(np.arange(len(line)), line)(
                np.arange(len(line) + 1) - 0.5
            )
        result.append(line if i % 2 else line[::-1])
    return result
