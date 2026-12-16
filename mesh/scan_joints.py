"""Register seated amigurumi seams in the intrinsic coordinates of the rounds."""

import numpy as np

from .core import join


def _rings(part):
    return [np.asarray(r, dtype=float) for r in part["surface_cm"]]


def _between(edge, child, host):
    a, b = edge["pairs"][0]
    return a[0] == child and b[0] == host


def _cycle(a, b):
    """Distribute skips evenly and align round markers without crossing seams."""
    n = min(len(a), len(b))
    left = (np.arange(n) + 0.5) * len(a) / n
    right = (np.arange(n) + 0.5) * len(b) / n
    i, j = left.astype(int), right.astype(int)
    # Infer direction and phase from the x/z positions. Both rings are
    # viewed in the same frame even though one is the underside of a head.
    aa, bb = a[:, [0, 2]], b[:, [0, 2]]
    aa, bb = aa - aa.mean(0), bb - bb.mean(0)
    candidates = np.vstack([j, -1 - j])[:, None, :] + np.arange(len(b))[None, :, None]
    candidates = candidates.reshape(-1, n) % len(b)
    costs = np.square(aa[i] - bb[candidates]).sum(axis=(1, 2))
    return i, candidates[costs.argmin()]


def _neck(plan, parts):
    old = next((j for j in plan["joins"] if _between(j, "Body", "Head")), None)
    if old is None:
        return
    body, head = _rings(parts["Body"]), _rings(parts["Head"])
    pitch, step = plan["gauge"]
    # Prefer a collar wide enough to resist pitch, but smaller than the
    # shoulder span. A seam right beside the closing ring acts like a hinge.
    old_r = old["pairs"][0][0][1] - 1
    span = max(map(len, body))
    target = np.clip(len(body[old_r]), 0.42 * span, 0.68 * span)
    options = []
    for r in range(len(body) // 2, len(body)):
        a = body[r]
        if len(a) < 0.36 * span:
            continue
        for s, b in enumerate(head[: len(head) // 2]):
            diff = abs(len(a) - len(b))
            if diff > max(4, len(a) * 0.16):
                continue
            separation = abs(a[:, 1].mean() - b[:, 1].mean()) / step
            score = (
                0.5 * diff
                + 0.35 * abs(len(a) - target)
                + separation
                + 0.15 * abs(old_r - r)
            )
            options.append((score, r, s))
    if not options:
        return
    _, r, s = min(options)
    a, b = body[r], head[s]
    # A reconstruction made from a foreshortened photo can displace the
    # entire skull forward of the torso. Move all its children together
    # along depth; do not move any image-plane landmarks or scale the head.
    dz = float(a[:, 2].mean() - b[:, 2].mean())
    if abs(dz) > pitch * 0.35:
        for name, part in parts.items():
            if name.split()[0] in {"Head", "Ear", "Muzzle", "Nose"}:
                part["surface_cm"] = [
                    (row + [0, 0, dz]).round(5).tolist() for row in _rings(part)
                ]
    i, j = _cycle(a, b)
    old["pairs"] = [
        [["Body", r + 1, int(u) + 1], ["Head", s + 1, int(v) + 1]]
        for u, v in zip(i, j, strict=True)
    ]
    _seat(parts["Body"], parts["Head"], old["pairs"], pitch)
    old["note"] = (
        "Сначала совместите середины затылка, подбородка и боков шеи. "
        "Проверьте горизонтальность глаз и пришейте по кругу между метками."
    )


def _ref(name, ring, index, phase):
    # Position is sampled halfway along each stitch, starting at the marker.
    post = int(np.floor(phase * len(ring))) % len(ring)
    return [name, index + 1, post + 1]


def _leg(plan, parts, side):
    """Two parallel contact tracks hold the medial wall, not the heel pole."""
    key = "Foot " + side
    body, leg = _rings(parts["Body"]), _rings(parts[key])
    if len(leg) < 8 or len(body) < 10:
        return
    pitch = plan["gauge"][0]
    lateral = 1 if side == "L" else -1
    # A circular stuffed round re-expands the flattened inside of a scanned
    # thigh. Its medial quarter needs to be against the body. Attaching the
    # closing pole instead points the leg along the outward hip normal.
    radius = max(map(len, leg)) * pitch / (2 * np.pi)
    ys = np.array([row[:, 1].mean() for row in body])
    height = float(np.median([r[:, 1].mean() for r in leg]))
    direction = leg[0].mean(0) - leg[-1].mean(0)
    tilt = np.clip(direction[1] / max(np.linalg.norm(direction), pitch), -0.3, 0.3)
    middle = np.vstack(leg).mean(0)
    across = abs(middle[0] - np.vstack(body)[:, 0].mean())
    torso_r = max(map(len, body)) * pitch / (2 * np.pi)
    # Angle of the forward anchor is estimated from the inner thigh at
    # sole height. The rear anchor stays on the flank, away from the tail.
    front = np.arcsin(np.clip((across - radius) / torso_r, 0.32, 0.61))
    start = max(2, round(0.46 * (len(leg) - 1)))
    end = max(start + 2, round(0.90 * (len(leg) - 1)))
    taken, pairs = set(), []
    for i in range(start, end + 1):
        t = (i - start) / (end - start)
        ring = leg[i]
        angle = front + (1.36 - front) * t
        for up in (-1, 1):
            # Two paths separated vertically resist both roll and yaw.
            y = height + up * 0.42 * radius + (0.5 - t) * tilt * (end - start) * pitch
            j = int(np.argmin(np.abs(ys - y)))
            b = _ref("Body", body[j], j, 0.5 + lateral * angle / (2 * np.pi))
            a = _ref(key, ring, i, lateral * (0.25 + up * 0.075))
            if tuple(a) in taken or tuple(b) in taken:
                continue
            taken.update([tuple(a), tuple(b)])
            pairs.append([a, b])
    if len(pairs) < 6:
        return
    _seat(parts[key], parts["Body"], pairs, pitch, leg=True)
    plan["joins"] = [edge for edge in plan["joins"] if not _between(edge, key, "Body")]
    join(
        plan,
        "GLUE",
        pairs,
        "Разверните подошву вперёд. Приколите внутреннюю часть бедра к туловищу "
        "по верхней и нижней линиям. Проверьте опору обеих лап и пришейте потайными стежками.",
    )


def _save(piece, rows):
    piece["surface_cm"] = [row.round(5).tolist() for row in rows]
    piece["y"] = [float(row[:, 1].mean()) for row in rows]


def _seat(part, host, pairs, pitch, *, leg=False):
    """Move contacting fabric smoothly, leaving remote rows and stitch IDs intact."""
    from scipy.spatial.distance import cdist

    src, dst = _rings(part), _rings(host)
    a = np.array([src[r - 1][s - 1] for (_, r, s), _ in pairs])
    b = np.array([dst[r - 1][s - 1] for _, (_, r, s) in pairs])
    if leg:
        # Correct depth of a fused thigh without spreading the visible toes.
        shift = np.array(
            [0.0, 0.0, np.clip(np.median(b[:, 2] - a[:, 2]), -4 * pitch, 4 * pitch)]
        )
        src = [r + shift for r in src]
        a += shift
    # Fit the hidden contact patch with regularised Gaussian interpolation.
    # Half a pitch of ease leaves space for the two yarn surfaces.
    delta = b - a
    distances = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.clip(1 - 0.5 * pitch / np.maximum(distances, 1e-6), 0, 1)
    radius = 2.2 * pitch

    def kernel(coords):
        return np.exp(-cdist(coords, a, "sqeuclidean") / (2 * radius**2))

    weights = np.linalg.solve(kernel(a) + 0.22 * np.eye(len(a)), delta)
    offsets = kernel(np.vstack(src)) @ weights
    amp = np.linalg.norm(offsets, axis=1, keepdims=True)
    offsets *= np.minimum(1.0, 2.6 * pitch / np.maximum(amp, 1e-6))
    adjusted = np.vstack(src) + offsets
    _save(part, np.split(adjusted, np.cumsum(list(map(len, src)))[:-1]))


def _contact(rings, host, fraction, window, taken):
    """Find a short tack near the requested landmark on an available stitch."""
    from scipy.spatial import cKDTree

    cloud = np.vstack(host)
    addresses = [(i, k) for i, row in enumerate(host) for k in range(len(row))]
    tree = cKDTree(cloud)
    best = None
    for i, row in enumerate(rings):
        dr = abs(i / (len(rings) - 1) - fraction)
        if dr > window:
            continue
        d, indices = tree.query(row)
        for k, dist in enumerate(d):
            target = addresses[indices[k]]
            if any(i == r for r, _ in taken) or target in taken.values():
                continue
            score = dist * (1.0 + dr)
            if best is None or score < best[0]:
                best = (score, (i, k), target, dist)
    return best


def _arc(plan, parts, concept):
    """Only fold both arms inward when both wrist tips visibly overlap the lap."""
    from .scan_limbs import wrist_arc

    widths = plan.get("scan", {}).get("limb_widths_cm")
    if not concept or not widths or not all("Foot " + side in parts for side in "LR"):
        return None
    toes = np.vstack([parts["Foot " + s]["surface_cm"][0] for s in "LR"])
    centre = (np.mean(abs(toes[:, 0])), np.mean(toes[:, 1]))
    radius = widths["Foot"] * 0.5
    arc = wrist_arc(concept, plan["size"], centre, radius, widths["Arm"] * 0.5)
    if (
        arc is None
        or arc[0] < widths["Arm"] * 0.55
        or arc[0] > centre[0] - 0.28 * radius
    ):
        return None
    return arc[:2]


def _rounded(arm, body, pitch):
    """Transport wrist cross sections along a bend, outside the chest wall."""
    from scipy.ndimage import gaussian_filter1d

    centers = np.stack([r.mean(axis=0) for r in arm])
    axis = gaussian_filter1d(centers, 1, axis=0, mode="nearest")
    axis[0], axis[-1] = centers[0], centers[-1]
    torso = np.vstack(body)
    origin = torso.mean(axis=0)
    shifts = np.zeros_like(axis)
    for i, (center, ring) in enumerate(zip(axis, arm, strict=True)):
        radius = len(ring) * pitch / (2 * np.pi)
        section = torso[np.abs(torso[:, 1] - center[1]) < radius + pitch]
        if not len(section):
            continue
        direction = (center - origin) * [1, 0, 1]
        direction /= max(np.linalg.norm(direction), 1e-8)
        delta = section - center
        depth = delta @ direction
        transverse = np.linalg.norm(delta - depth[:, None] * direction, axis=1)
        need = depth + radius - 0.5 * transverse**2 / radius
        reach = np.clip(need.max() + 0.4 * pitch, 0, 1.4 * radius)
        shifts[i] = direction * reach
    # Blend back into the measured edge before the shoulder seam.
    weights = np.clip((1 - np.linspace(0, 1, len(arm))) * 2.8, 0, 1)
    axis += gaussian_filter1d(shifts, 1, axis=0, mode="nearest") * weights[:, None]
    tangents = np.gradient(axis, axis=0)
    lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
    if np.min(lengths) < 1e-8:
        return arm
    tangents /= lengths
    first = arm[0] - centers[0]
    theta = 2 * np.pi * (np.arange(len(first)) + 0.5) / len(first)
    radial = np.cos(theta) @ first
    cross = np.sin(theta) @ first
    winding = np.sign(np.cross(radial, cross) @ tangents[0])
    if not winding:
        return arm
    out = []
    for i, row in enumerate(arm):
        t = tangents[i]
        radial = radial - t * (radial @ t)
        n = np.linalg.norm(radial)
        if n < 1e-6:
            return arm
        radial /= n
        cross = winding * np.cross(t, radial)
        theta = 2 * np.pi * (np.arange(len(row)) + 0.5) / len(row)
        radius = len(row) * pitch / (2 * np.pi)
        contour = np.cos(theta)[:, None] * radial + np.sin(theta)[:, None] * cross
        blend = 0.94 * weights[i]
        out.append(
            axis[i] + (1 - blend) * (row - centers[i]) + blend * radius * contour
        )
    return out


def _prune_tacks(plan, key, arm, host_name, host, pitch):
    """Drop unreachable old contacts only if the entire shoulder is sewn."""
    rim = {(key, len(arm), i + 1) for i in range(len(arm[-1]))}
    if not any(
        e["mode"] == "SEW"
        and not e.get("preview")
        and {tuple(a) for a, _ in e["pairs"]} == rim
        and len({tuple(b) for _, b in e["pairs"] if b[0] == "Body"}) == len(rim)
        for e in plan["joins"]
    ):
        return
    kept = []
    for edge in plan["joins"]:
        if (
            edge["mode"] == "GLUE"
            and not edge.get("preview")
            and _between(edge, key, host_name)
        ):
            pairs = [
                [a, b]
                for a, b in edge["pairs"]
                if a[0] != key
                or b[0] != host_name
                or np.linalg.norm(arm[a[1] - 1][a[2] - 1] - host[b[1] - 1][b[2] - 1])
                <= 2 * pitch
            ]
            if not pairs:
                continue
            if len(pairs) != len(edge["pairs"]):
                edge = {**edge, "pairs": pairs}
        kept.append(edge)
    plan["joins"] = kept


def _arm(plan, parts, side, arc):
    key, foot = "Arm " + side, "Foot " + side
    arm = _rings(parts[key])
    if len(arm) < 5:
        return
    pitch = plan["gauge"][0]
    body = _rings(parts["Body"])
    leg = _rings(parts[foot])
    if arc is not None:
        # A frontal image measures the hand centre, while the scan's first
        # ring is a pole. Apply the lateral correction gradually. The last
        # round remains in its measured position on the shoulder.
        radius = max(map(len, arm)) * pitch / (2 * np.pi)
        target = np.array([(-1 if side == "L" else 1) * arc[0], arc[1]])
        palm = np.vstack(arm[: min(3, len(arm))]).mean(0)
        move = target - palm[:2]
        limit = len(arm) * pitch * 0.50
        move = np.clip(move, [-limit, -0.5 * radius], [limit, 0.5 * radius])
        # Keep the inside of the wrist tangent to the chest as it moves.
        torso = np.vstack(body)
        distance = np.linalg.norm(torso[:, :2] - (palm[:2] + move), axis=1)
        clearance = torso[:, 2] + radius - distance**2 / (2 * radius)
        advance = np.clip(clearance.max() - palm[2], 0, radius)
        correction = np.r_[move, advance]
        arm = [
            row + correction * (1 - t) ** 1.5
            for row, t in zip(arm, np.linspace(0, 1, len(arm)), strict=True)
        ]
        _save(parts[key], arm)
    # Bend the elbow toward the torso. Do not dislodge the sewn shoulder.
    # The wrist follows the new seating depth of the nearest upper thigh.
    offsets = []
    for host, fraction, window in ((leg, 0.14, 0.18), (body, 0.55, 0.12)):
        contact = _contact(arm, host, fraction, window, {})
        if contact is None:
            continue
        _, (i, k), (j, q), distance = contact
        if distance > 4.5 * pitch:
            continue
        delta = host[j][q] - arm[i][k]
        delta *= np.clip((distance - 0.65 * pitch) / max(1e-6, distance), 0, 1)
        offsets.append((i, delta))
    if offsets:
        offsets.append((len(arm) - 1, np.zeros(3)))
        at, shift = zip(*offsets, strict=True)
        bends = np.stack(
            [np.interp(np.arange(len(arm)), at, axis) for axis in np.array(shift).T],
            axis=1,
        )
        arm = [r + v for r, v in zip(arm, bends, strict=True)]
        _save(parts[key], arm)

    # A fused scan may bury the arm along the chest even when the photo
    # has no clear arc at the wrist. Test the mid-arm against the outer
    # torso envelope before assigning any additional contact stitches.
    mid = arm[len(arm) // 2].mean(0)
    torso = np.vstack(body)
    d2 = np.sum((torso[:, :2] - mid[:2]) ** 2, axis=1)
    buried = np.max(torso[:, 2] - d2 / (4 * pitch)) > mid[2] + 0.22 * pitch
    if arc is not None or buried:
        arm = _rounded(arm, body, pitch)
        _save(parts[key], arm)

    for host_name, host, sites, note in (
        (
            "Body",
            body,
            (0.51, 0.72),
            "Прижмите локоть к боку, прихватите внутреннюю сторону руки потайными стежками.",
        ),
        (
            foot,
            leg,
            (0.10, 0.32),
            "Уложите кисть на верхнюю часть бедра и закрепите скрытыми стежками.",
        ),
    ):
        found = {}
        for fraction in sites:
            contact = _contact(arm, host, fraction, 0.15, found)
            if contact is None or contact[3] > 2 * pitch:
                continue
            _, source, target, _ = contact
            found[source] = target
        if not found:
            _prune_tacks(plan, key, arm, host_name, host, pitch)
            continue
        plan["joins"] = [
            edge
            for edge in plan["joins"]
            if not (_between(edge, key, host_name) and edge["mode"] == "GLUE")
        ]
        pairs = [
            [[key, i + 1, k + 1], [host_name, j + 1, q + 1]]
            for (i, k), (j, q) in found.items()
        ]
        join(plan, "GLUE", pairs, note)
        # Close the remaining local gap at the arm without pulling the
        # entire wrist through the thigh or translating the shoulder rim.
        if any(
            np.linalg.norm(arm[i][k] - host[j][q]) > pitch
            for (i, k), (j, q) in found.items()
        ):
            _seat(parts[key], parts[host_name], pairs, pitch)
            shifted = _rings(parts[key])
            shifted[-1] = arm[-1]
            _save(parts[key], shifted)
            arm = shifted


def _drape(parts, pitch):
    """Seat the removable collar on the registered neck, keeping the knitted width."""
    from scipy.ndimage import gaussian_filter1d

    host = np.vstack([np.vstack(_rings(parts[k])) for k in ("Body", "Head")])
    band = parts["Scarf"]
    rows = _rings(band)
    y0, y1 = np.min(np.vstack(rows)[:, 1]), np.max(np.vstack(rows)[:, 1])
    center = np.mean(np.vstack(rows)[:, [0, 2]], axis=0)
    fabric = host[(host[:, 1] > y0 - 0.35 * pitch) & (host[:, 1] < y1 + 0.22 * pitch)]
    if len(fabric) < 8:
        return
    xz = fabric[:, [0, 2]] - center
    adjusted = []
    for row in rows:
        v = row[:, [0, 2]] - center
        radius = np.linalg.norm(v, axis=1)
        normal = v / np.maximum(radius[:, None], 1e-6)
        depth = normal @ xz.T
        across = normal[:, ::-1] @ (xz * [1, -1]).T
        support = (depth - across**2 / (3 * pitch)).max(axis=1)
        gap = np.maximum(0, support + 0.98 * pitch - radius)
        delta = gaussian_filter1d(gap, 1.55, mode="wrap")
        # Distribute the local increase around the circumference. Avoid
        # solving a collision by stretching a single stitch through the chest.
        path = center + v + normal * np.minimum(2 * pitch, delta)[:, None]
        path = np.vstack((path, path[0]))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if arc[-1] > len(row) * pitch * 1.12:
            return
        u = np.arange(len(row)) * arc[-1] / len(row)
        moved = row.copy()
        moved[:, [0, 2]] = np.stack([np.interp(u, arc, c) for c in path.T], axis=1)
        adjusted.append(moved)
    band["surface_cm"] = [r.round(5).tolist() for r in adjusted]
    if "Scarf End" in parts:
        tab = parts["Scarf End"]
        collar = np.vstack(adjusted)
        flap = _rings(tab)
        for r in flap:
            x, y, z = r.T
            support = np.max(
                collar[:, 2, None] - (collar[:, 0, None] - x) ** 2 / (3 * pitch), axis=0
            )
            z += np.maximum(0, support + 0.86 * pitch - z) * np.clip(
                (y - y0 + 2 * pitch) / (2 * pitch), 0, 1
            )
        tab["surface_cm"] = [r.round(5).tolist() for r in flap]


def _scarf(plan, parts):
    """Model the two removable ties at the nape only during fitting."""
    name = "Scarf"
    strip = parts[name]
    if strip["kind"] != "strip" or len(strip["rows"]) < 3:
        return
    if any(_between(j, name, name) for j in plan["joins"]):
        return
    _drape(parts, plan["gauge"][0])
    last = len(strip["rows"])
    ties = [
        [[name, n, 1], [name, n, len(strip["rows"][n - 1]["colors"])]]
        for n in (2, last)
    ]
    join(plan, "GLUE", ties, "Только для примерки. Завязки на затылке.", preview=True)


def _unit(x):
    return x / max(np.linalg.norm(x), 1e-8)


def _lift(plan, parts, side, neck_y, common_count):
    sign = -1 if side == "L" else 1
    key, foot = "Arm " + side, "Foot " + side
    body = _rings(parts["Body"])
    thigh = _rings(parts[foot])
    arm = parts[key]
    old = _rings(arm)
    w, h = plan["gauge"]
    count = np.array(list(map(len, old)))
    radius = max(count) * w / (2 * np.pi)
    anchor_r = count[-1] * w / (2 * np.pi)
    # Seek a shoulder site just below the neck, on the anterior flank.
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    shoulder_y = neck_y - max(1.45 * anchor_r, 1.7 * h)
    target = _unit(np.array([sign, 0, 0.68]))
    rib = min(body, key=lambda ring: abs(ring[:, 1].mean() - shoulder_y))
    origin = rib.mean(0)
    edge = rib[np.argmax((rib - origin) @ target)]
    torso = np.vstack(body)
    if "Scarf" in parts:
        # Leave one stitch of clearance below the band, not its hanging tail.
        # A tilted torso round can cross the band even when its centre clears it.
        lower = np.vstack(parts["Scarf"]["surface_cm"])[:, 1].min()
        limit = lower - anchor_r - w
        if edge[1] > limit:
            wanted = edge.copy()
            wanted[1] = limit
            candidates = torso[
                (torso[:, 1] <= limit) & (torso[:, 1] > old[0][:, 1].mean() + h)
            ]
            if not len(candidates):
                return None
            edge = candidates[np.argmin(np.linalg.norm(candidates - wanted, axis=1))]
    # Local outward normal at the collar.
    distance = np.linalg.norm(torso - edge, axis=1)
    near = torso[distance < 2.5 * w]
    if len(near) < 5:
        return None
    normal = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][-1]
    if normal @ target < 0:
        normal = -normal
    shoulder = edge + 0.38 * w * normal
    # Keep the hand seated on the thigh, away from the ball of the foot.
    palm = old[0].mean(0).copy()
    top = np.vstack(thigh)
    seat = top[top[:, 1] > np.quantile(top[:, 1], 0.82)]
    wrist = np.median(seat, axis=0)
    palm[0] = np.clip(palm[0], wrist[0] - 0.5 * radius, wrist[0] + 0.5 * radius)
    palm[2] = np.clip(palm[2], wrist[2] - radius, wrist[2] + radius)
    palm[1] = min(palm[1], wrist[1] + radius)
    # Estimate the elbow with clearance for the measured full rounds.
    t = np.linspace(0, 1, 48)
    spine = palm[None, :] + t[:, None] * (shoulder - palm)
    mid = torso.mean(axis=0)
    for i in range(1, len(t) - 1):
        out = _unit((spine[i] - mid) * [1, 0, 1])
        d = torso - spine[i]
        along = d @ out
        across = np.sum((d - along[:, None] * out) ** 2, axis=1)
        gap = np.max(along + radius - across / (2 * radius))
        spine[i] += (
            out
            * np.clip(gap + 0.35 * w, 0, 1.6 * radius)
            * min(1, 5 * t[i], 3 * (1 - t[i]))
        )
    from scipy.ndimage import gaussian_filter1d

    spine = gaussian_filter1d(spine, 3, axis=0, mode="nearest")
    spine[0], spine[-1] = palm, shoulder
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
    # Preserve the terminal rows and motifs, insert sc only in the shaft.
    total = max(common_count, min(round(length[-1] / h) + 1, common_count + 4))
    extra = total - len(old)
    start = int(np.clip(round(len(old) * 0.52), 1, len(old) - 2))
    rows = arm["rows"]
    count = int(count[start])
    motif = rows[start]["colors"]
    if len(set(motif)) > 1 and extra:
        return None
    added = [{"ops": ["sc"] * count, "colors": list(motif)} for _ in range(extra)]
    rows = rows[: start + 1] + added + rows[start + 1 :]
    phase = np.linspace(0, length[-1], total)
    c = np.stack([np.interp(phase, length, a) for a in spine.T], axis=1)
    tangents = np.gradient(c, axis=0)
    # Close the upper edge against the chest rather than aiming into the sky.
    radial = np.array([0.0, -1.0, 0.0])
    rings = []
    for i, row in enumerate(rows):
        k = len(row["colors"])
        f = max(0, 1 - (total - i - 1) / 3) ** 1.5
        axis = _unit((1 - f) * _unit(-tangents[i]) + f * normal)
        radial = _unit(radial - axis * (axis @ radial))
        if np.linalg.norm(radial) < 0.98:
            return None
        across = np.cross(axis, radial)
        angle = 2 * np.pi * (np.arange(k) + 0.5) / k
        rings.append(
            c[i]
            + k
            * w
            / (2 * np.pi)
            * (np.cos(angle)[:, None] * radial + np.sin(angle)[:, None] * across)
        )
    addresses = [[i + 1, j + 1] for i, r in enumerate(body) for j in range(len(r))]
    _, idx = linear_sum_assignment(cdist(rings[-1], torso, "sqeuclidean"))
    pairs = [[[key, total, i + 1], ["Body", *addresses[j]]] for i, j in enumerate(idx)]
    return rows, rings, pairs, start, extra


def _raise_low_shoulders(plan):
    """Correct arms that extend in depth and disappear in the front view."""
    parts = {k["name"]: k for k in plan["pieces"]}
    arms = ["Arm L", "Arm R"]
    if not all(k in parts for k in arms + ["Body", "Head", "Foot L", "Foot R"]):
        return plan
    seams = [
        e
        for e in plan["joins"]
        if e["pairs"][0][0][0] == "Body" and e["pairs"][0][1][0] == "Head"
    ]
    if not seams:
        return plan
    neck = _rings(parts["Body"])[seams[0]["pairs"][0][0][1] - 1][:, 1].mean()
    paired = [_rings(parts[k]) for k in arms]
    y0 = np.mean([a[0][:, 1].mean() for a in paired])
    y1 = np.mean([a[-1][:, 1].mean() for a in paired])
    # If the open rim is already near the upper half of the chest,
    # preserve its measured position, allowing for rounding to whole rows.
    if y1 - y0 >= 0.42 * (neck - y0) or y1 < y0:
        return plan
    if any(r[0] in arms for motif in plan.get("embroidery", []) for r in motif["refs"]):
        return plan
    count = max(map(len, paired))
    new = [_lift(plan, parts, side, neck, count) for side in "LR"]
    if any(a is None for a in new):
        return plan
    # Use matching row counts even if the underlying scan has unequal
    # shoulder reaches. The narrower sleeve keeps its own circumference.
    matched = max(len(item[0]) for item in new)
    for index, side in enumerate("LR"):
        if len(new[index][0]) < matched:
            new[index] = _lift(plan, parts, side, neck_y=neck, common_count=matched)
            if new[index] is None or len(new[index][0]) != matched:
                return plan
    # Do not discard attachments belonging to a different assembly preset.
    for edge in plan["joins"]:
        for a, b in edge["pairs"]:
            if (
                b[0] in arms
                or a[0] in arms
                and (edge.get("preview") or b[0] not in ("Body", "Foot " + a[0][-1]))
            ):
                return plan
    plan["joins"] = [e for e in plan["joins"] if e["pairs"][0][0][0] not in arms]
    w = plan["gauge"][0]
    for side, (rows, rings, pairs, start, extra) in zip("LR", new, strict=True):
        key, foot = "Arm " + side, "Foot " + side
        arm = parts[key]
        arm["rows"] = rows
        if "target_counts" in arm:
            arm["target_counts"][start + 1 : start + 1] = [
                float(len(rings[start]))
            ] * extra
        _save(arm, rings)
        _seat(arm, parts["Body"], pairs, w)
        join(
            plan,
            "SEW",
            pairs,
            "Совместите верхний край руки с плечом и обшейте по кругу.",
        )
        for name, zones, note in [
            ("Body", [0.48, 0.70], "Прихватите локоть к боковой части туловища."),
            (foot, [0.12, 0.29], "Закрепите кисть на верхней части бедра."),
        ]:
            found = {}
            for t in zones:
                hit = _contact(_rings(arm), _rings(parts[name]), t, 0.17, found)
                if hit is not None and hit[3] < 2 * w:
                    found[hit[1]] = hit[2]
            if found:
                anchors = [
                    [[key, i + 1, j + 1], [name, u + 1, v + 1]]
                    for (i, j), (u, v) in found.items()
                ]
                _seat(arm, parts[name], anchors, w)
                join(plan, "GLUE", anchors, note)
    return plan


def refine(plan, concept=None):
    """Improve registration on an assembled seated scan and return the plan."""
    parts = {p["name"]: p for p in plan["pieces"]}
    if "Body" not in parts or "Head" not in parts:
        return plan
    _neck(plan, parts)
    arc = _arc(plan, parts, concept)
    for side in "LR":
        if "Foot " + side in parts:
            _leg(plan, parts, side)
            if "Arm " + side in parts:
                _arm(plan, parts, side, arc)
    _raise_low_shoulders(plan)
    if "Scarf" in parts:
        _scarf(plan, parts)
    return plan
