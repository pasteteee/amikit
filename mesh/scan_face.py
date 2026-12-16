"""Register facial marks from a front photograph to reconstructed stitch posts."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _marks(rgba, bounds):
    """Find paired opaque dark discs and narrow strokes within the projected skull."""
    (left, top), (right, bottom) = bounds
    w, h = right - left, bottom - top
    cx = (left + right) / 2
    r, g, b, a = rgba.transpose(2, 0, 1)
    dark = (a > 128) & (r < 112) & (g < 84) & (b < 85)
    labels, n = ndi.label(dark, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    blobs, candidates = [], []
    for i, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        dx, dy = xs.stop - xs.start, ys.stop - ys.start
        x, y = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
        if not (left < x < right and top < y < bottom):
            continue
        if areas[i] < 0.00025 * w * h:
            continue
        blob = (x, y, dx, dy, i)
        blobs.append(blob)
        if (
            0.05 * w < dx < 0.22 * w
            and 0.7 < dy / dx < 1.5
            and 0.25 * h < y - top < 0.80 * h
            and areas[i] > 0.49 * dx * dy
        ):
            candidates.append(blob)
    pairs = [
        (l, r)
        for l in candidates
        for r in candidates
        if l[0] < cx < r[0]
        and 0.20 * w < r[0] - l[0] < 0.72 * w
        and abs(l[0] + r[0] - 2 * cx) < 0.14 * w
        and abs(l[1] - r[1]) < 0.07 * h
        and 0.65 < l[2] / r[2] < 1.55
    ]
    if not pairs:
        # Glossy hardware can disappear into dark eye patches. Look for
        # paired, compact highlights completely enclosed by dark yarn.
        light = (a > 128) & (r > 155) & (g > 155) & (b > 155)
        islands, _ = ndi.label(light)
        glints = []
        radius = max(3, int(0.034 * w))
        for ys, xs in ndi.find_objects(islands):
            dx, dy = xs.stop - xs.start, ys.stop - ys.start
            if not (0.006 * w <= dx <= 0.041 * w and 0.5 < dy / dx < 2):
                continue
            x, y = (xs.start + xs.stop) // 2, (ys.start + ys.stop) // 2
            if not (0.1 * w < abs(x - cx) < 0.34 * w and 0.31 * h < y - top < 0.72 * h):
                continue
            if min(x, y) < radius:
                continue
            patch = dark[y - radius : y + radius, x - radius : x + radius]
            if patch.mean() > 0.76:
                glints.append((x, y, dx))
        matches = [
            (l, r)
            for l in glints
            for r in glints
            if l[0] < cx < r[0]
            and abs(l[0] + r[0] - 2 * cx) < 0.13 * w
            and abs(l[1] - r[1]) < 0.045 * h
            and 0.6 < l[2] / r[2] < 1.67
        ]
        if not matches:
            return None
        pair = max(matches, key=lambda p: min(p[0][2], p[1][2]))
        size = np.clip(4 * np.mean([p[2] for p in pair]), 0.07 * w, 0.135 * w)
        eyes = [(x, y + 0.15 * size, size, size, None) for x, y, _ in pair]
    else:
        eyes = max(pairs, key=lambda pair: min(areas[e[-1]] for e in pair))
    strokes = []
    for x, y, dx, dy, label in eyes:
        if label is None:
            continue
        choices = [
            blob
            for blob in blobs
            if abs(blob[0] - x) < dx
            and 0.65 * dy < y - blob[1] < 0.33 * h
            and 0.35 * dx < blob[2] < 1.8 * dx
            and blob[3] < 0.81 * blob[2]
        ]
        if choices:
            brow = min(choices, key=lambda b: abs(b[0] - x) + 0.5 * (y - b[1]))
            v, u = np.where(labels == brow[-1])
            path = _midline(u, v)
            side = "слева" if x < cx else "справа"
            strokes.append(("Head", path, f"Вышейте бровь {side} по изгибу лба."))
    mid, level = np.mean([eye[:2] for eye in eyes], axis=0)
    span = eyes[1][0] - eyes[0][0]
    for x, y, dx, dy, i in blobs:
        if (
            abs(x - mid) > 0.12 * span
            or not level < y < level + 0.55 * span
            or not 0.18 * span < dx < 0.75 * span
        ):
            continue
        v, u = np.where(labels == i)
        traced = list(_mouth(u, v, span))
        if len(traced) == 3:
            strokes.extend(traced)
            break
    if not any(name == "Muzzle" for name, _, _ in strokes):
        # A low-contrast smile can be pink on cream or brown on beige.
        # Only loosen the threshold in a small patch between the eyes.
        x0, x1 = int(mid - span * 0.43), int(mid + span * 0.43)
        y0, y1 = int(level + span * 0.06), int(level + span * 0.72)
        roi = rgba[max(0, y0) : y1, max(0, x0) : x1]
        if roi.size:
            for threshold in (110, 145, 160):
                ink = (roi[:, :, :3] < np.array([1.25, 1, 1.2]) * threshold).all(2) & (
                    roi[:, :, 3] > 128
                )
                regions, _ = ndi.label(ink, structure=np.ones((3, 3)))
                for idx, (ys, xs) in enumerate(ndi.find_objects(regions), 1):
                    width = xs.stop - xs.start
                    height = ys.stop - ys.start
                    if (
                        not 0.22 * span < width < 0.68 * span
                        or abs((xs.stop + xs.start) / 2 + max(0, x0) - mid)
                        > 0.09 * span
                        or height > 0.55 * span
                        or ys.stop == ink.shape[0]
                    ):
                        continue
                    v, u = np.where(regions == idx)
                    traced = list(_mouth(u + max(0, x0), v + max(0, y0), span))
                    if len(traced) == 3:
                        strokes.extend(traced)
                        break
                    if (
                        len(u) < 0.5 * width * height
                        and 0.10 * width < height < 0.58 * width
                    ):
                        blobs.append(
                            (
                                (xs.start + xs.stop - 1) / 2 + max(0, x0),
                                (ys.start + ys.stop - 1) / 2 + max(0, y0),
                                width,
                                height,
                                (v + max(0, y0), u + max(0, x0)),
                            )
                        )
                if any(name == "Muzzle" for name, _, _ in strokes):
                    break
    if not any(name == "Muzzle" for name, _, _ in strokes):
        # A coloured nose and a finer thread often have no connected
        # component in common. Keep only bilateral, narrow arcs.
        for x, y, dx, dy, i in blobs:
            if (
                abs(x - mid) > 0.10 * span
                or not 0.14 * span < y - level < 0.61 * span
                or not 0.22 * span < dx < 0.65 * span
                or not 0.11 * dx < dy < 0.72 * dx
            ):
                continue
            v, u = i if isinstance(i, tuple) else np.where(labels == i)
            if len(u) > 0.49 * dx * dy:
                continue
            both = [u[sign * (u - x) > 0.045 * dx] for sign in (-1, 1)]
            if min(map(len, both)) < 0.15 * len(u):
                continue
            center = abs(u - x) < 0.045 * dx
            if not center.any():
                continue
            joint = np.max(v[center])
            top = np.min(v[center])
            if joint - top > 0.035 * span:
                strokes.append(
                    (
                        "Muzzle",
                        [[x, top], [x, joint]],
                        "Проведите нить от носа к середине улыбки.",
                    )
                )
            for sign in (-1, 1):
                take = sign * (u - x) > 0.045 * dx
                path = _midline(u[take], v[take])[::sign]
                path[0] = x, joint
                side = "влево" if sign < 0 else "вправо"
                strokes.append(
                    ("Muzzle", path, f"Вышейте дугу улыбки от центра {side}.")
                )
            break
    return eyes, strokes


def _whiskers(rgba, eyes):
    """Require a matching fan of narrow lines on both cheeks."""
    mid, level = np.mean([eye[:2] for eye in eyes], axis=0)
    span = eyes[1][0] - eyes[0][0]
    both = []
    for sign in (-1, 1):
        left, right = sorted(
            (int(mid + sign * 0.55 * span), int(mid + sign * 1.25 * span))
        )
        top = int(level + 0.09 * span)
        x0 = max(left, 0)
        area = rgba[top : int(level + 0.64 * span), x0:right]
        if not area.size:
            return []
        fans = []
        for t in (72, 85, 98):
            mask = (area[:, :, :3] < np.array([1.25, 1, 1.08]) * t).all(2) & (
                area[:, :, 3] > 128
            )
            components, _ = ndi.label(mask, structure=np.ones((3, 3)))
            fan = []
            for i, (ys, xs) in enumerate(ndi.find_objects(components), 1):
                width = xs.stop - xs.start
                if (
                    not 0.23 * span < width < 0.62 * span
                    or ys.stop - ys.start > 0.50 * width
                ):
                    continue
                v, u = np.where(components == i)
                if not 0.006 * span < len(u) / width < 0.045 * span:
                    continue
                slope, origin = np.polyfit(u, v, 1)
                if np.std(v - slope * u - origin) > 0.025 * span:
                    continue
                line = _midline(u + x0, v + top)[::sign]
                fan.append((v.mean(), slope * sign, line))
            fan.sort(key=lambda item: item[0])
            if len(fan) in (2, 3, 4) and fan[-1][1] - fan[0][1] > 0.15:
                fans.append(fan)
        if not fans:
            return []
        both.append(max(fans, key=len))
    if len(both[0]) != len(both[1]):
        return []
    strokes = []
    for l, r in zip(*both, strict=True):
        if abs(l[0] - r[0]) > 0.09 * span:
            return []
        for side, line in (("слева", l[2]), ("справа", r[2])):
            strokes.append(
                ("Head", line, f"Вышейте усик {side} от щеки к краю головы.")
            )
    return strokes


def _midline(u, v):
    """Trace a thread by its column medians, retaining the actual curvature."""
    x, y = zip(*[(x, np.median(v[u == x])) for x in np.unique(u)])
    points = np.linspace(x[0], x[-1], 5)
    return np.column_stack((points, np.interp(points, x, y)))


def _mouth(u, v, span):
    # A connected nose is much wider than the vertical thread under it.
    widths = np.bincount(v)
    peak = np.argmax(widths)
    stem = np.flatnonzero(widths[peak:] < 0.24 * widths[peak])
    if not len(stem):
        return
    start = peak + stem[0]
    if v.max() - start < 0.055 * span:
        return
    if not np.any(v == start):
        return
    mid = np.median(u[v == start])
    center = (abs(u - mid) < 0.018 * span) & (v >= start)
    if not center.any():
        return
    joint = v[center].max()
    if joint - start < 0.035 * span:
        return
    yield (
        "Muzzle",
        [[mid, start], [mid, joint]],
        "Проведите нить от носа к середине улыбки.",
    )
    for sign in (-1, 1):
        mask = (sign * (u - mid) > 0.017 * span) & (v >= start)
        if not mask.any() or np.ptp(u[mask]) < 0.07 * span:
            continue
        path = _midline(u[mask], v[mask])[::sign]
        path[0] = mid, joint
        side = "влево" if sign < 0 else "вправо"
        yield "Muzzle", path, f"Вышейте дугу улыбки от центра {side}."


def _register(piece, project, path, gauge, *, stem=False):
    """Cast points onto visible posts. Penalize a back face even at equal UV."""
    xyz = np.vstack(piece["surface_cm"])
    uv = np.asarray(project(xyz))
    addresses = [
        [piece["name"], i, j]
        for i, row in enumerate(piece["surface_cm"], 1)
        for j in range(1, len(row) + 1)
    ]
    mapping = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], xyz[:, :2], rcond=None)[0]
    targets = np.c_[path, np.ones(len(path))] @ mapping
    refs = []
    pitch = max(gauge)
    for point in targets:
        d2 = np.sum((xyz[:, :2] - point) ** 2, axis=1)
        visible = np.argmax(xyz[:, 2] - d2 / (0.35 * pitch))
        if d2[visible] > (1.7 * pitch) ** 2:
            return None
        refs.append(addresses[visible])
    # Two guide samples may hit the same post. Keep one puncture per post,
    # preserving the endpoints shared with other strokes.
    keep = []
    for index, ref in enumerate(refs):
        if not keep or ref != refs[keep[-1]]:
            keep.append(index)
        elif index == len(refs) - 1:
            keep[-1] = index
    if stem and len(keep) == 1 and len(targets) == 2:
        # The two guide points may share the nearest post at a coarse
        # gauge. Keep the fork fixed and use a neighbouring post under the
        # nose for the other end, placing the thread between the posts.
        d2 = np.sum((xyz[:, :2] - targets[0]) ** 2, axis=1)
        value = xyz[:, 2] - d2 / (0.35 * pitch)
        value[addresses.index(refs[-1])] = -np.inf
        near = int(np.argmax(value))
        if d2[near] <= pitch**2 and addresses[near] != refs[-1]:
            return [addresses[near], refs[-1]], targets.round(5).tolist()
    return [refs[i] for i in keep], targets[keep].round(5).tolist()


def _eye_pair(head, project, centers, gauge):
    """Choose both punctures together, preserving the photographed inclination."""
    pair = _register(head, project, centers, gauge)
    if not pair or len(pair[0]) != 2:
        return pair
    posts = np.vstack(head["surface_cm"])
    targets = np.array(pair[1])
    pitch = max(gauge)
    delta = posts[:, :2] - targets[:, None, :]
    cost = np.sum(delta**2, axis=2)
    cost += (posts[:, 2].max() - posts[:, 2]) * (0.19 * pitch)
    left, right = np.argsort(cost, axis=1)[:, :6]
    level = delta[0, left, 1][:, None] - delta[1, right, 1]
    score = cost[0, left][:, None] + cost[1, right] + 2.5 * level**2
    i, j = np.unravel_index(score.argmin(), score.shape)
    take = [int(left[i]), int(right[j])]
    if take[0] == take[1] or np.linalg.norm(delta[[0, 1], take], axis=1).max() > pitch:
        return pair
    ends = np.cumsum([len(r) for r in head["surface_cm"]])
    refs = []
    for k in take:
        row = int(np.searchsorted(ends, k, side="right"))
        refs.append(["Head", row + 1, k + 1 - (int(ends[row - 1]) if row else 0)])
    return refs, pair[1]


def _seat_smile(pieces, paths, gauge, project):
    """Fit the photographed mouth below the compiled nose, preserving the fork."""
    muzzle = np.vstack(pieces["Muzzle"]["surface_cm"])
    nose = np.vstack(pieces["Nose"]["surface_cm"])
    uv = project(muzzle)
    transform = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], muzzle[:, :2], rcond=None)[
        0
    ]
    curves = [np.c_[path, np.ones(len(path))] @ transform for path in paths]
    origin = curves[0][0]
    width, height = gauge
    bottom = np.quantile(nose[:, 1], 0.02)
    center = np.mean(nose[:, 0])
    # Threads start at the lower rim. Keep a margin from the attachment
    # so the last row does not hide the very bottom of the smile.
    space = max(0.9 * height, bottom - muzzle[:, 1].min() - 0.24 * height)
    available = (
        min(muzzle[:, 0].max() - center, center - muzzle[:, 0].min()) - 0.36 * width
    )
    desired = np.vstack(curves) - origin
    sx = np.clip(available / max(np.abs(desired[:, 0]).max(), 1e-5), 0.55, 1)
    sy = np.clip(space / max(-desired[:, 1].min(), 1e-5), 0.56, 1.1)
    return [
        np.array([center, bottom]) + (curve - origin) * [sx, sy] for curve in curves
    ]


def _thread_colour(plan, rgba, paths, role, fallback):
    """Read the thread core, avoiding the bright neighbouring stitches."""
    samples = []
    for path in paths:
        for x, y in np.round(path).astype(int):
            patch = rgba[max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4]
            pix = patch[patch[:, :, 3] > 128, :3]
            if len(pix):
                samples.append(pix[pix.mean(1).argsort()[len(pix) // 5]])
    if len(samples) < 3:
        return fallback
    shade = np.median(samples, axis=0)
    if shade.mean() > 172:
        return fallback
    named = [("ink", "чёрный"), ("dark", "тёмно-коричневый")]
    for k, _ in named:
        if (
            k in plan["palette"]
            and np.linalg.norm(shade - list(bytes.fromhex(plan["palette"][k][1:])))
            <= 38
        ):
            return k
    k = "thread_" + role
    plan["palette"][k] = "#" + bytes(shade.astype(np.uint8)).hex()
    name = (
        "пыльно-розовый"
        if shade[0] - shade[1] > 30 and shade[2] > 88
        else ("тёмно-коричневый" if shade[0] - shade[2] > 18 else "графитовый")
    )
    plan.setdefault("color_names", {})[k] = name
    return k


def apply(plan, image_path, project):
    """Add visible eyes and embroidery, leaving the shape and stitch counts intact."""
    pieces = {p["name"]: p for p in plan["pieces"]}
    head = pieces.get("Head")
    if not head or not image_path:
        return False
    with Image.open(image_path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    xyz = np.vstack(head["surface_cm"])
    uv = np.asarray(project(xyz))
    found = _marks(rgba, (uv.min(0), uv.max(0)))
    if not found:
        # An ear or cheek can change the fitted silhouette enough for
        # a highlight to fall just outside the estimated hardware bounds.
        center = (uv.min(0) + uv.max(0)) * 0.5
        for fraction in (0.43, 0.58):
            extent = np.ptp(uv, axis=0) * [fraction, 0.5]
            found = _marks(rgba, (center - extent, center + extent))
            if found:
                break
    if not found:
        return False
    eyes, strokes = found
    pair = _eye_pair(head, project, [eye[:2] for eye in eyes], plan["gauge"])
    if not pair or len(pair[0]) != 2:
        return False
    ratio = np.ptp(xyz[:, :2], axis=0) / np.ptp(uv, axis=0)
    mm = max(1, round(10 * np.mean([ratio * eye[2:4] for eye in eyes])))
    plan["eyes"] = {"refs": pair[0], "xy_cm": pair[1], "mm": mm}
    color = next((k for k in ("dark", "ink") if k in plan["palette"]), None)
    if not color:
        return True
    occupied = {stroke["refs"][0][0] for stroke in plan.get("embroidery", [])}
    strokes.extend(_whiskers(rgba, eyes))
    threads = {
        role: _thread_colour(
            plan, rgba, [path for k, path, _ in strokes if k == role], role, color
        )
        for role in ("Head", "Muzzle")
        if role not in occupied
    }
    mouth = [path for name, path, _ in strokes if name == "Muzzle"]
    fitted = None
    if len(mouth) == 3 and {"Nose", "Muzzle"} <= pieces.keys():
        fitted = iter(_seat_smile(pieces, mouth, plan["gauge"], project))
    for name, path, note in strokes:
        if name not in pieces or name in occupied:
            continue
        if name == "Muzzle" and fitted is not None:
            result = _register(
                pieces[name],
                lambda p: p[:, :2],
                next(fitted),
                plan["gauge"],
                stem=len(path) == 2,
            )
        else:
            result = _register(pieces[name], project, path, plan["gauge"])
        if result and len(result[0]) > 1:
            refs, xy = result
            plan.setdefault("embroidery", []).append(
                {
                    "feature": "portrait_smile",
                    "color": threads[name],
                    "refs": refs,
                    "xy_cm": xy,
                    "ru": note,
                }
            )
    return True
