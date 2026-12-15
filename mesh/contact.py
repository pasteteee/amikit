"""Attach each arm along its inward side and keep its outer cap rounded."""

import numpy as np

from .core import join
from .sewing import stitch


def secure(plan, body, panda, lines):
    """Find a run of body posts near the inner edge of the segmented limb."""
    size = plan["size"]
    _w, h = plan["gauge"]
    points = np.vstack(body["surface_cm"])
    posts = [
        stitch(body, r, s)
        for r, row in enumerate(body["surface_cm"], 1)
        for s in range(1, len(row) + 1)
    ]
    used = {
        tuple(b)
        for seam in plan["joins"]
        for a, b in seam["pairs"]
        if b[0] == "Body" and seam["mode"] == "SEW"
    }
    for arm in plan["pieces"]:
        name = arm["name"]
        if not name.startswith("Arm ") or name not in lines:
            continue
        side = 1 if name.endswith("R") else -1
        source = lines[name]
        n = len(arm["rows"])
        if n < 6:
            continue
        wrist = next(
            s
            for s in plan["joins"]
            if s["pairs"][0][0][:2] == [name, 3] and s["pairs"][0][1][0] == "Body"
        )
        # Match the part's inner silhouette instead of a fixed azimuth.
        # For a holding pose leave the fingers free to wrap around the seed.
        bands = (0.117, 0.235) if panda else (0.293, 0.355)
        reach = size * np.linspace(
            *bands, max(3, round((bands[1] - bands[0]) * size / h) + 1)
        )
        inner = source[
            (source[:, 2] > size * (0.10 if panda else 0.13))
            & (abs(source[:, 0]) < size * 0.22)
        ]
        if not len(inner):
            continue
        selected = []
        for y in reach:
            score = abs(inner[:, 1] - y) + 0.26 * abs(inner[:, 0])
            target = inner[score.argmin()]
            errors = np.linalg.norm(points - target, axis=1) + 0.65 * abs(
                points[:, 1] - y
            )
            for k in np.argsort(errors)[:16]:
                addr = tuple(posts[k])
                if addr not in used and side * points[k, 0] > 0 and points[k, 2] > 0:
                    selected.append(posts[k])
                    used.add(addr)
                    break
        if len(selected) < 3:
            continue
        wrist["pairs"] = [
            [stitch(arm, 3, 1), selected[0]],
            [stitch(arm, 3, 2), selected[1]],
        ]
        wrist["note"] = (
            "Приколите запястье двумя булавками. Поверните внутреннюю сторону лапки к туловищу и прихватите обе точки."
        )
        end = min(n - 2, max(4, round(n * (0.72 if panda else 0.66))))
        numbers = np.rint(np.linspace(4, end, min(len(selected) - 2, end - 3))).astype(
            int
        )
        targets = np.rint(np.linspace(2, len(selected) - 1, len(numbers))).astype(int)
        pairs = [
            [stitch(arm, int(r), 1), selected[int(i)]]
            for r, i in zip(numbers, targets, strict=True)
        ]
        join(
            plan,
            "GLUE",
            pairs,
            "От запястья к плечу проложите потайные стежки нитью в тон. Подтягивайте по одному до контакта без складки. Сохраните округлость с наружной стороны.",
        )
        plan["joins"][-1]["contact"] = True
        arm["stuff_pct"] = 40
        arm["note"] += (
            " Оставьте полосу вдоль начала рядов мягкой, наполните преимущественно наружную половину. Совместите её внутренний край с боком, не разворачивайте ладонь наружу."
        )


def fit(plan, rows, units):
    """Spread the draw of each hidden stitch over neighbouring posts in cm."""
    w = plan["gauge"][0] * units
    audit = {}
    for seam in plan["joins"]:
        if not seam.get("contact"):
            continue
        name = seam["pairs"][0][0][0]
        arm = rows[name]
        wrist = next(
            s
            for s in plan["joins"]
            if s["pairs"][0][0][:2] == [name, 3] and s["pairs"][0][1][0] == "Body"
        )
        pairs = wrist["pairs"] + seam["pairs"]

        def point(ref):
            k, j, i = ref
            return rows[k][j - 1][i - 1]

        def gaps(pairs=pairs):
            return np.array([np.linalg.norm(point(a) - point(b)) for a, b in pairs])

        before = gaps()
        # Lock the two end rounds. Ease tension over the inner half of
        # adjacent courses, leaving the elbow and fingertips rounded.
        for _ in range(9):
            shifts = [np.zeros_like(ring) for ring in arm]
            weights = [np.ones((len(ring), 1)) * 0.13 for ring in arm]
            for a, b in pairs:
                _, r, s = a
                delta = point(b) - point(a)
                length = np.linalg.norm(delta)
                correction = delta * max(0.0, 1 - 0.73 * w / max(1.0e-8, length))
                for j in range(max(1, r - 3), min(r + 2, len(arm) - 1)):
                    ring = arm[j]
                    theta = (
                        2
                        * np.pi
                        * (
                            (np.arange(len(ring)) + 0.5) / len(ring)
                            - (s - 0.5) / len(arm[r - 1])
                        )
                    )
                    weight = (
                        np.exp(-0.5 * ((j + 1 - r) / 0.9) ** 2)
                        * np.maximum(0, np.cos(theta)) ** 2
                    )
                    shifts[j] += weight[:, None] * correction
                    weights[j] += weight[:, None]
            for j in range(1, len(arm) - 1):
                arm[j] += 0.46 * shifts[j] / weights[j]
        audit[name] = {
            "anchors": len(pairs),
            "before_mm": np.round(before * 10 / units, 2).tolist(),
            "after_mm": np.round(gaps() * 10 / units, 2).tolist(),
        }
    for seam in plan["joins"]:
        if seam.get("neck_fold"):
            name = seam["pairs"][0][0][0]
            distance = _neck_fold(rows, seam, w, plan["gauge"][1] * units)
            audit.setdefault(name, {})["max_fold_mm"] = round(
                float(distance * 10 / units), 2
            )
    return audit


def _neck_fold(rows, seam, w, h):
    """Fold the soft shoulder into the neck and ease the last courses.

    Both layers go to the same ordered arc. Work relative to actual collar
    stitches so the height and the width adapt to the gauge and the toy.
    """
    pairs = sorted(seam["pairs"], key=lambda pair: pair[0][2])
    arm = rows[pairs[0][0][0]]
    collar = rows["Body"][-1]
    target = np.array([collar[b[2] - 1] for a, b in pairs])
    normal = target - collar.mean(0)
    normal[:, 1] = 0
    normal /= np.maximum(1.0e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    edge = target.copy()
    edge[:, 1] += 0.6 * h
    # Select the outward layer according to the last round before shaping.
    face = np.ones((len(edge), 1))
    face[len(edge) // 2 :] *= -1

    def area(ring):
        delta = ring - ring.mean(0)
        return np.cross(delta, np.roll(delta, -1, axis=0)).sum(0)

    # Keep the sign of the oriented area, even on the mirrored shoulder.
    edge -= normal * w * 0.23
    layers = normal * w * 0.23 * face
    sign = 1 if area(edge + layers) @ area(arm[-2]) >= 0 else -1
    edge += layers * sign
    arm[-1][:] = edge
    # The free tube turns upwards at the elbow. Reduce the pitch of that
    # turn before sewing, otherwise the front half forms an exposed lip.
    reach = min(
        len(arm) - 3,
        max(4, round(0.13 * np.ptp(np.vstack(rows["Body"])[:, 1]) / h) + 4),
    )
    for d in range(1, reach + 1):
        ring = arm[-1 - d]
        t = d / (reach + 1)
        ease = 1 - t * t * (3 - 2 * t)
        y = edge[:, 1].mean() - h * d
        centre = ring.mean(0)
        ring[:, 1] += ease * (y - ring[:, 1])
        rel = ring[:, [0, 2]] - centre[[0, 2]]
        # Gradually turn the cross section into a flat double layer.
        n = normal[:, [0, 2]].mean(0)
        n /= max(1.0e-8, np.linalg.norm(n))
        radius = w * len(ring) / (2 * np.pi)
        depth = (rel @ n)[:, None]
        base = target[:, [0, 2]].mean(0)
        shift = base - centre[[0, 2]] + np.array([0.0, 0.68 * h * d])
        shift += n * (0.24 * h * d - 0.42 * w)
        ring[:, [0, 2]] += ease * (shift - n * depth * 0.64)
        # Keep a loose simulator post from sticking through the shoulder.
        dr = ring[:, [0, 2]] - ring[:, [0, 2]].mean(0)
        ring[:, [0, 2]] -= (
            ease
            * dr
            * np.maximum(
                0,
                1
                - radius
                / np.maximum(1.0e-8, np.linalg.norm(dr, axis=1, keepdims=True)),
            )
        )
    if area(edge) @ area(arm[-2]) < 0:
        edge -= 2 * layers * sign
        arm[-1][:] = edge
    return np.linalg.norm(edge - target, axis=1).max()
