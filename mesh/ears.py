"""Reconstruct ear cups from oblique triangle sections, preserving the concavity."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .core import paint, round_ops
from .relief import sample


def _slice(triangles, distance, w):
    a = triangles
    b = a[:, [1, 2, 0]]
    mask = (a[:, :, 0] > distance) != (b[:, :, 0] > distance)
    a, b = a[mask], b[mask]
    if len(a) < 12:
        return None
    t = (distance - a[:, 0]) / (b[:, 0] - a[:, 0])
    cut = (a + (b - a) * t[:, None])[:, 1:].reshape(-1, 2, 2)
    # Sweep through the section from top to bottom. Keep both walls of
    # the cup even where the inner wall turns back on itself.
    low, high = cut[:, :, 0].min(), cut[:, :, 0].max()
    v = np.linspace(low + 1e-6, high - 1e-6, 96)
    start = cut[:, 0, 0]
    delta = cut[:, 1, 0] - start
    u = (v[:, None] - start) / np.where(abs(delta) > 1e-9, delta, np.nan)
    z = cut[:, 0, 1] + u * (cut[:, 1, 1] - cut[:, 0, 1])
    ok = (u >= 0) & (u <= 1)
    front = np.where(ok, z, -np.inf).max(axis=1)
    back = np.where(ok, z, np.inf).min(axis=1)
    valid = (front - back) > w * 0.15
    if valid.sum() < 24:
        return None
    front = np.interp(v, v[valid], front[valid])
    back = np.interp(v, v[valid], back[valid])
    centre = (front + back) * 0.5
    # Inset the yarn centreline. Never invert the two fabric layers.
    half = np.maximum(0.23 * w, (front - back) * 0.5 - 0.32 * w)
    xy = np.c_[np.r_[v[::-1], v], np.r_[(centre + half)[::-1], centre - half]]
    xy[:, 0] = (xy[:, 0] - (low + high) * 0.5) * max(
        0.65, 1 - 0.68 * w / (high - low)
    ) + (low + high) * 0.5
    return gaussian_filter1d(xy, min(11, 7 * w / (high - low)), axis=0, mode="wrap")


def _align(ring, reference):
    # One phase and winding for the entire stack. Never independently flip
    # neighbouring rows to match a noisy point from the simulation.
    n = len(ring)
    idx = np.arange(n)
    variants = np.vstack([idx[:, None] + idx, idx[:, None] - idx]) % n
    return variants[np.argmin(((ring[variants] - reference) ** 2).sum(axis=(1, 2)))]


def register(plan, sections, labels, rgb, panda):
    if sections is None or not hasattr(sections, "faces"):
        return
    w = plan["gauge"][0]
    directions = []
    for seam in plan["joins"]:
        if seam["pairs"][0][0][0].startswith("Ear ") and seam.get("trace"):
            edge = np.asarray(seam["trace"]["target_cm"])
            directions.append(abs(np.linalg.svd(edge - edge.mean(0))[2][-1, :2]))
    if not directions:
        return
    # The cap may obscure an entire side. Estimate the inclination from
    # both temple seams, then measure each ear independently.
    tilt = np.mean(directions, axis=0)
    for seam in plan["joins"]:
        name = seam["pairs"][0][0][0]
        if not name.startswith("Ear ") or not seam.get("trace"):
            continue
        right = name.endswith("R")
        label = ((101, 186) if panda else (100, 155))[int(right)]
        part = next(p for p in plan["pieces"] if p["name"] == name)
        target = np.asarray(seam["trace"]["target_cm"])
        origin = target.mean(0)
        axis = np.array([tilt[0] * (1 if right else -1), tilt[1], 0.0])
        axis /= np.linalg.norm(axis)
        cross = np.array([-axis[1], axis[0], 0]) * np.sign(axis[0])
        axes = np.stack([axis, cross, [0.0, 0.0, 1.0]], axis=1)
        faces = sections.faces[np.all(labels[sections.faces] == label, axis=1)]
        if not len(faces):
            continue
        tri = (sections.xyz[faces] - origin) @ axes
        cloud = sections.xyz[labels == label]
        tree = cKDTree(cloud)
        r, g, b = rgb[labels == label].astype(float).T
        cream = (r > 150) & (g > 0.81 * r) & (b > 0.64 * r)
        tip = np.quantile(tri[:, :, 0], 0.998)
        if tip < 1.5 * w:
            continue
        count = max(
            4,
            round(tip / plan["gauge"][1]) + 1,
            1 + int(np.ceil((len(target) - 6) / 6)),
        )
        levels = np.linspace(tip - 0.44 * w, 0, count)[:-1]
        slices = [_slice(tri, d, w) for d in levels]
        if any(a is None for a in slices):
            continue
        dense = [
            np.column_stack((np.full(len(a), d), a)) @ axes.T + origin
            for a, d in zip(slices, levels, strict=True)
        ]
        order = _align(sample(dense[-1], len(target)), target)
        counts = [6]
        for j, curve in enumerate(dense[1:], 1):
            perimeter = np.linalg.norm(curve - np.roll(curve, 1, axis=0), axis=1).sum()
            length = max(6, 2 * round(perimeter / (2 * w)))
            floor = max(len(target) - 6 * (count - j - 1), counts[-1] - 4, 6)
            counts.append(min(max(length, floor), counts[-1] + 6))
        counts.append(len(target))
        rows = []
        for j, n in enumerate(counts):
            ops = round_ops(counts[j - 1], n, j) if j else ["sc"] * n
            rows.append({"ops": ops, "colors": ["fur"] * n})
        part["rows"] = rows
        for src, _ in seam["pairs"]:
            src[1] = len(rows)
        direction = 1 if (order[1] - order[0]) % len(order) == 1 else -1
        phase = (order[0] + 0.5 - 0.5 * direction) / len(order)
        courses = []
        for j, (row, path) in enumerate(zip(part["rows"][:-1], dense, strict=True)):
            n = len(row["colors"])
            points = sample(path, n * 16)
            indices = np.rint(
                (phase * n + direction * (np.arange(n) + 0.5)) * 16 - 0.5
            ).astype(int)
            ring = points[indices % len(points)]
            courses.append(ring.round(4).tolist())
            scores = cream[tree.query(ring, k=11)[1]].mean(axis=1)
            # Only the front wall contains the lining.
            if not panda:
                scores[(ring[:, 2] - origin[2]) < 0] = 0
            if j == 0:
                scores[:] = scores.mean()
            paint(row, np.where(scores > 0.44, "cream", "fur").tolist())
        # Widen into the actual sewn edge. Bridge incomplete cuts near
        # the temple using the measured line of contact.
        courses.append(target.round(4).tolist())
        paint(rows[-1], ["fur"] * len(target))
        # Locate the deepest depression relative to the upper and lower
        # edges of each inner wall. A hidden stitch draws it towards the back.
        candidates = []
        for j, a in enumerate(slices[1:], 1):
            inner = a[: len(a) // 2]
            depth = (
                np.interp(np.arange(len(inner)), [16, 79], inner[[16, 79], 1])
                - inner[:, 1]
            )
            i = 24 + int(np.argmax(depth[24:-24]))
            if depth[i] < 0.15 * w:
                continue
            ring = (np.array(courses[j]) - origin) @ axes
            front = int(np.argmin(np.linalg.norm(ring[:, 1:] - inner[i], axis=1)))
            back = int(np.argmin(abs(ring[:, 1] - ring[front, 1]) + ring[:, 2]))
            if front != back:
                candidates.append((depth[i], j, front, back))
        part["cup_cm"] = courses
        part["cup_axis"] = axis.round(6).tolist()
        part["note"] = (
            "Вяжите от кончика. Внутреннюю стенку вдавите пальцем по цветной разметке. Сначала приколите верхнюю и нижнюю точки края, затем переднюю и заднюю. Проверьте, что ряды не перекручены."
        )
        if candidates:
            amount, j, front, back = max(candidates)
            mm = max(1, round(10 * min(amount, w)))
            part["ear_tuck"] = {
                "row": j + 1,
                "front": front + 1,
                "back": back + 1,
                "depth_mm": mm,
            }
            part["note"] += (
                f" До пришивания в ряду {j + 1} проведите нить в тон от петли {back + 1} сзади к петле {front + 1} внутри ушка и обратно через соседний столбик. Подтяните середину примерно на {mm} мм, сохраняя округлый край. Спрячьте узел внутри."
            )
        if part.get("stuff"):
            part["note"] += (
                " Немного наполнителя уложите вдоль заднего края, середину оставьте свободной."
            )
        seam["note"] = (
            "Совместите первую петлю с первой меткой. Расправьте внутреннюю впадину к лицу, пришейте по указанным точкам."
        )


def seat(part, rows, plan, units):
    """Pin the rim to the final host stitches and spread the pull inward."""
    cup = [np.asarray(a) * units for a in part["cup_cm"]]
    name = part["name"]
    seam = next(s for s in plan["joins"] if s["pairs"][0][0][0] == name)
    host = np.array([rows[k][r - 1][s - 1] for _, (k, r, s) in seam["pairs"]])
    axis = np.array(part["cup_axis"])
    w = plan["gauge"][0] * units
    # The assembled row follows the head at a yarn-radius stand-off.
    # Transmit only the smooth component of the displacement to the bowl.
    smooth = gaussian_filter1d(host, 1.02, axis=0, mode="wrap")
    target = 0.74 * smooth + 0.26 * host + 0.29 * w * axis
    delta = target - cup[-1]
    for i, ring in enumerate(cup[:-1]):
        fraction = i / (len(cup) - 1)
        phase = np.arange(len(delta)) + 0.5
        t = (np.arange(len(ring)) + 0.5) * len(delta) / len(ring)
        shift = np.column_stack(
            [np.interp(t, phase, a, period=len(delta)) for a in delta.T]
        )
        ring += shift * fraction**3
    cup[-1] = target
    tuck = part.get("ear_tuck")
    if tuck:
        # Restore the hollow lost to yarn thickness and row smoothing.
        # The two thread passes share the pull. Preserve an inner gap at
        # least one strand thick and leave the sewn edge fixed.
        j = tuck["row"] - 1
        a, b = tuck["front"] - 1, tuck["back"] - 1
        front, back = cup[j][a].copy(), cup[j][b].copy()
        gap = front[2] - back[2]
        draw = min(tuck["depth_mm"] * units * 0.1, max(0.0, gap - 0.72 * w))
        for i, ring in enumerate(cup[:-1]):
            distance = np.linalg.norm(ring - front, axis=1)
            fade = np.exp(-0.5 * (distance / (1.12 * w)) ** 2)
            fade *= np.clip((ring[:, 2] - back[2]) / max(gap, 1e-6), 0, 1)
            ring[:, 2] -= 0.8 * draw * fade
    return cup


def winding(rows, plan):
    """Flag collapsed or reversed neighbouring rings on all round pieces.

    Keep diagnostics separate from yarn numbering. Reversing the indices of
    a sewn round would change colours, landmarks and its seam addresses.
    """
    report = {}
    for part in plan["pieces"]:
        name = part["name"]
        if part["kind"] == "strip" or len(rows[name]) < 2:
            continue
        previous = None
        flips = []
        collapsed = []
        for j, row in enumerate(rows[name], 1):
            a = row - row.mean(axis=0)
            area = np.cross(a, np.roll(a, -1, axis=0)).sum(0)
            length = np.linalg.norm(area)
            if length < 1.0e-6 or length < 0.08 * np.sum(a * a) / len(a):
                collapsed.append(j)
                continue
            normal = area / length
            if previous is not None and previous @ normal < -0.35:
                flips.append(j)
            previous = normal
        report[name] = {"possible_reversals": flips, "degenerate_rounds": collapsed}
    return report
