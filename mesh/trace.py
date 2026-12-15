"""Register seams to the source mesh, preserving the order of the rim."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .core import paint


def _arc(path):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _sample(path, count):
    arc = _arc(path)
    s = np.arange(count) * (arc[-1] / count)
    return np.array([np.interp(s, arc, x) for x in path.T]).T


def outlines(boundaries, width, panda):
    """Suppress segmentation noise below a stitch and keep physical seam length."""
    names = (
        {101: "Ear L", 186: "Ear R"}
        if panda
        else {100: "Ear L", 155: "Ear R", 104: "Foot L", 149: "Foot R", 105: "Arm L"}
    )
    out = {}
    for (a, b), paths in boundaries.items():
        if a != 1 or (b not in names and not (panda and b == 100)):
            continue
        for path in paths:
            if not np.allclose(path[0], path[-1]):
                continue
            length = _arc(path)[-1]
            if length < 3 * width:
                continue
            n = max(64, round(length / width * 12))
            smooth = gaussian_filter1d(
                _sample(path, n), 0.42 * width * n / length, axis=0, mode="wrap"
            )
            smooth = np.vstack([smooth, smooth[0]])
            if b in names:
                out[names[b]] = smooth
                break
            # Merged limb, base and tail. Use just the upper arc of each shoulder.
            if abs(path[:, 0].mean()) > np.ptp(path[:, 0]) * 0.25:
                side = "L" if path[:, 0].mean() < 0 else "R"
                out.setdefault("Arm " + side, smooth)
    if not panda and "Arm L" in out:
        # The right arm was merged into the prop. Mirror around the ear midpoint.
        right = out["Arm L"].copy()
        right[:, 0] = (
            sum(out[k][:, 0].mean() for k in ("Ear L", "Ear R") if k in out)
            - right[:, 0]
        )
        out["Arm R"] = right
    return out


def edge_count(path, width):
    return max(8, 2 * round(_arc(path)[-1] / (2 * width)))


def _match(path, prior, width, shoulder):
    """Fit both orientations and every phase. Only take a short arc for folded shoulders."""
    n = len(prior)
    size = max(8 * n, round(8 * _arc(path)[-1] / width))
    xy = _sample(path, size)
    stride = size * width / _arc(path)[-1] if shoulder else size / n
    starts = np.arange(size)[:, None]
    steps = np.rint(np.arange(n) * stride).astype(int)
    paths = xy[np.vstack([starts + steps, starts - steps]) % size]
    loss = np.sum((paths - prior) ** 2, axis=(1, 2))
    return paths[loss.argmin()]


def register(plan, panda, lines):
    """Project consecutive rim stitches onto distinct available parent stitches."""
    grids = {}
    for p in plan["pieces"]:
        if p["name"] not in {"Body", "Head"}:
            continue
        rings = [np.asarray(r) for r in p["surface_cm"]]
        keys = [
            (p["name"], i, j)
            for i, r in enumerate(rings, 1)
            for j in range(1, len(r) + 1)
        ]
        grids[p["name"]] = (keys, np.vstack(rings), {k: i for i, k in enumerate(keys)})
    w = plan["gauge"][0]
    reserved = set()
    for seam in plan["joins"]:
        src, dst = seam["pairs"][0]
        name = src[0]
        estimated = name.startswith(("Foot ", "Cheek ")) or name == "Muzzle"
        if (
            seam["mode"] != "SEW"
            or (name not in lines and not estimated)
            or dst[0] not in grids
        ):
            continue
        keys, grid, index = grids[dst[0]]
        shoulder = name.startswith("Arm")
        pairs = sorted(seam["pairs"], key=lambda pair: pair[0][2])
        selected = pairs[: len(pairs) // 2] if shoulder else pairs
        old = grid[[index[tuple(ref)] for _, ref in selected]]
        target = _match(lines[name], old, w, shoulder) if name in lines else old.copy()
        if shoulder and panda and name in lines:
            # Label 100 spans the front paw, haunch and tail. A register
            # against the whole loop can sew the shoulder into the hip.
            # Select the summit of the front limb and keep its two slopes.
            path = lines[name][:-1]
            peak = np.argmax(path[:, 1])
            arc = _arc(lines[name])
            distance = (np.arange(len(selected)) - (len(selected) - 1) / 2) * w
            query = (arc[peak] + distance) % arc[-1]
            target = np.stack([np.interp(query, arc, q) for q in lines[name].T], axis=1)
            if np.linalg.norm(target[::-1] - old) < np.linalg.norm(target - old):
                target = target[::-1]
        measured = "relief_cm" in seam
        if measured:
            target = np.asarray(seam["relief_cm"])
        elif name not in lines and len(set(map(tuple, old))) < len(old):
            # Recover a smooth closed rim from the quantised construction
            # points. The first harmonic fits an ellipse in its local plane.
            theta = np.arange(len(old)) * (2 * np.pi / len(old))
            basis = np.column_stack((np.ones(len(old)), np.cos(theta), np.sin(theta)))
            target = basis @ np.linalg.lstsq(basis, old, rcond=None)[0]
        if panda and name.startswith("Ear "):
            # Register the inset to the *visible* side of the measured rim,
            # accounting for the spiral phase drift towards the tip.
            ear = next(p for p in plan["pieces"] if p["name"] == name)
            front = (np.argmax(target[:, 2]) + 0.5) / len(target)
            for j, row in enumerate(ear["rows"][2:], 2):
                n = len(row["colors"])
                centre = front - 0.14 * (1 - j / (len(ear["rows"]) - 1))
                delta = abs(((np.arange(n) + 0.5) / n - centre + 0.5) % 1 - 0.5)
                paint(
                    row,
                    np.where(
                        delta < 0.12 * (1 - j / len(ear["rows"])) + 0.045,
                        "cream",
                        "fur",
                    ).tolist(),
                )
        # Global assignment prevents two adjacent rim stitches sharing a hole.
        cost = cdist(target, grid, "sqeuclidean")
        for ref in reserved:
            if ref in index:
                cost[:, index[ref]] = np.inf
        if shoulder and panda:
            # Fit one contiguous arc on the neck rim. An independent closest
            # point assignment can cross the two slopes or dip to lower rows.
            rim = np.flatnonzero([key[1] == keys[-1][1] for key in keys])
            runs = (np.arange(len(rim))[:, None] + np.arange(len(selected))) % len(rim)
            options = rim[np.vstack([runs, runs[:, ::-1]])]
            scores = cost[np.arange(len(selected)), options].sum(axis=1)
            chosen = options[scores.argmin()]
            seam["neck_fold"] = True
            seam["note"] = (
                "Не набивайте три верхних ряда. Сложите плечо плоско, попарно совместите петли края. "
                "Вшейте оба слоя в последний ряд туловища под головой. Уберите сгиб внутрь горловины и захватите его при соединении головы с туловищем."
            )
        else:
            _, chosen = linear_sum_assignment(cost)
        if not np.isfinite(cost[np.arange(len(chosen)), chosen]).all():
            raise ValueError("Insufficient space for seam " + name)
        reserved.update(keys[i] for i in chosen)
        for j, i in enumerate(chosen):
            selected[j][1] = list(keys[i])
            if shoulder:
                pairs[-1 - j][1] = list(keys[i])
        if name not in lines and not measured:
            seam["pairs"] = pairs
            seam["placement"] = "estimated"
            continue
        mirrored = not panda and name == "Arm R"
        seam["trace"] = {
            "method": "relief"
            if measured
            else "mirrored"
            if mirrored
            else ("partial" if shoulder else "boundary"),
            "target_cm": target.round(4).tolist(),
            "before_mm": round(
                float(10 * np.linalg.norm(target - old, axis=1).mean()), 2
            ),
            "after_mm": round(
                float(10 * np.linalg.norm(target - grid[chosen], axis=1).mean()), 2
            ),
        }
        if panda and name.startswith("Ear "):
            seam["note"] = (
                "Сначала приколите основание в четырёх точках. Разверните светлую вставку вперёд."
            )
        seam["note"] += " " + (
            "Контур плеча отражён с другой стороны."
            if mirrored
            else "Приколите по верхней дуге разметки плеча."
            if shoulder
            else "Проложите шов по контуру детали, следуя точкам по порядку."
        )
        if not shoulder:
            seam["pairs"] = pairs
