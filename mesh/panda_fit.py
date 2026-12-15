"""Block the panda's cap and soft appendages from the measured garment and paws."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def measure(xyz, labels, size):
    """Sample vertical sections from above, and locate each paw on the floor."""
    data = {}
    # The berry and leaves meet irregularly. Project the upper skin of both,
    # omitting the stem, and bridge tiny holes at their shared boundary.
    cloth = xyz[np.isin(labels, [200, 201])]
    if len(cloth) > 100:
        step = size / 56
        cells = np.rint(cloth[:, [0, 2]] / step).astype(int) + 28
        top = np.zeros((57, 57))
        np.maximum.at(top, tuple(np.clip(cells, 0, 56).T), cloth[:, 1])
        a, b = np.nonzero(top)
        if len(a) < 8:
            return {}
        data["roof"] = (
            np.c_[(a - 28) * step, top[a, b], (b - 28) * step].round(4).tolist()
        )
        green = xyz[labels == 201]
        if len(green):
            data["tip"] = (
                np.median(green[green[:, 1] > green[:, 1].max() - 0.018 * size], axis=0)
                .round(4)
                .tolist()
            )
    for side, name, label in [(-1, "L", 101), (1, "R", 186)]:
        ear = xyz[(labels == label) & (side * xyz[:, 0] > 0.27 * size)]
        if len(ear):
            data["Ear " + name] = (
                np.quantile(ear, [0.01, 0.99], axis=0).round(4).tolist()
            )
        feet = xyz[
            (labels == 100)
            & (side * xyz[:, 0] > 0.02 * size)
            & (xyz[:, 1] > 0.03 * size)
            & (xyz[:, 1] < 0.194 * size)
        ]
        for part, mask in [
            ("Foot ", (side * feet[:, 0] > 0.225 * size) & (feet[:, 2] > 0.035 * size)),
            ("Arm ", (side * feet[:, 0] < 0.2 * size) & (feet[:, 2] > 0.18 * size)),
        ]:
            points = feet[mask]
            if len(points) > 12:
                toe = points[points[:, 2] > points[:, 2].max() - 0.021 * size]
                data[part + name] = np.mean(toe, axis=0).round(4).tolist()
    # The segmentation includes the rear support in the body. Take its
    # actual depth at successive heights instead of assuming a circular tail.
    back = []
    for y in np.linspace(0.025 * size, 0.28 * size, 16):
        band = xyz[(abs(xyz[:, 1] - y) < 0.014 * size) & (xyz[:, 2] < 0)]
        if len(band):
            back.append([y, np.quantile(band[:, 2], 0.006)])
    if len(back) > 3:
        data["back"] = np.round(back, 4).tolist()
    return data


def _dress(rows, guide, w):
    roof = np.asarray(guide["roof"])
    tree = cKDTree(roof[:, [0, 2]])

    def outer(q):
        d, i = tree.query(q[:, [0, 2]], k=min(8, len(roof)))
        return np.average(roof[i, 1], axis=1, weights=1 / (0.04 * w * w + d * d))

    for j, r in enumerate(rows["Beret"]):
        # The crown lies under the five-point calyx. Keep the opening
        # curved and let the lower courses descend along the sloping crown.
        r[:, 2] -= 0.32 * w
        r[:, 0] += w * 0.26
        target = outer(r) - w * (0.48 + 0.23 * np.clip(1 - j / 6, 0, 1))
        delta = gaussian_filter1d(target - r[:, 1], 0.86, mode="wrap")
        r[:, 1] += np.clip(delta, -2 * w, 0.6 * w) * min(
            1.0, (len(rows["Beret"]) - j) / 4
        )
    if "tip" in guide:
        top = np.asarray(guide["tip"])
        stem = rows.get("Stem", [])
        if stem:
            for t, r in zip(np.linspace(0, 1, len(stem)), stem):
                centre = (1 - t) * top + t * rows["Beret"][0].mean(axis=0)
                centre[1] += w * (t - 0.32)
                centre[1] = min(
                    centre[1], rows["Beret"][0][:, 1].mean() + w * (1.95 - t)
                )
                r += centre - r.mean(axis=0)
    for name in rows:
        if name.startswith("Leaf "):
            for r in rows[name]:
                hub = rows["Beret"][0].mean(axis=0)
                r[:, [0, 2]] += (hub[[0, 2]] - r[:, [0, 2]]) * 0.23
                target = outer(r) - 0.15 * w
                r[:, 1] += 0.8 * np.clip(target - r[:, 1], -2 * w, w)
    for r in rows["Head"][:5]:
        # Keep the stuffed crown under the removable fabric.
        r[:, 1] -= np.clip(r[:, 1] - outer(r) + w * 1.23, 0, 0.68 * w)


def _paw(rings, tip, w, front, wrist=None):
    """Bend a tube from its stitched opening towards the measured toe.

    Sweep the original round counts in the direction of the limb. Fix the
    sewn last round and blend back into the simulator's cuff orientation.
    """
    end = rings[-1].mean(axis=0)
    start = np.array(tip)
    start[2] -= (0.28 if front else 0.24) * w
    side = np.sign(start[0])
    t = np.linspace(0, 1, len(rings))
    # The paw first rounds over the toes before turning into the leg.
    s = t**1.25
    path = start[None, :] + s[:, None] * (end - start)
    arc = np.sin(np.pi * t)
    path[:, 0] += side * arc * (0.34 if front else 0.64) * w
    path[:, 1] += arc * (-0.3 if front else -0.16) * w
    if front:
        path[:, 1] = start[1] + (end[1] - start[1]) * t**1.7
        path[:, 2] -= w * 0.72 * arc
        path[:, 0] -= w * 0.69 * arc * side
    # Keep the foot supported on the work surface.
    # Rear feet have an attached rim and a free tip. Start at the rim
    # so a collapsed first round cannot choose the opposite winding.
    order = range(len(rings) - 1) if front else range(len(rings) - 2, -1, -1)
    for i in order:
        ring = rings[i]
        n = len(ring)
        radius = w * n / (2 * np.pi)
        if i == 0:
            radius *= 0.37
        if i == 1:
            radius *= 0.76
        c = path[i]
        a = (np.arange(n) + 0.5) * 2 * np.pi / n
        if front:
            # The inner wrist turns toward the belly as the arm rises.
            phase = np.arctan2(-0.4 * side, 0.92)
        else:
            phase = -0.42 * side
        h = np.column_stack([np.cos(a + phase), np.sin(a + phase)])
        h[:, 0] *= 1 if front else 0.96
        h[:, 1] *= 0.91 if front else 0.93
        d = path[min(i + 1, len(rings) - 1)] - path[max(0, i - 1)]
        d /= max(np.linalg.norm(d), 1.0e-6)
        x = np.cross(d, [0, 1, 0])
        x /= max(np.linalg.norm(x), 1.0e-6)
        y = np.cross(x, d)
        candidate = c + radius * h @ np.stack([x, y])
        candidate[:, 1] += max(0, 0.4 * w - candidate[:, 1].min())
        # Preserve the winding and avoid twisting the yarn at the cuff.
        if not front:
            fixed = rings[i + 1]
            # Match course centres at fractional post positions. Keep
            # the cuff's ordering and every attachment address intact.
            phase_index = (np.arange(n) + 0.5) * len(fixed) / n - 0.5
            sample = np.stack(
                [
                    np.interp(phase_index, np.arange(len(fixed)), q, period=len(fixed))
                    for q in fixed.T
                ],
                axis=1,
            )
        elif i:
            prev = rings[i - 1]
            sample = prev[np.floor(np.arange(n) * len(prev) / n).astype(int)]
        else:
            sample = ring
        options = np.array(
            [
                np.roll(a, j, axis=0)
                for a in [candidate, candidate[::-1]]
                for j in range(n)
            ]
        )
        diff = ((options - sample) ** 2).sum(axis=(1, 2))
        orient = ((options - ring) ** 2).sum(axis=(1, 2))
        if not front:
            # A steep seam can make point distance ambiguous. Only allow
            # a reflection when the next ring has that same winding.
            area = np.cross(
                sample - sample.mean(0), np.roll(sample, -1, 0) - sample.mean(0)
            ).sum(0)
            winding = np.cross(
                candidate - candidate.mean(0),
                np.roll(candidate, -1, 0) - candidate.mean(0),
            ).sum(0)
            if area @ winding > 1.0e-9:
                diff[n:] = np.inf
            elif area @ winding < -1.0e-9:
                diff[:n] = np.inf
        q = options[np.argmin(diff + orient * (0.06 + t[i] ** 5))]
        if front and wrist is not None and i == 2:
            # Place the two wrist stitches on the inside, away from the claws.
            gap = np.linalg.norm(options[:, :2] - wrist[None, :, :], axis=2).sum(axis=1)
            q = options[np.argmin(gap)]
        ring += (q - ring) * (1 - t[i] ** 10)
    if front:
        for i in (1, 0):
            ring = rings[i]
            nxt = rings[i + 1]
            sample = nxt[
                np.floor(np.arange(len(ring)) * len(nxt) / len(ring)).astype(int)
            ]
            candidates = [
                np.roll(a, j, axis=0)
                for a in [ring, ring[::-1]]
                for j in range(len(ring))
            ]
            ring[:] = min(candidates, key=lambda q: np.linalg.norm(q - sample))
    if wrist is not None:
        # Reach the pinned wrist without stretching two single stitches.
        # Move neighbouring posts less, then blend along the sleeve.
        deltas = wrist - rings[2][:2]
        gaps = np.linalg.norm(deltas, axis=1)
        delta = np.mean(
            deltas * np.clip(1 - 0.92 * w / np.maximum(gaps, 1e-8), 0, 1)[:, None],
            axis=0,
        )
        for j, ring in enumerate(rings[:-1]):
            theta = (np.arange(len(ring)) - 0.5) * 2 * np.pi / len(ring)
            q = np.maximum(0, np.cos(theta)) ** 2
            ring += np.exp(-0.5 * ((j - 2) / 1.45) ** 2) * q[:, None] * delta


def fit(plan, rows, units):
    guide = plan.get("panda_measurements")
    if not guide:
        return
    w = plan["gauge"][0]
    cm = {name: [r / units for r in rings] for name, rings in rows.items()}
    if "roof" in guide and "Beret" in rows:
        _dress(cm, guide, w)
    for side in ("L", "R"):
        name = "Ear " + side
        if name in guide and name in cm:
            rings = cm[name]
            lo, hi = np.array(guide[name])
            top = max(r[:, 1].max() for r in rings)
            for t, r in zip(np.linspace(0, 1, len(rings)), rings):
                r[:, 1] -= (
                    (top - hi[1] + 0.53 * w)
                    * (1 - t**3)
                    * np.clip((r[:, 1] - lo[1]) / (hi[1] - lo[1]), 0, 1)
                )
                r[:, 2] -= 0.25 * w * (1 - t)
        for part in ("Arm ", "Foot "):
            name = part + side
            if name in guide and name in cm:
                wrist = None
                if part == "Arm ":
                    seam = next(
                        (
                            j
                            for j in plan["joins"]
                            if len(j["pairs"]) == 2
                            and j["pairs"][0][0][:2] == [name, 3]
                        ),
                        None,
                    )
                    if seam:
                        wrist = np.array(
                            [cm[n][i - 1][k - 1] for (_, (n, i, k)) in seam["pairs"]]
                        )
                _paw(cm[name], guide[name], w, part == "Arm ", wrist)
    if "back" in guide and "Tail" in cm:
        y, z = np.array(guide["back"]).T
        pins = {
            i - 1: cm[n][a - 1][b - 1]
            for seam in plan["joins"]
            for (name, i, s), (n, a, b) in seam["pairs"]
            if name == "Tail"
        }
        if pins and min(q[1] for q in pins.values()) > plan["size"] * 0.145:
            idx = np.array(sorted(pins))
            targets = np.array([pins[i] for i in idx])
            path = np.array(
                [np.interp(np.arange(len(cm["Tail"])), idx, q) for q in targets.T]
            ).T
            path[:, 0] = gaussian_filter1d(path[:, 0], 0.8)
            for i, r in enumerate(cm["Tail"]):
                radius = w * len(r) / (2 * np.pi)
                rad = path[i] * np.array([1, 0, 1])
                rad /= max(1.0e-5, np.linalg.norm(rad))
                phase = np.arange(len(r)) * 2 * np.pi / len(r)
                d = phase - 0.52
                r[:] = (
                    path[i]
                    + np.outer(np.cos(d) * radius - radius - 0.26 * w, [0, 1, 0])
                    + np.outer(radius * (0.52 + 0.72 * np.sin(d)), rad)
                )
        for r in cm["Tail"]:
            # Redistribute contact across the whole round to avoid flat spots.
            limit = np.interp(r[:, 1], y, z) + 0.48 * w
            r[:, 2] += gaussian_filter1d(
                np.maximum(limit - r[:, 2], 0), 0.95, mode="wrap"
            )
    for seam in plan["joins"]:
        pairs = seam["pairs"]
        if not pairs:
            continue
        name, j, _ = pairs[0][0]
        if not name.startswith("Arm ") or j != len(cm[name]):
            continue
        for (_, i, k), (n, y, z) in pairs:
            point = cm[name][i - 1][k - 1]
            point += 0.72 * (cm[n][y - 1][z - 1] - point)
    for name, rings in cm.items():
        for target, q in zip(rows[name], rings):
            target[:] = q * units
