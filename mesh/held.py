"""Seat the hamster's seed against the chest, with the scarf underneath."""

import numpy as np


def measure(xyz, labels, size):
    # The prop label includes stray vertices on the paws and scarf. Use
    # robust end sections for the lean, and the exposed face for depth.
    x, _, z = xyz.T
    v = xyz[(labels == 201) & (abs(x) < 0.12 * size) & (z > 0.2 * size)]
    if len(v) < 30:
        return None
    low, high = np.quantile(v[:, 1], [0.025, 0.975])
    bands = []
    for y in np.linspace(low, high, 13):
        section = v[abs(v[:, 1] - y) <= (high - low) / 20]
        if len(section) < 5:
            continue
        left, right = np.quantile(section[:, 0], [0.05, 0.95])
        bands.append([y, left, right, np.quantile(section[:, 2], 0.95)])
    return np.round(bands, 4).tolist() if len(bands) >= 4 else None


def seat(plan, rows, width, height, units):
    """Fit existing stitch centres in place. Preserve shoulder seam positions."""
    if "Seed" not in rows or "Body" not in rows:
        return
    seed = rows["Seed"]
    if len(seed) < 3:
        return
    bands = plan.get("held_cm")
    if not bands:
        # Legacy 14 cm hamster plans predate the measured sections.
        bands = np.array(
            [
                [2.40, -0.94, 0.04, 4.06],
                [3.31, -1.38, 1.09, 4.43],
                [4.68, -1.02, 1.3, 4.53],
                [6.05, -0.8, 1.39, 4.38],
                [6.97, -0.25, 1.17, 4.23],
                [7.42, -0.53, 1.26, 4.26],
            ]
        ) * (plan["size"] / 14)
    y, left, right, front = np.asarray(bands).T * units
    low = y[0] + 0.35 * height
    high = min(y[-1], plan["landmarks"]["smile_y"] * units - 1.4 * height)
    chest = sorted((np.mean(r[:, 1]), np.max(r[:, 2])) for r in rows["Body"])
    by, bz = np.asarray(chest).T
    cx = (left + right) / 2
    # A continuous axis avoids bending towards neighbouring labels.
    axis = np.linspace(cx[-2], cx[0], len(seed))
    radius = (right - left) / 2
    smooth = np.convolve(
        np.pad(radius, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid"
    )
    for ring, x, level in zip(seed, axis, np.linspace(high, low, len(seed))):
        # Cap the oval by available yarn, especially at the pointed end.
        budget = width * len(ring)
        rx = np.clip(
            np.interp(level, y, smooth) - 0.35 * width, 0.15 * budget, 0.205 * budget
        )
        rz = 0.082 * budget
        front_z = np.interp(level, y, front) - 0.35 * width
        body_z = np.interp(level, by, bz)
        clearance = 0.8
        if "Scarf" in rows:
            clearance += 0.83 * np.clip((level - low) / (high - low) * 4 - 1.55, 0, 1)
        cz = max(front_z - rz, body_z + clearance * width + rz)
        angle = 2 * np.pi * np.arange(len(ring)) / len(ring)
        ring[:, 0] = x - rx * np.sin(angle)
        ring[:, 1] = level
        ring[:, 2] = cz - rz * np.cos(angle)

    # Ease the transition at the lower hem over several courses.
    z = np.array([row[:, 2].mean() for row in seed])
    line = np.linspace(z[0], z[-1], len(z))
    for row, dz in zip(seed, 0.52 * (line - z)):
        row[:, 2] += dz
    if plan.get("collar"):
        # Pinch the upper husk flat against the scarf. Share the required
        # depth reduction between the two layers of the filled seed.
        for row in seed:
            mid = row[:, 2].mean()
            excess = max(
                0, row[:, 2].max() + 0.36 * width - np.interp(row[0, 1], y, front)
            )
            row[:, 2] -= np.minimum(0.42 * width, excess * 0.56) + 0.24 * (
                row[:, 2] - mid
            )
    grip = seed[len(seed) // 2]
    for name, side in (("Arm L", -1), ("Arm R", 1)):
        arm = rows.get(name)
        if arm is None or len(arm) < 2:
            continue
        edge = grip[np.argmax(side * grip[:, 0])]
        target = edge + np.array([side * width * 0.74, 0, 0])
        offset = target - arm[0].mean(axis=0)
        for ring, t in zip(arm[:-1], np.linspace(0, 1, len(arm))):
            ring += (1 - t * t * (3 - 2 * t)) * offset
            # Let the elbows hang below the scarf and roll inward toward
            # the chest. Keep the sewn rim and gripping stitches fixed.
            fold = np.sin(t * np.pi)
            ring[:, 1] -= height * 1.06 * fold
            ring[:, 2] -= width * 0.61 * fold
            ring[:, 1] -= 0.15 * fold * (ring[:, 1] - ring[:, 1].mean())
