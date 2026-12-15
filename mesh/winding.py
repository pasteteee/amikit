"""Repair folded fingertip courses without reordering their stitch IDs."""

import numpy as np


def _area(ring):
    delta = ring - ring.mean(0)
    return np.cross(delta, np.roll(delta, -1, 0)).sum(0)


def _basis(n):
    angle = (np.arange(n) + 0.5) * 2 * np.pi / n
    return np.column_stack([np.cos(angle), np.sin(angle)])


def repair_free(plan, all_rows):
    """Ease the first two hand courses using the wrist's first harmonic.

    Never touch the six upper arm rows, a sewn wrist or a gripping post.
    The first two rounds of a magic ring can collapse to a pin in a site
    simulation, making their noisy area vectors unsuitable as guides.
    """
    for name, rings in all_rows.items():
        if not name.startswith("Arm ") or len(rings) < 8:
            continue
        pins = [
            (r - 1, s - 1)
            for seam in plan["joins"]
            for pair in seam["pairs"]
            for part, r, s in pair
            if part == name and r <= 2
        ]
        if not pins or len(set(pins)) > 1 or pins[0][0] != 0:
            continue
        palm, knuckle, wrist = rings[:3]
        areas = np.array([_area(row) for row in rings[:3]])
        widths = np.linalg.norm(areas, axis=1)
        if widths[-1] < 1.0e-7:
            continue
        folded = any(
            areas[j] @ areas[j + 1] < -0.35 * widths[j] * widths[j + 1] for j in (0, 1)
        )
        collapsed = widths[0] < 0.025 * widths[-1] or widths[1] < 0.20 * widths[-1]
        if not (folded or collapsed):
            continue
        harmonic = np.linalg.lstsq(
            _basis(len(wrist)), wrist - wrist.mean(0), rcond=None
        )[0]
        a, radii, b = np.linalg.svd(harmonic, full_matrices=False)
        if radii[0] < 1.0e-7:
            continue
        # Preserve eccentricity while preventing a pinched seed grip from
        # flattening the first two courses into a line.
        frame = (a * np.maximum(radii, 0.64 * radii[0])) @ b
        if np.cross(*frame) @ areas[2] < 0:
            frame[1] *= -1
        k = pins[0][1]
        fingertip = _basis(len(palm)) @ frame * (0.72 * len(palm) / len(wrist))
        palm[:] = palm[k] + (fingertip - fingertip[k])
        if folded or widths[1] < 0.20 * widths[-1]:
            t = len(knuckle) / len(wrist)
            centre = 0.5 * knuckle.mean(0) + 0.25 * (wrist.mean(0) + palm.mean(0))
            knuckle[:] = centre + _basis(len(knuckle)) @ frame * t
