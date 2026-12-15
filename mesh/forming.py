"""Predict pinning the stitched core to the measured cross sections.

Minimize the displacement of neighbouring stitch pairs subject to soft
targets on the original mesh. The graph includes the rim seams, rolled
edges and temporary garment ties. Unpinned pieces follow their attachments.
This is a fitting guide, not a simulation of material stress.
"""

from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def form(plan, rows, units):
    ids = {}
    source = []
    targets = []
    weights = []
    edges = []
    width = plan["gauge"][0]
    for part in plan["pieces"]:
        name = part["name"]
        strip = part["kind"] == "strip"
        surface = part.get("surface_cm")
        prev = None
        for r, ring in enumerate(rows[name], 1):
            ring = np.asarray(ring) / units
            idx = np.arange(len(ring)) + len(source)
            ids.update({(name, r, j): i for j, i in enumerate(idx, 1)})
            source.extend(ring)
            if surface is not None:
                target = np.array(surface[r - 1])
                # Place the centreline just inside the measured outer fabric.
                direction = target - target.mean(axis=0)
                radius = np.linalg.norm(direction, axis=1, keepdims=True)
                target -= direction * np.minimum(
                    0.22, width * 0.40 / np.maximum(radius, 1e-6)
                )
                targets.extend(target)
                weights.extend([1.8] * len(ring))
            else:
                targets.extend(ring)
                weights.extend([0.0] * len(ring))
            if strip and r % 2 == 0:
                idx = idx[::-1]
            edges.extend((a, b, 1.0) for a, b in pairwise(idx))
            if not strip:
                edges.append((idx[0], idx[-1], 1.0))
            if prev is not None:
                # Connect both daughters of increases and both parents of
                # decreases. The design grid numbers output posts, not ops.
                i = j = 0
                for op in part["rows"][r - 1]["ops"]:
                    before = 1 + int(op == "dec")
                    after = 1 + int(op == "inc")
                    for a in prev[i : i + before]:
                        for b in idx[j : j + after]:
                            edges.append((a, b, 1.4))
                    i += before
                    j += after
            prev = idx
    for seam in plan["joins"]:
        for a, b in seam["pairs"]:
            edges.append(
                (ids[tuple(a)], ids[tuple(b)], 2.0 if seam["preview"] else 6.0)
            )
    source = np.asarray(source)
    targets = np.asarray(targets)
    weights = np.asarray(weights)
    a, b, w = map(np.array, zip(*edges))
    mat = coo_matrix(
        (np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
        shape=(len(source),) * 2,
    )
    # The editor's origin is the body centre, while the source starts at
    # the floor. Remove the translation before reporting registration errors.
    pinned = weights > 0
    source += (targets[pinned] - source[pinned]).mean(axis=0)
    system = mat.tocsr() + diags(weights + 1.0e-7)
    rhs = weights[:, None] * (targets - source)
    if plan.get("sculpting"):
        from .sculpt import tension

        rhs += tension(plan, ids, targets)
    shift = spsolve(system, rhs)
    # The target is a jig in centimetres, independent of the yarn simulation.
    # Soft stops include clearance for yarn thickness. Resolve the contacts
    # with the same neighbours and seams rather than clipping the mesh.
    if "bounds_cm" in plan:
        lo, hi = np.asarray(plan["bounds_cm"])
        for axis in range(3):
            for _ in range(8):
                x = source[:, axis] + shift[:, axis]
                bound = np.clip(x, lo[axis] + 0.38 * width, hi[axis] - 0.38 * width)
                active = (abs(bound - x) > 1.0e-6) * 8.0
                if not active.any():
                    break
                new = spsolve(
                    system + diags(active),
                    rhs[:, axis] + active * (bound - source[:, axis]),
                )
                diff = np.max(abs(shift[:, axis] - new))
                shift[:, axis] = new
                if diff < 1.0e-5:
                    break
    if not np.isfinite(shift).all():
        raise ValueError("Invalid blocking constraints")
    fitted = source + shift
    moved = np.linalg.norm(shift[a] - shift[b], axis=1)

    def error(x):
        return round(
            float(np.linalg.norm(x[pinned] - targets[pinned], axis=1).mean() * 10), 2
        )

    report = {
        "pinned_stitches": int(pinned.sum()),
        "core_error_before_mm": error(source),
        "core_error_after_mm": error(fitted),
        "p95_relative_motion_mm": round(float(np.percentile(moved, 95) * 10), 2),
    }
    result = {
        name: [np.empty_like(row, dtype=float) for row in rings]
        for name, rings in rows.items()
    }
    for (name, r, j), i in ids.items():
        result[name][r - 1][j - 1] = fitted[i] * units
    return result, report
