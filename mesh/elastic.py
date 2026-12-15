"""Offline stitch network with separate course and wale constraints."""

import numpy as np


def relax(part, gauge, iterations=48):
    w, h = gauge
    rings = [np.asarray(r) for r in part["surface_cm"]]
    edges = []
    limits = []
    prev = None
    offset = 0
    inner = []
    for row, ring in zip(part["rows"], rings):
        idx = np.arange(len(ring)) + offset
        offset += len(ring)
        edges.extend(zip(idx, np.roll(idx, -1)))
        limits.extend([w] * len(idx))
        if prev is not None:
            i = j = 0
            for op in row["ops"]:
                a = 1 + (op == "dec")
                b = 1 + (op == "inc")
                for u in prev[i : i + a]:
                    for v in idx[j : j + b]:
                        edges.append((u, v))
                        limits.append(h if a == b else np.hypot(h, w * 0.45))
                i += a
                j += b
        delta = ring - ring.mean(0)
        inner.append(
            ring
            - delta
            / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), w)
            * (0.4 * w)
        )
        prev = idx
    a, b = np.array(edges).T
    rest = np.array(limits)
    reference = np.vstack(inner)
    x = reference.copy()
    # Project link stretch in parallel. A soft restoring force represents
    # blocking against the template and keeps the original asymmetric form.
    degree = np.bincount(np.r_[a, b])[:, None]

    def lengths():
        return np.linalg.norm(x[b] - x[a], axis=1)

    initial = float(np.mean(abs(lengths() / rest - 1)))
    for _ in range(iterations):
        d = x[b] - x[a]
        force = d * (1 - rest / np.maximum(1e-8, lengths()))[:, None]
        shift = np.zeros_like(x)
        np.add.at(shift, a, force)
        np.add.at(shift, b, -force)
        x += 0.76 * shift / degree + 0.11 * (reference - x)
    strain = abs(lengths() / rest - 1)
    info = {
        "method": "constrained template",
        "links": len(edges),
        "mean_before": initial,
        "mean_after": float(strain.mean()),
        "p95": float(np.percentile(strain, 95)),
        "stitches": len(x),
        "max_shift_mm": float(np.linalg.norm(x - reference, axis=1).max() * 10),
    }
    return np.split(x, np.cumsum([len(r) for r in rings[:-1]])), info
