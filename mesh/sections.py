"""Rasterize exact triangle/height cuts onto measured crochet courses."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Sections:
    def __init__(self, xyz, faces, labels, width):
        # Remove other pieces before slicing. Mixed faces terminate at the
        # labelled boundary and are handled separately by interfaces().
        core = faces[np.all(labels[faces] == 1, axis=1)]
        self.faces = faces
        self.xyz = xyz
        self.core = core
        self.width = width
        y = xyz[core, 1]
        self.bottom = y.min(axis=1)
        self.top = y.max(axis=1)
        self.cache = {}
        self.report = {
            "triangles": len(faces),
            "core_triangles": len(core),
            "parts": {},
        }

    def segments(self, y):
        """Half-open cuts give a single intersection at a shared vertex."""
        if y in self.cache:
            return self.cache[y]
        tri = self.xyz[self.core[(self.bottom <= y) & (self.top > y)]]
        a = tri
        b = tri[:, [1, 2, 0]]
        crossing = (a[:, :, 1] <= y) != (b[:, :, 1] <= y)
        a, b = a[crossing], b[crossing]
        t = (y - a[:, 1]) / (b[:, 1] - a[:, 1])
        cuts = (a + t[:, None] * (b - a))[:, [0, 2]].reshape(-1, 2, 2)
        cuts = cuts[np.linalg.norm(cuts[:, 0] - cuts[:, 1], axis=1) > 1.0e-8]
        self.cache[y] = cuts
        return cuts

    def refine(self, rings, name):
        updated = []
        counts = []
        for ring in rings:
            y = ring[0, 1]
            cut = self.segments(y)
            n = len(ring)
            xz = ring[:, [0, 2]]
            centre = xz.mean(axis=0)
            # Oversample the prior ring in working order. Intersect each ray
            # with the actual wall, preserving front, back and both sides.
            k = 6
            u = np.arange(n * k) / k
            base = np.column_stack(
                [np.interp(u, np.arange(n), a, period=n) for a in xz.T]
            )
            radii = np.linalg.norm(base - centre, axis=1)
            if not len(cut) or min(radii) < 1.0e-6:
                updated.append(ring)
                counts.append(0.0)
                continue
            unit = (base - centre) / radii[:, None]
            a = cut[:, 0] - centre
            delta = cut[:, 1] - cut[:, 0]
            # Limit memory at fine gauges by processing blocks of rays.
            best = []
            for j in range(0, len(unit), 96):
                d = unit[j : j + 96, None, :]
                det = _cross(d, delta)
                safe = np.where(abs(det) > 1.0e-10, det, np.nan)
                t = _cross(a, d) / safe
                distance = _cross(a, delta) / safe
                residual = distance - radii[j : j + 96, None]
                valid = (t >= -1.0e-7) & (t <= 1 + 1.0e-7) & (distance > 0)
                idx = np.argmin(np.where(valid, abs(residual), np.inf), axis=1)
                rows = np.arange(len(d))
                best.append(np.where(valid[rows, idx], residual[rows, idx], np.inf))
            correction = np.concatenate(best)
            # A horizontal base, a folded tail or a missing patch behind a
            # garment must not replace a stitch with a remote surface.
            limit = np.minimum(radii * 0.185, self.width * 1.14)
            ok = abs(correction) <= limit
            counts.append(round(float(ok.mean()), 4))
            # Low-pass below a fraction of a stitch, fading into the prior
            # where a cut is open at a seam.
            corr = gaussian_filter1d(
                np.where(ok, correction, 0.0), 0.35 * k, mode="wrap"
            )
            curve = base + unit * corr[:, None]
            curve = np.vstack([curve, curve[0]])
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            # Pin front between the two middle posts, even if one cheek
            # extends farther or a seam is hidden under an accessory.
            mid = (n - 1) * k // 2
            s = (arc[mid] + (np.arange(n) - (n - 1) / 2) * arc[-1] / n) % arc[-1]
            updated.append(
                np.c_[
                    np.interp(s, arc, curve[:, 0]),
                    np.full(n, y),
                    np.interp(s, arc, curve[:, 1]),
                ]
            )
        self.report["parts"][name] = {
            "covered_fraction_by_row": counts,
            "sampled_planes": len(rings),
        }
        return updated
