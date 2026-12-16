"""Horizontal stitch paths on the original triangular surface, in centimetres."""

import numpy as np
from scipy.spatial import cKDTree


def _nodes(points, tolerance):
    # Always intersect an edge from low to high. This makes shared edges
    # bit-identical, including those split into separate vertices by UVs.
    xz = points.reshape(-1, 3)[:, [0, 2]]
    unique, ids = np.unique(xz, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    # A GLB export can also round two copies of the same vertex differently.
    # Only weld unmatched, mutually nearest ends at numerical precision.
    ends = np.flatnonzero(np.bincount(ids) == 1)
    if len(ends) >= 2:
        border = unique[ends]
        dist, index = cKDTree(border).query(border, k=2)
        near = index[:, 1]
        match = (dist[:, 1] <= tolerance) & (near[near] == np.arange(len(ends)))
        remap = np.arange(len(unique))
        remap[ends[match]] = np.minimum(ends[match], ends[near[match]])
        ids = remap[ids]
    return ids.reshape(-1, 2)


def _chains(nodes):
    """Trace each segment once. Do not guess a connection at a branch."""
    incident = {}
    seen = set()
    for i, (a, b) in enumerate(nodes.tolist()):
        edge = (min(a, b), max(a, b))
        if a == b or edge in seen:
            continue
        seen.add(edge)
        incident.setdefault(a, []).append((i, 0, b))
        incident.setdefault(b, []).append((i, 1, a))
    used = set()
    # Start at the ends of open chains first, then pick any remaining loop.
    for cycle in (False, True):
        for start, edges in incident.items():
            if (len(edges) == 2) != cycle:
                continue
            for edge in edges:
                if edge[0] in used:
                    continue
                path = []
                while edge[0] not in used:
                    i, flip, node = edge
                    used.add(i)
                    path.append((i, flip))
                    other = incident[node]
                    if node == start or len(other) != 2:
                        break
                    edge = other[1] if other[0][0] == i else other[0]
                yield np.asarray(path).T, node == start


def _sample(points, normals, geometric, ids, closed, pitch):
    delta = points[:, 1] - points[:, 0]
    # Orient both the outer wall and any inner walls by their own normals.
    direction = normals.sum(axis=1)
    if np.sum(delta[:, 0] * direction[:, 2] - delta[:, 2] * direction[:, 0]) < 0:
        points = points[::-1, ::-1]
        normals = normals[::-1, ::-1]
        geometric, ids = geometric[::-1], ids[::-1]
    if closed:
        # A stable rear marker, independent of the order of the input faces.
        start = np.lexsort((points[:, 0, 0], points[:, 0, 2]))[0]
        indices = (np.arange(len(ids)) + start) % len(ids)
        points, normals = points[indices], normals[indices]
        geometric, ids = geometric[indices], ids[indices]
    length = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    arc = np.r_[0, length.cumsum()]
    count = max(3 if closed else 1, round(arc[-1] / pitch))
    s = np.linspace(0, arc[-1], count + int(not closed), endpoint=not closed)
    j = np.searchsorted(arc[1:], s, side="right").clip(max=len(ids) - 1)
    t = ((s - arc[j]) / length[j]).clip(0, 1)[:, None]
    pts = points[j, 0] + t * (points[j, 1] - points[j, 0])
    ns = normals[j, 0] + t * (normals[j, 1] - normals[j, 0])
    zero = np.linalg.norm(ns, axis=1) < 1e-12
    ns[zero] = geometric[j[zero]]
    ns /= np.linalg.norm(ns, axis=1)[:, None]
    return pts, ns, ids[j], closed


def courses(vertices, faces, normals, pitch, step):
    """Yield (points, unit normals, original face indices, closed) per contour.

    Y is up. Pitch is the desired arc length per stitch, step the vertical
    row spacing. Normals are per vertex, or None for face winding. Open paths
    include both endpoints. Closed paths never repeat the starting stitch.
    """
    if not (0 < pitch < np.inf and 0 < step < np.inf):
        raise ValueError("Pitch and step must be finite and positive")
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.intp)
    if not f.size:
        return
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected 3D vertices and triangular faces")
    if normals is not None:
        normals = np.asarray(normals, dtype=float)
        if normals.shape != v.shape:
            raise ValueError("Expected one normal per vertex")
    heights = v[:, 1][f]
    low, high = heights.min(axis=1), heights.max(axis=1)
    bottom, top = low.min(), high.max()
    rows = max(1, round((top - bottom) / step))
    tolerance = min(pitch * 1e-5, np.ptp(v, axis=0).max() * 1e-7)
    for row in range(rows):
        y = (bottom + top) / 2 + (row - (rows - 1) / 2) * step
        # Count a vertex on the plane on just one side, ignoring flat faces.
        ids = np.flatnonzero((low <= y) & (high > y))
        if not len(ids):
            continue
        triangles = v[f[ids]]
        geometric = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        valid = np.linalg.norm(geometric, axis=1) > 0
        ids, geometric = ids[valid], geometric[valid]
        if not len(ids):
            continue
        order = np.argsort(heights[ids], axis=1)
        a, b, c = np.take_along_axis(f[ids], order, axis=1).T
        below = v[b, 1] <= y
        lo = np.column_stack((a, np.where(below, b, a)))
        hi = np.column_stack((c, np.where(below, c, b)))
        t = ((y - v[lo, 1]) / (v[hi, 1] - v[lo, 1]))[..., None]
        points = v[lo] + t * (v[hi] - v[lo])
        points[:, :, 1] = y
        if normals is None:
            ns = np.repeat(geometric[:, None], 2, axis=1)
        else:
            ns = normals[lo] + t * (normals[hi] - normals[lo])
        for (index, flip), closed in _chains(_nodes(points, tolerance)):
            order = (index[:, None], np.column_stack((flip, 1 - flip)))
            yield _sample(
                points[order], ns[order], geometric[index], ids[index], closed, pitch
            )
