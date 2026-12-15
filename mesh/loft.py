"""Compile measured cross-sections of a multipart toy, in centimetres."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .core import join, piece
from .surface import optimize


def make(plan, name, ru, profile, color, *, axis="y", closed=True, stuff=75, note=""):
    w, h = plan["gauge"]
    path = np.asarray(profile, float)
    step = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1) ** 2 + np.mean(
        np.diff(path[:, 3:], axis=0) ** 2, axis=1
    )
    arc = np.r_[0, np.cumsum(np.sqrt(step))]
    spline = PchipInterpolator(arc, path)
    limit = max(4, 2 * round(np.pi * h / w))
    n = max(2, round(arc[-1] / h) - int(closed))
    theta = np.linspace(0, 2 * np.pi, 193)
    while True:
        samples = spline(np.linspace(0, arc[-1], n + 1 + int(closed))[1 : n + 1])
        ellipse = samples[:, None, 3:] * np.stack(
            [np.sin(theta), -np.cos(theta)], axis=1
        )
        dist = np.cumsum(np.linalg.norm(np.diff(ellipse, axis=1), axis=2), axis=1)
        targets = dist[:, -1] / w
        last = 6 if closed else max(6, 2 * round(targets[-1] / 2))
        if last <= 6 + (n - 1) * limit:
            break
        n += 1
    counts = optimize(targets, limit, last)
    part = piece(
        plan, name, ru, counts, color, "closed" if closed else "open", bool(stuff), note
    )
    rings = []
    for i, k in enumerate(counts):
        a = np.interp((np.arange(k) + 0.5) * dist[i, -1] / k, np.r_[0, dist[i]], theta)
        x, y, z, rx, rb = samples[i]
        ring = np.tile([x, y, z], (k, 1))
        ring[:, 0] += rx * np.sin(a)
        ring[:, 2 if axis == "y" else 1] -= rb * np.cos(a)
        rings.append(ring.round(5).tolist())
    part.update(
        surface_cm=rings,
        y=samples[:, 1].round(5).tolist(),
        stuff_pct=stuff,
        target_counts=targets.round(3).tolist(),
    )
    return part


def attach(plan, part, parent, note, *, source=-1, mode="SEW", indices=None):
    ring = np.array(part["surface_cm"][source])
    ids = np.arange(len(ring)) if indices is None else np.array(indices)
    posts = [
        (i, j)
        for i, r in enumerate(parent["surface_cm"], 1)
        for j in range(1, len(r) + 1)
    ]
    space = np.vstack(parent["surface_cm"])
    _, chosen = linear_sum_assignment(cdist(ring[ids], space, "sqeuclidean"))
    row = source % len(part["rows"]) + 1
    pairs = [
        [[part["name"], row, int(i + 1)], [parent["name"], *posts[k]]]
        for i, k in zip(ids, chosen, strict=True)
    ]
    join(plan, mode, pairs, note)
    return pairs


def proxy(plan, path):
    """Triangulate the designed surfaces for inspection before adding yarn."""
    import trimesh

    scene = trimesh.Scene()
    for p in plan["pieces"]:
        strip = p["kind"] == "strip"
        verts = []
        faces = []
        colors = []
        for i, (r, row) in enumerate(zip(p["surface_cm"], p["rows"], strict=True)):
            pts = np.array(r)
            shades = row["colors"]
            if strip and i % 2:
                pts = pts[::-1]
                shades = shades[::-1]
            off = len(verts)
            verts.extend(pts)
            colors.extend([list(bytes.fromhex(plan["palette"][k][1:])) for k in shades])
            n = len(pts)
            if i:
                m = len(p["surface_cm"][i - 1])
                j = k = 0
                end = 1 if strip else 0
                while j < m - end or k < n - end:
                    a = off - m + j % m
                    b = off + k % n
                    if k >= n - end or (
                        j < m - end and (j + 1) / (m - end) <= (k + 1) / (n - end)
                    ):
                        j += 1
                        faces.append([a, off - m + j % m, b])
                    else:
                        k += 1
                        faces.append([a, off + k % n, b])
            elif not strip:
                faces.extend([[0, j + 1, j] for j in range(1, n - 1)])
        if p["kind"] == "closed":
            faces.extend([[off, off + j, off + j + 1] for j in range(1, n - 1)])
        mesh = trimesh.Trimesh(
            np.asarray(verts) * 0.01,
            faces,
            vertex_colors=np.asarray(colors, dtype=np.uint8),
            process=False,
        )
        mesh.fix_normals()
        scene.add_geometry(mesh, node_name=p["name"])
    path.write_bytes(scene.export(file_type="glb"))
