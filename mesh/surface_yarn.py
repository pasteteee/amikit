"""Build a physical-scale yarn reference before pattern discretisation.

This layer never uses a segmented plan, a concept silhouette or editor points.
A post is a swept strand on the actual mesh, not an instruction to the maker.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .model import UNITS_PER_CM, Model, tubes, unit
from .surface_courses import courses
from .surface_source import load_surface


def _slices(v, f, n, pitch, step, rotation):
    rows = []
    for p, normal, ids, closed in courses(v @ rotation, f, n @ rotation, pitch, step):
        across = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        if not closed:
            across[[0, -1]] = p[[1, -1]] - p[[0, -2]]
        # Align against the tangent in this slice. This works on inside
        # surfaces too, including the rolled rim of an ear.
        x = unit(np.cross([0.0, 1.0, 0.0], normal))
        fallback = unit(across)
        x = np.where(np.linalg.norm(x, axis=1, keepdims=True) > 0.1, x, fallback)
        rows.append((p @ rotation.T, normal @ rotation.T, x @ rotation.T, ids))
    return tuple(np.concatenate(a) for a in zip(*rows))


def _anchors(v, f, n, pitch, step):
    main = _slices(v, f, n, pitch, step, np.eye(3))

    # Crosswise short rows on horizontal surfaces, such as soles, chin,
    # crown and the lip of a collar. Test distance on the same side of
    # thin fabric so opposite folds cannot erase one another.
    def space(a):
        return np.column_stack((a[0], a[1] * pitch * 0.65))

    for rotation in (
        [[1.0, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ):
        caps = _slices(v, f, n, pitch, step, np.array(rotation))
        if not caps:
            continue
        if not main:
            main = caps
            continue
        distance = cKDTree(space(main)).query(space(caps))[0]
        keep = distance > 0.73 * min(pitch, step)
        main = tuple(
            np.concatenate((a, b[keep])) for a, b in zip(main, caps, strict=True)
        )
    return main


def _project(tree, v, normals, centers, normal, pitch):
    # Nearby point planes approximate curvature across each post, without
    # attracting the yarn to the far side of a pinch or adjacent garment.
    shape = centers.shape
    q = centers.reshape(-1, 3)
    distances, ix = tree.query(q, k=min(4, len(v)))
    direction = np.broadcast_to(normal[:, None, :], shape).reshape(-1, 1, 3)
    aligned = (normals[ix] * direction).sum(-1)
    weight = np.clip((aligned - 0.45) * 3, 0, 1) / ((0.12 * pitch) ** 2 + distances**2)
    offset = ((v[ix] - q[:, None]) * normals[ix]).sum(-1)
    depth = (offset * weight).sum(1) / np.maximum(1e-10, weight.sum(1))
    xyz = centers + (
        np.clip(depth, -0.25 * pitch, 0.25 * pitch)[:, None] * direction[:, 0]
    ).reshape(shape)
    index = np.arange(len(ix)), np.argmax(weight, axis=1)
    return xyz, ix[index], (distances[index] < 0.32 * pitch) & (weight[index] > 0)


def _paths(p, x, y):
    # Both legs return behind the chain at its midpoint. The change in depth
    # keeps the underpass behind the visible V as the local frame turns.
    t = np.linspace(0, 1, 7)[None, :, None]
    arc = np.sin(np.pi * t)
    for side in (-1, 1):
        yield (
            (
                p[:, None]
                + x[:, None] * (side * (0.045 + 0.315 * t + 0.028 * arc))
                + y[:, None] * (t - 0.52)
            ),
            (0.24 * arc - 0.14),
        )
    t = np.linspace(-0.5, 0.5, 6)[None, :, None]
    yield (
        (p[:, None] + x[:, None] * t + y[:, None] * (0.48 - 0.09 * np.cos(t * np.pi))),
        0.06 * np.cos(t * np.pi) - 0.04,
    )
    yield (p[:, None] + x[:, None] * t), np.full_like(t, -0.18)


def _edge_fit(xyz, lo, hi, delta, width):
    # Ease the thread into the original support planes over a few stitches.
    # Outside those narrow strips there is no change of scale or placement.
    lower, upper = delta
    span = np.minimum(
        (hi - lo) * 0.49,
        np.where(np.array([lower, -upper]) > 0, 1.5 * np.abs(delta), width),
    )
    a, b = np.maximum(span, 1e-9)
    left = np.maximum(0.0, 1 - (xyz - lo) / a)
    right = np.maximum(0.0, 1 - (hi - xyz) / b)
    xyz += left**1.35 * lower + right**1.35 * upper
    return 1 + 1.35 * (right**0.35 * upper / b - left**0.35 * lower / a)


def _dimension(model, cloud, bounds, v, pitch):
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    delta = v.min(0) - lo, v.max(0) - hi
    if np.max(np.abs(delta)) > 1.5 * pitch:
        raise ValueError("A surface extremum is missing from the sampled courses")

    def attr(key):
        a = model.doc["accessors"][attrs[key]]
        byte = model.doc["bufferViews"][a["bufferView"]]["byteOffset"]
        return a, np.ndarray((a["count"], 3), "<f4", model.binary, byte)

    limits = []
    for mesh in model.doc["meshes"]:
        attrs = mesh["primitives"][0]["attributes"]
        a, pos = attr("POSITION")
        _, ns = attr("NORMAL")
        points = pos.astype(float) * 100
        derivative = _edge_fit(points, lo, hi, delta, 2.4 * pitch)
        pos[:] = points / 100
        ns[:] = unit(ns / derivative)
        a["min"], a["max"] = pos.min(0).tolist(), pos.max(0).tolist()
        limits.extend([a["min"], a["max"]])
    _edge_fit(cloud, lo, hi, delta, 2.4 * pitch)
    return np.ptp(limits, axis=0) * 1000


def build(source, folder, height_cm=16, gauge=(0.4, 0.4)):
    """Export target.glb as yarn only, with an independent geometric audit."""
    from .surface_audit import audit_surface

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pitch, step = gauge
    if (
        not np.isfinite((pitch, step, height_cm)).all()
        or min(pitch, step, height_cm) <= 0
    ):
        raise ValueError("Expected positive finite dimensions")
    # Keep the visual sampling finer than the eventual hand pattern.
    scale = min(1.0, height_cm / (55 * pitch))
    pitch *= scale
    step = min(0.86 * pitch, step * scale)
    v, f, n, sample = load_surface(source, height_cm)
    rows = _anchors(v, f, n, pitch, step)
    if not rows:
        raise ValueError("No contours on this surface")
    p, normal, tangent, tri = rows
    rgb = sample(p, tri).astype(float) / 255
    yarn = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    radius = 0.278 * pitch
    tree = cKDTree(v)
    # Retain separate UV islands at duplicated vertices. Only sample a
    # second triangle if it is close to the same side of this exact fold.
    face_at = np.zeros(len(v), dtype=int)
    face_at[f] = np.arange(len(f))[:, None]
    model = Model()
    cloud = []
    bounds = []
    for i in range(0, len(p), 350):
        ix = slice(i, i + 350)
        outward = normal[ix]
        x = tangent[ix] * pitch
        y = unit(np.cross(outward, x)) * step
        parts = []
        for path, relief in _paths(p[ix], x, y):
            skin, near, valid = _project(tree, v, n, path, outward, pitch)
            thread = skin + outward[:, None, :] * (relief * pitch - 0.6 * radius)
            cloud.extend(
                [
                    thread.reshape(-1, 3),
                    (0.5 * (thread[:, 1:] + thread[:, :-1])).reshape(-1, 3),
                ]
            )
            strand = tubes(
                thread * UNITS_PER_CM,
                outward[:, None],
                np.ones_like(yarn[ix]),
                radius * UNITS_PER_CM,
                7,
            )
            dye = sample(skin.reshape(-1, 3), face_at[near]).astype(float) / 255
            dye = np.where(dye <= 0.04045, dye / 12.92, ((dye + 0.055) / 1.055) ** 2.4)
            base = np.repeat(yarn[ix], len(path[0]), axis=0)
            dye = np.where(valid[:, None], dye, base)
            # Apply local source colour before occlusion shading. A fine
            # marking can cross one leg of a post without recolouring both.
            strand[2].reshape(-1, 7, 3)[:] *= dye[:, None]
            parts.append(strand)
            xyz = strand[0] / UNITS_PER_CM
            bounds.extend([xyz.min(0), xyz.max(0)])
        model.mesh(f"Surface {i + 1}", parts)
    cloud = np.vstack(cloud)
    exported = _dimension(model, cloud, bounds, v, pitch)
    result = audit_surface(v, f, cloud, radius)
    result.update(
        source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        posts=len(p),
        height_cm=height_cm,
        step_cm=step,
        pitch_cm=pitch,
        exported_size_mm=exported.round(3).tolist(),
        source_size_mm=(10 * np.ptp(v, axis=0)).round(3).tolist(),
    )
    model.doc["asset"]["extras"] = {
        "source": result["source_sha256"],
        "role": "surface-reference",
    }
    model.write(folder / "target.glb")
    np.savez_compressed(
        folder / "target.npz",
        centers=cloud.astype("f4"),
        radius_cm=radius,
        anchors=p,
        faces=tri,
    )
    (folder / "target.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result
