"""Static GLB surface in centimetres, retaining primitive boundaries and UV seams."""

from pathlib import Path

import numpy as np
from trimesh.exchange.gltf import load_glb
from trimesh.scene.transforms import SceneGraph


def _linear_table():
    s = np.arange(256) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


_LINEAR = _linear_table()


def _srgb(rgb):
    x = np.clip(rgb, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.rint(255 * s).astype(np.uint8)


def clean_texture(rgb):
    """Optional conservative impulse filter on an RGB image. Never used by default.

    Change a single high-contrast texel only if *all* eight neighbours agree.
    This preserves thin lines and edges. Do not use for intentional single dots.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB texture")
    result = rgb.copy()
    if min(rgb.shape[:2]) < 3:
        return result
    for y in range(1, len(rgb) - 1, 128):
        block = rgb[y - 1 : y + 129]
        ring = [
            block[dy : dy + len(block) - 2, dx : dx + block.shape[1] - 2]
            for dy in range(3)
            for dx in range(3)
            if (dy, dx) != (1, 1)
        ]
        lo, hi = np.minimum.reduce(ring), np.maximum.reduce(ring)
        mid = (lo.astype(np.int16) + hi + 1) // 2
        center = result[y : y + len(block) - 2, 1:-1]
        isolated = ((hi - lo).max(2) <= 10) & (np.abs(center - mid).max(2) >= 80)
        center[isolated] = mid[isolated]
    return result


def _texture(texture, uv):
    """Linear-light bilinear lookup with the glTF default REPEAT wrapping."""
    # Trimesh converts glTF's top-left origin to bottom-left.
    wh = np.array(texture.shape[1::-1])
    xy = (uv * [1, -1] + [0, 1]) * wh - 0.5
    ij = np.floor(xy).astype(np.int64)
    x, y = (ij % wh).T
    nx, ny = ((ij + 1) % wh).T
    u, v = np.split(xy - ij, 2, axis=1)
    top = _LINEAR[texture[y, x]] * (1 - u) + _LINEAR[texture[y, nx]] * u
    bottom = _LINEAR[texture[ny, x]] * (1 - u) + _LINEAR[texture[ny, nx]] * u
    return top * (1 - v) + bottom * v


def _material(data):
    visual = data.get("visual")
    mat = getattr(visual, "material", None)
    color = data.get("vertex_colors")
    if visual is not None:
        color = visual.vertex_attributes.get("color", color)
    if color is not None:
        color = np.asarray(color)[:, :3]
        if color.dtype.kind == "u":
            color = color / np.iinfo(color.dtype).max
    factor = getattr(mat, "baseColorFactor", None)
    if factor is not None:
        factor = np.asarray(factor[:3]) / 255.0
    tex = getattr(mat, "baseColorTexture", None)
    if tex is not None:
        if visual.uv is None:
            raise ValueError("Missing base texture coordinates")
        tex = np.asarray(tex.convert("RGB"))
    return color, factor, tex, getattr(visual, "uv", None)


def _weights(tri, pts):
    # Cross products avoid subtracting nearly equal squared edge lengths on
    # skinny triangles. A collapsed face has no unique UV, take its nearest corner.
    a, b, c = tri.transpose(1, 0, 2)
    u, v, p = b - a, c - a, pts - a
    n = np.cross(u, v)
    denom = np.einsum("ij,ij->i", n, n)
    weights = np.column_stack(
        [
            np.einsum("ij,ij->i", np.cross(p, v), n),
            np.einsum("ij,ij->i", np.cross(u, p), n),
        ]
    )
    np.divide(weights, denom[:, None], out=weights, where=denom[:, None] > 0)
    weights = np.column_stack([1 - weights.sum(axis=1), weights]).clip(0, 1)
    bad = denom == 0
    if bad.any():
        d = tri[bad] - pts[bad, None]
        weights[bad] = np.eye(3)[np.einsum("ijk,ijk->ij", d, d).argmin(axis=1)]
    return weights / weights.sum(axis=1, keepdims=True)


def _sampler(vertices, faces, groups):
    ends = np.array([group[0] for group in groups])

    def sample(pts, face_ids):
        """Sample N points on their indexed triangles. Returns unlit sRGB bytes."""
        pts = np.asarray(pts, float)
        ids = np.asarray(face_ids)
        if ids.ndim != 1 or pts.shape != (len(ids), 3):
            raise ValueError("Expected points (N,3) and face indices (N,)")
        if not len(ids):
            return np.empty((0, 3), np.uint8)
        if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(faces):
            raise ValueError("Invalid face indices")
        result = np.empty((len(ids), 3), np.uint8)
        for start in range(0, len(ids), 32768):
            block = ids[start : start + 32768]
            owners = np.searchsorted(ends, block, side="right")
            for k in np.unique(owners):
                _, offset, material = groups[k]
                col, factor, tex, uv = material
                idx = np.flatnonzero(owners == k) + start
                rgb = np.ones((len(idx), 3))
                if col is not None or tex is not None:
                    corners = faces[ids[idx]]
                    weights = _weights(vertices[corners], pts[idx])
                    local = corners - offset
                    if col is not None:
                        rgb *= np.einsum("ij,ijk->ik", weights, col[local])
                    if tex is not None:
                        rgb *= _texture(
                            tex, np.einsum("ij,ijk->ik", weights, uv[local])
                        )
                if factor is not None:
                    rgb *= factor
                result[idx] = _srgb(rgb)
        return result

    return sample


def _normals(vertices, faces, source, linear):
    if source is not None and np.linalg.det(linear) != 0:
        normals = np.asarray(source) @ np.linalg.inv(linear)
    else:
        # Area-weighted fallback for scans with no authored normals.
        normals = np.zeros_like(vertices)
        for start in range(0, len(faces), 65536):
            f = faces[start : start + 65536]
            a, b, c = vertices[f].transpose(1, 0, 2)
            n = np.cross(b - a, c - a)
            for corner in f.T:
                np.add.at(normals, corner, n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=normals, where=lengths > 0)


def load_surface(path, height_cm):
    """Return (vertices, triangles, vertex_normals, sample) for the static GLB.

    Keep the original Y-up world axes. Apply only the scene transforms and
    one translation and uniform scale. The sampler takes points in centimetres
    and face indices in this exact mesh, including duplicated seam vertices.
    """
    if not np.isfinite(height_cm) or height_cm <= 0:
        raise ValueError("Expected a positive height in cm")
    # Use the raw primitives before Trimesh quantizes linear vertex colours.
    with Path(path).open("rb") as stream:
        data = load_glb(stream, process=False, merge_primitives=False)
    graph = SceneGraph(base_frame=data["base_frame"], repair_rigid=None)
    for edge in data["graph"]:
        graph.update(**edge)
    xyz, triangles, directions, groups = [], [], [], []
    materials = {}
    nv = nf = 0
    for node in graph.nodes_geometry:
        world, key = graph[node]
        primitive = data["geometry"][key]
        if "faces" not in primitive or not len(primitive["faces"]):
            continue
        linear = world[:3, :3]
        vertices = primitive["vertices"] @ linear.T + world[:3, 3]
        faces = np.asarray(primitive["faces"], np.int64)
        if np.linalg.det(linear) < 0:
            faces = faces[:, ::-1]
        xyz.append(vertices)
        triangles.append(faces + nv)
        directions.append(
            _normals(vertices, faces, primitive.get("vertex_normals"), linear)
        )
        if key not in materials:
            materials[key] = _material(primitive)
        nf += len(faces)
        groups.append((nf, nv, materials[key]))
        nv += len(vertices)
    if not xyz:
        raise ValueError("GLB has no triangle surface")
    vertices, faces, normals = map(np.vstack, (xyz, triangles, directions))
    low, high = vertices.min(0), vertices.max(0)
    if not np.isfinite([low, high]).all() or high[1] <= low[1]:
        raise ValueError("GLB has invalid or zero Y extent")
    origin = (low + high) / 2
    origin[1] = low[1]
    vertices -= origin
    vertices *= height_cm / (high[1] - low[1])
    return vertices, faces, normals, _sampler(vertices, faces, groups)
