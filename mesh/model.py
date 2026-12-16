"""Build our yarn geometry from the stitch plan and simulated anchor positions.

python -m amikit.mesh.model FOLDER FOLDER/v1.pts.json FOLDER/model.glb
Only numeric anchors are imported. All yarn, eyes and embroidery are procedural.
"""

import argparse
import json
import struct
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from .export import yarnify
from .fabric import binding, drape_scarf, seam_binding
from .verify import audit, numbering

UNITS_PER_CM = 1.305


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def colour(code):
    srgb = np.frombuffer(bytes.fromhex(code.lstrip("#")), dtype=np.uint8) / 255
    return np.where(srgb < 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _yarn_maps():
    """Generate a seamless four-ply relief and fine helically wound fibres."""
    v, u = np.indices((192, 128), dtype=float)
    u /= 128
    v /= 192
    phase = 2 * np.pi * (4 * u - 5 * v + 0.032 * np.sin(2 * np.pi * (3 * u + v)))
    ply = (1 + np.cos(phase)) * 0.5
    groove = (1 - ply) ** 4
    filaments = np.sin(phase * 9 + 1.2 * np.sin(2 * np.pi * (u + v))) + 0.56 * np.cos(
        phase * 13
    )
    height = ply - 0.36 * groove + 0.018 * filaments
    # Periodic central differences avoid a lighting discontinuity at the seam.
    x, y = [np.roll(height, 1, axis=i) - np.roll(height, -1, axis=i) for i in (1, 0)]
    normal = unit(np.stack([x * 3.1, y * 3.1, np.ones_like(x)], -1))
    value = np.clip(254 - 65 * groove + 7 * filaments, 0, 255)
    for rgb in (normal * 127 + 128, np.repeat(value[..., None], 3, axis=2)):
        buf = BytesIO()
        Image.fromarray(np.rint(rgb).astype("uint8")).save(buf, format="PNG")
        yield buf.getvalue()


class Model:
    """Small glTF 2.0 writer. Keep garment pieces as independent, named nodes."""

    def __init__(self):
        self.binary = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "Fidelity crochet"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "materials": [
                {
                    "name": name,
                    "doubleSided": True,
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0,
                        "roughnessFactor": rough,
                    },
                }
                for name, rough in [("Yarn", 0.94), ("Polished eyes", 0.14)]
            ],
            "accessors": [],
            "bufferViews": [],
        }

        # Share one small pair of glTF textures across every yarn colour.
        self.doc.update(images=[], textures=[])
        for i, data in enumerate(_yarn_maps()):
            self.doc["bufferViews"].append(
                {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
            )
            self.binary.extend(data)
            self.binary.extend(bytes(-len(self.binary) % 4))
            self.doc["images"].append({"bufferView": i, "mimeType": "image/png"})
            self.doc["textures"].append({"source": i})
        yarn = self.doc["materials"][0]
        yarn["normalTexture"] = {"index": 0, "scale": 0.93}
        yarn["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 1}

    def add(self, array, kind, dtype):
        data = np.ascontiguousarray(array, dtype=dtype)
        if not np.isfinite(data).all():
            raise ValueError(f"Invalid {kind} array")
        views = self.doc["bufferViews"]
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(self.binary),
                "byteLength": data.nbytes,
                "target": 34963 if kind == "index" else 34962,
            }
        )
        self.binary.extend(data.tobytes())
        self.binary.extend(bytes(-len(self.binary) % 4))
        acc = {
            "bufferView": len(views) - 1,
            "count": len(data),
            "componentType": {"<f4": 5126, "<u4": 5125, "u1": 5121, "<u2": 5123}[dtype],
            "type": "SCALAR" if data.ndim == 1 else f"VEC{data.shape[1]}",
        }
        if kind == "POSITION":
            acc.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        if dtype in ("u1", "<u2") and kind != "index":
            acc["normalized"] = True
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def mesh(self, name, parts, material=0, group="toy"):
        vertices, normals, colors, faces = zip(*(g[:4] for g in parts))
        offsets = np.cumsum([0] + [len(p) for p in vertices[:-1]])
        indices = np.concatenate([f + i for f, i in zip(faces, offsets)]).ravel()
        rgba = np.c_[np.clip(np.vstack(colors), 0, 1), np.ones(sum(map(len, vertices)))]
        attrs = {
            "POSITION": self.add(
                np.vstack(vertices) / (100 * UNITS_PER_CM), "POSITION", "<f4"
            ),
            "NORMAL": self.add(np.vstack(normals), "NORMAL", "<f4"),
            "COLOR_0": self.add(np.rint(255 * rgba), "COLOR_0", "u1"),
        }
        if material == 0:
            uv = np.vstack(
                [g[4] if len(g) == 5 else np.zeros((len(g[0]), 2)) for g in parts]
            )
            attrs["TEXCOORD_0"] = self.add(np.rint(65535 * uv), "TEXCOORD_0", "<u2")
        primitive = {
            "attributes": attrs,
            "indices": self.add(indices, "index", "<u2" if len(rgba) < 65535 else "<u4"),
            "material": material,
        }
        index = len(self.doc["meshes"])
        self.doc["meshes"].append({"name": name, "primitives": [primitive]})
        self.doc["nodes"].append(
            {"name": name, "mesh": index, "extras": {"group": group}}
        )
        self.doc["scenes"][0]["nodes"].append(index)

    def write(self, path):
        self.doc["buffers"] = [{"byteLength": len(self.binary)}]
        data = json.dumps(self.doc, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 4)
        with Path(path).open("wb") as f:
            f.write(
                struct.pack(
                    "<4sIII4s",
                    b"glTF",
                    2,
                    28 + len(data) + len(self.binary),
                    len(data),
                    b"JSON",
                )
            )
            f.write(data)
            f.write(struct.pack("<I4s", len(self.binary), b"BIN\0"))
            f.write(self.binary)


def grid(points, normals, colours, seam=False):
    """Join rings along each strand, closing only around its circumference."""
    n, k, m, _ = points.shape
    ids = np.arange(n * k * m).reshape(n, k, m)[:, :-1]
    other = np.roll(ids, -1, axis=-1)
    if seam:
        ids, other = ids[:, :, :-1], other[:, :, :-1]
    tris = np.stack([ids, other, ids + m, other, other + m, ids + m], axis=-1)
    return tuple(a.reshape(-1, 3) for a in (points, normals, colours, tris))


def tubes(curves, outward, yarn, radius, sides=7, tuck=True):
    """Batched swept strands with a tapered, shaded return under the fabric."""
    t = np.linspace(0, 1, curves.shape[1])[None, :, None, None]
    tangent = unit(np.gradient(curves, axis=1))
    cross = np.cross(outward, tangent)
    perpendicular = np.eye(3)[np.argmin(abs(tangent), axis=2)]
    across = unit(
        np.where(
            np.linalg.norm(cross, axis=-1, keepdims=True) < 1e-6,
            np.cross(perpendicular, tangent),
            cross,
        )
    )
    up = np.cross(tangent, across)
    # Split the hidden bottom generator for texture continuity. Retaining
    # the same vertex budget also saves two triangles per cross section.
    a = np.linspace(-np.pi / 2, 3 * np.pi / 2, sides)[None, None, :, None]
    n = across[:, :, None, :] * np.cos(a) + up[:, :, None, :] * np.sin(a)
    fade = np.sin(t * np.pi) ** 0.5
    width = (0.8 + 0.2 * fade) if tuck else (0.12 + 0.88 * np.minimum(1, fade * 2))
    points = curves[:, :, None, :] + n * (radius * width)
    ao = (
        (0.63 + 0.37 * fade) * (0.84 + 0.16 * np.sin(a))
        if tuck
        else np.ones_like(fade + a)
    )
    # Parametrize along actual strand length, not the curve sample number.
    lengths = np.linalg.norm(np.diff(curves, axis=1), axis=-1)
    arc = np.c_[np.zeros(len(curves)), np.cumsum(lengths, axis=1)]
    v = arc / np.maximum(3 * np.pi * radius, arc[:, -1:] / 0.84)
    # Distinct starting phases prevent repeated highlights on adjacent posts.
    v += 0.16 * ((np.arange(len(curves)) * 0.61803399) % 1)[:, None]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, sides), v[:, :, None]), -1)
    return (*grid(points, n, ao * yarn[:, None, None, :], seam=True), uv.reshape(-1, 2))


def eye(center, radius, yarn):
    a = np.linspace(0.001, np.pi - 0.001, 22)[:, None]
    b = np.arange(32)[None, :] * (2 * np.pi / 32)
    n = np.stack(
        np.broadcast_arrays(np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)),
        axis=-1,
    )
    return grid(
        (center + radius * n)[None], n[None], np.broadcast_to(yarn, n.shape)[None]
    )


def safety_eye(center, radius, axis):
    """Rounded resin cap with a dark pupil, amber iris and a polished lens."""
    axis = unit(axis)
    right = unit(np.cross([0.0, 1.0, 0.0], axis))
    up = unit(np.cross(axis, right))
    basis = np.stack([right, up, axis])
    a = np.linspace(0.001, np.pi - 0.001, 60)[:, None]
    b = -np.arange(64)[None, :] * np.pi / 32
    x, y, z = np.broadcast_arrays(
        np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)
    )
    dome = np.stack([x, y, z * 0.76], axis=-1)
    normal = unit(np.stack([x, y, z / 0.76], axis=-1) @ basis)
    r = np.hypot(x, y)
    pupil = colour("#140e0d")
    warm = colour("#7d4925")
    edge = colour("#2c1610")
    iris = (np.clip((r - 0.59) * 35, 0, 1) * np.clip((0.93 - r) * 19, 0, 1) * (z > 0))[
        ..., None
    ]
    shade = 0.24 + 0.62 * np.maximum(0, -y) + 0.08 * np.cos(32 * b)
    col = (
        np.where((r < 0.70)[..., None], pupil, edge) * (1 - iris)
        + warm * iris * shade[..., None]
    )
    # Small white glints at the same position on both lenses.
    glint = np.exp(-((((x + 0.24) / 0.145) ** 2 + ((y - 0.32) / 0.14) ** 2) ** 2)) * (
        z > 0
    )
    col += glint[..., None] * (1 - col)
    return grid((center + radius * dome @ basis)[None], normal[None], col[None])


def resample(row, count, strip):
    """Interpolate neighbouring courses at the same fractional stitch number."""
    if strip:
        index = np.linspace(0, len(row) - 1, count)
    else:
        index = (np.arange(count) + 0.5) * len(row) / count - 0.5
    i = np.floor(index).astype(int)
    return row[i] + (index - i)[:, None] * (row[(i + 1) % len(row)] - row[i])


def frames(rows, strip, width):
    """Recover yarn directions and expand coincident magic-ring and increase anchors."""
    if strip:
        rows = [p[::-1] if j % 2 else p for j, p in enumerate(rows)]
    else:
        rows = [0.5 * p + 0.25 * (np.roll(p, -1, 0) + np.roll(p, 1, 0)) for p in rows]
        if len(rows) > 1 and np.ptp(rows[0], axis=0).max() < width * 0.2:
            next_ring = resample(rows[1], len(rows[0]), False)
            rows[0] += 0.52 * (next_ring - next_ring.mean(0))
    result = []
    for i, p in enumerate(rows):
        if len(rows) == 1:
            # Standalone magic ring of the small nose. Its centre is the
            # common anchor and its front is the face's tangent plane.
            angle = np.arange(len(p)) * 2 * np.pi / len(p)
            p = p.mean(0) + width * np.column_stack(
                [0.49 * np.cos(angle), 0.35 * np.sin(angle), np.full(len(p), 0.24)]
            )
            along = p - p.mean(0)
        else:
            prev = resample(rows[max(0, i - 1)], len(p), strip)
            after = resample(rows[min(i + 1, len(rows) - 1)], len(p), strip)
            along = after - prev
        across = (
            np.gradient(p, axis=0)
            if strip
            else 0.5 * (np.roll(p, -1, 0) - np.roll(p, 1, 0))
        )
        normal = unit(np.cross(across, along))
        if len(rows) == 1:
            normal[:] = (0, 0, 1)
        if strip and i % 2:
            p, across, along, normal = p[::-1], -across[::-1], along[::-1], normal[::-1]
        result.append((p, across, along, normal))
    if not strip and len(rows) > 1:
        direction = sum(np.sum(n * (p - p.mean(0))) for p, _, _, n in result)
        if direction < 0:
            result = [(p, a, b, -n) for p, a, b, n in result]
    return result


def yarn_geometry(frame, yarn, width, height, *, follow_rows=False):
    p, across, along, outward = (np.vstack(rows) for rows in zip(*frame))
    bad = np.linalg.norm(outward, axis=1) < 0.5
    outward[bad] = unit((p - p.mean(0))[bad])
    outward[np.linalg.norm(outward, axis=1) < 0.5] = (0, 0, 1)
    fallback = np.eye(3)[np.argmin(abs(outward), axis=1)]
    across = np.where(
        (np.linalg.norm(across, axis=1) < 1e-5)[:, None],
        np.cross(outward, fallback) * width,
        across,
    )
    dx = unit(across)
    dy = unit(np.cross(outward, dx))
    dy[(dy * along).sum(1) < 0] *= -1
    w = np.clip(np.linalg.norm(across, axis=1), 0.72 * width, 1.6 * width)[:, None]
    row_pitch = height
    if follow_rows:
        # A formed stitch spans the gap to adjacent rows. The central
        # difference in frames covers two rows except at the open edges.
        row_pitch = np.clip(
            abs(np.sum(dy * along, axis=1, keepdims=True)) / 2, height, 1.34 * height
        )
    x, y = dx * w, dy * row_pitch
    # An underpass fills the stitch core. Two bowed strands cross over it
    # and return beneath the raised chain at the next row.
    parts = []
    for side in (-1, 1):
        t = np.linspace(0, 1, 7)[None, :, None]
        arc = np.sin(np.pi * t)
        curve = (
            p[:, None, :]
            + x[:, None, :] * (side * (0.035 + 0.335 * t + 0.035 * arc))
            + y[:, None, :] * (t - 0.51)
            + outward[:, None, :] * width * (0.24 * arc - 0.06)
        )
        parts.append(tubes(curve, outward[:, None, :], yarn, 0.262 * width))
    t = np.linspace(-0.5, 0.5, 5)[None, :, None]
    chain = (
        p[:, None, :]
        + x[:, None, :] * t
        + y[:, None, :] * (0.46 - 0.06 * np.cos(np.pi * t))
        + outward[:, None, :] * width * 0.17 * np.cos(np.pi * t)
    )
    parts.append(tubes(chain, outward[:, None, :], yarn, 0.16 * width))
    core = p[:, None, :] + x[:, None, :] * t - outward[:, None, :] * 0.16 * width
    parts.append(tubes(core, outward[:, None, :], yarn * 0.68, 0.56 * height))
    return parts, (p, outward)


def anchors(folder, pts_file, plan, variant="full"):
    if (folder / (variant + ".yarnify.txt")).read_text(encoding="utf-8") != yarnify(
        plan
    ):
        raise ValueError("The editor export does not match this plan")
    coords = json.loads(Path(pts_file).read_text(encoding="utf-8"))
    audit(plan, coords)
    indices = numbering(plan)
    all_rows = {}
    for piece in plan["pieces"]:
        name = piece["name"]
        all_rows[name] = []
        for ids, row in zip(indices[name], piece["rows"]):
            # A turning chain consumes an index but does not make a new post.
            posts = ids[-len(row["colors"]) :]
            all_rows[name].append(
                np.array([coords[str(j)] for j in posts], dtype=float)
            )
    if not plan.get("eyes"):
        # A standalone scarf is already flat in the editor. The hat may
        # face down. Rotate the assembly rigidly around its local centre.
        cloud = np.vstack([np.vstack(rings) for rings in all_rows.values()])
        origin = (cloud.min(0) + cloud.max(0)) / 2
        axes = np.eye(3)
        if "Body" in all_rows:
            body = all_rows["Body"]
            up = unit(body[-1].mean(0) - body[0].mean(0))
            # The first stitch of each course is the back marker.
            ring = max(body, key=len)
            forward = unit(ring.mean(0) - (ring[0] + ring[-1]) * 0.5)
            right = unit(np.cross(up, forward))
            axes = np.stack([right, up, np.cross(right, up)], axis=1)
        if "Beret" in all_rows:
            hat = all_rows["Beret"]
            up = unit(hat[0].mean(0) - hat[-1].mean(0))
            helper = np.eye(3)[np.argmin(abs(up))]
            right = unit(np.cross(up, helper))
            axes = np.stack([right, up, np.cross(right, up)], axis=1)
        scale = plan["gauge"][0] / 0.5
        return {
            k: [(row - origin) @ axes * scale for row in rings]
            for k, rings in all_rows.items()
        }

    # Align the complete assembly by a single rigid transform. Some simulation
    # runs return the head upside down with respect to the world Y axis.
    body = all_rows["Body"]
    origin = np.vstack(body).mean(0)
    up = unit(body[-1].mean(0) - body[0].mean(0))
    ref = plan["eyes"]["refs"]
    eye_points = [all_rows[k][r - 1][s - 1] for k, r, s in ref]
    head = np.vstack(all_rows[ref[0][0]])
    forward = unit(np.mean(eye_points, 0) - head.mean(0))
    right = unit(np.cross(up, forward))
    axes = np.stack([right, up, np.cross(right, up)], axis=1)
    # Simulation anchors assume 5 mm wide stitches. Match verify.audit while
    # keeping tapestry yarn and purchased eyes at their actual physical size.
    gauge_scale = plan["gauge"][0] / 0.5
    return {
        k: [(row - origin) @ axes * gauge_scale for row in rows]
        for k, rows in all_rows.items()
    }


def neck_seam(model, plan, anchor, palette, width):
    """Whip stitches through the matching loops of the two open rims."""
    rims = {p["name"]: p["rows"][-1]["colors"] for p in plan["pieces"]}
    for seam in plan["joins"]:
        if seam["mode"] != "SEW" or seam.get("preview"):
            continue
        pairs = [(a, b) for a, b in seam["pairs"] if {a[0], b[0]} == {"Body", "Head"}]
        if not pairs:
            continue
        start, stop = (
            np.array([anchor[tuple(ref)][0] for ref in side]) for side in zip(*pairs)
        )
        radial = unit((start - start.mean(0)) + (stop - stop.mean(0)))
        t = np.linspace(0, 1, 9)[None, :, None]
        parts = []
        # One outer leg, then carry the thread inside to the next pair.
        for side in (0, 1):
            end = np.roll(stop, -1, axis=0) if side else stop
            offset = -0.28 if side else 0.16
            curve = start[:, None, :] * (1 - t) + end[:, None, :] * t
            curve += radial[:, None, :] * width * (offset * np.sin(np.pi * t) - 0.10)
            yarn = np.stack([palette[rims[p[side][0]][p[side][2] - 1]] for p in pairs])
            parts.append(tubes(curve, radial[:, None, :], yarn, width * 0.29))
        parts.append(
            seam_binding(
                start - 0.12 * width * radial,
                stop - 0.12 * width * radial,
                radial,
                [
                    np.stack([palette[rims[ref[0]][ref[2] - 1]] for ref in side])
                    for side in zip(*pairs)
                ],
            )
        )
        model.mesh("seam@Body-Head", parts)


def satin_pad(stroke, rows, ink, width):
    """Parallel embroidery passes follow the measured roll of a sole."""
    x, y, rx, ry = np.array(stroke["oval_cm"]) * UNITS_PER_CM
    count = stroke["passes"]
    u = np.linspace(-0.965, 0.965, count)[:, None]
    v = np.linspace(-1, 1, 21)[None, :]
    px, py = np.broadcast_arrays(x + rx * u, y + ry * v * np.sqrt(1 - u * u))
    face = np.vstack(rows)
    d2 = (px[:, :, None] - face[:, 0]) ** 2 + (py[:, :, None] - face[:, 1]) ** 2
    surface = (face[:, 2] - d2 / (3 * width)).max(axis=2)
    z = surface + width * (0.66 - 0.28 * v**10 + 0.15 * (1 - u * u) * (1 - v * v))
    return tubes(
        np.stack([px, py, z], axis=-1),
        np.array([0.0, 0.0, 1.0]),
        np.tile(ink, (count, 1)),
        rx * 1.15 / count,
        10,
    )


def satin_nose(plan, rows, ink, width):
    """Fan satin stitches from a soft triangular tip to the top edge."""
    count = plan["nose_wraps"]
    centre = np.vstack(rows).mean(0)
    x = np.linspace(-1.0, 1.0, count)[:, None]
    t = np.linspace(0.0, 1.0, 19)[None, :]
    w = plan["landmarks"]["nose_width"] * UNITS_PER_CM * 0.5
    h = plan["landmarks"]["nose_height"] * UNITS_PER_CM * 0.55
    dx = w * x * (0.34 + 0.65 * t + 0.23 * np.sin(t * np.pi))
    dy = h * (2 * t - 1 + 0.4 * x**2 * (1 - t) - 0.18 * x**2 * t)
    dz = width * (0.12 + 0.8 * np.sin(np.pi * t) ** 0.54 - 0.38 * x**2)
    curves = centre + np.stack([dx, dy, dz], axis=-1)
    return tubes(
        curves, np.array([0, 0, 1.0]), np.tile(ink, (count, 1)), w * 1.18 / count, 10
    )


def _thread_surface(face, d2, width):
    """Estimate the front of the yarn under a fine embroidered line.

    Restrict the support to nearby posts. A broad parabolic envelope pulls
    the stitches under a steep chin towards the distant tip of the nose.
    """
    radius = 0.63 * width
    near = d2 <= np.maximum(
        radius**2, d2.min(axis=1, keepdims=True) + (0.27 * width) ** 2
    )
    rim = np.sqrt(np.maximum(0, radius**2 - d2))
    candidates = np.where(near, face[:, 2] + rim, -np.inf)
    depth = candidates.max(axis=1)
    # Smooth post transitions without moving the shared ends of the arcs.
    depth[1:-1] = 0.25 * (depth[:-2] + 2 * depth[1:-1] + depth[2:])
    return depth


def generate(folder, pts_file, output_glb, *, form_to_mesh=False, variant="full"):
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8-sig"))
    if variant in ("toy", "wear"):
        from .api import subset

        plan = subset(plan, variant == "wear")
    elif variant != "full":
        raise ValueError("Unknown pattern variant")
    if form_to_mesh and variant != "full":
        raise ValueError("Blocking needs the assembled pattern")
    direct = form_to_mesh and plan.get("sections", {}).get("rays")
    lofted = form_to_mesh and plan.get("lofted")
    if lofted:
        from .core import validate
        from .ears import winding

        all_rows = {
            part["name"]: [np.asarray(r) * UNITS_PER_CM for r in part["surface_cm"]]
            for part in plan["pieces"]
        }
        report = {"stitches": validate(plan), "winding": winding(all_rows, plan)}
        (folder / "elastic.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
    elif direct:
        from .elastic import relax

        if variant != "full" or not form_to_mesh:
            raise ValueError("Direct contours require a fitted complete model")
        rings, report = relax(plan["pieces"][0], plan["gauge"])
        all_rows = {"Body": [r * UNITS_PER_CM for r in rings]}
        (folder / "elastic.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
    else:
        all_rows = anchors(folder, pts_file, plan, variant)
    if form_to_mesh and not direct and not lofted:
        from .forming import form

        all_rows, report = form(plan, all_rows, UNITS_PER_CM)
        if plan.get("panda_measurements"):
            from .panda_fit import fit as fit_panda

            fit_panda(plan, all_rows, UNITS_PER_CM)
        from .relief import block

        block(plan, all_rows, UNITS_PER_CM)
    width, height = np.array(plan["gauge"]) * UNITS_PER_CM
    if not lofted and "Scarf" in all_rows and "Body" in all_rows:
        all_rows["Scarf"] = drape_scarf(
            plan, all_rows, width, height, formed=form_to_mesh
        )
    if form_to_mesh:
        for piece in plan["pieces"]:
            if "cup_cm" in piece:
                from .ears import seat

                all_rows[piece["name"]] = seat(piece, all_rows, plan, UNITS_PER_CM)
                continue
            if "outer_cm" not in piece:
                continue
            ear = all_rows[piece["name"]]
            lo, hi = np.array(piece["outer_cm"]) * UNITS_PER_CM
            from .relief import cup

            cup(ear, lo, hi, width)
    if form_to_mesh and not direct and not lofted:
        from .ears import winding

        # Magic rings can arrive as one shared point. Expand their posts
        # using the winding of the next round before testing orientation.
        for piece in plan["pieces"]:
            rings = all_rows[piece["name"]]
            if (
                piece["kind"] != "strip"
                and len(rings) > 1
                and np.ptp(rings[0], axis=0).max() < 0.2 * width
            ):
                next_ring = resample(rings[1], len(rings[0]), False)
                rings[0] += 0.52 * (next_ring - next_ring.mean(0))
        from .contact import fit as fit_contacts

        report["arm_contacts"] = fit_contacts(plan, all_rows, UNITS_PER_CM)
        from .winding import repair_free

        repair_free(plan, all_rows)
        report["winding"] = winding(all_rows, plan)
        (folder / "forming.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
    palette = {k: colour(v) for k, v in plan["palette"].items()}
    model = Model()
    anchor = {}
    for piece in plan["pieces"]:
        name = piece["name"]
        rows = all_rows[name]
        frame = frames(rows, piece["kind"] == "strip", width)
        yarn = np.stack([palette[c] for row in piece["rows"] for c in row["colors"]])
        geometry, (p, n) = yarn_geometry(
            frame, yarn, width, height, follow_rows=form_to_mesh
        )
        geometry.append(
            binding(
                frame,
                yarn,
                width,
                strip=piece["kind"] == "strip",
                closed=piece["kind"] == "closed",
            )
        )
        if name == "Nose" and form_to_mesh and plan.get("nose_wraps"):
            geometry.append(satin_nose(plan, rows, palette["ink"], width))
        model.mesh(name, geometry, group=piece.get("group", "toy"))
        j = 0
        for r, row in enumerate(rows, 1):
            for s in range(1, len(row) + 1):
                anchor[name, r, s] = (p[j], n[j])
                j += 1
    neck_seam(model, plan, anchor, palette, width)
    for i, ref in enumerate((plan.get("eyes") or {}).get("refs", [])):
        p, n = anchor[tuple(ref)]
        radius = plan["eyes"]["mm"] * UNITS_PER_CM / 20
        if plan.get("landmarks", {}).get("eye_peaks_cm") or plan["eyes"].get("xy_cm"):
            axis = unit(0.46 * n + np.array([0.0, 0.0, 0.54]))
            seat = p + n * width * 0.32
            if form_to_mesh:
                m = plan["landmarks"] if not direct and not lofted else None
                # Between adjacent stitches the needle can move by up to
                # half a pitch. Keep the centre registered to its relief peak.
                xy = (
                    np.array(
                        [(-1 if i == 0 else 1) * m["eye_x"], m["eye_y"]]
                        if m
                        else plan["eyes"]["xy_cm"][i]
                    )
                    * UNITS_PER_CM
                )
                seat[:2] += np.clip(xy - seat[:2], -0.64 * width, 0.64 * width)
            lens = safety_eye(seat, radius, axis)
        else:
            lens = eye(p + n * width * 0.34, radius, palette["ink"])
        model.mesh(f"eye{i + 1}@{ref[0]}", [lens], 1)
    for i, stroke in enumerate(plan.get("embroidery", [])):
        refs = stroke["refs"]
        p, n = (np.array(v) for v in zip(*(anchor[tuple(ref)] for ref in refs)))
        feature = stroke.get("feature")
        if feature == "satin_pad" and form_to_mesh:
            pad = satin_pad(
                stroke, all_rows[refs[0][0]], palette[stroke["color"]], width
            )
            model.mesh(f"embroidery{i + 1}@{refs[0][0]}", [pad])
            continue
        if feature == "portrait_smile" and form_to_mesh:
            p[:, :2] = np.array(stroke["xy_cm"]) * UNITS_PER_CM
            n[:] = [0, 0, 1]
        if feature == "brow":
            # Needle entry is continuous between the posts given as guides.
            p[1, 0] = (p[0, 0] + p[2, 0]) * 0.5
            p[1, 1] = p[0, 1] + stroke["arch_cm"] * UNITS_PER_CM
            p[2, 1] = p[0, 1] - stroke["drop_cm"] * UNITS_PER_CM
        if feature in ("philtrum", "smile"):
            # A needle can pass through the ring centre or between stitches.
            # Locate the shared puncture on the local surface, including the
            # post on the other side of the midline on even courses.
            nm, row, s = refs[-1 if feature == "philtrum" else 2]
            edge = all_rows[nm][row - 1]
            middle = (
                edge.mean(0)
                if row == 1
                else edge[len(edge) // 2 - 1 : len(edge) // 2 + 1].mean(0)
            )
            if feature == "philtrum":
                p[-1] = middle
                p[0] = np.vstack(all_rows["Nose"]).mean(0)
                p[0, 1] -= width * 0.28
                n[:] = [0, 0, 1]
            else:
                p[2] = middle
                p[[0, 4], 1] = middle[1] + height * 0.5
                # Mark the low point halfway across each arc.
                p[[1, 3], 0] = (middle[0] + p[[0, 4], 0]) * 0.5
                p[[1, 3], 1] = middle[1] - height * 0.43
                n[:] = [0, 0, 1]
        t = np.linspace(0, len(p) - 1, 1 + 8 * (len(p) - 1))
        spline = CubicSpline(np.arange(len(p)), np.c_[p, n], bc_type="natural")(t)
        normals = unit(spline[:, 3:])
        lift = 0.51 - 0.23 * np.exp(-12 * np.minimum(t, t[-1] - t))
        if feature in ("philtrum", "smile"):
            lift = np.full_like(t, 0.59)
        curve = spline[:, :3] + normals * (width * lift[:, None])
        if feature in ("philtrum", "smile") or (
            feature in ("brow", "portrait_smile") and form_to_mesh
        ):
            # Lay embroidery against the undulating cheek surface. Interpolate
            # the depth of the face directly beneath each thread sample.
            face = np.vstack(all_rows[refs[0][0]])
            d2 = ((curve[:, None, :2] - face[None, :, :2]) ** 2).sum(axis=2)
            curve[:, 2] = np.max(face[:, 2] - d2 / (3 * width), axis=1) + 0.54 * width
            if feature == "portrait_smile":
                curve[:, 2] = _thread_surface(face, d2, width)
            if feature == "brow":
                # Sample the temple slope locally. A maximum over a wide area
                # would suspend the outer end in front of the rounded temple.
                delta = face[None, :, :2] - curve[:, None, :2]
                wt = np.exp(-d2 / (width * 0.95) ** 2) * (face[None, :, 2] > 0)
                basis = np.concatenate((np.ones_like(delta[:, :, :1]), delta), axis=2)
                system = basis.transpose(0, 2, 1) * wt[:, None, :]
                fit = np.linalg.solve(
                    system @ basis + 1e-7 * np.eye(3), (system @ face[:, 2])[:, :, None]
                )
                curve[:, 2] = fit[:, 0, 0] + width * (
                    0.53 - 0.30 * np.exp(-8 * np.minimum(t, t[-1] - t))
                )
            if feature == "philtrum":
                curve[:, 2] += np.maximum(0, p[0, 2] - curve[0, 2]) * np.exp(-4 * t)
        if refs[0][0] == "Seed" and form_to_mesh:
            # Needle passes should follow the changing seed circumference.
            # Include the intervening rows when an instruction skips one.
            rows = all_rows["Seed"]
            u = np.linspace(refs[0][1] - 1, refs[-1][1] - 1, len(t))
            ridge_points = []
            for j in range(len(rows)):
                angle = np.interp(
                    j,
                    [r - 1 for _, r, s in refs],
                    [(s - 1) / len(rows[r - 1]) for _, r, s in refs],
                )
                index = int(np.round(angle * len(rows[j]))) % len(rows[j])
                pt, direction = anchor["Seed", j + 1, index + 1]
                ridge_points.append(pt + direction * width * 0.44)
            curve = CubicSpline(
                np.arange(len(ridge_points)), ridge_points, bc_type="natural"
            )(u)
        thread = palette[stroke["color"]][None, :]
        geom = tubes(
            curve[None, :, :],
            normals[None, :, :],
            thread,
            width
            * (
                0.185
                if stroke["color"] == "cream"
                and refs[0][0].startswith(("Arm ", "Foot "))
                else 0.115
                if stroke["color"] == "cream"
                else 0.122
                if feature == "portrait_smile"
                else 0.076
            ),
            10,
            False,
        )
        model.mesh(f"embroidery{i + 1}@{refs[0][0]}", [geom])
    model.write(output_glb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("full", "toy", "wear"), default="full")
    parser.add_argument("folder", type=Path)
    parser.add_argument("pts_file", type=Path)
    parser.add_argument("output_glb", type=Path)
    generate(**vars(parser.parse_args()))
