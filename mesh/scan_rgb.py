"""Transfer embedded GLB colours to the measured surfaces of a fused scan."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .core import paint
from .scan_face import _register


def _colours(mesh):
    visual = mesh.visual
    if not visual.defined:
        return None
    if visual.kind == "texture":
        mat = visual.material
        if getattr(visual, "uv", None) is None or (
            getattr(mat, "baseColorTexture", None) is None
            and getattr(mat, "image", None) is None
        ):
            return None
        texels = np.asarray(visual.to_color().vertex_colors)[:, :3]
        factor = getattr(mat, "baseColorFactor", None)
        if factor is None or np.all(factor[:3] == 255):
            return texels
        # PBR multiplies a display-encoded texture by a linear factor.
        t = texels.astype(float) / 255
        linear = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4) * (
            np.asarray(factor[:3]) / 255
        )
    else:
        # Trimesh exposes glTF COLOR_0 as normalized linear bytes.
        linear = np.asarray(visual.vertex_colors[:, :3], float) / 255
    srgb = np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return np.rint(255 * srgb).clip(0, 255).astype(np.uint8)


def _palette(rgb):
    # Pick frequently observed pigments before isolated texels. Keep small
    # high-contrast areas (nose, cheeks) even on a nearly monochrome animal.
    bins = (rgb.astype(int) // 16) @ np.array([256, 16, 1])
    counts = np.bincount(bins)
    # Keep separate, deliberately chosen swatches on vertex-painted meshes.
    # A pair of pastel shades can be similar yet label different features.
    if np.count_nonzero(counts) <= 10:
        keys = rgb.astype(np.int32) @ np.array([65536, 256, 1])
        _, index, freq = np.unique(keys, return_index=True, return_counts=True)
        if len(index) <= 10:
            return rgb[index[np.argsort(-freq)]]
    choices = []
    for k in np.argsort(-counts)[:96]:
        if counts[k] < max(1, len(rgb) * 0.0005):
            break
        shade = np.median(rgb[bins == k], axis=0)
        if choices and np.min(np.linalg.norm(np.asarray(choices) - shade, axis=1)) < 40:
            continue
        choices.append(shade)
        if len(choices) == 10:
            break
    if not choices:
        choices.append(np.median(rgb, axis=0))
    return np.asarray(choices, dtype=np.uint8)


def _eyes(plan, xyz, faces, mask):
    """Require a matched pair of compact, dark, connected frontal patches."""
    head = next((p for p in plan["pieces"] if p["name"] == "Head"), None)
    if not head or mask.sum() < 12:
        return None
    points = np.vstack(head["surface_cm"])
    w, h, _ = np.ptp(points, axis=0)
    cx, cy, cz = (points.min(0) + points.max(0)) * 0.5
    mask = mask & (xyz[:, 2] > cz) & (abs(xyz[:, 1] - cy) < 0.32 * h)
    n = int(mask.sum())
    if n < 12:
        return None
    triangles = faces[mask[faces].sum(1) >= 2]
    edges = np.vstack(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    edges = mask.cumsum()[edges[mask[edges].all(1)]] - 1
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    _, groups = connected_components(graph, directed=False)
    candidates = []
    for i in np.argsort(-np.bincount(groups))[:16]:
        blob = xyz[mask][groups == i]
        if len(blob) < 6:
            continue
        x, y, _ = (blob.max(0) + blob.min(0)) * 0.5
        dx, dy, _ = np.ptp(blob, axis=0)
        if (
            0.04 * w < dx < 0.21 * w
            and 0.64 * dx < dy < 1.65 * dx
            and 0.09 * w < abs(x - cx) < 0.4 * w
        ):
            candidates.append((x, y, (dx + dy) * 0.5))
    pairs = [
        (a, b)
        for a in candidates
        for b in candidates
        if a[0] < cx < b[0]
        and abs(a[0] + b[0] - 2 * cx) < 0.075 * w
        and abs(a[1] - b[1]) < 0.05 * h
        and min(a[2], b[2]) > 0.7 * max(a[2], b[2])
    ]
    if not pairs:
        return None
    eyes = max(pairs, key=lambda pair: pair[0][2] + pair[1][2])
    match = _register(head, lambda p: p[:, :2], [e[:2] for e in eyes], plan["gauge"])
    if not match or len(match[0]) != 2:
        return None
    plan["eyes"] = {
        "mm": max(1, round(5 * sum(e[2] for e in eyes))),
        "refs": match[0],
        "xy_cm": match[1],
    }
    hardware = np.zeros(len(xyz), bool)
    for x, y, d in eyes:
        hardware |= (xyz[:, 2] > cz) & (
            np.hypot(xyz[:, 0] - x, xyz[:, 1] - y) < 0.66 * d
        )
    return hardware


def _sample(part, samples, normals, pigment, pitch, count):
    from .model import frames

    rows = [np.asarray(row) for row in part["surface_cm"]]
    posts = np.vstack(rows)
    strip = part["kind"] == "strip"
    directions = np.vstack([basis[3] for basis in frames(rows, strip, pitch)])
    dist, idx = cKDTree(samples).query(posts, k=min(16, len(samples)))
    dist = dist.reshape(len(posts), -1)
    idx = idx.reshape(len(posts), -1)
    # Restrict a stitch to its own anatomical region and to agreeing
    # normals. A thin ear must never pick up the opposite lining.
    weight = np.exp(-((dist / (0.55 * pitch)) ** 2))
    if not strip:
        cosine = np.einsum("ijk,ik->ij", normals[idx], directions)
        weight *= np.maximum(0, cosine)
    weight[dist > 1.65 * pitch] = 0
    scores = np.zeros((len(posts), count))
    np.add.at(scores, (np.arange(len(posts))[:, None], pigment[idx]), weight)
    chosen = scores.argmax(axis=1)
    # Unobserved surfaces under a join inherit the dominant local yarn.
    chosen[scores.sum(1) < 1e-6] = np.bincount(pigment).argmax()
    return np.split(chosen, np.cumsum(list(map(len, rows)))[:-1])


def _trace_mouth(plan, muzzle, nose, xyz, pigment, dark):
    """Resolve sub-stitch marks before quantising the muzzle to yarn."""
    origin = np.median(nose, axis=0)
    lower = np.quantile(nose[:, 1], 0.03)
    width = np.ptp(nose[:, 0])
    pitch = plan["gauge"][0]
    if width < 0.6 * pitch:
        return False
    x, y, z = xyz.T
    mask = (
        (pigment == dark)
        & (y < lower)
        & (z > origin[2] - width)
        & (abs(x - origin[0]) < width)
    )
    if mask.sum() < 15 or mask.mean() > 0.18:
        return False
    a = x[mask] - origin[0]
    b = y[mask]
    floor = np.quantile(b, 0.02)
    if lower - floor < 0.72 * pitch:
        return False
    # At the smile junction the stem forks. Trace both sides by the
    # median height of the coloured vertices in narrow vertical bands.
    arcs = []
    for sign in [-1, 1]:
        side = sign * a
        end = np.quantile(side, 0.985)
        if end < 0.75 * pitch or end < 0.31 * width:
            return False
        path = []
        for u in np.linspace(0.19 * end, 0.95 * end, 5):
            strip = b[(abs(side - u) < 0.13 * end) & (b < lower - 0.27 * pitch)]
            if (
                len(strip) < 2
                or np.median(abs(strip - np.median(strip))) > 0.32 * pitch
            ):
                return False
            path.append([origin[0] + sign * u, np.median(strip)])
        arcs.append(path)
    junction = [origin[0], np.mean([p[0][1] for p in arcs])]
    if (
        lower - junction[1] < 0.38 * pitch
        or min(np.sum(abs(a) < 0.16 * pitch), np.sum(b > junction[1])) < 3
    ):
        return False
    strokes = []
    for path, note in [
        (
            [[origin[0], lower], junction],
            "Проведите нить от нижнего края носика к центру улыбки.",
        ),
        (
            [junction] + arcs[0],
            "Вышейте левую половину улыбки от центра через нижнюю точку к уголку.",
        ),
        (
            [junction] + arcs[1],
            "Вышейте правую половину улыбки от центра через нижнюю точку к уголку.",
        ),
    ]:
        match = _register(muzzle, lambda p: p[:, :2], path, plan["gauge"])
        if not match or len(match[0]) < 2:
            return False
        refs, xy = match
        strokes.append(
            {
                "feature": "portrait_smile",
                "color": f"scan{dark}",
                "refs": refs,
                "xy_cm": xy,
                "ru": note,
            }
        )
    plan.setdefault("embroidery", []).extend(strokes)
    return True


def apply(plan, xyz, mesh, labels):
    """Use embedded surface colour when present, keeping stitch geometry fixed."""
    rgb = _colours(mesh)
    if rgb is None:
        return False
    if rgb.shape != xyz.shape or labels.shape != (len(xyz),):
        raise ValueError("Scan colours, labels and vertices must be aligned")
    keys = {name: int(key) for key, name in plan["scan"]["vertex_labels"].items()}
    active = np.isin(
        labels, [keys[p["name"]] for p in plan["pieces"] if p["name"] in keys]
    )
    if not active.any():
        return False
    if "Head" in keys and not plan.get("eyes"):
        eyes = _eyes(
            plan, xyz, mesh.faces, (labels == keys["Head"]) & (rgb.max(1) < 75)
        )
        if eyes is not None:
            active &= ~((labels == keys["Head"]) & eyes)
    if not active.any():
        return False
    shades = _palette(rgb[active])
    pigment = cKDTree(shades).query(rgb)[1]
    names = [f"scan{i}" for i in range(len(shades))]
    plan["palette"].update(
        {
            key: "#" + bytes(shade).hex()
            for key, shade in zip(names, shades, strict=True)
        }
    )
    for part in plan["pieces"]:
        if part["name"] not in keys:
            continue
        mask = active & (labels == keys[part["name"]])
        if not mask.any():
            continue
        if part["name"] == "Muzzle" and "Nose" in keys:
            nose_mask = labels == keys["Nose"]
            if nose_mask.sum() > 20:
                dark = np.bincount(pigment[nose_mask]).argmax()
                if max(shades[dark]) < 108 and _trace_mouth(
                    plan, part, xyz[nose_mask], xyz[mask], pigment[mask], dark
                ):
                    mask &= pigment != dark
        yarns = _sample(
            part,
            xyz[mask],
            mesh.vertex_normals[mask],
            pigment[mask],
            max(plan["gauge"]),
            len(names),
        )
        for i, (row, yarn) in enumerate(zip(part["rows"], yarns, strict=True)):
            if i == 0 and part["kind"] != "strip":
                yarn[:] = np.bincount(yarn).argmax()
            paint(row, [names[j] for j in yarn])
    plan["scan"]["colour_source"] = mesh.visual.kind
    return True
