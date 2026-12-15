"""Register vertex paint and facial landmarks on the actual crochet courses."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import sculpt
from .core import paint


def _groups(points, size):
    if not len(points):
        return []
    # A sparse proximity graph separates the eyebrow from the eye. Collapse
    # coincident vertices from triangle seams before building the graph.
    points = np.unique(np.round(points / size, 4), axis=0) * size
    tree = cKDTree(points)
    count, labels = connected_components(
        tree.sparse_distance_matrix(tree, 0.0135 * size)
    )
    return [
        points[labels == j]
        for j in np.flatnonzero(np.bincount(labels, minlength=count) >= 7)
    ]


def register_face(m, xyz, rgb, lab, panda):
    """Use bilateral painted features when present. Keep concept-only details."""
    size = m["height"]
    x, y, z = xyz.T
    r, g, b = rgb.astype(float).T
    front = (lab == 1) & (y > 0.48 * size) & (z > 0.075 * size)
    if not panda:
        pink = front & (r > g * 1.25) & (b > g * 0.625)
        for_side = [xyz[pink & (x * s > 0) & (z > 0.168 * size)] for s in (-1, 1)]
        if min(map(len, for_side)) >= 15:
            m.update(
                cheek_x=round(
                    float(np.mean([abs(np.median(a[:, 0])) for a in for_side])), 3
                ),
                cheek_y=round(
                    float(np.mean([np.median(a[:, 1]) for a in for_side])), 3
                ),
                cheek_width=round(
                    float(
                        np.mean(
                            [
                                np.ptp(np.quantile(a[:, 0], [0.02, 0.98]))
                                for a in for_side
                            ]
                        )
                    ),
                    3,
                ),
            )
        return
    dark = front & (r < 115) & (g < 100) & (b < 90)
    groups = _groups(xyz[dark], size)
    eyes = []
    brows = []
    for s in (-1, 1):
        side = [a for a in groups if 0.055 * size < s * a[:, 0].mean() < 0.245 * size]
        if len(side) < 2:
            return
        eye, brow = sorted(
            sorted(side, key=len, reverse=True)[:2], key=lambda a: a[:, 1].mean()
        )
        if not 0.02 * size < brow[:, 1].mean() - eye[:, 1].mean() < 0.13 * size:
            return
        eyes.append(eye)
        brows.append(brow)

    def position(parts):
        return np.mean([np.abs(a.mean(0)) for a in parts], axis=0)

    ex, ey, _ = position(eyes)
    bx, by, _ = position(brows)
    diameter = np.mean([np.sqrt(np.prod(np.ptp(a[:, :2], axis=0))) for a in eyes])
    snout = xyz[front & (abs(x) < 0.08 * size) & (y < ey)]
    if not len(snout):
        return
    apex = np.median(snout[snout[:, 2] >= np.quantile(snout[:, 2], 0.98), 1])
    if not 0.025 * size < ey - apex < 0.18 * size:
        return
    data = {
        "eye_x": ex,
        "eye_y": ey,
        "brow_x": bx,
        "brow_y": by,
        "brow_width": np.mean([np.ptp(a[:, 0]) for a in brows]),
        "brow_arch": 0.018 * size,
        "brow_drop": 0.024 * size,
        "nose_y": apex + 0.024 * size,
        "smile_y": apex - 0.026 * size,
        "cheek_y": (ey + apex) / 2,
    }
    if m.get("source") == "concept+mesh":
        m["portrait_eye_mm"] = m["eye_mm"]
        m["portrait_brow_offset"] = round(m["brow_y"] - m["eye_y"], 3)
    m.update({k: round(float(v), 3) for k, v in data.items()})
    m.update(
        eye_mm=max(4, round(10 * diameter)), face_registration="paired vertex clusters"
    )


def _vote(tree, values, ring, height):
    # Nine quadrature samples per stitch, with a local neighbourhood at each
    # sample. Do not transfer paint from the accessories or a nearby limb.
    tangent = (np.roll(ring, -1, 0) - np.roll(ring, 1, 0)) * 0.5
    points = np.stack(
        [
            ring + a * tangent + [0, b * height, 0]
            for a in (-0.32, 0, 0.32)
            for b in (-0.32, 0, 0.32)
        ],
        axis=1,
    )
    ids = tree.query(points, k=min(7, len(values)))[1]
    return values[ids].reshape(len(ring), -1).mean(axis=1)


def _course(row, score):
    # Optimise whole operations. Resolve near-ties with the neighbours on
    # either side, and suppress single noisy posts in a solid area.
    score = score * 0.78 + 0.11 * (np.roll(score, 1) + np.roll(score, -1))
    colors = []
    for op in row["ops"]:
        n = 1 + int(op == "inc")
        colors.extend(
            ["cream" if score[len(colors) : len(colors) + n].mean() >= 0.5 else "fur"]
            * n
        )
    return colors


def apply(plan, xyz, rgb, lab, panda):
    size = plan["size"]
    body = lab == 1
    r, g, b = rgb.astype(float).T
    light = (g > 0.81 * r) & (b > 0.64 * r) & (r > 150)
    fur = body & ~light & (r > 120) & (b < 0.63 * g)
    if (body & light).sum() < 30 or fur.sum() < 30:
        return

    def yarn(name, mask):
        if mask.sum() >= 15:
            plan["palette"][name] = "#" + "{:02x}{:02x}{:02x}".format(
                *tuple(np.rint(np.median(rgb[mask], axis=0)).astype(int))
            )

    yarn("cream", body & light)
    yarn("fur", fur)
    if panda:
        yarn("dark", body & (r < 115))
        yarn("berry", lab == 200)
        yarn("calyx", lab == 201)
        for piece in plan["pieces"]:
            if piece["name"] == "Beret":
                for row in piece["rows"]:
                    row["colors"] = [
                        "cream" if c == "pip" else c for c in row["colors"]
                    ]
        plan["palette"].pop("pip", None)
    else:
        yarn("blush", body & (r > g * 1.25) & (b > 0.625 * g) & ~light)
        yarn("mint", lab == 200)
        yarn("husk", lab == 201)
    mask = body.copy()
    # The dark eye and brow marks sit on top of the cream mask. Peach
    # patches are restored as paired runs below, after surface sampling.
    ground = light | (
        (r < 115) & (xyz[:, 1] > 0.48 * size)
        if panda
        else (b > 0.625 * g) & (r > g * 1.25)
    )
    tree = cKDTree(xyz[mask])
    values = ground[mask]
    for part in plan["pieces"]:
        name = part["name"]
        if name not in ("Head", "Body"):
            continue
        rings = [np.asarray(a) for a in part["surface_cm"]]
        for j, (ring, row) in enumerate(zip(rings, part["rows"], strict=True)):
            if not j:
                continue
            score = _vote(tree, values, ring, plan["gauge"][1])
            y = ring[0, 1] / size
            # Reject unrelated paint on the inside of ear sockets and cap.
            score[ring[:, 2] < -0.02 * size] = 0
            if not panda and y > 0.754:
                score[:] = 0
            if y < (0.40 if panda else 0.51):
                # One central bib. Bridge occlusion under the seed; reject
                # white triangles at the feet and on the underside.
                x, _, z = ring.T
                good = (
                    (score > 0.43)
                    & (z > 0)
                    & (abs(x) < size * (0.13 if panda else 0.225))
                )
                edge = np.where(good, abs(x), 0)
                if y < (0.125 if panda else 0.045):
                    edge[:] = 0
                reach = np.mean([edge[s * x > 0].max(initial=0) for s in (-1, 1)])
                score = (
                    (abs(x - x.mean()) < reach + 0.32 * plan["gauge"][0])
                    & (z > 0)
                    & (reach > 0)
                ).astype(float)
            else:
                # These seated designs have bilateral markings. Pool reflected
                # evidence when it agrees, without erasing strong asymmetry.
                score = 0.74 * score + 0.26 * score[::-1]
            paint(row, _course(row, score))
        if not panda:
            sculpt.blush(part, rings, plan["landmarks"], plan["gauge"])
    plan["color_transfer"] = {
        "method": "surface neighbourhood",
        "samples_per_post": 9,
        "body_vertices": int(body.sum()),
    }
