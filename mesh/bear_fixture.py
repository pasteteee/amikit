"""Synthetic teddy scan with one continuous shell and vertex colours. Units in cm."""

from pathlib import Path

import numpy as np
import trimesh

SEED = np.array([-7.013, -1.149, -5.037], dtype=np.float32)
STEP = 0.055
SHAPE = (263, 348, 219)
FUR = "#AF6A40"
SOLE = "#F8D6A2"
EAR = "#E89B7F"
INK = "#251820"
BLUSH = "#DF806B"


def field(x, y, z, colour=False):
    # Fold the two sides together only for evaluating the symmetric solids.
    ax = abs(x)

    def egg(x, y, z, rx, ry, rz):
        return (np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2) - 1) * min(
            rx, ry, rz
        )

    def union(p, q, k):
        return np.minimum(p, q) - np.maximum(0, k - abs(p - q)) ** 2 / (4 * k)

    belly = egg(x, y - 3.79, z + 0.37, 3.46, 3.92, 3.07)
    neck = egg(x, y - 7.51, z + 0.46, 2.05, 1.6, 1.81)
    shape = union(belly, neck, 0.32)
    head = egg(x, y - 11.34, z + 0.34, 4.32, 3.69, 3.48)
    # Mildly rounded cheeks and small sculpted snout.
    head = union(head, egg(ax - 1.91, y - 10.47, z - 1.58, 1.80, 1.43, 1.14), 0.38)
    shape = union(shape, head, 0.28)
    ear = egg(ax - 3.55, y - 14.08, z + 0.64, 1.69, 1.73, 0.92)
    bowl = egg(ax - 3.67, y - 14.18, z - 0.46, 1.19, 1.21, 0.56)
    ear = -union(-ear, bowl, 0.16)
    shape = union(shape, ear, 0.22)
    snout = egg(x, y - 10.29, z - 2.94, 1.63, 1.22, 1.07)
    shape = union(shape, snout, 0.22)
    nose = egg(x, y - 10.72, z - 3.90, 0.59, 0.405, 0.34)
    shape = union(shape, nose, 0.055)
    eye = egg(ax - 1.91, y - 11.58, z - 2.77, 0.41, 0.47, 0.37)
    shape = union(shape, eye, 0.055)
    # Oval hind paws with soles turned slightly upward.
    foot = egg(ax - 3.05, y - 1.60 - 0.045 * z, z - 1.40, 1.94, 1.91, 3.21)
    toe = egg(ax - 3.14, y - 1.91, z - 3.88, 1.69, 1.79, 1.04)
    leg = union(foot, toe, 0.35)
    shape = union(shape, leg, 0.21)
    # Shoulder to wrist runs down and forward, the wrist above the knee.
    dy = y - 5.28
    dz = z - 1.33
    arm = egg(
        ax - 2.97 + 0.10 * dy,
        0.755 * dy - 0.656 * dz,
        0.656 * dy + 0.755 * dz,
        1.16,
        2.60,
        1.15,
    )
    hand = egg(ax - 3.12, y - 4.11, z - 2.77, 1.17, 1.24, 1.15)
    arm = union(arm, hand, 0.31)
    shape = union(shape, arm, 0.30)
    base = -union(-shape, y, 0.23)  # a stable flat base, no floor plane
    if not colour:
        return base

    colors = np.full(x.shape, FUR, dtype="<U7")
    colors[
        (belly < 0.10) & (z > 0.3) & ((x / 2.01) ** 2 + ((y - 4.04) / 2.52) ** 2 < 1)
    ] = SOLE
    colors[
        (toe < 0.15)
        & (z > 4)
        & (((ax - 3.14) / 1.17) ** 2 + ((y - 1.9) / 1.24) ** 2 < 1)
    ] = SOLE
    colors[
        (ear < 0.15)
        & (z > -0.46)
        & (((ax - 3.67) / 1.1) ** 2 + ((y - 14.18) / 1.13) ** 2 < 1)
    ] = EAR
    colors[(z > 1.95) & (((ax - 2.63) / 0.59) ** 2 + ((y - 10.49) / 0.35) ** 2 < 1)] = (
        BLUSH
    )
    colors[(snout < 0.068) & (z > 2.65)] = SOLE
    colors[(eye < 0.037) | (nose < 0.038)] = INK
    colors[(z > 3.42) & ((ax < 0.06) & (y > 9.91) & (y < 10.5))] = INK
    smile = 9.90 - 0.18 * np.sin(4.2 * ax)
    colors[(z > 3.42) & (ax < 0.78) & (abs(y - smile) < 0.060)] = INK
    colors[
        (eye < 0.02)
        & (z > 2.91)
        & (
            ((x - np.sign(x) * 1.91 + 0.10) / 0.109) ** 2 + ((y - 11.72) / 0.11) ** 2
            < 1
        )
    ] = "#FFFFFF"
    return np.stack(
        [np.frombuffer(bytes.fromhex(c[1:]), dtype=np.uint8) for c in colors]
    )


def surface_nets(s):
    """A mixed cell gets one dual vertex at the centroid of its crossings."""
    mask = s < 0
    quads = []
    crossings = []
    for axis in range(3):
        change = np.diff(mask, axis=axis)
        p = np.array(np.nonzero(change)).T
        u, v, w = np.roll(np.eye(3, dtype=np.int32), -axis, axis=0)
        cells = p[:, None, :] + np.array([0 * v, -v, -v - w, -w])
        f = s[tuple(p.T)]
        t = f / (f - s[tuple((p + u).T)])
        crossings.append(p + u * t[:, None])
        # Winding of the dual face follows outward direction at the sign change.
        cells[f >= 0] = cells[f >= 0, ::-1]
        quads.append(np.ravel_multi_index(cells.transpose(2, 0, 1), s.shape))
    pts = np.concatenate(crossings)
    _, labels = np.unique(np.concatenate(quads).ravel(), return_inverse=True)
    faces = labels.reshape(-1, 4)
    xyz = np.stack([np.bincount(labels, np.repeat(a, 4)) for a in pts.T], axis=1)
    xyz /= np.bincount(labels)[:, None]
    xyz = xyz * STEP + SEED
    return xyz, np.concatenate([faces[:, [0, 1, 2]], faces[:, [2, 3, 0]]])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new path for the generated fixture")
    x, y, z = [
        SEED[i] + np.arange(s, dtype=np.float32) * STEP for i, s in enumerate(SHAPE)
    ]
    samples = np.empty(SHAPE, dtype=np.float32)
    for j in range(0, len(y), 12):
        samples[:, j : j + 12, :] = field(
            x[:, None, None], y[None, j : j + 12, None], z[None, None, :]
        )
    samples[abs(samples) < 1e-6] = 1e-6
    # Resolve ambiguous dual quads at deep limb creases. Only a few grid
    # nodes near zero need nudging to avoid a four-sided nonmanifold edge.
    for _ in range(5):
        changed = 0
        for axis in range(3):
            s = np.moveaxis(samples, axis, 0)
            sign = s < 0
            diag = (sign[:, :-1, :-1] == sign[:, 1:, 1:]) & (
                sign[:, :-1, 1:] == sign[:, 1:, :-1]
            )
            for i, j, k in np.argwhere(diag & (sign[:, :-1, 1:] != sign[:, :-1, :-1])):
                cell = s[i, j : j + 2, k : k + 2]
                idx = np.unravel_index(abs(cell).argmin(), cell.shape)
                cell[idx] *= -0.3
                changed += 1
        if not changed:
            break
    verts, faces = surface_nets(samples)
    colours = field(*verts.T, colour=True)
    # glTF stores COLOR_0 in linear RGB.
    linear = np.where(
        colours / 255 <= 0.04045,
        colours / 255 / 12.92,
        ((colours / 255 + 0.055) / 1.055) ** 2.4,
    )
    rgb = np.round(255 * linear).astype(np.uint8)
    mesh = trimesh.Trimesh(
        vertices=verts * 0.01, faces=faces, vertex_colors=rgb, process=False
    )
    print(mesh, mesh.bounds, mesh.is_volume, mesh.euler_number, mesh.body_count)
    print(mesh.is_watertight, mesh.is_winding_consistent, mesh.volume)

    if not mesh.is_volume:
        bad = mesh.edges_unique[np.bincount(mesh.edges_unique_inverse) != 2]
        print(verts[bad[:8]])
    assert mesh.is_volume and mesh.body_count == 1 and mesh.euler_number == 2
    mesh.export(args.output)
