"""Map a registered cutout to yarn dyes without baking studio shadows into the mesh."""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage as nd
from scipy.cluster.vq import kmeans2, vq


def _features(rgb):
    # Brightness is less reliable than chroma at a fold.
    top = rgb.max(axis=-1, keepdims=True)
    return np.concatenate((rgb / (top + 26) * 175, top * 0.47), axis=-1)


def yarns(pixels):
    """Retain the lit side of each frequent dye, grouping dimmer samples by hue."""
    rgb = pixels.astype(np.float64)
    small = rgb[:: max(1, len(rgb) // 27000)]
    if not len(small):
        raise ValueError("No opaque yarn samples")
    if len(small) < 24 or len(np.unique(small[:64], axis=0)) < 24:
        colors, inverse = np.unique(rgb, axis=0, return_inverse=True)
        if len(colors) <= 10:
            return np.rint(colors).astype("uint8"), inverse.reshape(-1)
    desc = _features(small)
    centres, _ = kmeans2(desc, 24, iter=14, minit="++", seed=17)
    group = vq(desc, centres)[0]
    shades = []
    for k in np.argsort(-np.bincount(group)):
        region = small[group == k]
        if len(region) < 0.004 * len(small):
            continue
        c = np.median(region, axis=0)
        shades.append(c)
    # Coloured shadows are darker versions of the lit pigment; merge them
    # before quantizing the actual stitches, including the soles and ear lining.
    dyes = []
    for c in sorted(shades, key=lambda c: -c.max()):
        peak = c.max()
        if peak < 53:
            continue
        normalized = c / peak
        if any(
            (
                (
                    np.linalg.norm(normalized - ref / ref.max()) < 0.115
                    and peak > ref.max() * 0.60
                )
                or (
                    np.ptp(normalized) > 0.38
                    and np.ptp(ref / ref.max()) > 0.38
                    and np.linalg.norm(normalized - ref / ref.max()) < 0.27
                    and peak > ref.max() * 0.44
                )
            )
            for ref in dyes
        ):
            continue
        dyes.append(c)
    if not dyes:
        dyes.append(np.median(small, axis=0))
    if np.mean(small.max(1) < 54) > 0.002:
        dyes.append(np.array([35.0, 30.0, 30.0]))
    if len(dyes) > 10:
        nearest = vq(_features(small), _features(np.stack(dyes)))[0]
        keep = np.argsort(-np.bincount(nearest, minlength=len(dyes)))[:10]
        dyes = [dyes[i] for i in keep]
    dyes = np.array(dyes)

    # Match a dye with a bounded amount of shading. A black accent must not
    # leak into a normal shadow, and a coloured shadow must not become pink.
    def assign(px):
        result = []
        for chunk in np.array_split(px, max(1, len(px) // 20000)):
            gain = (chunk @ dyes.T) / (dyes * dyes).sum(1).clip(1)
            gain = np.clip(gain, 0.53, 1.13)
            diff = np.linalg.norm(chunk[:, None, :] - gain[:, :, None] * dyes, axis=2)
            result.append((diff + np.abs(1 - gain) * 21).argmin(1))
        return np.concatenate(result)

    return np.rint(dyes).astype("uint8"), assign(rgb)


def project_mesh(source, concept, output):
    from .shell import load

    _, mesh = load(Path(source), 16)
    xyz = np.asarray(mesh.vertices)
    with Image.open(concept) as image:
        a = np.asarray(image.convert("RGBA"))
    if a[:, :, 3].min() > 128:
        raise ValueError("Supply an RGBA cutout with a transparent background")
    mask = a[:, :, 3] > 128
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("The reference cutout is empty")
    y0, y1 = np.quantile(y, [0.0005, 0.9995])
    # Fit horizontal scale to the head. A faint studio shadow below the
    # sole must not shift markings on the face.
    v = (xyz - xyz.min(0)) / np.ptp(xyz[:, 1])
    head = v[:, 1] > 0.57
    head_x = x[y < y0 + 0.43 * (y1 - y0)]
    if not len(head_x):
        raise ValueError("Missing upper silhouette")
    hx = np.quantile(head_x, [0.001, 0.999])
    mid = np.mean(np.quantile(xyz[head, 0], [0.001, 0.999]))
    ratio = (hx[1] - hx[0]) / np.ptp(np.quantile(xyz[head, 0], [0.001, 0.999]))
    u = np.mean(hx) + (xyz[:, 0] - mid) * ratio
    w = y0 + (1 - v[:, 1]) * (y1 - y0)
    # A small amount of diffusion suppresses single-thread highlights.
    smooth = nd.gaussian_filter(a[:, :, :3].astype("f"), (3.4, 3.4, 0))
    inside = nd.binary_erosion(mask, iterations=max(1, round(0.011 * (y1 - y0))))
    nearest = nd.distance_transform_edt(
        ~inside, return_distances=False, return_indices=True
    )
    yx = nearest[
        :,
        np.rint(w).astype(int).clip(0, len(mask) - 1),
        np.rint(u).astype(int).clip(0, mask.shape[1] - 1),
    ]
    palette, idx = yarns(smooth[inside])
    dye = np.zeros(mask.shape, np.uint8)
    dye[inside] = idx
    # Remove spurious stitch-sized islands while preserving long borders.
    votes = np.stack(
        [
            nd.uniform_filter((dye == i).astype("f"), size=13)
            for i in range(len(palette))
        ]
    )
    dye = votes.argmax(0)
    label = dye[tuple(yx)]
    z = xyz[:, 2]
    bins = np.minimum((v[:, 1] * 80).astype(int), 79)
    split = np.array(
        [
            np.quantile(z[bins == i], 0.32) if (bins == i).any() else np.median(z)
            for i in range(80)
        ]
    )
    front = z > nd.gaussian_filter1d(split, 1.5)[bins]
    # Outer rear surfaces inherit yarn from the visible sides of the same
    # latitude. Do not duplicate eyes, bibs or the hanging scarf at the back.
    for low, high in ((0, 0.36), (0.36, 0.544), (0.544, 0.90), (0.90, 1.01)):
        band = (v[:, 1] >= low) & (v[:, 1] < high)
        if not band.any():
            continue
        outer = (
            band
            & front
            & (abs(xyz[:, 0] - mid) > np.quantile(abs(xyz[band, 0] - mid), 0.64))
        )
        if outer.sum():
            dominant = np.bincount(label[outer]).argmax()
            label[band & ~front] = dominant
    s = palette[label].astype(float) / 255
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.rint(
            255 * np.where(s < 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
        ).astype("uint8"),
    )
    mesh.export(Path(output))
    return palette.tolist()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".glb":
        parser.error("Choose a new GLB output path")
    try:
        project_mesh(args.mesh, args.cutout, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
