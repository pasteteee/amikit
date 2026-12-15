"""Read segmented, vertex-painted GLB and fit crochet courses to its profile."""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


def load(config, size=None):
    # Old jobs contain absolute POSIX paths and shell fragments. Treat them
    # strictly as data and resolve only the input basenames next to the job.
    path = Path(config)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    size = float(cfg.get("size", 14) if size is None else size)
    if not 9 <= size <= 35:
        raise ValueError("Supported toy height is 9–35 cm")
    glb, labels = (path.with_name(Path(cfg[key]).name) for key in ("glb", "labels"))
    data = glb.read_bytes()
    magic, version, total, n, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected a binary glTF 2.0 model")
    meta = json.loads(data[20 : 20 + n])
    length, tag = struct.unpack_from("<I4s", data, 20 + n)
    if tag != b"BIN\0" or length != len(data) - 28 - n:
        raise ValueError("Expected one embedded binary buffer")
    if (
        len(meta["meshes"]) != 1
        or len(meta["meshes"][0]["primitives"]) != 1
        or any(
            set(node) & {"matrix", "rotation", "scale", "translation"}
            for node in meta["nodes"]
        )
    ):
        raise ValueError(
            "Bake transforms and export a single primitive before labelling"
        )
    attrs = meta["meshes"][0]["primitives"][0]["attributes"]

    def attr(key):
        a = meta["accessors"][attrs[key]]
        view = meta["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5126: "<f4"}[a["componentType"]])
        dim = {"VEC3": 3, "VEC4": 4}[a["type"]]
        stride = view.get("byteStride", dim * dtype.itemsize)
        offset = a.get("byteOffset", 0)
        if (
            "sparse" in a
            or view["buffer"] != 0
            or offset < 0
            or stride < dim * dtype.itemsize
            or offset + (a["count"] - 1) * stride + dim * dtype.itemsize
            > view["byteLength"]
        ):
            raise ValueError(f"Invalid buffer view for {key}")
        x = np.ndarray(
            (a["count"], dim),
            dtype,
            data,
            28 + n + view.get("byteOffset", 0) + offset,
            strides=(stride, dtype.itemsize),
        )[:, :3].astype(float)
        return x if dtype.kind == "f" else x / np.iinfo(dtype).max

    xyz, linear = attr("POSITION"), attr("COLOR_0")
    lab = np.load(labels, allow_pickle=False)
    if (
        lab.shape != (len(xyz),)
        or lab.dtype.kind not in "iu"
        or linear.shape != xyz.shape
        or not np.isfinite(xyz).all()
        or not np.isfinite(linear).all()
        or not np.ptp(xyz[:, 1])
        or not {1, 200, 201} <= set(np.unique(lab))
    ):
        raise ValueError("Check the vertex order, colour array and segmentation labels")
    xyz -= (xyz.min(0) + xyz.max(0)) / 2
    xyz *= size / np.ptp(xyz[:, 1])
    xyz[:, 1] += size / 2
    rgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
    )
    return xyz, np.clip(np.rint(255 * rgb), 0, 255).astype("uint8"), lab


def optimize(target, step=6, end=6):
    """Least-squares path with symmetric deltas, curvature and complexity costs."""
    states = {(6, 0): (0.0, [6])}
    for k, t in enumerate(target[1:], 1):
        new = {}
        for (prev, delta), (cost, path) in states.items():
            for d in range(-step, step + 1, 2):
                n = prev + d
                if (
                    n < 6
                    or n > prev * 2
                    or prev > n * 2
                    or abs(n - end) > (len(target) - 1 - k) * step
                ):
                    continue
                loss = (
                    cost
                    + (n - t) ** 2
                    + 0.11 * (d - delta) ** 2
                    + 0.75 * bool(d)
                    + 0.4 * bool(n % 6)
                )
                if (n, d) not in new or loss < new[n, d][0]:
                    new[n, d] = loss, path + [n]
        states = new
    if not states:
        raise ValueError("Insufficient courses for the requested closure")
    return min(states.values())[1]


def profile(xyz, labels, gauge, panda):
    """Use trimmed transverse spans to exclude whiskers and partial labels.

    The toy has an elliptic cross section. After stuffing the radius is
    approximated by the mean semi-axis. Follow arc length, including the
    nearly horizontal cap and base where a vertical row grid loses courses.
    """
    width, height = gauge
    size = np.ptp(xyz[:, 1])
    body = xyz[labels == 1]
    top = np.quantile(body[:, 1], 0.999)
    samples = []
    for y in np.linspace(0.02 * size, top - 0.012 * size, 80):
        band = body[np.abs(body[:, 1] - y) < 0.012 * size]
        if len(band) < 40:
            continue
        x, z = (
            np.diff(np.quantile(band[:, [0, 2]], [0.02, 0.98], axis=0), axis=0)[0] / 2
        )
        # Under the tilted cap, one half of the forehead is occluded.
        if panda and y > 0.70 * size:
            x = max(x, np.quantile(abs(band[:, 0]), 0.94))
        r = 0.64 * x + 0.36 * z
        if panda and y < 0.37 * size:
            # Exclude the curled striped tail fused to the back.
            r = min(r, z * 1.06)
        samples.append((y, r))
    y, radius = np.asarray(samples).T
    radius = gaussian_filter1d(radius, 1.5)
    middle = np.flatnonzero((y > 0.34 * size) & (y < 0.53 * size))
    neck = middle[np.argmin(radius[middle])]
    step = max(4, 2 * round(np.pi * height / width))
    seam = max(12, 2 * round(np.pi * radius[neck] / (width * 1.10)))

    def courses(ys, rs, end):
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(rs)))]
        # Calibration against the assembled pieces in the editor. Stuffing
        # stretches the meridian most on the one-piece, pear-shaped core.
        # Two open neck rims add a physical join in the simulator.
        # Calibrate from the discrepancy between the sum of their row
        # heights and the source height. The single core has no such join.
        stretch = (1.47 if ys[-1] > ys[0] else 1.32) if panda else 1.27
        count = max(
            round(arc[-1] / (height * stretch)) - int(end == 6),
            1 + (abs(end - 6) + step - 1) // step,
        )
        s = np.linspace(0, arc[-1], count + 1 + int(end == 6))[1 : count + 1]
        target = np.interp(s, arc, rs) * (2 * np.pi / width)
        # Do not shrink the seat, which is flattened against the table.
        expansion = np.interp(
            s / arc[-1], [0, 0.25, 0.60, 0.85, 1], [1, 1, 1.06, 1.05, 1]
        )
        ns = optimize(target / expansion, step, end)
        return {
            "y": np.interp(s, arc, ys).round(4).tolist(),
            "counts": ns,
            "target": target.round(2).tolist(),
        }

    if not panda:
        return [courses(np.r_[y[0] / 3, y, top], np.r_[0, radius, 0], 6)]
    return [
        courses(np.r_[y[0] / 3, y[: neck + 1]], np.r_[0, radius[: neck + 1]], seam),
        courses(
            np.r_[top, y[: neck - 1 : -1]], np.r_[0, radius[: neck - 1 : -1]], seam
        ),
    ]
