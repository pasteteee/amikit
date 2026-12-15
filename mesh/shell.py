"""Direct single-piece GLB compiler. Units in centimetres, Y up, +Z front."""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .core import paint, piece, validate
from .export import _nearest_color
from .surface import optimize


class BranchedSurface(ValueError):
    """A single circumferential chart cannot cover this cross section."""


def load(path, size):
    import trimesh

    if not 9 <= size <= 35:
        raise ValueError("Expected a height of 9–35 cm")
    with Path(path).open("rb") as file:
        header = file.read(20)
        if len(header) != 20 or header[:4] != b"glTF" or header[16:] != b"JSON":
            raise ValueError("Expected a binary GLB with embedded geometry")
        n = struct.unpack_from("<I", header, 12)[0]
        meta = json.loads(file.read(n))
        for item in meta.get("buffers", []) + meta.get("images", []):
            if item.get("uri") and not item["uri"].startswith("data:"):
                raise ValueError("Embed all images and buffers inside the GLB")
    mesh = trimesh.load_scene(
        path, file_type="glb", process=False, allow_remote=False
    ).to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Expected a triangle mesh")
    xyz = np.asarray(mesh.vertices, dtype=float).copy()
    if not np.isfinite(xyz).all() or min(np.ptp(xyz, axis=0)) <= 0:
        raise ValueError("Degenerate or non-finite mesh")
    xyz -= (xyz.min(0) + xyz.max(0)) / 2
    xyz *= size / np.ptp(xyz[:, 1])
    xyz[:, 1] += size / 2
    if max(np.ptp(xyz, axis=0)) > size * 3:
        raise ValueError("Orient the model upright along the Y axis")
    return xyz, mesh


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Slicer:
    """Cast rays into triangle-plane cuts, keeping UV seams and visible relief."""

    def __init__(self, xyz, mesh, n):
        self.mesh = mesh
        self.tri = xyz[mesh.faces]
        self.low = self.tri[:, :, 1].min(1)
        self.high = self.tri[:, :, 1].max(1)
        a = np.pi - (np.arange(n) * 2 * np.pi / n)
        self.rays = np.c_[np.sin(a), np.cos(a)]
        self.coverage = []
        self.multi = []
        self.uv = None
        visual = mesh.visual
        if visual.kind == "texture" and getattr(visual, "uv", None) is not None:
            mat = visual.material
            image = getattr(mat, "baseColorTexture", None)
            if image is None:
                image = getattr(mat, "image", None)
            if image is not None:
                self.tex = np.asarray(image.convert("RGB"))
                self.uv = np.asarray(visual.uv)
        if self.uv is None:
            self.vertex = (
                visual.to_color() if visual.kind == "texture" else visual
            ).vertex_colors[:, :3]

    def cut(self, y, *, categorical=False):
        f = np.flatnonzero((self.low <= y) & (self.high > y))
        if not len(f):
            raise ValueError("Empty section. Split disconnected parts before compiling")
        tri = self.tri[f]
        mask = tri[:, :, 1] <= y
        i, j = np.nonzero(mask != np.roll(mask, -1, axis=1))
        a, b = tri[i, j], tri[i, (j + 1) % 3]
        v = ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        seg = (a + (b - a) * v)[:, [0, 2]].reshape(-1, 2, 2)
        center = (seg.max((0, 1)) + seg.min((0, 1))) * 0.5
        start = seg[:, 0] - center
        diff = seg[:, 1] - seg[:, 0]
        picked = []
        frac = []
        rs = []
        multi = []
        for block in np.array_split(self.rays, max(1, len(self.rays) // 32)):
            d = block[:, None]
            det = _cross(d, diff)
            det = np.where(abs(det) > 1e-12, det, np.nan)
            t = _cross(start, d) / det
            distance = _cross(start, diff) / det
            good = (t >= -1.0e-7) & (t <= 1 + 1.0e-7) & (distance > 0)
            score = np.where(good, distance, -1.0)
            idx = score.argmax(1)
            row = np.arange(len(block))
            rs.extend(score[row, idx])
            picked.extend(idx)
            frac.extend(t[row, idx])
            multi.extend((good & (score < score[row, idx, None] - 0.03)).any(axis=1))
        r = np.array(rs)
        ok = np.flatnonzero(r > 0)
        self.coverage.append(len(ok) / len(r))
        self.multi.append(float(np.mean(multi)))
        if len(ok) < 0.89 * len(r):
            raise BranchedSurface(
                "Open or branched section. Split into pieces before compiling"
            )
        coords = self.uv if self.uv is not None else self.vertex.astype(float)
        faces = self.mesh.faces[f]
        e0, e1 = coords[faces[i, j]], coords[faces[i, (j + 1) % 3]]
        edge = (e0 + (e1 - e0) * v).reshape(len(f), 2, -1)[np.asarray(picked)[ok]]
        attrs = edge[:, 0] + (edge[:, 1] - edge[:, 0]) * np.array(frac)[ok, None]
        if self.uv is not None:
            h, w = self.tex.shape[:2]
            rgb = self.tex[
                ((1 - attrs[:, 1]) * h).astype(int) % h,
                (attrs[:, 0] * w).astype(int) % w,
            ]
        elif categorical:
            # Choose one vertex pigment from the intersected triangle.
            # Interpolating blue and cream in RGB can invent a pink stitch.
            ids = np.asarray(picked)[ok]
            u = np.asarray(frac)[ok, None]
            weights = np.eye(3)[j] * (1 - v) + np.eye(3)[(j + 1) % 3] * v
            lo, hi = weights.reshape(len(f), 2, 3)[ids].transpose(1, 0, 2)
            vid = ((1 - u) * lo + u * hi).argmax(axis=1)
            rgb = coords[faces[ids, vid]]
        else:
            rgb = attrs
        x = np.arange(len(r))
        radius = np.interp(x, ok, r[ok], period=len(r))
        col = np.column_stack([np.interp(x, ok, c, period=len(r)) for c in rgb.T])
        return center + self.rays * radius[:, None], col


def _palette(rgb):
    # Stable farthest-first seeding. Stop adding shades within a single yarn.
    data = np.asarray(rgb, float)
    centers = [np.median(data, axis=0)]
    for _ in range(5):
        dist = ((data[:, None] - centers) ** 2).sum(2).min(1)
        if np.percentile(dist, 99) < 44**2:
            break
        centers.append(data[dist.argmax()])
    for _ in range(10):
        indices = ((data[:, None] - centers) ** 2).sum(2).argmin(1)
        centers = np.array(
            [
                np.mean(data[indices == k], axis=0) if np.any(indices == k) else c
                for k, c in enumerate(centers)
            ]
        )
    palette = {
        f"y{k}": "#" + bytes(np.rint(c).clip(0, 255).astype("uint8")).hex()
        for k, c in enumerate(centers)
    }
    return palette, indices


def match(before, after):
    """Shortest path aligning actual parents and daughters around the contour."""
    m, n = len(before), len(after)
    if m == n:
        return ["sc"] * m
    inc = n > m
    small, large = (before, after) if inc else (after, before)
    extra = len(large) - len(small)
    table = {(0, False): (0.0, [])}
    cost = ((small[:, None] - large) ** 2).sum(2)
    for i in range(len(small)):
        next_table = {}
        for (used, last), (loss, ops) in table.items():
            k = i + used
            for change in (0, 1):
                count = used + change
                if count > extra or extra - count > len(small) - i - 1:
                    continue
                delta = cost[i, k] + (cost[i, k + 1] if change else 0)
                key = count, bool(change)
                value = (
                    loss
                    + float(delta)
                    + 0.18 * (last and change)
                    + 0.018 * (count - extra * (i + 1) / len(small)) ** 2
                )
                if key not in next_table or value < next_table[key][0]:
                    next_table[key] = (
                        value,
                        ops + [(("inc" if inc else "dec") if change else "sc")],
                    )
        table = next_table
    return min(table.values())[1]


def _forming_notes(plan, rings, cloud):
    """Turn fitted site measurements into actionable stuffing and pull landmarks."""

    def cm(x):
        return f"{x:.1f}".replace(".", ",")

    dims = np.array([np.ptp(r[:, [0, 2]], axis=0) for r in rings])
    width = plan["gauge"][0]
    peak = int(np.argmax(dims[:, 0]))
    stations = sorted({peak, *(int(f * len(rings)) for f in (0.23, 0.49, 0.72))})
    measures = " · ".join(
        f"р. {i + 1} — {cm(dims[i, 0])} × {cm(dims[i, 1])}" for i in stations
    )
    part = plan["pieces"][0]
    part["note"] += (
        " До закрытия проверьте ширину и глубину в сантиметрах. " + measures + "."
    )
    if dims[peak, 0] > 1.35 * dims[peak, 1]:
        part["note"] += (
            " Разложите наполнитель небольшими порциями по бокам. Сжимайте основу между ладонями спереди и сзади, контролируя глубину. Излишек наполнителя округлит сечение."
        )
    # Remove overall taper and ellipticity before finding periodic troughs.
    middle = cloud[len(cloud) // 3 : 2 * len(cloud) // 3]
    delta = middle - middle.mean(1, keepdims=True)
    radius = np.linalg.norm(delta, axis=2)
    signal = radius.mean(0)
    freq = np.fft.rfft(signal) / len(signal)
    wave = int(np.argmax(abs(freq[4:13]))) + 4
    if len(rings[peak]) < 4 * wave or abs(freq[wave]) * 4 < 0.57 * width:
        return
    if abs(freq[wave]) ** 2 < 0.58 * np.sum(abs(freq[4:]) ** 2):
        return
    phase = (np.pi - np.angle(freq[wave])) / (2 * np.pi)
    ring = rings[peak][:, [0, 2]]
    ring = ring - ring.mean(0)
    t = (0.5 - np.arctan2(ring[:, 0], ring[:, 1]) / (2 * np.pi)) % 1
    marks = [
        int(np.argmin(abs((t - (phase + j) / wave + 0.5) % 1 - 0.5))) + 1
        for j in range(wave)
    ]
    plan["grooves"] = {"row": peak + 1, "stitches": marks}
    plan["finish"].append(
        f"Чтобы сохранить {wave} продольных бороздок, отметьте на ряду {peak + 1} петли "
        + ", ".join(map(str, marks))
        + ". "
        + "Закрепите длинную нить снизу. Проведите её по поверхности через метку к макушке, верните иглу сквозь наполнитель к основанию. Слегка подтяните. Повторите для остальных меток, чередуя противоположные стороны. Сверьте ширину с выкройкой и спрячьте узел."
    )


def calibration(previous, path, size, gauge):
    """Damped correction from an actual measured editor run on this job."""
    import hashlib

    previous = Path(previous)
    plan = json.loads((previous / "plan.json").read_text(encoding="utf8"))
    report = json.loads((previous / "silhouette.json").read_text(encoding="utf8"))
    if (
        plan.get("source_sha256") != hashlib.sha256(Path(path).read_bytes()).hexdigest()
        or plan["size"] != size
        or plan["gauge"] != list(gauge)
    ):
        raise ValueError("Calibration requires the same GLB, size and gauge")
    base = plan.get("editor_expansion", [1.0, 1.0])
    src, actual = report["source"], report["model"]
    span = lambda x: x["width_cm"] + x["depth_cm"]
    return [
        float(np.clip(base[0] * (span(actual) / span(src)) ** 0.54, 0.84, 1.18)),
        float(
            np.clip(
                base[1] * (actual["height_cm"] / src["height_cm"]) ** 0.89, 0.82, 1.36
            )
        ),
    ]


def build(path, size, gauge, previous=None, *, portrait=None):
    import hashlib

    expansion = calibration(previous, path, size, gauge) if previous else [1.0, 1.0]
    w, h = gauge
    xyz, mesh = load(path, size)
    n = max(144, round(np.ptp(xyz, axis=0).max() * np.pi * 3 / w))
    slicer = Slicer(xyz, mesh, n)
    levels = np.linspace(0.015 * size, 0.985 * size, max(90, round(4 * size / h)))
    samples = [slicer.cut(y, categorical=bool(portrait)) for y in levels]
    if np.mean(slicer.multi) > 0.24:
        raise BranchedSurface(
            "Too many nested surfaces for one piece. Split along the branches"
        )
    xz = gaussian_filter1d(np.array([s[0] for s in samples]), 0.9, axis=1, mode="wrap")
    xz = gaussian_filter1d(xz, 0.78, axis=0)
    # Arc length along the wall includes both rounded caps. Radii alone
    # would discard side-to-side drift and asymmetry of the cut surface.
    caps = [np.repeat(p.mean(0, keepdims=True), n, axis=0) for p in (xz[0], xz[-1])]
    cloud = np.concatenate([[caps[0]], xz, [caps[1]]])
    ys = np.r_[0, levels, size]
    travel = np.sqrt((np.diff(cloud, axis=0) ** 2).sum(2) + np.diff(ys)[:, None] ** 2)
    arc = np.r_[0, np.cumsum(np.median(travel, axis=1))]
    lengths = np.linalg.norm(cloud - np.roll(cloud, 1, axis=1), axis=2).sum(1)
    step = max(4, 2 * round(np.pi * h / w))
    nr = max(
        5,
        round(arc[-1] / (h * expansion[1])) - 1,
        2 * int(np.ceil((lengths.max() / w - 6) / step)) + 1,
    )
    if nr > 240:
        raise ValueError("Surface too long for this gauge")
    pos = np.linspace(0, arc[-1], nr + 2)[1:-1]
    y = np.interp(pos, arc, ys)
    target = np.interp(pos, arc, lengths) / w
    counts = optimize(target / expansion[0], step, 6)
    plan = {
        "title": "Форма по модели",
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "editor_expansion": expansion,
        "size": size,
        "gauge": list(gauge),
        "pieces": [],
        "joins": [],
        "eyes": None,
        "embroidery": [],
        "bounds_cm": [xyz.min(0).tolist(), xyz.max(0).tolist()],
        "palette": {},
        "finish": [
            "Проверьте контур по выкройке в двух проекциях до стягивания последнего ряда."
        ],
        "sections": {
            "triangles": len(mesh.faces),
            "planes": len(samples),
            "rays": n,
            "coverage": round(float(np.mean(slicer.coverage)), 5),
            "overlap": round(float(np.mean(slicer.multi)), 5),
        },
    }
    body = piece(
        plan,
        "Body",
        "Основная деталь",
        counts,
        "y0",
        "closed",
        True,
        "Начните снизу. Закрепите маркер в первой петле со стороны спинки. При набивке сохраняйте форму сечения каждого ряда.",
    )
    body.update(
        y=y.round(5).tolist(), target_counts=target.round(2).tolist(), stuff_pct=80
    )
    colors = []
    rings = []
    for level, at, count in zip(y, pos, counts):
        k = np.searchsorted(arc, at)
        u = (at - arc[k - 1]) / (arc[k] - arc[k - 1])
        contour = (1 - u) * cloud[k - 1] + u * cloud[k]
        points = np.vstack([contour, contour[0]])
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        fraction = (np.arange(count) + 0.5) * dist[-1] / count
        x, z = (np.interp(fraction, dist, v) for v in points.T)
        rings.append(np.c_[x, np.full(count, level), z])
        nearest = int(np.argmin(abs(levels - level)))
        index = np.rint(np.interp(fraction, dist, np.arange(n + 1))).astype(int) % n
        colors.extend(samples[nearest][1][index])
    body["surface_cm"] = [r.round(5).tolist() for r in rings]
    if portrait and mesh.visual.kind == "vertex":
        pigments, populations = np.unique(
            mesh.visual.vertex_colors[:, :3], axis=0, return_counts=True
        )
        pigments = pigments[np.argsort(-populations)]
    else:
        pigments = []
    if 0 < len(pigments) <= 12:
        # Preserve small intentional areas, even below one percent (blush, beak).
        plan["palette"] = {
            f"y{i}": "#" + bytes(c).hex() for i, c in enumerate(pigments)
        }
        labels = ((np.asarray(colors, float)[:, None] - pigments) ** 2).sum(2).argmin(1)
    else:
        plan["palette"], labels = _palette(colors)

    def shade(value):
        red, green, blue = bytes.fromhex(value[1:])
        if blue > 1.35 * red and blue > green * 1.2:
            return "тёмно-синий" if blue < 155 else "синий"
        if green > blue * 1.25 and green > red:
            return "салатовый" if green > 180 else "зелёный"
        return _nearest_color(value)

    plan["color_names"] = {
        key: shade(value) + " " + str(i + 1)
        for i, (key, value) in enumerate(plan["palette"].items())
    }
    offset = 0
    for j, (r, row) in enumerate(zip(rings, body["rows"])):
        if j:
            row["ops"] = match(rings[j - 1], r)
        c = labels[offset : offset + len(r)]
        # Clean isolated colour noise without blurring a two-post motif.
        a, b = np.roll(c, 1), np.roll(c, -1)
        paint(row, ["y" + str(k) for k in np.where(a == b, a, c)])
        offset += len(r)
    if portrait:
        _features(plan, rings, portrait)
    _forming_notes(plan, rings, cloud)
    if previous:
        body["note"] += (
            " Число петель скорректировано по растяжению в редакторе. Сначала свяжите и набейте небольшой образец, чтобы проверить реальную плотность."
        )
    validate(plan)
    return plan


def _features(plan, rings, portrait):
    scale = plan["size"] / float(portrait["height_cm"])
    front = [
        (i, j, p)
        for i, r in enumerate(rings, 1)
        for j, p in enumerate(r, 1)
        if p[2] > 0
    ]
    coords = np.array([p[:2] for i, j, p in front])

    def closest(xy):
        i, j, _ = front[np.argmin(np.linalg.norm(coords - xy, axis=1))]
        return ["Body", i, j]

    eyes = portrait.get("eyes", [])
    if len(eyes) == 2:
        xy = np.array([[e["x"], e["y"]] for e in eyes]) * scale
        refs = list(map(closest, xy))
        if refs[0] != refs[1]:
            diameter = round(2.5 * scale * sum(e["width"] + e["height"] for e in eyes))
            plan["eyes"] = {"refs": refs, "mm": max(3, diameter), "xy_cm": xy.tolist()}
    smile = portrait.get("smile")
    if smile:
        path = np.array(smile["points"]) * scale
        picks = np.linspace(0, len(path) - 1, 5).round().astype(int)
        refs = []
        guides = []
        for pt in path[picks]:
            ref = closest(pt)
            if not refs or refs[-1] != ref:
                guides.append(pt.tolist())
                refs.append(ref)
        if len(refs) > 1:
            plan["palette"]["ink"] = smile["color"]
            plan["color_names"]["ink"] = "тёмная нить"
            plan["embroidery"].append(
                {
                    "refs": refs,
                    "color": "ink",
                    "feature": "portrait_smile",
                    "xy_cm": guides,
                    "ru": "Проложите улыбку по дуге стебельчатым швом, середину опустите на один ряд.",
                }
            )
    plan["portrait"] = {
        "depth_ratio": portrait["depth_ratio"],
        "height_cm": plan["size"],
    }
    plan["finish"].append(
        "Глубина оценена по виду спереди. Сверьте профиль при набивке и расправьте переходы цвета."
    )
