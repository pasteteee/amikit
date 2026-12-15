"""Transfer the front view's fox markings to stitches on a registered 3D scan."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .core import paint


def _zones(image_path):
    """Separate yarn colours after averaging across individual stitch shadows."""
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGBA"), dtype=float)
    alpha = image[:, :, 3] / 255
    y = np.flatnonzero((alpha > 0.5).any(axis=1))
    if not len(y):
        return {}
    scale = max(1, (y[-1] - y[0]) / 320)
    mass = ndi.gaussian_filter(alpha, scale)
    r, g, b = [
        ndi.gaussian_filter(channel * alpha, scale) / np.maximum(mass, 0.01)
        for channel in image[:, :, :3].transpose(2, 0, 1)
    ]
    # Ignore the pale fringe that may survive background removal.
    inside = ndi.binary_erosion(mass > 0.6, iterations=round(3 * scale))
    blush = (r > 195) & (r > g * 1.3) & (b > 0.51 * r) & (b > 0.79 * g)
    masks = {
        "cream": ((b > 0.59 * r) & (g > 0.69 * r) & (r > 145) & (r >= b)) | blush,
        "blush": blush,
        "dark": (r < 133) & (r > 1.24 * g) & (b > 0.34 * g),
        "yellow": (r > 170) & (g > 150) & (g > 0.75 * r) & (b < 0.67 * g) & (r > g),
    }
    zones = {}
    for name, mask in masks.items():
        mask = ndi.binary_closing(mask & inside, iterations=round(1.5 * scale))
        labels, _ = ndi.label(mask)
        sizes = np.bincount(labels.ravel())
        keep = sizes >= 15 * scale**2
        keep[0] = False
        cleaned = keep[labels]
        if name == "cream":
            # Eye beads, brows and embroidery interrupt the yarn behind them.
            cleaned = ndi.binary_fill_holes(cleaned)
        zones[name] = ndi.label(cleaned)[0]
    return zones


def _sample(zone, uv, single=False):
    """Sample at stitch centres. An adjacent patch must not cross a seam."""
    x, y = np.rint(uv).astype(int).T
    h, w = zone.shape
    hit = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ids = np.zeros(len(uv), dtype=int)
    ids[hit] = zone[y[hit], x[hit]]
    if single and ids.any():
        return ids == (1 + np.bincount(ids)[1:].argmax())
    return ids > 0


def _stripes(part, uv, zone):
    """Quantise the measured stripe centres to whole turning rows."""
    rows = part["rows"]
    centres = np.array([p.mean(0) for p in uv])
    selected = set()
    for box in ndi.find_objects(zone):
        if box is None:
            continue
        sy, sx = box
        cx, cy = (sx.start + sx.stop) / 2, (sy.start + sy.stop) / 2
        j = int(np.argmin(abs(centres[:, 1] - cy)))
        width = np.ptp(uv[j][:, 0])
        if abs(cx - centres[j, 0]) > 0.8 * width:
            continue
        if not (centres[:, 1].min() <= cy <= centres[:, 1].max()):
            continue
        selected.add(j)
    if selected:
        for i, row in enumerate(rows):
            paint(row, ["yellow" if i in selected else "teal"] * len(row["colors"]))


def _paint_part(part, zones, project):
    name = part["name"].split()[0]
    rings = [np.asarray(ring) for ring in part["surface_cm"]]
    split = np.cumsum([len(ring) for ring in rings])[:-1]
    uv = np.asarray(project(np.vstack(rings)), float)
    if name == "Scarf":
        _stripes(part, np.split(uv, split), zones["yellow"])
        return
    cream = _sample(zones["cream"], uv, single=True)
    if name == "Body":
        # Recover the portion of the centred bib hidden by a scarf end.
        reflected = uv.copy()
        reflected[:, 0] = uv[:, 0].min() + uv[:, 0].max() - uv[:, 0]
        mirror = _sample(zones["cream"], np.vstack([uv, reflected]), single=True)
        cream |= mirror[len(uv) :]
    dark = _sample(zones["dark"], uv)
    blush = _sample(zones["blush"], uv)
    votes = np.split(np.column_stack([cream, dark, blush]), split)
    dark_rows = set()
    if name in ("Ear", "Arm"):
        # Continue a cap around the tip. Do not copy surface marks onto backs.
        fractions = np.array([v[:, 1].mean() for v in votes])
        # A forepaw points at the camera. Foreshortening puts its brown
        # pad over much of the upper arm, even at the shoulder seam.
        threshold = 0.78 if name == "Arm" else 0.35
        cap = np.flatnonzero(fractions > threshold)
        if len(cap):
            height = [r[:, 1].mean() for r in rings]
            first = height[0] > height[-1] if name == "Ear" else height[0] < height[-1]
            # Ignore unrelated shadows at the shoulder and ear root.
            group = np.split(cap, np.flatnonzero(np.diff(cap) > 2) + 1)
            if first:
                dark_rows = set(range(group[0][-1] + 1))
            else:
                dark_rows = set(range(group[-1][0], len(rings)))
    if name == "Foot":
        # The sole is a disc. Its concentric rounds project onto the rear
        # rounds as well, so stop reading it at the widest section.
        width = [np.ptp(r[:, 0]) + np.ptp(r[:, 1]) for r in rings]
        edge = int(np.argmax(width))
        tip = int(np.argmax([r[:, 2].mean() for r in rings]))
        front = set(range(min(tip, edge), max(tip, edge) + 1))
    for i, (row, ring, vote) in enumerate(zip(part["rows"], rings, votes, strict=True)):
        light, brown, pink = vote.T
        colors = np.array(row["colors"], dtype=object)
        if i in dark_rows:
            colors[:] = "dark"
        elif name == "Foot":
            if i in front and light.mean() > 0.55:
                colors[:] = "cream"
            elif i in front and (brown | light).mean() > 0.45:
                colors[:] = "dark"
        elif name in ("Head", "Body", "Ear"):
            visible = ring[:, 2] > np.median(ring[:, 2])
            # Avoid isolated one-stitch gaps in a continuous ear lining.
            if name == "Ear":
                light = light | (np.roll(light, 1) & np.roll(light, -1))
            colors[visible & light] = "cream"
            if name == "Head":
                colors[visible & pink] = "blush"
        if i == 0:
            colors[:] = max(dict.fromkeys(colors), key=colors.tolist().count)
        paint(row, colors.tolist())

    if name == "Head":
        # Continue a broad lower mask under the jaw where the front
        # photograph is occluded by the top edge of the scarf.
        rows = part["rows"]
        broad = [
            i
            for i, row in enumerate(rows)
            if row["colors"].count("cream") > 0.28 * len(row["colors"])
        ]
        if broad and broad[0] > 1 and rings[0][:, 1].mean() < rings[-1][:, 1].mean():
            start = broad[0]
            for i in range(max(1, start - 4), start):
                if "blush" in rows[i]["colors"]:
                    continue
                z = rings[i][:, 2]
                front = z > np.median(z) + 0.11 * np.ptp(z)
                paint(rows[i], np.where(front, "cream", rows[i]["colors"]).tolist())


def apply(plan, image_path, project):
    """Paint only the projected fox pieces. Preserve off-camera design colours."""
    if not image_path:
        return
    zones = _zones(image_path)
    if not zones:
        return
    for part in plan["pieces"]:
        role = part["name"].split()[0]
        if (
            role in {"Head", "Body", "Ear", "Arm", "Foot"}
            or part["name"] == "Scarf End"
        ):
            _paint_part(part, zones, project)
