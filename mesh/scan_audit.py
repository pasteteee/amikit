"""Orthographic silhouette audit of a source GLB against the stitch centres.

Only the global bounding-box centre and uniform height scale are normalised.
The plan surface is the triangulated strip between successive rows, before
adding yarn thickness or simulating stuffing. No concept image is used.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .loft import proxy
from .shell import load

# Looking down from above makes depth errors visible. The rear silhouette
# would be just the horizontal reflection of the front silhouette.
VIEWS = (("front", 0, 1), ("side", 2, 1), ("top", 0, 2))
SHADES = ("#FFFFFF", "#E47746", "#378BB8", "#C7D7D5")
RESOLUTION = 640


def _geometry(path):
    # load applies scene node transforms, centres X/Z and puts min Y at 0.
    xyz, mesh = load(path, 10)
    xyz[:, 1] -= 5
    return xyz / 10, np.asarray(mesh.faces)


def _plan_geometry(plan):
    if not plan.get("pieces"):
        raise ValueError("No pieces to audit")
    for piece in plan["pieces"]:
        rows = piece.get("surface_cm", [])
        if len(rows) < 2 or len(rows) != len(piece["rows"]):
            raise ValueError(f"Missing surface rows for {piece['name']}")
        for points, row in zip(rows, piece["rows"], strict=True):
            if (
                np.shape(points) != (len(row["colors"]), 3)
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Invalid stitch positions for {piece['name']}")
    # Reuse the engine's exact ring zipper, alternating strip winding and
    # end caps. A GLB round trip also gives both inputs the same precision.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.glb"
        proxy(plan, path)
        return _geometry(path)


def _mask(geometry, axes, dims):
    xyz, faces = geometry
    width, height = map(int, dims)
    # Supersample before thresholding to reduce the bias from thick polygon
    # edges, especially where the two meshes have different triangle counts.
    coords = np.rint(xyz[:, axes] * [2 * RESOLUTION, -2 * RESOLUTION] + dims).astype(
        np.int32
    )
    img = Image.new("L", (2 * width, 2 * height))
    draw = ImageDraw.Draw(img)
    for start in range(0, len(faces), 8192):
        triangles = coords[faces[start : start + 8192]].reshape(-1, 6)
        for tri in triangles.tolist():
            draw.polygon(tri, fill=255)
    return np.asarray(img.resize((width, height), Image.Resampling.BOX)) >= 128


def _compare(source, rows):
    common = np.maximum(np.ptp(source[0], axis=0), np.ptp(rows[0], axis=0))
    views = {}
    for key, u, v in VIEWS:
        axes = [u, v]
        dims = np.ceil(common[axes] * RESOLUTION).astype(int) + 6
        a = _mask(source, axes, dims)
        b = _mask(rows, axes, dims)
        overlay = a.astype(np.uint8) + 2 * b
        counts = np.bincount(overlay.ravel(), minlength=4)
        union = int(counts[1:].sum())
        if not union:
            raise ValueError(f"Empty projection in {key} view")
        views[key] = (
            overlay,
            {
                "iou": round(int(counts[3]) / union, 6),
                "intersection_px": int(counts[3]),
                "only_source_px": int(counts[1]),
                "only_rows_px": int(counts[2]),
            },
        )
    return views


def _chart(views):
    for family in ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(family, 18)
            break
        except OSError:
            continue
    else:
        font = None
    ru = font is not None
    names = ("Спереди", "Сбоку", "Сверху") if ru else ("Front", "Side", "Top")
    labels = (
        ("Только GLB", "Только ряды", "Совпадение")
        if ru
        else ("GLB only", "Rows only", "Overlap")
    )
    title = (
        "Совпадение силуэтов GLB и поверхности рядов"
        if ru
        else "GLB and row silhouette overlap"
    )
    heading = ImageFont.truetype(family, 24) if ru else ImageFont.load_default(size=24)
    if not ru:
        font = ImageFont.load_default(size=18)
    canvas = Image.new("RGB", (1152, 518), SHADES[0])
    pen = ImageDraw.Draw(canvas)
    ink = "#193F42"
    pen.text((32, 20), title, font=heading, fill=ink)
    palette = np.array([list(bytes.fromhex(s[1:])) for s in SHADES], np.uint8)
    largest = max(max(im.shape) for im, _ in views.values())
    for i, (overlay, values) in enumerate(views.values()):
        cx = i * 384 + 192
        img = Image.fromarray(palette[overlay])
        size = tuple(max(1, round(x * 335 / largest)) for x in img.size)
        canvas.paste(
            img.resize(size, Image.Resampling.LANCZOS),
            (cx - size[0] // 2, 229 - size[1] // 2),
        )
        score = f"{values['iou']:.1%}"
        if ru:
            score = score.replace(".", ",")
        pen.text(
            (cx, 424), f"{names[i]}   {score}", anchor="mm", font=heading, fill=ink
        )
        x = 118 + i * 384
        pen.rounded_rectangle((x, 475, x + 18, 493), 4, fill=SHADES[i + 1])
        pen.text((x + 28, 483), labels[i], anchor="lm", font=font, fill=ink)
    return canvas


def audit(glb, plan_path, output):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8-sig"))
    source = _geometry(glb)
    rows = _plan_geometry(plan)
    views = _compare(source, rows)
    report = {
        "surface": "stitch_centres",
        "normalization": "bbox centre, uniform scale by Y extent",
        "pixels_per_height": RESOLUTION,
        "views": {key: values for key, (_, values) in views.items()},
    }
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    _chart(views).save(folder / "scan-audit.png")
    (folder / "scan-audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = audit(args.glb, args.plan, args.output)
    print(json.dumps({k: v["iou"] for k, v in result["views"].items()}))


if __name__ == "__main__":
    main()
