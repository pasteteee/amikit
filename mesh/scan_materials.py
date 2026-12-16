"""Apply a compact, per-part yarn guide to a seated scan and re-export the pattern."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .core import paint


def apply(plan, guide, photo):
    """Keep geometry and stitch operations intact. Assign a material per stitch."""
    yarn = guide["yarn"]
    keys = list(yarn)
    palette = np.array(
        [list(bytes.fromhex(yarn[k][0].lstrip("#"))) for k in keys], float
    )
    if palette.shape != (len(keys), 3):
        raise ValueError("Expected six-digit yarn colours")
    ids = ["dye_" + k for k in keys]
    plan["palette"].update(
        {code: yarn[k][0] for code, k in zip(ids, keys, strict=True)}
    )
    plan.setdefault("color_names", {}).update(
        {code: yarn[k][1] for code, k in zip(ids, keys, strict=True)}
    )
    with Image.open(photo) as source:
        rgba = np.asarray(source.convert("RGBA"))
    rgb = rgba[:, :, :3].astype(float)
    mask = rgba[:, :, 3] > 128
    if mask.all():
        raise ValueError("Use the same transparent front cutout as for reconstruction")
    y, x = np.nonzero(mask)
    x0, x1 = np.quantile(x, [0.001, 0.999])
    y0, y1 = np.quantile(y, [0.001, 0.999])
    scale = (y1 - y0) / plan["size"]
    cx = (x0 + x1) / 2
    blur = gaussian_filter(rgb, (scale * 0.067, scale * 0.067, 0))

    def lookup(xyz, names):
        # Only compare to yarns allowed on the visible face of this piece.
        uv = [y1 - xyz[:, 1] * scale, cx + xyz[:, 0] * scale]
        observed = np.stack(
            [
                map_coordinates(p, uv, order=1, mode="nearest")
                for p in blur.transpose(2, 0, 1)
            ],
            axis=1,
        )
        options = np.array([keys.index(k) for k in names])
        refs = palette[options]
        brightness = np.clip(
            (observed @ refs.T) / np.maximum(1, (refs**2).sum(1)), 0.58, 1.20
        )
        error = np.linalg.norm(
            observed[:, None, :] - brightness[:, :, None] * refs, axis=2
        )
        error += np.abs(1 - brightness) * 25
        return options[error.argmin(1)]

    if "eye_centres" in guide:
        from .scan_face import _register

        head = next(p for p in plan["pieces"] if p["name"] == "Head")
        coords = np.asarray(guide["eye_centres"], float)
        if coords.shape != (2, 2) or not ((coords >= 0) & (coords <= 1)).all():
            raise ValueError("Expected two normalized eye centres")
        coords *= np.array([mask.shape[1], mask.shape[0]])
        targets = np.column_stack(
            ((coords[:, 0] - cx) / scale, (y1 - coords[:, 1]) / scale)
        )
        match = _register(head, lambda points: points[:, :2], targets, plan["gauge"])
        if not match or len(match[0]) != 2:
            raise ValueError("Eye centres outside head surface")
        plan["eyes"] = {
            "mm": guide.get("eye_mm", 10),
            "refs": match[0],
            "xy_cm": match[1],
        }
    regions = guide["parts"]
    for part in plan["pieces"]:
        name = part["name"]
        role = name.removesuffix(" L").removesuffix(" R")
        rule = regions.get(name, regions.get(role, regions["default"]))
        if isinstance(rule, str):
            rule = {"base": rule}
        base = keys.index(rule["base"])
        rows = part["surface_cm"]
        xyz = np.vstack(rows)
        idx = np.full(len(xyz), base)
        low, high = xyz.min(0), xyz.max(0)
        f = (xyz - low) / np.maximum(high - low, 0.001)
        u, v, z = f.T
        course = np.repeat(np.linspace(0, 1, len(rows)), list(map(len, rows)))
        if rule.get("sample"):
            sampled = lookup(xyz, [rule["base"], *rule["sample"]])
            face = (z > 0.54) & (v > 0.045) & (v < 0.965)
            if role == "Head":
                # Reflections and embroidery are not yarn changes.
                face &= (v > 0.11) & (abs(u - 0.5) < 0.455)
                if not rule.get("mask"):
                    for ex, ey in (plan.get("eyes") or {}).get("xy_cm", []):
                        r = plan["eyes"]["mm"] * 0.061
                        face &= np.hypot(xyz[:, 0] - ex, xyz[:, 1] - ey) > r
            idx[face] = sampled[face]
        if "cheeks" in rule:
            # The lower cheek boundary follows the relief across both sides.
            q = np.abs(u - 0.5) * 2
            area = (
                (z > 0.49)
                & (
                    v
                    < 0.39 - 0.14 * q * q + 0.075 * np.exp(-(((q - 0.42) / 0.22) ** 2))
                )
                & (v > 0.035)
            )
            idx[area] = keys.index(rule["cheeks"])
        if "lining" in rule:
            # Use the forward-facing arc of each course, even on tilted ears.
            offset = 0
            for j, row in enumerate(rows):
                count = len(row)
                rel = j / max(1, len(rows) - 1)
                front = np.argmax(np.asarray(row)[:, 2])
                delta = np.abs(np.arange(count) - front)
                span = 0.145 * np.sqrt(max(0, 1 - ((rel - 0.50) / 0.365) ** 2))
                take = np.minimum(delta, count - delta) < span * count
                idx[offset : offset + count][take] = keys.index(rule["lining"])
                offset += count
        if "end" in rule:
            color, limit = rule["end"]
            idx[course <= limit] = keys.index(color)
        if "bib" in rule:
            color, width, top, bottom = rule["bib"]
            t = (v - bottom) / (top - bottom)
            edge = width * np.sqrt(np.maximum(0, 1 - (2 * t - 1) ** 2))
            idx[(z > 0.60) & (abs(u - 0.5) < edge)] = keys.index(color)
        if "pad" in rule:
            color, limit = rule["pad"]
            idx[course <= limit] = keys.index(color)
            if "toes" in rule:
                toe = keys.index(rule["toes"])
                offset = 0
                for j, row in enumerate(rows):
                    if j <= 1:
                        idx[offset : offset + len(row)] = toe
                    if j == max(3, round((len(rows) - 1) * limit * 0.78)):
                        xx = np.asarray(row)[:, 0]
                        yy = np.asarray(row)[:, 1]
                        angle = np.arctan2(xx - np.mean(xx), yy - np.mean(yy))
                        for t in [-1.24, -0.42, 0.42, 1.24]:
                            k = np.argmin(abs(angle - t))
                            idx[offset + k] = toe
                            idx[offset + (k + 1) % len(row)] = toe
                    offset += len(row)
        offset = 0
        for j, row in enumerate(part["rows"]):
            count = len(row["colors"])
            labels = idx[offset : offset + count]
            if j == 0 or (part["kind"] == "strip" and j == 1):
                labels[:] = np.bincount(labels).argmax()
            paint(row, [ids[i] for i in labels])
            offset += count
    plan["scan"]["colour_source"] = "part-guide"
    return plan


def export(source, dest, guide, photo):
    from .api import write
    from .model import generate

    plan = json.loads((source / "plan.json").read_text("utf8"))
    data = json.loads(guide.read_text("utf-8-sig"))
    apply(plan, data, photo)
    write(plan, dest)
    generate(dest, None, dest / "formed.glb", form_to_mesh=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "dest", "guide", "photo"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        parser.error("Choose an empty output folder for the new pattern")
    export(args.source, args.dest, args.guide, args.photo)
