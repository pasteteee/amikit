"""Overlay sheet of a part map: per view the picture and the coloured parts with labels, then the part tree and
the checks. `python -m amikit.partmap.viz <partmap_dir> [out.png]`"""
from __future__ import annotations

import colorsys
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .format import load
from .segment import read_view

TILE = 512


def _font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _palette(n):
    return [tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.618) % 1, 0.75, 0.95)) for i in range(n)]


def sheet(root, out=None) -> Path:
    pm = load(root)
    out = Path(out or Path(root) / "sheet.png")
    ids = [p["id"] for p in pm.parts]
    pal = _palette(len(ids))
    f, fs = _font(15), _font(13)
    tiles = []
    for v in pm.views:
        img = read_view(v["image"])[0]
        lab, _ = pm.label_image(v["id"])
        col = np.array([(0, 0, 0)] + pal, np.float32)[lab]
        ov = np.where(lab[..., None] > 0, img * 0.35 + col * 0.65, img * 0.6 + 255 * 0.4).astype(np.uint8)
        # outlines between parts
        edge = np.zeros(lab.shape, bool)
        edge[:-1] |= lab[:-1] != lab[1:]
        edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        ov[edge] = (40, 30, 30)
        s = TILE / max(img.shape[:2])
        a = Image.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s)))
        b = Image.fromarray(ov).resize(a.size)
        d = ImageDraw.Draw(b)
        for i, pid in enumerate(ids):
            pv = pm.part(pid)["views"].get(v["id"], {})
            lm = pv.get("landmarks", {})
            if "c" not in lm:
                continue
            x, y = lm["c"][0] * s, lm["c"][1] * s
            for k in ("base_c", "tip"):
                if k in lm:
                    px, py = lm[k][0] * s, lm[k][1] * s
                    d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 255, 255) if k == "tip" else (0, 0, 0))
            d.text((x, y), pid, fill=(0, 0, 0), font=fs, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
        t = Image.new("RGB", (a.width * 2, a.height + 24), (255, 255, 255))
        t.paste(a, (0, 24))
        t.paste(b, (a.width, 24))
        ImageDraw.Draw(t).text((6, 4), f"{v['id']}  az {v['azimuth_deg']}  el {v['elevation_deg']}  "
                                       f"coverage {v.get('coverage', 1):.0%}", fill=(0, 0, 0), font=f)
        tiles.append(t)
    lines = ["Part tree (parent -> children):"] + pm.tree().splitlines()
    bad = [c for c in pm.doc.get("checks", []) if not c["ok"]]
    good = [c for c in pm.doc.get("checks", []) if c["ok"]]
    lines += ["", f"Checks: {len(good)} ok, {len(bad)} failed"] + ["  FAIL " + (c.get("detail") or str(c)) for c in bad]
    th = 20 * len(lines) + 20
    W = max(t.width for t in tiles)
    cols = 1 if len(tiles) == 1 else 2
    rows = (len(tiles) + cols - 1) // cols
    H = sum(max(t.height for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows))
    canvas = Image.new("RGB", (W * cols, H + th), (255, 255, 255))
    y = 0
    for r in range(rows):
        row = tiles[r * cols:(r + 1) * cols]
        for c, t in enumerate(row):
            canvas.paste(t, (c * W, y))
        y += max(t.height for t in row)
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        d.text((10, y + 10 + 20 * i), line, fill=(170, 20, 20) if "FAIL" in line else (0, 0, 0), font=f)
    canvas.save(out)
    return out


if __name__ == "__main__":
    print(sheet(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
