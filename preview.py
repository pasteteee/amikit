"""Transparent previews of a toy for the site: the studio render with a clear backdrop and only the soft contact
shadow left of the floor (Renderer.render(transparent=True)), cropped to the toy in the middle of a square canvas.

    python -m amikit.preview <spec.json> <out_dir> [--views 34,front] [--size 900] [--pad 0.06]

Writes <out_dir>/preview_<view>.png (RGBA). Same geometry, colours and light as the opaque views, so a preview
always shows exactly what the pattern makes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .render import VIEW_NAMES, Renderer, _step
from .toy import Toy

SHADE_MOST = 160        # the alpha of a toy's shade on the table stays under this, but for the line where it touches it
SHADE_ROOM = 0.09       # the room it has on each side of the toy, a share of the toy's size
SHADE_ENDS = 0.22, 0.05         # how far from the canvas's sides, and from its top and bottom, it starts to run out


def crop_alpha(im: Image.Image, pad: float = 0.06) -> Image.Image:
    """The toy in the middle of a square canvas and as large in it whatever its shape: `pad` of its size, and SHADE_ROOM
    more for its shade, on each side of it. The shade runs out softly before the canvas ends, so a tile of any colour never
    shows the picture's edge."""
    im = im.convert("RGBA")
    box = im.getchannel("A").point(lambda v: 255 * (v > SHADE_MOST)).getbbox()
    if not box:
        return im
    x0, y0, x1, y1 = box
    side = round(max(x1 - x0, y1 - y0) * (1 + 2 * (pad + SHADE_ROOM)))
    x, y = round((x0 + x1 - side) / 2), round((y0 + y1 - side) / 2)
    im = im.crop((x, y, x + side, y + side))
    t = (np.arange(side) + 0.5) / side
    across, along = (_step(0.0, ends, np.minimum(t, 1.0 - t)) for ends in SHADE_ENDS)
    # (what is as solid as the toy stays as it is)
    a = np.asarray(im.getchannel("A"))
    im.putalpha(Image.fromarray(np.where(a > SHADE_MOST, a, a * np.minimum(across, along[:, None])).astype(np.uint8)))
    return im


def write_previews(r: Renderer, out_dir, views=("34", "front"), pad: float = 0.06) -> dict[str, Path]:
    """One transparent PNG per view of the scene the renderer already holds; returns {view: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for v in views:
        p = out / f"preview_{v}.png"
        crop_alpha(r.render(r.azimuth(v), transparent=True), pad=pad).save(p, compress_level=2)
        paths[v] = p
    return paths


def render_previews(spec: dict | Toy, out_dir, views=("34", "front"), size: int = 900, pad: float = 0.06,
                    fast: bool = False) -> dict[str, Path]:
    """Build the toy once and write one transparent PNG per view; returns {view: path}."""
    toy = spec if isinstance(spec, Toy) else Toy(spec)
    parts = toy.settled(ku=4 if fast else 6, kv=3 if fast else 5)
    r = Renderer(size=size, ssaa=2)
    try:
        r.set_scene(parts, ao_dirs=48 if fast else 128)
        return write_previews(r, out_dir, views, pad)
    finally:
        r.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--views", default="34,front", help=f"comma separated, of {', '.join(VIEW_NAMES)}")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--pad", type=float, default=0.06)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
    views = tuple(v.strip() for v in a.views.split(",") if v.strip())
    unknown = [v for v in views if v not in VIEW_NAMES]
    if unknown:
        raise SystemExit(f"unknown views: {unknown}")
    paths = render_previews(spec, a.out, views=views, size=a.size, pad=a.pad, fast=a.fast)
    print(json.dumps({"ok": True, "previews": {k: str(v) for k, v in paths.items()}}))


if __name__ == "__main__":
    main()
