"""Silhouette check against the AI views from several sides (3/4, side, back): direction errors (a tail sticking out
sideways instead of back, an arm toward the viewer instead of up) show only from the sides the shape was not measured
from.

    python -m amikit.viewcheck spec.json --views fox-34.jpg:18 fox-side.jpg:90 fox-back.jpg:180 [--out sheet.png]

Each AI picture's toy is found against its plain background; the render is scaled to the same height, same top,
same centre. Prints silhouette IoU per view.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _fg_ai(im):
    a = np.asarray(im.convert("RGB")).astype(int)
    # the background: the colour of the corners, plain and light
    c = np.median(np.concatenate([a[:20, :20].reshape(-1, 3), a[:20, -20:].reshape(-1, 3)]), 0)
    d = np.abs(a - c).sum(-1)
    m = d > 40
    # the soft ground shadow: a greyer, darker background under the feet, not the toy
    sat = a.max(-1) - a.min(-1)
    rows = np.where(m.any(1))[0]
    if len(rows):
        y_cut = int(rows.min() + 0.8 * (rows.max() - rows.min()))
        sh = (sat < 45) & (a.mean(-1) > 120) & (np.arange(a.shape[0])[:, None] > y_cut)
        m &= ~sh
    from scipy import ndimage
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(m)


def _xc_top(mask, frac=0.7):
    """Horizontal centre of the top part of a mask (a ground shadow or a tail out to one side at the bottom does
    not shift it)."""
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    m = ys < y0 + frac * (y1 - y0)
    return 0.5 * (xs[m].min() + xs[m].max())


def _place(mask_src, box_dst, shape, xc_src=None, xc_dst=None):
    ys, xs = np.where(mask_src)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bx0, by0, bx1, by1 = box_dst
    if xc_src is not None and xc_dst is not None:
        x0 = x1 = xc_src
        bx0 = bx1 = xc_dst
    sc = (by1 - by0) / max(y1 - y0, 1)
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    sx = ((xx - (bx0 + bx1) / 2) / sc + (x0 + x1) / 2).round().astype(int)
    sy = ((yy - by0) / sc + y0).round().astype(int)
    ok = (sx >= 0) & (sx < mask_src.shape[1]) & (sy >= 0) & (sy < mask_src.shape[0])
    out = np.zeros(shape, bool)
    out[ok] = mask_src[sy[ok], sx[ok]]
    return out


def check(spec, views, out=None, size=700):
    from .toy import Toy
    from .render import Renderer
    r = Renderer(size=size, ssaa=1)
    r.set_scene(Toy(spec).build(ku=4, kv=3), ao_dirs=32)
    rows, tiles = [], []
    for path, az in views:
        ai = Image.open(path).convert("RGB")
        ma = _fg_ai(ai)
        im = r.render(float(az), 3.0, fov=16, transparent=True)
        mb_src = np.asarray(im)[..., 3] > 128
        ys, xs = np.where(ma)
        # same height and top; centred on the top 70 % (the AI picture's ground shadow is not the toy)
        mb = _place(mb_src, (xs.min(), ys.min(), xs.max(), ys.max()), ma.shape, _xc_top(mb_src), _xc_top(ma))
        iou = float((ma & mb).sum() / max((ma | mb).sum(), 1))
        rows.append((Path(path).name, float(az), iou))
        if out:
            t = np.full(ma.shape + (3,), 255, np.uint8)
            t[ma] = (230, 150, 150); t[mb] = (150, 150, 230); t[ma & mb] = (150, 90, 150)
            tiles.append(Image.fromarray(t).resize((400, int(400 * ma.shape[0] / ma.shape[1]))))
    r.release()
    if out and tiles:
        W = sum(t.width for t in tiles); H = max(t.height for t in tiles)
        S = Image.new("RGB", (W, H), "white"); x = 0
        for t in tiles:
            S.paste(t, (x, 0)); x += t.width
        S.save(out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.viewcheck")
    ap.add_argument("spec")
    ap.add_argument("--views", nargs="+", required=True, help="picture:azimuth")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    views = [(v.rsplit(":", 1)[0], float(v.rsplit(":", 1)[1])) for v in a.views]
    rows = check(json.loads(Path(a.spec).read_text()), views, a.out)
    for n, az, iou in rows:
        print(f"  {n:28s} az {az:5.0f}  silhouette IoU {iou:.3f}")


if __name__ == "__main__":
    main()
