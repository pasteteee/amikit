"""Build a style's test toys and lay them out next to the style's reference photos (styles 16-21).

    python -m amikit.stylekit._late_render <style> <out_dir> [--refs DIR] [--full] [--only name,...]

For every toy in TOYS[style]: writes <out>/<name>.json, builds <out>/<name>/ (renders, pattern, flags) and then
  <out>/compare.png   row 1: reference photos of the style; row 2+: our toys, front and 3/4, cut out, equal height
  <out>/lineup.png    all toys of the style side by side (3/4 view), the way a series is shown
Reference photos are internal only (style-references/README.md): never publish compare.png.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import build as style_build
from .base import save

BG = (245, 241, 236)

TOYS = {
    "spooky": [("ghost", {}), ("ghost_pumpkin", {"species": "ghost", "prop": "pumpkin"}),
               ("ghost_boo", {"species": "ghost", "mood": "boo", "bow": True}), ("cat", {}),
               ("bunny", {"palette": "pink"}), ("bat", {}), ("monster", {})],
    "ugly": [("monster", {}), ("frog", {}), ("cat", {}), ("bird", {}), ("blob", {})],
    "blind": [("bear", {}), ("pig", {}), ("frog", {}), ("fox", {}), ("bunny", {}), ("panda", {}),
              ("cat", {}), ("mouse", {})],
    "weighted": [("ball", {}), ("ball_pink", {"species": "ball", "palette": "pink"}), ("whale", {}),
                 ("whale_pink", {"species": "whale", "palette": "pink"}), ("frog", {}), ("bear", {}),
                 ("chick", {})],
    "puppet": [("bunny", {}), ("bear", {}), ("pig", {}), ("dog", {}), ("cat", {}), ("chick", {}),
               ("lion", {}), ("elephant", {})],
    "reversible": [("octopus_happy", {"species": "octopus", "mood": "happy"}),
                   ("octopus_grumpy", {"species": "octopus", "mood": "grumpy"}),
                   ("octopus_lilac", {"species": "octopus", "mood": "happy", "palette": "lilac_yellow"}),
                   ("octopus_lilac_grumpy", {"species": "octopus", "mood": "grumpy", "palette": "lilac_yellow"}),
                   ("blob_happy", {"species": "blob", "mood": "happy", "palette": "teal_pink"}),
                   ("blob_grumpy", {"species": "blob", "mood": "grumpy", "palette": "teal_pink"})],
}

REFS = {"spooky": "16-spooky", "ugly": "17-ugly", "blind": "18-blind", "weighted": "19-weighted",
        "puppet": "20-puppet", "reversible": "21-reversible"}


def _font(n):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def crop_toy(im: Image.Image) -> Image.Image:
    """Cut the toy out of a render: the box of pixels that differ from the background corner colour."""
    a = np.asarray(im.convert("RGB")).astype(int)
    bg = a[2, 2]
    d = np.abs(a - bg).sum(axis=2) > 40
    d[int(a.shape[0] * 0.93):] = False
    ys, xs = np.where(d)
    if len(xs) == 0:
        return im
    pad = 12
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad),
                    min(im.height, ys.max() + pad)))


def fit_h(im, H):
    return im.resize((max(1, int(im.width * H / im.height)), H), Image.LANCZOS)


def row(images, H, gap=10, labels=None):
    ims = [fit_h(i, H) for i in images]
    W = sum(i.width for i in ims) + gap * (len(ims) + 1)
    lab = 26 if labels else 0
    out = Image.new("RGB", (W, H + gap * 2 + lab), BG)
    x = gap
    dr = ImageDraw.Draw(out)
    for k, i in enumerate(ims):
        out.paste(i, (x, gap))
        if labels:
            dr.text((x + 4, H + gap + 2), labels[k], fill=(60, 50, 45), font=_font(18))
        x += i.width + gap
    return out


def stack(rows, title=None):
    W = max(r.width for r in rows)
    th = 50 if title else 0
    out = Image.new("RGB", (W, sum(r.height for r in rows) + th), BG)
    if title:
        ImageDraw.Draw(out).text((14, 10), title, fill=(40, 30, 25), font=_font(28))
    y = th
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def build_one(spec_path: Path, out: Path, full: bool):
    cmd = [sys.executable, "-m", "amikit.build", str(spec_path), str(out)] + ([] if full else ["--fast"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-1500:]


def run(style, out, refs=None, full=False, only=None, jobs=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    toys = [(n, o) for n, o in TOYS[style] if not only or n in only]
    paths = []
    for name, opts in toys:
        o = dict(opts)
        sp = o.pop("species", name)
        spec = style_build(style, sp, **o)
        spec["name"] = f"{style}_{name}"
        paths.append((name, save(spec, out / f"{name}.json")))
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda np_: build_one(np_[1], out / np_[0], full), paths))
    for (name, _), (rc, log) in zip(paths, res):
        tail = log.strip().splitlines()[-1] if log.strip() else ""
        print(f"{name}: rc={rc} {tail}")
    # sheets
    names = [n for n, _ in toys if (out / n / "view_34.png").exists()]
    if not names:
        return
    fronts = [crop_toy(Image.open(out / n / "view_front.png")) for n in names]
    threes = [crop_toy(Image.open(out / n / "view_34.png")) for n in names]
    H = 300
    lineup = stack([row(threes, H, labels=names)], title=f"{style}: engine toys (3/4)")
    lineup.save(out / "lineup.png")
    rows = []
    if refs:
        rp = sorted(Path(refs).glob("[0-9][0-9].jpg"))
        if rp:
            ims = [Image.open(p).convert("RGB") for p in rp]
            rows.append(row(ims[:5], H, labels=[f"ref {p.stem}" for p in rp[:5]]))
            if len(ims) > 5:
                rows.append(row(ims[5:10], H, labels=[f"ref {p.stem}" for p in rp[5:10]]))
    pairs = []
    for f, t in zip(fronts, threes):
        pairs += [f, t]
    labels = []
    for n in names:
        labels += [f"{n} front", "3/4"]
    per = 8
    for i in range(0, len(pairs), per):
        rows.append(row(pairs[i:i + per], H, labels=labels[i:i + per]))
    stack(rows, title=f"{style}: references (top) vs engine (bottom)").save(out / "compare.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("style")
    ap.add_argument("out")
    ap.add_argument("--refs")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    run(a.style, a.out, a.refs, a.full, a.only.split(",") if a.only else None, a.jobs)
