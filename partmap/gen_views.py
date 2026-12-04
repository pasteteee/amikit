"""Make a 4-view turnaround (front, left side, back, 3/4) of one toy preview with a Gemini image model.

The previews pipeline owns the real 4-view sheets; this is a helper for tests and for toys that only have one picture.

    python -m amikit.partmap.gen_views <preview.png> <out_dir> [--describe "text"] [--model gemini-3.1-flash-image]
    python -m amikit.partmap.gen_views --text "a kitten in a shark hoodie" <style_ref.png> <out_dir>
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

VIEWS = {
    "front": "straight FRONT view: the camera looks the toy in the face, azimuth 0 degrees",
    "side_l": "exact LEFT SIDE profile view: the camera is at the toy's own left side, azimuth 90 degrees, the toy faces the viewer's left",
    "back": "straight BACK view: the camera is behind the toy, azimuth 180 degrees, the face is not visible",
    "q34": "three-quarter view: the camera is 45 degrees to the toy's own left, the toy faces slightly to the viewer's left",
}

VIEW_PROMPT = """IMAGE 1 shows a crochet amigurumi toy. Make a product photograph of this EXACT same toy from another angle: {view}.
Keep everything identical: the same parts in the same places (same number of ears, arms, legs, tail), the same clothing and accessories, the same yarn colours and colour blocks, the same proportions. Pose: standing upright and symmetric, arms down at the sides, no waving, so the views line up. Add or remove nothing.
Camera at the toy's mid height, level, long lens so it looks nearly orthographic, the whole toy in the frame filling about 75% of the frame height, the feet resting on the floor at the same height in every view.
Seamless warm cream paper backdrop (#FBF3E7), soft diffused light from the upper left, a small soft contact shadow, true colours, crisp focus. No props, text or hands."""

TEXT_PROMPT = """Make a product photograph of a crochet amigurumi toy: {text}.
Use IMAGE 1 only as a reference for the craft quality, the yarn, the friendly face finish and the light; never copy its character, shape or colours.
Straight FRONT view, standing upright and symmetric, arms down at the sides. Tight neat single-crochet rounds in soft matte cotton, glossy dark safety eyes with one small catchlight, soft rosy blush, small embroidered smile. Camera at mid height, long lens, the whole toy filling about 75% of the frame height, seamless warm cream paper backdrop (#FBF3E7), soft window light from the upper left, small soft contact shadow. No props, text or hands."""


def _img_part(path: Path) -> dict:
    im = Image.open(path).convert("RGB")
    im.thumbnail((1024, 1024))
    b = io.BytesIO()
    im.save(b, "PNG")
    return {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(b.getvalue()).decode()}}


def generate(prompt: str, images: list[Path], out: Path, model: str) -> Path:
    parts = [{"text": prompt}] + [_img_part(p) for p in images]
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "1:1"}}}
    req = urllib.request.Request(API.format(model=model, key=os.environ["GEMINI_API_KEY"]),
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=300))
            for c in r.get("candidates", []):
                for p in c.get("content", {}).get("parts", []):
                    d = p.get("inlineData") or p.get("inline_data")
                    if d:
                        out.write_bytes(base64.b64decode(d["data"]))
                        return out
            last = RuntimeError(json.dumps(r)[:400])
        except Exception as e:  # network / 5xx: retry with backoff
            last = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"image generation failed: {last}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="preview of the toy (or, with --text, a style reference)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--text", help="describe a new toy; the source is then only a style reference")
    ap.add_argument("--model", default="gemini-3.1-flash-image")
    ap.add_argument("--views", default=",".join(VIEWS))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)
    if a.text:
        src = generate(TEXT_PROMPT.format(text=a.text), [src], a.out / "concept.png", a.model)
        print("concept", src)
    for v in a.views.split(","):
        p = generate(VIEW_PROMPT.format(view=VIEWS[v]), [src], a.out / f"{v}.png", a.model)
        print(v, p)


if __name__ == "__main__":
    sys.exit(main())
