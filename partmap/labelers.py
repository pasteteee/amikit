"""AI labelers: look at the views of one toy and write labels.json (parts, hierarchy, box + points per view).

Backends: gemini (GEMINI_API_KEY, default gemini-3.5-flash) and anthropic (ANTHROPIC_API_KEY, default
claude-opus-5-5). An agent can also write labels.json by hand-eye (see examples/); the segmenter does not care
who labelled. Coordinates come back normalised to 0..1000 and are scaled by the segmenter (coord_size).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from pathlib import Path

from PIL import Image

from .format import ATTACH, DEFAULT_AZIMUTH, KINDS

PROMPT = """You label the parts of ONE crochet amigurumi toy shown in {n} picture(s) of the same toy: {views}.
{toy}
Return ONLY JSON:
{{"parts": [{{"id": snake_case, "label": short name, "kind": one of {kinds},
  "parent": id of the part it is attached to or worn on (null only for the body, the single root),
  "attach": one of {attach} (root for the body; worn = garment on the toy; part_of = piece of a garment;
            sewn = separate crocheted piece; embroidered = thread on the surface; colour_zone = colour patch),
  "layer": 0 for the toy itself, 1 for clothing, 2 for things on clothing,
  "side": "left"|"right"|"center" (the TOY's own left/right, not the viewer's),
  "pair": id of the mirror part or null, "colour": "#rrggbb",
  "placement": where exactly on the parent it sits}}],
 "views": {{"<view id>": {{"<part id>": {{"box": [x0, y0, x1, y1], "pos": [[x, y], ...], "neg": [[x, y], ...],
     "amodal_box": [x0, y0, x1, y1] only if part of it is hidden behind another part}}}}}}}}
Rules:
- Coordinates are integers normalised to 0..1000 of the picture width (x) and height (y).
- Separate every component a crocheter would make or embroider. Clothing is its own subtree: a hoodie, its hood,
  sleeves; details of a garment (shark teeth, fins, ears on a hood, buttons) have the GARMENT part as parent,
  never the toy's head or body. Teeth on a hood rim belong to the hood.
- Face features (eyes, nose, mouth, brows, whiskers, blush) are children of the part whose surface they are on.
- In each view list only parts that are visible there. pos: 1-4 points well inside the visible part; neg:
  points on neighbouring parts of the same colour that the box also covers.
"""


def parse_views_arg(s: str) -> dict:
    """front=f.png,q34=q.png@30,3 -> {id: {image, azimuth_deg, elevation_deg}}"""
    out = {}
    for item in re.split(r",(?=[a-z_0-9]+=)", s):
        vid, rest = item.split("=", 1)
        path, _, ang = rest.partition("@")
        az, _, el = ang.partition(",")
        out[vid] = {"image": str(Path(path).resolve()),
                    "azimuth_deg": float(az) if az else DEFAULT_AZIMUTH.get(vid, 0),
                    "elevation_deg": float(el) if el else 0}
    return out


def _png(path: str) -> bytes:
    from .segment import read_view
    rgb, _ = read_view(path)
    im = Image.fromarray(rgb)
    im.thumbnail((1024, 1024))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def _json(text: str) -> dict:
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M)
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def _ask_gemini(prompt, images, model):
    parts = [{"text": prompt}]
    for vid, b in images:
        parts += [{"text": f"view {vid}:"}, {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(b).decode()}}]
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}}
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
           f"?key={os.environ['GEMINI_API_KEY']}")
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])


def _ask_anthropic(prompt, images, model):
    import anthropic
    content = []
    for vid, b in images:
        content += [{"type": "text", "text": f"view {vid}:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(b).decode()}}]
    content.append({"type": "text", "text": prompt})
    msg = anthropic.Anthropic().messages.create(model=model, max_tokens=8000,
                                                messages=[{"role": "user", "content": content}])
    return "".join(c.text for c in msg.content if c.type == "text")


def label_views(views: dict, backend="gemini", toy: str | None = None, model: str | None = None) -> dict:
    images = [(vid, _png(v["image"])) for vid, v in views.items()]
    desc = ", ".join(f"{vid} (camera azimuth {v['azimuth_deg']} deg; 0 = facing the toy's face, 90 = at the toy's "
                     f"own left side)" for vid, v in views.items())
    prompt = PROMPT.format(n=len(views), views=desc, toy=f"The toy is: {toy}." if toy else "",
                           kinds=", ".join(KINDS), attach=", ".join(ATTACH))
    if backend == "gemini":
        text = _ask_gemini(prompt, images, model or "gemini-3.5-flash")
    elif backend == "anthropic":
        text = _ask_anthropic(prompt, images, model or "claude-opus-5-5")
    else:
        raise ValueError(backend)
    got = _json(text)
    out = {"toy": toy or "toy", "labeler": f"{backend}:{model or 'default'}", "parts": got["parts"], "views": {}}
    for vid, v in views.items():
        out["views"][vid] = {**v, "coord_size": [1000, 1000], "prompts": got.get("views", {}).get(vid, {})}
    return out
