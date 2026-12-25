"""Colour calibration of the renderer: a yarn ball of a known colour, the median of its lit front. It is to be the colour
of the yarn's card, but for white and black yarn (render.yarn_seen).

    python -m amikit.calibrate            -> prints input -> output per grey level and channel, and how true a
                                             few yarn colours render with the calibration this backend has
    python -m amikit.calibrate --write    -> also measures this GL backend's curve and writes it to
                                             calibration.json (render.cal_out_for reads it; llvmpipe, the
                                             server's backend, is render.CAL_OUT)
"""
from __future__ import annotations
import json
import numpy as np

from .toy import Toy
from .render import Renderer

LEVELS = np.linspace(0.05, 1.0, 9)


def swatch_spec(rgb):
    hexc = "#" + "".join(f"{int(round(c * 255)):02x}" for c in rgb)
    return {"name": "swatch", "colours": {"c": hexc},
            "parts": [{"id": "ball", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 6"], "colour": "c"}],
            "assembly": [{"part": "ball"}]}


def measure(rgb, renderer=None, raw=False):
    """Lit-front colour of a yarn ball; raw=True measures without the inverse calibration (to refit CAL_OUT)."""
    toy = Toy(swatch_spec(rgb))
    parts = toy.build(ku=4, kv=3)
    r = renderer or Renderer(300, 1)
    r.use_calibration = not raw
    r.set_scene(parts, ao_dirs=24)
    im = np.asarray(r.render(0, 8, fit=1.0)).astype(float)
    h, w, _ = im.shape
    # the front-lit centre of the ball (a disc around the middle of the frame)
    yy, xx = np.mgrid[0:h, 0:w]
    m = (xx - w * 0.5) ** 2 + (yy - h * 0.48) ** 2 < (0.12 * w) ** 2
    return np.median(im[m], axis=0) / 255.0


def curve():
    r = Renderer(300, 1)
    out = np.array([measure((g, g, g), r, raw=True) for g in LEVELS])
    return LEVELS, out


def fit(renderer=None):
    """This backend's CAL_OUT: the raw rendered grey (strongest channel) at render.CAL_IN's levels."""
    from .render import CAL_IN
    r = renderer or Renderer(300, 1)
    out = [0.0] + [float(measure((g, g, g), r, raw=True).max()) for g in CAL_IN[1:]]
    return np.round(np.maximum.accumulate(out), 3)


CHECK = {"grey": (128, 128, 128), "cream": (245, 230, 199), "orange": (217, 130, 47), "blue": (127, 174, 221),
         "mint": (159, 211, 191), "pink": (227, 168, 181), "yellow": (247, 208, 44), "red": (216, 35, 42),
         "light pink": (244, 200, 205), "light blue": (190, 215, 235), "beige": (225, 205, 175),
         "off-white": (246, 240, 228), "peach": (240, 180, 150), "butter": (250, 225, 120), "teal": (60, 140, 140),
         "brown": (138, 90, 53), "navy": (40, 60, 110), "bright orange": (240, 138, 28), "white": (251, 250, 247),
         "black": (47, 44, 52), "dark brown": (74, 48, 38), "dark grey": (90, 90, 94)}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from .render import backend_key, yarn_seen
    r = Renderer(300, 1)
    key = backend_key(r.ctx.info.get("GL_RENDERER", ""))
    print("backend:", key)
    if "--write" in sys.argv:
        tab = fit(r)
        f = Path(__file__).with_name("calibration.json")
        data = json.loads(f.read_text(encoding="utf8")) if f.is_file() else {}
        data[key] = tab.tolist()
        f.write_text(json.dumps(data, indent=1), encoding="utf8")
        r.cal_out = tab
        print("CAL_OUT written:", tab.tolist())
    for g in LEVELS:
        print(f"{g:.3f} -> raw {np.round(measure((g, g, g), r, raw=True), 3)}  calibrated {np.round(measure((g, g, g), r), 3)}")
    for name, rgb in CHECK.items():
        c = np.array(rgb) / 255.0
        got, want = (np.round(x * 255).astype(int).tolist() for x in (measure(c, r), yarn_seen(c)))
        print(f"{name:13s} {rgb} -> {got}, wanted {want}")
