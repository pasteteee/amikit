"""Shared helpers of the styles 06-10 modules (realistic, clothes, inobject, loaf, pocket).

Not auto-imported by the registry (leading underscore); the style modules import it.
"""
from __future__ import annotations

import copy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from ..stylegen import species as S
from ..stylegen.base import Host
from ._kit1115 import Spec

# ---- palettes: per species, named coats. Keys: main, light (belly / muzzle / socks), dark (markings),
# nose, inner (inside of the ears), iris (eye colour; None = plain black safety eyes)
PALETTES: dict[str, dict[str, dict]] = {
    "cat": {
        "grey":    {"main": "#8c8a8c", "light": "#c9c6c4", "dark": "#5e5b5c", "nose": "#d98c96", "inner": "#e8a7b0", "iris": "#d79a2b"},
        "tabby":   {"main": "#bf9c81", "light": "#f4eee6", "dark": "#53392a", "nose": "#d98c96", "inner": "#e8a7b0", "iris": "#7fa35a"},
        "ginger":  {"main": "#d9823b", "light": "#f6ead6", "dark": "#a85a22", "nose": "#e58f98", "inner": "#f2b3a3", "iris": "#6f9a4c"},
        "tuxedo":  {"main": "#262324", "light": "#f4f1ec", "dark": "#141213", "nose": "#e58f98", "inner": "#e8a7b0", "iris": "#c9a227"},
        "calico":  {"main": "#f4f1ec", "light": "#f4f1ec", "dark": "#2a2626", "nose": "#e58f98", "inner": "#e8a7b0", "iris": "#c9a227", "patch": "#d9823b"},
        "white":   {"main": "#f4f1ec", "light": "#ffffff", "dark": "#d8d2cb", "nose": "#f0a0aa", "inner": "#f2b8c0", "iris": "#6ea3d0"},
        "beige":   {"main": "#dcc4b0", "light": "#f7f0e8", "dark": "#8d6f5c", "nose": "#ef93a4", "inner": "#f0a3ae", "iris": "#7fa35a"},
    },
    "dog": {
        "grey":      {"main": "#a6a8af", "light": "#f8f6f2", "dark": "#4e4e57", "nose": "#1f1c1c", "inner": "#f8f6f2", "iris": None},
        "slate":     {"main": "#767378", "light": "#f8f6f2", "dark": "#2c2a2e", "nose": "#1f1c1c", "inner": "#f8f6f2", "iris": None},
        "husky":     {"main": "#88868b", "light": "#f4f2ee", "dark": "#3e3d42", "nose": "#1f1c1c", "inner": "#f4f2ee", "iris": "#5fa3d8"},
        "chihuahua": {"main": "#d8b48a", "light": "#f3e6d2", "dark": "#b38a5c", "nose": "#1f1c1c", "inner": "#f3e6d2", "iris": None},
        "lab":       {"main": "#3b3735", "light": "#4a4542", "dark": "#1f1c1b", "nose": "#141212", "inner": "#3b3735", "iris": "#7a5230"},
        "golden":    {"main": "#d39a55", "light": "#efd2a4", "dark": "#a8743f", "nose": "#231f1f", "inner": "#efd2a4", "iris": None},
        "beagle":    {"main": "#c98a4a", "light": "#f6f1ea", "dark": "#2c2522", "nose": "#231f1f", "inner": "#c98a4a", "iris": None},
    },
    "bear": {
        "brown": {"main": "#a26746", "light": "#f5ead8", "dark": "#6e3f1f", "nose": "#231f1f", "inner": "#f7f0e4", "iris": None},
        "caramel": {"main": "#b5724b", "light": "#f8f0e4", "dark": "#6e4226", "nose": "#231f1f", "inner": "#faf5ec", "iris": None},
        "toffee": {"main": "#c18a66", "light": "#f8f0e4", "dark": "#6e4226", "nose": "#231f1f", "inner": "#faf5ec", "iris": None},
        "honey": {"main": "#c98f53", "light": "#f3e2c3", "dark": "#8d5a2b", "nose": "#231f1f", "inner": "#f3e2c3", "iris": None},
        "white": {"main": "#f4f1ec", "light": "#ffffff", "dark": "#d8d2cb", "nose": "#231f1f", "inner": "#f6d6da", "iris": None},
        "pink":  {"main": "#f2b6c4", "light": "#fbe3e8", "dark": "#d98aa0", "nose": "#231f1f", "inner": "#fbe3e8", "iris": None},
    },
    "bunny": {
        "cream": {"main": "#f1e8dc", "light": "#fbf8f2", "dark": "#c9b597", "nose": "#ef93a4", "inner": "#eeb8be", "iris": None},
        "white": {"main": "#f7f4ef", "light": "#ffffff", "dark": "#dcd6ce", "nose": "#ef93a4", "inner": "#ecaeb5", "iris": None},
        "grey":  {"main": "#b9b8c0", "light": "#e9e7ec", "dark": "#8c8a94", "nose": "#e99aa6", "inner": "#f6c9cf", "iris": None},
        "tan":   {"main": "#cfa67a", "light": "#f3e6d2", "dark": "#a37b52", "nose": "#5a3a2a", "inner": "#f3e6d2", "iris": None},
    },
    "fox": {
        "red": {"main": "#d9692c", "light": "#f8f1e6", "dark": "#2c2522", "nose": "#231f1f", "inner": "#f8f1e6", "iris": None},
    },
    "mouse": {
        "grey": {"main": "#b9acd0", "light": "#efecf2", "dark": "#9a94a8", "nose": "#ef8fa6", "inner": "#f3a3b3", "iris": None},
    },
}

DEFAULT_PALETTE = {"cat": "tabby", "dog": "grey", "bear": "brown", "bunny": "cream", "fox": "red", "mouse": "grey"}

ALIASES = {"kitten": "cat", "kitty": "cat", "puppy": "dog", "teddy": "bear", "rabbit": "bunny", "hare": "bunny"}


def species_of(s: str) -> str:
    s = s.strip().lower()
    return ALIASES.get(s, s)


def palette(species: str, name: str | None = None) -> tuple[str, dict]:
    sp = species_of(species)
    pals = PALETTES.get(sp)
    if not pals:
        raise KeyError(f"no palette for {species!r}")
    key = (name or DEFAULT_PALETTE[sp]).lower()
    if key not in pals:
        raise KeyError(f"{sp} palettes: {', '.join(pals)} (got {name!r})")
    return key, dict(pals[key])


def colours_from(pal: dict, extra: dict | None = None) -> dict:
    c = {"main": pal["main"], "light": pal["light"], "dark": pal["dark"], "nose": pal["nose"],
         "inner": pal["inner"], "black": "#1e1a19", "blush": "#f2978c"}
    if pal.get("iris"):
        c["iris"] = pal["iris"]
    if pal.get("patch"):
        c["patch"] = pal["patch"]
    c.update(extra or {})
    return c


def kind_of(species: str, pal: dict, ear: str | None = None, own: dict | None = None) -> S.Species:
    """The species the shared features are drawn for, in the yarns of a palette. ear: another kind of ear than its own, own:
    other traits (`Species`) it has in this style."""
    plain = S.SPECIES[species]
    traits = {"ear": ear or plain.ear, "mouth": "w" if species == "bunny" else plain.mouth, "marks": [], **(own or {})}
    return replace(plain, **traits, colours={**plain.colours, **{k: pal[k] for k in ("main", "light", "inner", "nose", "dark")}})


def features(spec: dict, species: str, pal: dict, steps: list, eyes: tuple, *, on: str = "head", ear: str | None = None,
             own: dict | None = None, ears: dict | None = None, **face) -> dict:
    """The ears and the face all styles share (stylegen/species.py) on the head worked in `steps`, in black thread. eyes: how
    far down the head they are (a share of its rounds), how far round it (degrees) and how big; on: the piece that is the head
    (a body of one piece is worked from the bottom up); ear, own: see `kind_of`; ears: options of `add_ears`, face: of
    `add_face`. Returns the round and the az of the eyes."""
    kind, st = kind_of(species, pal, ear, own), Spec(spec, thread="black")
    host = Host(on, steps, crown_at_start=on == "head")
    S.add_ears(st, kind, host, **(ears or {}))
    down, az, mm = eyes
    return S.add_face(st, kind, host, eye_from_top=down * host.n, eye_az=az, eye_mm=mm, **{"brows": True, **face})


def eye(on, rnd, az, size, pal=None, **kw):
    e = {"type": "safety_eye", "on": on, "at": {"round": rnd, "az": az}, "size_mm": size, "mirror": True,
         "highlight": True, "id": kw.pop("id", "eye")}
    if pal and pal.get("iris"):
        e.update(iris="iris", pupil=kw.pop("pupil", 0.55))
    e.update(kw)
    return e


def apply_ops(spec: dict, ops: list[dict]) -> dict:
    """Run amikit custom ops (marking / spot / ...) through edit.apply; the coat markings land as colour zones."""
    if not ops:
        return spec
    from ..edit import apply
    new, _ = apply(spec, ops, validate=False)
    return new


def build_dir(spec_path: Path, out: Path, fast: bool = True) -> Path:
    cmd = [sys.executable, "-m", "amikit.build", str(spec_path), str(out)] + (["--fast"] if fast else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return out


def compare_sheet(refs: list[Path], renders: list[tuple[str, Path]], out: Path, title: str, cell: int = 300):
    """Top row: reference photos; bottom rows: engine renders (label, png). One jpg for the person."""
    from PIL import Image, ImageDraw, ImageFont

    def fit(p):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell, cell))
        bg = Image.new("RGB", (cell, cell), "white")
        bg.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
        return bg

    cols = max(len(refs), min(len(renders), 6), 1)
    rrows = (len(renders) + cols - 1) // cols
    W, H = cols * cell, 50 + (cell + 24) * (1 + rrows)
    sheet = Image.new("RGB", (W, H), (246, 241, 235))
    d = ImageDraw.Draw(sheet)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        fs = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        f = fs = ImageFont.load_default()
    d.text((12, 12), title, fill=(40, 30, 25), font=f)
    y = 50
    for i, p in enumerate(refs[:cols]):
        sheet.paste(fit(p), (i * cell, y))
        d.text((i * cell + 6, y + cell + 3), f"ref {Path(p).stem}", fill=(90, 80, 70), font=fs)
    for k, (label, p) in enumerate(renders):
        r, c = divmod(k, cols)
        yy = y + (cell + 24) * (r + 1)
        sheet.paste(fit(p), (c * cell, yy))
        d.text((c * cell + 6, yy + cell + 3), label, fill=(40, 30, 25), font=fs)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


def deep(x):
    return copy.deepcopy(x)


def nrounds(rounds_list: list) -> int:
    """Exact number of expanded crochet rounds for a part's `rounds` list."""
    from .. import rounds as R
    return len(R.counts(rounds_list))


def _scale_val(val, s: float, nd: int = 2):
    if isinstance(val, (list, tuple)):
        return [round(float(x) * s, nd) for x in val]
    return round(float(val) * s, nd)


def set_yarn(spec: dict, yarn: str | None):
    """`yarn`: a weight from skill/styles.json (Fingering, Sport, DK, Worsted, Bulky) or "velvet" (= Bulky chenille,
    the plush yarn most loaf / pocket-hug sellers use). Same rounds, bigger stitches: scales gauge and mm-valued
    details (eye/nose sizes, embroidery dimensions, assembly sink/pad/lift) proportionally to `stitch_mm`."""
    if not yarn:
        return spec
    from .. import styles as presets
    ys = presets._data()["yarns"]
    key = {"velvet": "Bulky", "chenille": "Bulky", "plush": "Bulky"}.get(yarn.lower(), yarn)
    key = next((k for k in ys if k.lower() == key.lower()), None)
    if key is None:
        raise KeyError(f"yarn {yarn!r}: one of {', '.join(ys)} or velvet")
    old_stitch = float((spec.get("yarn") or {}).get("stitch_mm", 4.0))
    new_yarn = dict(ys[key])
    spec["yarn"] = new_yarn
    scale = float(new_yarn.get("stitch_mm", old_stitch)) / max(old_stitch, 1e-6)
    if abs(scale - 1.0) > 1e-4:
        for f in spec.get("face", []):
            for k in ("size_mm", "width_mm", "height_mm", "thickness_mm", "lift_mm", "length_mm", "link_mm", "offset_mm"):
                if k in f and f[k] is not None:
                    f[k] = _scale_val(f[k], scale, 1 if k == "size_mm" else 2)
        for e in spec.get("assembly", []):
            for k in ("sink", "pad", "lift", "shift", "cup", "inset", "offset_mm"):
                if k in e and e[k] is not None:
                    e[k] = _scale_val(e[k], scale, 2)
        for p in spec.get("parts", []):
            if "cleft" in p:
                p["cleft"] = _scale_val(p["cleft"], scale, 2)
            if isinstance(p.get("cord"), dict):
                for k in ("length_mm", "thickness_mm", "link_mm"):
                    if k in p["cord"]:
                        p["cord"][k] = _scale_val(p["cord"][k], scale, 2)
            for z in p.get("colours", []):
                if isinstance(z.get("patch"), dict):
                    for k in ("size_mm", "offset_mm"):
                        if k in z["patch"]:
                            z["patch"][k] = _scale_val(z["patch"][k], scale, 1)
    return spec
