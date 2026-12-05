"""amikit.partmap/1: which toy part is where in each view of an AI preview, and what is attached to what.

A part map is a folder:

    partmap.json
    masks/<view>/_silhouette.png        the whole toy in that view
    masks/<view>/<part>.png             visible pixels of the part (front-most part wins, no overlaps)
    masks/<view>/<part>.amodal.png      optional: the full estimated outline incl. hidden pixels
    sheet.png                           optional: overlay for people

Masks are 8-bit greyscale PNGs of the full image size (0 = out, 255 = in). Everything is documented in PARTMAP.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

SCHEMA = "amikit.partmap/1"

KINDS = ("body", "head", "ear", "arm", "leg", "tail", "muzzle", "face_feature", "marking", "clothing",
         "clothing_detail", "accessory", "horn", "wing", "fin", "other")
ATTACH = ("root", "sewn", "worn", "part_of", "embroidered", "colour_zone", "glued", "held")
SIDES = ("left", "right", "center")
VISIBILITY = ("full", "partial", "hidden")
VIEW_IDS = ("front", "q34", "side_l", "back", "side_r", "q34_r", "top")
# camera azimuth around the toy, seen from above: 0 = camera looks the toy in the face, +90 = camera at the
# toy's own LEFT side (the toy faces the viewer's left), 180 = behind
DEFAULT_AZIMUTH = {"front": 0, "q34": 45, "side_l": 90, "back": 180, "side_r": -90, "q34_r": -45, "top": 0}


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").save(path, optimize=True)


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


class PartMap:
    """A loaded part map. `doc` is the JSON; masks load lazily as bool arrays (H, W)."""

    def __init__(self, root: Path, doc: dict):
        self.root = Path(root)
        self.doc = doc
        self._cache: dict[str, np.ndarray] = {}

    # --- JSON access ---------------------------------------------------------------------------------------
    @property
    def views(self) -> list[dict]:
        return self.doc["views"]

    @property
    def parts(self) -> list[dict]:
        return self.doc["parts"]

    def view(self, vid: str) -> dict:
        return next(v for v in self.views if v["id"] == vid)

    def part(self, pid: str) -> dict:
        return next(p for p in self.parts if p["id"] == pid)

    def children(self, pid: str | None) -> list[dict]:
        return [p for p in self.parts if p.get("parent") == pid]

    def tree(self) -> str:
        """The part hierarchy as an indented text tree."""
        out = []

        def walk(pid, depth):
            for p in self.children(pid):
                extra = f" [{p['kind']}, {p['attach']}" + (f", {p['side']}" if p.get("side") not in (None, "center") else "") + "]"
                out.append("  " * depth + p["id"] + extra)
                walk(p["id"], depth + 1)
        walk(None, 0)
        return "\n".join(out)

    # --- masks ---------------------------------------------------------------------------------------------
    def _load(self, rel: str | None) -> np.ndarray | None:
        if not rel:
            return None
        if rel not in self._cache:
            self._cache[rel] = read_mask(self.root / rel)
        return self._cache[rel]

    def silhouette(self, vid: str) -> np.ndarray:
        return self._load(self.view(vid)["silhouette"])

    def mask(self, pid: str, vid: str, amodal: bool = False) -> np.ndarray | None:
        """Visible mask of a part in a view (None if not seen). amodal=True gives the full estimated outline
        when there is one, else the visible mask."""
        pv = self.part(pid).get("views", {}).get(vid)
        if not pv:
            return None
        if amodal and pv.get("amodal"):
            return self._load(pv["amodal"])
        return self._load(pv.get("mask"))

    def image(self, vid: str) -> np.ndarray:
        p = Path(self.view(vid)["image"])
        return np.asarray(Image.open(p if p.is_absolute() else self.root / p).convert("RGB"))

    def label_image(self, vid: str) -> tuple[np.ndarray, list[str]]:
        """(H, W) int array: 0 = background, i+1 = parts[i]; with the id list."""
        sil = self.silhouette(vid)
        lab = np.zeros(sil.shape, np.int32)
        ids = [p["id"] for p in self.parts]
        for i, pid in enumerate(ids):
            m = self.mask(pid, vid)
            if m is not None:
                lab[m] = i + 1
        return lab, ids


def load(root: str | Path) -> PartMap:
    root = Path(root)
    doc = json.loads((root / "partmap.json").read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{root}: schema {doc.get('schema')!r}, expected {SCHEMA}")
    return PartMap(root, doc)


def validate(doc: dict) -> list[str]:
    """Structural errors in a part-map document (an empty list means it is valid)."""
    errs = []
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA}")
    vids = set()
    for v in doc.get("views", []):
        for k in ("id", "image", "size", "azimuth_deg", "elevation_deg", "camera", "silhouette", "toy_bbox"):
            if k not in v:
                errs.append(f"view {v.get('id')}: missing {k}")
        cam = v.get("camera", {})
        if not (cam.get("ortho") is True or isinstance(cam.get("fov_deg"), (int, float))):
            errs.append(f"view {v.get('id')}: camera needs ortho: true or fov_deg")
        vids.add(v.get("id"))
    ids = [p.get("id") for p in doc.get("parts", [])]
    if len(set(ids)) != len(ids):
        errs.append("duplicate part ids")
    idset = set(ids)
    roots = [p for p in doc.get("parts", []) if p.get("parent") is None]
    if len(roots) != 1:
        errs.append(f"exactly one root part expected, got {[p.get('id') for p in roots]}")
    for p in doc.get("parts", []):
        pid = p.get("id")
        if p.get("kind") not in KINDS:
            errs.append(f"{pid}: kind {p.get('kind')!r} not in {KINDS}")
        if p.get("attach") not in ATTACH:
            errs.append(f"{pid}: attach {p.get('attach')!r} not in {ATTACH}")
        if p.get("parent") is not None and p["parent"] not in idset:
            errs.append(f"{pid}: parent {p['parent']!r} is not a part")
        if p.get("side") not in SIDES:
            errs.append(f"{pid}: side {p.get('side')!r} not in {SIDES}")
        if p.get("pair") is not None and p["pair"] not in idset:
            errs.append(f"{pid}: pair {p['pair']!r} is not a part")
        for vid, pv in p.get("views", {}).items():
            if vid not in vids:
                errs.append(f"{pid}: view {vid} is not in views")
            if pv.get("visibility") not in VISIBILITY:
                errs.append(f"{pid}/{vid}: visibility {pv.get('visibility')!r}")
    # no cycles
    par = {p.get("id"): p.get("parent") for p in doc.get("parts", [])}
    for pid in par:
        seen, cur = set(), pid
        while cur is not None:
            if cur in seen:
                errs.append(f"{pid}: parent cycle")
                break
            seen.add(cur)
            cur = par.get(cur)
    return errs
