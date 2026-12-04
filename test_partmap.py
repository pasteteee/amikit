"""amikit.partmap: format, overlap resolution, landmarks and the child-on-parent check (no model needed)."""
import json

import numpy as np
from PIL import Image, ImageDraw

from amikit.partmap import format as F
from amikit.partmap.segment import BoxMasker, build, silhouette


def _scene(tmp_path, teeth_on_rim=True):
    im = Image.new("RGB", (400, 400), (251, 243, 231))
    d = ImageDraw.Draw(im)
    d.ellipse([100, 60, 300, 260], fill=(110, 130, 150))   # hood
    d.ellipse([140, 110, 260, 240], fill=(230, 160, 100))  # face in the opening
    d.rectangle([150, 250, 250, 360], fill=(110, 130, 150))  # hoodie torso
    ty = 108 if teeth_on_rim else 160
    teeth = [[(x, ty), (x + 20, ty), (x + 10, ty + 18)] for x in (150, 175, 200, 225)]
    for t in teeth:
        d.polygon(t, fill=(250, 250, 250))
    p = tmp_path / "front.png"
    im.save(p)
    labels = {
        "toy": "test",
        "parts": [
            {"id": "body", "kind": "body"},
            {"id": "head", "kind": "head", "parent": "body"},
            {"id": "hoodie", "kind": "clothing", "parent": "body", "attach": "worn", "layer": 1},
            {"id": "hood", "kind": "clothing", "parent": "hoodie", "attach": "part_of", "layer": 1},
            {"id": "teeth", "kind": "clothing_detail", "parent": "hood", "attach": "sewn", "layer": 2},
        ],
        "views": {"front": {"image": str(p), "prompts": {
            "hood": {"poly": [[100, 60], [300, 60], [300, 260], [100, 260]]},
            "head": {"poly": [[140, 110], [260, 110], [260, 240], [140, 240]]},
            "hoodie": {"poly": [[150, 250], [250, 250], [250, 360], [150, 360]]},
            "teeth": {"poly": [[150, ty], [245, ty], [245, ty + 18], [150, ty + 18]]},
        }}},
    }
    return labels


def test_silhouette_ignores_backdrop(tmp_path):
    labels = _scene(tmp_path)
    rgb = np.asarray(Image.open(labels["views"]["front"]["image"]).convert("RGB"))
    sil = silhouette(rgb)
    assert sil[150, 200] and not sil[10, 10] and not sil[380, 20]


def test_teeth_on_hood_rim_pass(tmp_path):
    doc = build(_scene(tmp_path, True), tmp_path / "pm", masker=BoxMasker(), log=lambda *a: None)
    assert not F.validate(doc)
    teeth = [c for c in doc["checks"] if c["part"] == "teeth"]
    assert teeth and all(c["ok"] for c in teeth)


def test_teeth_on_forehead_fail(tmp_path):
    doc = build(_scene(tmp_path, False), tmp_path / "pm", masker=BoxMasker(), log=lambda *a: None)
    bad = [c for c in doc["checks"] if c["part"] == "teeth" and not c["ok"]]
    assert bad and bad[0]["mostly_on"] == "head"


def test_masks_partition_silhouette_and_load(tmp_path):
    build(_scene(tmp_path), tmp_path / "pm", masker=BoxMasker(), log=lambda *a: None)
    pm = F.load(tmp_path / "pm")
    sil = pm.silhouette("front")
    lab, ids = pm.label_image("front")
    assert ((lab > 0) == sil).all()
    total = sum(pm.mask(i, "front").sum() for i in ids if pm.mask(i, "front") is not None)
    assert total == sil.sum()  # no overlaps
    assert pm.part("body")["views"]["front"]["visibility"] == "hidden"
    assert "base_c" in pm.part("teeth")["views"]["front"]["landmarks"]
    v = pm.view("front")
    assert v["camera"] == {"ortho": True} and v["toy_height_px"] > 0
    assert "teeth" in pm.tree()


def test_coord_size_scales_prompts(tmp_path):
    labels = _scene(tmp_path)
    pr = labels["views"]["front"]["prompts"]
    for p in pr.values():
        p["poly"] = [[x * 2.5, y * 2.5] for x, y in p["poly"]]  # as if written on a 1000 px copy
    labels["views"]["front"]["coord_size"] = [1000, 1000]
    doc = build(labels, tmp_path / "pm", masker=BoxMasker(), log=lambda *a: None)
    hood = next(p for p in doc["parts"] if p["id"] == "hood")["views"]["front"]["bbox"]
    assert abs(hood[0] - 100) <= 3 and abs(hood[2] - 300) <= 3


def test_validate_catches_bad_tree():
    doc = {"schema": F.SCHEMA, "views": [], "parts": [
        {"id": "a", "kind": "body", "attach": "root", "parent": None, "side": "center"},
        {"id": "b", "kind": "ear", "attach": "sewn", "parent": "zzz", "side": "up"}]}
    errs = F.validate(doc)
    assert any("parent" in e for e in errs) and any("side" in e for e in errs)
