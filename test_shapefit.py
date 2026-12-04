"""Shape fit: a known toy seen from 4 sides is rebuilt from its outlines (visual hull), and the rebuilt toy matches
the outlines from sides the fit never saw; one view with the right depth prior gives back the same widths."""
import json
import math

import numpy as np
from PIL import Image

from amikit import shapefit as sf


def _part(pid, kind, parent, origin, axis, L, rx, ry, colour="orange"):
    s = np.linspace(0, L, 24)
    bump = np.sin(np.pi * np.clip(s / L, 0, 1)) ** 0.6       # closed rounded ends, fullest in the middle
    prof = np.stack([s, rx * bump + 0.5, ry * bump + 0.5, 0 * s, 0 * s], 1)
    a = sf._unit(axis)
    return {"id": pid, "kind": kind, "parent": parent, "colour": colour,
            "frame": {"origin_mm": list(origin), "axis": a.tolist(), "front": sf.part_front(a).tolist()},
            "profile": prof}


def toy():
    return {p["id"]: p for p in [
        _part("body", "body", None, (0, 2, 0), (0, 1, 0), 70, 36, 30),
        _part("head", "head", "body", (0, 160, 3), (0, -1, 0), 86, 52, 40),      # deeper than wide? no: 0.77
        _part("ear_l", "ear", "head", (40, 182, 0), (-0.7, -1, 0), 40, 16, 5),
        _part("ear_r", "ear", "head", (-40, 182, 0), (0.7, -1, 0), 40, 16, 5),
        _part("tail", "tail", "body", (45, 70, -60), (-0.5, -0.6, 0.62), 70, 18, 14),
        _part("leg_l", "leg", "body", (16, 0, 14), (0, 1, -0.3), 28, 11, 11),
        _part("leg_r", "leg", "body", (-16, 0, 14), (0, 1, -0.3), 28, 11, 11),
    ]}


def render_partmap(gt, d, azs, size=600, s=0.4):
    d.mkdir(parents=True, exist_ok=True)
    views, parts = [], {pid: {"id": pid, "kind": p["kind"], "parent": p["parent"], "attach": "sewn" if p["parent"] else "root",
                              "colour": p["colour"], "views": {}} for pid, p in gt.items()}
    for az in azs:
        vid = f"v{az}"
        v = sf.View(vid, az, 0, (size, size), s, size / 2, size - 20)
        (d / "masks" / vid).mkdir(parents=True, exist_ok=True)
        sil = np.zeros((size, size), bool)
        for pid, p in gt.items():
            m = sf.rasterise(p, v, (size, size))
            sil |= m
            Image.fromarray((m * 255).astype(np.uint8)).save(d / "masks" / vid / f"{pid}.png")
            parts[pid]["views"][vid] = {"mask": f"masks/{vid}/{pid}.png", "amodal": f"masks/{vid}/{pid}.png", "depth": 0}
        Image.fromarray((sil * 255).astype(np.uint8)).save(d / "masks" / vid / "_silhouette.png")
        views.append({"id": vid, "azimuth_deg": az, "elevation_deg": 0, "size": [size, size], "mm_per_px": s,
                      "center_x": size / 2, "ground_y": size - 20, "silhouette": f"masks/{vid}/_silhouette.png"})
    (d / "partmap.json").write_text(json.dumps({"format": "amikit.partmap/1", "views": views, "parts": list(parts.values())}))


def test_four_views_rebuild_unseen_sides(tmp_path):
    gt = toy()
    render_partmap(gt, tmp_path / "pm", [0, 90, 180, 270])
    views, sils, parts = sf.load_partmap(tmp_path / "pm")
    fitted = sf.fit(views, sils, parts, voxel_mm=1.0)
    assert all(f["method"] == "visual_hull" for f in fitted.values())
    # held-out views the fit never saw
    for az in (35, 135, 225):
        v = sf.View("x", az, 8, (600, 600), 0.4, 300, 580)
        a = np.zeros((600, 600), bool)
        b = np.zeros((600, 600), bool)
        for pid in gt:
            a |= sf.rasterise(gt[pid], v, a.shape)
            b |= sf.rasterise(fitted[pid], v, a.shape)
        assert sf.iou(a, b) > 0.93, (az, sf.iou(a, b))
    # the head's depth (40) differs from its width (52): the hull recovers both
    hp = np.asarray(fitted["head"]["profile"])
    assert abs(hp[:, 1].max() - 52.5) < 3.5 and abs(hp[:, 2].max() - 40.5) < 3.5, hp[:, 1:3].max(0)
    # the tail leans back: its axis is recovered
    ta = np.asarray(fitted["tail"]["frame"]["axis"])
    assert abs(abs(ta @ sf._unit((-0.5, -0.6, 0.62))) - 1) < 0.05


def test_one_view_with_prior(tmp_path):
    gt = {k: v for k, v in toy().items() if k in ("body", "leg_l")}
    render_partmap(gt, tmp_path / "pm", [0])
    views, sils, parts = sf.load_partmap(tmp_path / "pm")
    fitted = sf.fit(views, sils, parts)
    bp = np.asarray(fitted["body"]["profile"])
    assert fitted["body"]["method"] == "single_view"
    assert abs(bp[:, 1].max() - 36.5) < 2.0
    sc = sf.score(fitted, views, sils, parts)
    assert sc["views"]["v0"] > 0.95
