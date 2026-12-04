"""labels.json for the v6 4-view previews (768 px) from compact tables written on a 1000-unit grid per view."""
import json
from pathlib import Path
D = "/mnt/project-files/ai-previews/views/v6/small/{t}-{v}.jpg"
FILE = {"front": "front", "q34": "34", "side_l": "side", "side_r": "side", "back": "back"}
AZ = {"front": 0, "q34": 30, "side_l": 90, "side_r": -90, "back": 180}


def P(id, kind, parent=None, attach=None, layer=0, side="center", pair=None, label=None, placement=None):
    d = {"id": id, "kind": kind, "parent": parent, "layer": layer, "side": side, "pair": pair}
    for k, v in (("attach", attach), ("label", label), ("placement", placement)):
        if v:
            d[k] = v
    return d


def LR(base, kind, parent, attach="sewn", layer=0, label=None):
    """A mirrored pair base_l / base_r."""
    return [P(f"{base}_l", kind, parent, attach, layer, "left", f"{base}_r", label),
            P(f"{base}_r", kind, parent, attach, layer, "right", f"{base}_l", label)]


def write(toy, parts, views):
    out = {"toy": toy, "labeler": "claude (agent, by eye on a 1000-unit grid)", "parts": parts, "views": {}}
    for vid, tab in views.items():
        prompts = {}
        for pid, spec in tab.items():
            if isinstance(spec[0], (int, float)):
                spec = (spec,)
            box = spec[0]
            pos = spec[1] if len(spec) > 1 and spec[1] else [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]]
            pr = {"box": box, "pos": pos}
            if len(spec) > 2 and spec[2]:
                pr["neg"] = spec[2]
            prompts[pid] = pr
        out["views"][vid] = {"image": D.format(t=toy, v=FILE[vid]), "azimuth_deg": AZ[vid], "elevation_deg": 3,
                             "camera": {"fov_deg": 25}, "coord_size": [1000, 1000], "prompts": prompts}
    p = Path(__file__).parent / toy / "labels.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return p
