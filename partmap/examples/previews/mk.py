"""Write labels.json for the 4-view AI previews from compact tables: part -> box [, pos [, neg]]."""
import json, sys
from pathlib import Path
D = "/mnt/project-files/ai-previews/views/"
IMG = {"front": D + "in/{t}.png", "q34": D + "out/{t}-34.jpg", "side_l": D + "out/{t}-side.jpg", "back": D + "out/{t}-back.jpg", "side_r": D + "out/{t}-side.jpg"}
AZ = {"front": 0, "q34": 30, "side_l": 90, "back": 180, "side_r": -90}

def P(id, kind, parent=None, attach=None, layer=0, side="center", pair=None, label=None, placement=None):
    d = {"id": id, "kind": kind, "parent": parent, "layer": layer, "side": side, "pair": pair}
    if attach: d["attach"] = attach
    if label: d["label"] = label
    if placement: d["placement"] = placement
    return d

def write(toy, parts, views, labeler="claude (agent, by eye on a 100 px grid)", coord_size=None):
    out = {"toy": toy, "labeler": labeler, "parts": parts, "views": {}}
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
            if len(spec) > 3 and spec[3]:
                pr.update(spec[3])
            prompts[pid] = pr
        out["views"][vid] = {"image": IMG[vid].format(t=toy), "azimuth_deg": AZ[vid], "elevation_deg": 3,
                             "camera": {"fov_deg": 25}, "prompts": prompts}
        if coord_size and vid in coord_size:
            out["views"][vid]["coord_size"] = coord_size[vid]
    p = Path(__file__).parent / toy / "labels.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(p)
