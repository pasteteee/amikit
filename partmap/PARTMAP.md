# amikit.partmap/1: toy parts from AI previews

Goal: from the AI preview views of a toy (front / 3/4 / side / back), know **which component is where**
(per-view pixel masks) and **what is attached to what** (a part tree), so the shape fitter puts every piece on
the right parent. Example: a kitten in a shark hoodie. The teeth are children of the *hood*, not of the kitten's
head, and a check fails if the teeth sit on the forehead.

## Pipeline

```
views (1..4 pictures) ──► labeler ──► labels.json ──► segment (SAM 2.1 + silhouette) ──► partmap/
                          (AI: parts, tree,           exact masks, no overlaps, hidden
                           box + points per view)     outlines, landmarks, checks
```

```
# labels from an AI model
python -m amikit.partmap.segment out/fox --labeler gemini --toy "fox with a bandana" \
    --views front=front.png,q34=q34.png@45,3,side_l=side.png,back=back.png
# or from a labels.json written by an agent / a person
python -m amikit.partmap.segment amikit/partmap/examples/kitten-shark/labels.json out/kitten-shark
python -m amikit.partmap.viz out/kitten-shark            # sheet.png overlay
```

* **Labeler** (`labelers.py`): Gemini or Claude, or an agent writing `labels.json` itself (see `examples/`).
  It decides the inventory, the tree and rough prompts. It never draws masks.
* **Masker** (`sam.py`): SAM 2.1 hiera-tiny ONNX on CPU (about 2 s for each view). The model is about 155 MB and
  downloads once to `$AMIKIT_MODELS` or `~/.cache/amikit`. `--masker box` gives box ellipses for tests
  without the model.
* **Silhouette**: alpha if the picture is a cut-out. Otherwise the pixels that differ from a fitted
  backdrop, minus the soft contact shadow, limited to what some part reaches.
* **Overlaps**: each pixel goes to one part. The labeler's `depth` wins first, then the smaller part. Small
  things like eyes, teeth and patches sit in front of what carries them. Unclaimed toy pixels go to the
  nearest part, so the masks cover the silhouette exactly.

## labels.json (labeler output)

```json
{"toy": "kitten-shark", "labeler": "gemini:gemini-3.5-flash",
 "parts": [{"id": "teeth", "label": "white shark teeth", "kind": "clothing_detail", "parent": "hood",
            "attach": "sewn", "layer": 2, "side": "center", "pair": null, "colour": "#f4f2ee",
            "placement": "row along the top rim of the hood's face opening"}],
 "views": {"q34": {"image": "q34.webp", "azimuth_deg": 30, "elevation_deg": 8, "camera": {"fov_deg": 25},
                   "coord_size": [1000, 1000],
                   "prompts": {"teeth": {"box": [x0,y0,x1,y1], "pos": [[x,y]], "neg": [[x,y]],
                                         "amodal_box": [..], "depth": 0, "points": {"tip": [x,y]},
                                         "poly": [[x,y],...]}}}}}
```
`coord_size` is the frame the prompt coordinates are written in. Leave it out for image pixels. `poly`
replaces SAM with an exact polygon.

## partmap.json (what consumers read)

| field | meaning |
|---|---|
| `views[].id` | `front`, `q34`, `side_l`, `back` (also `side_r`, `q34_r`, `top`) |
| `views[].azimuth_deg` | camera around the toy, seen from above: 0 faces the face, **+90 sees the toy's own LEFT side**, 180 is behind |
| `views[].elevation_deg`, `camera` | `{"ortho": true}` or `{"fov_deg": f}` |
| `views[].mirror_of` | id of the view this one was mirrored from, or null |
| `views[].toy_bbox`, `toy_height_px`, `top_y`, `ground_y` | puts all views on one scale: toy height in px, top and floor line |
| `views[].silhouette` | mask of the whole toy |
| `views[].coverage` | share of the silhouette covered by part masks (1.0) |
| `parts[].kind` | body, head, ear, arm, leg, tail, muzzle, face_feature, marking, clothing, clothing_detail, accessory, horn, wing, fin, other |
| `parts[].parent` | the part it is attached to or worn on. The body is the only root |
| `parts[].attach` | root, sewn, worn (garment on the toy), part_of (piece of a garment), embroidered, colour_zone, glued, held (an accessory in a paw) |
| `parts[].layer` | 0 is the toy, 1 is clothing, 2 is something on clothing |
| `parts[].side`, `ordinal`, `pair` | the toy's own left/right. `ordinal` matches paired parts across views (left 0, right 1) |
| `parts[].views[v].mask` | visible pixels (PNG, image size, 0/255) |
| `parts[].views[v].amodal` | estimated full outline incl. hidden pixels, with `amodal_estimated: true` |
| `parts[].views[v].visibility` | full / partial / hidden |
| `parts[].views[v].depth` | number of parts in front of it (0 means nothing hides it) |
| `parts[].views[v].occluded_by` | ids of the parts that hide some of it |
| `parts[].views[v].landmarks` | pixel points. All parts get `c` (centroid). Parts with a parent get `base_c` (where they meet it). Ears, tails, limbs, fins and horns get `tip`. A head also gets `eye_l`, `eye_r`, `nose`, `mouth`, `mouth_l` and `mouth_r` from its face features. Labeler-given points are added |
| `checks[]` | `child_on_parent` checks that a part's outline touches its parent enough (held ≥ 5 %, sewn ≥ 12 %, embroidered/colour zone ≥ 35 %, failures name `mostly_on`). Sibling parts and background contact are neutral. A garment's contact with the toy it covers is neutral too. A joint hidden behind siblings gives `unverified: true`. `pair` checks mirror pairs |

```python
from amikit.partmap import load
pm = load("out/kitten-shark")
pm.mask("teeth", "q34")            # bool (H, W)
pm.mask("tail", "front", amodal=True)
pm.label_image("q34")              # int labels + ids
print(pm.tree())
```

## Examples (`examples/`)
* `previews/<toy>/labels.json`: the 4-view AI previews (front, q34, side, back) of fox, woodland-fox (a mushroom
  `held` by a paw), chibi-cat-frog-hoodie (frog eyes on the hood, kitten ears through it), bear-in-a-bee-costume
  (wing on the sweater, antennae on the head) and jumbo-octopus (tentacles; which tentacle is which across views
  is a best guess). The tables are in `previews/<toy>.py`; `python previews/<toy>.py` rewrites the labels.
* `fox-guide`: the guide fox, one q34 view (cut-out). It has 16 parts and all checks pass.
* `kitten-shark`: the AI preview of the kitten in a shark hoodie. It has 20 parts, and the teeth sit on the hood rim
  (45 % of their outline on the hood), so the check passes.
* `kitten-shark-3d`: the current engine render of the same costume, front and q34 views. The teeth fail the check
  with "teeth sit mostly on head (98 %), expected on hood". That is the bug the part map is there to catch.
