# Shape fit: outlines in the pictures -> the 3D form of every part

`python -m amikit.shapefit <partmap_dir> <out_dir> [--height-mm 200]` reads an `amikit.partmap/1` folder
(`partmap/PARTMAP.md`) and writes `shapefit.json` (`amikit.shapefit/1`), `fit_overlay.png` (the picture's outline in
red, the fitted parts in blue, per view) and `turntable.png` (the fitted solids with their colour zones from 5 sides).

Every solid part (not markings, eyes or embroidery, which become colour zones and face items of the part they are
drawn on) is a generalised cylinder, the form a piece worked in rounds takes:

- `frame`: `origin_mm` (the start: magic-ring end), `axis` (start -> end), `front` (the part's az 0). Toy space: mm,
  x = toy's left, y = up, z = front; az +90 = axis x front.
- `profile`: rows `[s_mm, rx_mm, ry_mm, cx_mm, cy_mm]` every 2 mm along the axis: rx side to side, ry front to back,
  cx/cy the slice centre's offset (a lopsided or softly bent piece). `start`: head `top`, body `bottom`, the rest `tip`.
- `attach_mm` (the end on the parent), `thickness_mm` (flat pieces), `method` (`visual_hull` | `single_view`).
- `colour_zones`: `main_colour` and zones `[{colour, shape: [[s_mm, az_deg], ...]}]`, read by classifying each
  pixel to the toy's yarn colours (k-means in Lab on a texture-smoothed picture, shades of one yarn merged) and
  mapping it onto the fitted surface. A central part seen from one side gets the other side by mirroring.
- top level: `face` (safety_eye s/az/size, brow and mouth as `line` [[s, az]...], blush), `palette`, `iou`.

## How the form is found
- **Two or more views** that see a part (>= 30 deg apart): visual hull. A voxel survives when it projects inside
  the part's outline in every view (inside the toy's silhouette where the part has no outline). Per 2 mm slice
  the ellipse is fitted to the hull's extent across each view's own image directions (exact there), not to the
  hull's corners (a hull from 4 square-on views has rectangular slices, 15 % too fat if averaged).
- **One view**: the outline gives the axis and the width per slice; depth = width x a prior per kind (head 0.88,
  body 0.92, tail 0.85, ear 0.30); the part's depth comes from where it meets its parent (in front of it unless
  the parent hides it; heads and ears sit in the middle of the parent's depth).

## Accuracy (test_shapefit.py)
- Known toy, 4 views (0/90/180/270): silhouettes from views the fit never saw (18/35/135/225 deg) match at
  IoU 0.95-0.97; max widths within 0.6 mm (head 52 x 40 mm recovered as 52.6 x 40.1). With AI-like inconsistent
  views (each shifted up to 3 px, outlines +-2 px) IoU 0.94-0.96, widths within 2 mm. Weakest: a part whose axis is
  oblique to every view (tail leaning back) is up to 7 mm too deep; a 3/4 view fixes that.
- Guide fox, one view (az 18): reprojection IoU 0.979 on that view (self-consistency only; the depth is a prior).


## Worn pieces, spines and dark yarns

- A worn clothing piece covering at least a third of the root's outline (a bee costume, a hoodie) is fitted as the body
  (`fit_as: "body"`: start bottom, vertical axis); a hood is fitted as a head (`fit_as: "head"`: start top, axis down).
  `kind` keeps the labeler's kind.
- Tube parts (leg, arm, tail, tentacle) get `spine`: the outline's skeleton in the view that shows most of the part,
  lifted to 3D at the part's mean depth, ordered attach → tip, every 3 mm, with `radius_mm` per point,
  `path_mm`, `chord_mm`, `turn_deg` and `curled` (path/chord >= 1.2 or turn >= 120 deg). The engine sweeps a tube
  along a curled spine. The spine is planar in its view (one depth), so it bends in that view's plane only.
- Palette: a colour far darker than another of the same hue but nearly as saturated is a separate yarn
  (dark brown socks), not a shadow.

## Shells, mushroom pieces, per-slice depth

- Worn shells (costume, hoodie, hood) are measured on the garment plus what it wraps and the upper half of a leg that
  hides its lower edge, convex-hulled per view.
- A two-tone accessory whose second colour is a real block joined to the first (a mushroom's stem) is split into
  `<id>_stem` (upright, start bottom, keeps the parent) and `<id>_cap` (dome, start top, sewn on the stem). Spots on
  the cap do not split it. A stem seen in several views is measured in its clearest view only.
- Heads, bodies and shells get per-slice depth (ry) and forward offset (cy) from the most side-on view, kept when it
  fits the other views better (`depth_from`: view and blend).

## Generic garments, 3D spines, batch

- Garment shells are found by coverage, not names: clothing covering >= half of a head parent is a head shell; worn
  clothing covering >= 35 % of its body is a body shell ("hood" in the id still marks a hood).
- Curled spines get depth: offsets at 5 control points along the spine toward the traced view's camera are searched to
  cover the part's outline in the other views (`depth_from_views`, `other_views_iou`). `iou_straight` / `iou_tube`
  compare the straight profile with the tube; `render_tube` says which one matches the pictures better.
- `python -m amikit.shapefit <folder of part maps> <out> --batch` fits every `<slug>/partmap.json` into
  `<out>/<slug>/` and writes `summary.json` (trusts front and q34 when present).
