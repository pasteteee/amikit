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
