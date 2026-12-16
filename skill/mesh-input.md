# From a 3D mesh to a crochet pattern

The hamster with a scarf and seed and the red panda in a strawberry beret already have
labelled meshes. **Run these jobs locally.** No neural model, API key or network
request is needed. The optional image improves measurements of small facial features.
Image reconstruction and segmentation are separate upstream tasks.

## Run locally

With Amikit installed (Python 3.12+, `pip install -e .` from the repository root),
run `python -m amikit.mesh JOB OUTPUT --concept IMAGE`. Use a separate output
folder per run. For example, with the six supplied files in `models/` and the
original front views in `refs/`, run

```sh
python -m amikit.mesh models/hamster.json out/hamster --concept refs/hamster.png
python -m amikit.mesh models/panda.json out/panda --concept refs/red_panda.png
```

With just the six files, omit `--concept IMAGE`. The compiler uses mesh measurements
and default estimates for missing landmarks. Inspect `plan.json` under `landmarks.source`
for `concept+mesh` or `mesh+priors`. Use a single upright front view, whole toy in
frame, white or transparent background. A four-view sheet will confound face detection.

```python
from pathlib import Path
from amikit.mesh import generate

plan = generate(
    Path("models/hamster.json"),
    Path("out/hamster"),
    size=14,
    gauge=(0.5, 0.445),
    concept=Path("refs/hamster.png"),
)
```

`size` sets the target height in centimetres (9–35, default from the job or 14).
Measure a swatch of the intended yarn. `--gauge 0.5 0.445` gives the width of one
single crochet and the height of one row in centimetres. Width must be 0.35–0.65
and the height/width ratio 0.70–1.05.

## Input contract

Keep each job beside its GLB and NumPy array. Only the input basenames are resolved.
A minimal job looks like this.

```json
{"glb":"hamster_in.glb","labels":"hamster.labels.npy","size":14}
```

For the panda use `red_panda_in.glb` and `red_panda.labels.npy`. Legacy shell fragments
and absolute output paths in jobs are ignored. Never execute them.

Use binary glTF 2.0 with one mesh, one indexed triangle primitive and one embedded binary buffer.
Bake transforms into positions. Use +Y up, +Z toward the camera and +X toward
the viewer's right. Supply float32 `POSITION` and linear RGB `COLOR_0` for each
vertex. Texture-only colour is insufficient. Save a one-dimensional integer
`.npy` array with one label per final position in precisely the same order.
Exporting, welding, splitting or sorting vertices can invalidate labels even if
the counts still match. Overlay the labels on the exported mesh before use.

These are the measured conventions of the two fixtures. Left and right refer to
the front view. The dispatch in `mesh/api.py` recognizes these layouts only.

| Label | Hamster | Red panda |
| --- | --- | --- |
| 1 | Body and head | Body and head |
| 100 | Left ear | Lower body and limbs, including parts of the tail |
| 101, 186 | — | Left and right ears |
| 104, 149 | Left and right hind feet | — |
| 105 | Visible forepaw used to size the pair | — |
| 155 | Right ear | — |
| 200 | Scarf | Beret |
| 201 | Held seed | Green strawberry top |
| 300 | — | Residual base region in the supplied mesh |

Preserve real boundaries in the source. The compiler fits a stitch grid to
measured profiles and traces boundaries across triangles. It samples ear and
hamster hind foot loops and shoulder arcs. The hamster’s missing right shoulder
is mirrored from the left. See the trace data for per-seam grid errors. For instance, the panda's lower regions share a label and
the compiler uses position to isolate the paws and tail. A single front
image cannot establish the hidden geometry or guarantee an exact handmade fit.

## Optional prompts for an upstream model

Use these only when an asset is missing. Replace braces with the available
inputs. Give geometry work to a tool that can actually produce a mesh and
vertex labels. A language or vision model can supply review notes. Its notes
are for the operator and do not form a second Amikit input format.

### 1. Reconstruct from the original views

```text
Reconstruct {subject} from {front} and the available {side/back views}.
Use the front view as the identity reference. Keep the pose, overall outline,
head/body proportions, eye centres, gaze, brow angle, nose, mouth curvature,
cheek volume, markings, ear lining, toe divisions and asymmetric details.
Retain the exact prop grip and garment folds. For the hamster preserve the
puffed cheeks, blush, scarf knot, two ends and seed ridges. For the panda
preserve the face mask, ringed tail, tilted strawberry cap, pips and calyx.
Apply only details supported by this subject's references. Avoid restyling,
baked shadows and artificial yarn relief. Separate the anatomy under clothing
from the garment and the held object. Maintain one common coordinate frame.
Keep observed and inferred areas distinct in your review notes. Return a mesh
and aligned front, side and back previews. Flag uncertain hidden surfaces.
```

### 2. Mark borders and prepare the export

```text
Use {mesh}, {reference views} and {applicable label table}. Follow the real
part boundaries at ear roots, shoulders, feet, neck, tail and garment edges.
Inspect contact from both sides. A change of fur colour alone is not a seam.
Keep clothing removable when its opening or ties allow dressing. Separate
stitches that join garment parts from temporary contacts with the toy.
Preserve the volume under the scarf and the head under the cap. If a limb
merges with a prop, mark the contact and flag the uncertainty before export.
Keep a detailed source copy. Bake transforms and vertex colours. Export one
GLB primitive in +Y up, +Z front coordinates and labels in the final POSITION
order. Verify each region with front, side and back label overlays. Report
missing regions and ambiguous boundaries. If neither layout fits, stop before
assigning fixture IDs and provide the detailed source and region inventory.
```

### 3. Review only uncertain details

```text
Compare {reference} with {matched view of the compiled result} at the same
scale and orientation. List only visible discrepancies. For each give the
part, measurement or direction of error, evidence and confidence. Prioritize
eye spacing and level, cheek projection, smile, silhouette, contact between
paws and prop, garment clearance and visible colour boundaries. Separate
unobserved surfaces from errors. Do not rewrite rounds or invent hidden details.
```

## Reuse work without reducing quality

- Reuse an approved mesh and labels for every size, yarn and gauge trial. Run
  counting, colour charts, stitch validation and repeated exports locally.
- For upstream inference, cache the accepted result against the exact source
  bytes, ordered view roles, prompt, model revision and settings. Reuse it
  only when those inputs match. Keep originals at full resolution. Reuse an
  uploaded asset reference only if the provider supports it and it is valid.
- Keep the stable instructions first. Compact JSON separators while preserving
  string contents, image bytes and all distinct views. Do not shorten signed
  history or drop a second view because it looks similar. Request a targeted
  review only when an unresolved discrepancy needs visual judgment.

## Check the result

Read `pattern.ru.md`, `colors.svg` and `plan.json` together. Compare the assembled
`full.yarnify.txt` with `toy.yarnify.txt` and `wear.yarnify.txt` in the
[Yarnify3D editor](https://yarnify3d.com/crochet-editor). Preview-only joins
hold clothing in place in the full simulation. They do not instruct the
crocheter to sew clothing onto the toy. Check embroidery in the written
pattern as the editor receives it in comments.

The Python function returns the plan and writes the patterns, stitch plan, colour chart and a printable blocking guide in `blocking.svg`. To build
`model.glb` offline from a matching simulation, add `--points PATH` to the CLI.
Keep the original `full.yarnify.txt` beside the saved points. The separate
`--verify` option sends the pattern to Yarnify3D and requires `YARNIFY_RUNNER`
pointing to a local `yshot.cjs`. Neither flag is needed to make instructions.

## Adding a class

Collect aligned references, a vertex-coloured GLB, per-vertex labels and
a mapping of IDs to parts, paired sides, seam contours, contact regions,
wearable openings and hidden surfaces. Record the finished dimensions and
swatch. Include a hand-checked sample pattern and views for comparison.
A new layout needs explicit dispatch, measurement and construction rules,
plus tests for stitch arithmetic, seam references, clothing separation
and fit. Renaming the job or reusing the panda's IDs cannot add a class.

## Read the two geometry estimates separately

`model.glb` uses the physical editor’s saved stitch positions after rigid alignment.
`formed.glb` is a second estimate for pinning and stuffing. It uses a sparse
least-squares system to fit the core courses to the source rings and softly limit
the assembly to the original extents. The system links stitches, parent loops,
permanent seams and temporary clothing contacts. It does not predict tension,
material stretch, collisions or the feasibility of the suggested stuffing.
Compare `silhouette.svg` (free) and `formed.svg` (target) at the same scale.
Print `blocking.svg` at actual size, check the 5 cm scale and measure both axes
at the marked rows while filling. A poor free fit needs a physical fitting test,
even when the target view is close.

## Independent assembly checks

From the installed engine, set `YARNIFY_RUNNER` to the absolute path of the
site's `experiments/image-to-3d/tools/yarnify_preview/yshot.cjs`. Node must
be able to load Playwright. Run once per generated folder, using the real
editor only for new patterns. Append `--existing` to a verify command to
audit the points already on disk.

```sh
python -m amikit.mesh.verify OUTPUT --variant toy
python -m amikit.mesh.verify OUTPUT --variant wear
python -m amikit.mesh.model OUTPUT OUTPUT/toy.pts.json OUTPUT/toy.glb --variant toy
python -m amikit.mesh.model OUTPUT OUTPUT/wear.pts.json OUTPUT/wear.glb --variant wear
```

These GLBs use independent poses, so a loosened scarf appears as a strip.
Hiding a garment in the assembled view keeps its familiar pose. A leading
chain starts at ID 0 in the editor. A leading magic circle reserves ID 0
and starts visible stitches at ID 1. Written references remain one-based.

## Courses, dressing and lessons

The base courses intersect horizontal planes with triangles whose three vertices
belong to the core. Six rays per stitch refine an initial contour. Seams, large
gaps and surfaces behind other parts use the prior contour. Check
`plan.sections.parts` for accepted ray fractions by row. This fraction measures
the sampling step only. The output does not reconstruct every triangle.

The hamster uses a continuous body and head. The cheeks are shaped with local
increases, decreases, stuffing and two balanced needle passes. Colour changes
encode blush. The held seed is sewn at its lower half. Pass the removable
scarf under its free tip. The fitted preview samples the garment around the
neck and includes a local compression allowance. The underlying fabric joins
adjacent rows through changes in stitch count. The knot and hidden areas are
estimates. Test these against a stuffed sample.

For labelled jobs add `--video` with `--verify` or `--points`. To reuse the same demonstration
frames across projects, run the following with Node, Playwright, Chrome,
esbuild, Three.js and FFmpeg on PATH or in the local module search path.

```sh
python -m amikit.mesh.video out/hamster out/panda
```

The silent MP4 uses the fitted GLB, motion examples for a right-handed
crocheter and row cards from the generated pattern. Hand and hook poses
constrain a continuous thread with a fixed arc-length budget per example.
The contact solver approximates interactions with the hook and adjacent strands.
The remaining toy rows and assembly instructions are presented as cards.
No extra neural calls are made.

The gesture sequence follows [Lion Brand](https://www.lionbrand.com/pages/how-to-crochet-making-single-crochet)
and [PlanetJune](https://www.planetjune.com/blog/amigurumi-help/how-to-crochet-an-invisible-decrease/).
The face shaping steps draw on [Stitches n Scraps](https://stitchesnscraps.com/tutorial-needle-sculpting-amigurumi-doll-face/).

## Fused seated scan

Use the following command with a dense, fused, Y-up GLB facing +Z. The
tested shapes are a seated fox with a hanging scarf end and a bare teddy
with round ears, forward soles and embedded vertex colours. Keep the whole animal in view.

```sh
python -m amikit.mesh fox-hf.glb out/scan --anatomy seated-scarf --size 16 --gauge .36 .366 --concept fox.png
python -m amikit.mesh bear.glb out/bear --anatomy seated --size 16 --gauge .36 .366
```

The same options work after `python -m service mesh` in the engine service.
The default `--anatomy auto` tries this route when a single shell hits a
branched cut. Use `--anatomy single` to reject branches.
`--anatomy seated` detects the scarf from the off-centre depth relief and
checks for a tail against the side surfaces. `seated-scarf` requires the scarf. The seated preset
estimates relative locations, fits oriented regions to surface samples and
normals, integrates the measured wall lengths and closes occluded surfaces
under seams. It assumes a seated pose with raised ears, a protruding muzzle and paired paws. Other poses,
clothing or species need separate validation. No remote calls are used
unless verification on Yarnify3D is requested.

The GLB determines the rows and attachment points. Vertex colours and UV textures
are sampled separately for each part using the surface normals. A paired
dark eye region can become hardware. The stem and arcs of a thin mouth
are traced to actual stitch references for embroidery. An optional front
cutout supplies colour zones on unpainted fox scans. A colourless input
without that image uses the preset palette and omits face annotations. `segments.npy`
contains the inferred labels in loaded vertex order. The label map and
source SHA-256 are in `plan.json`. Negative labels identify excluded base
samples and the two wearable components. Never use this array as a labelled
hamster or panda job.

`formed.glb` is the fitted shape at the stitch locations. `scan-audit.png`
compares projected stitch surfaces with the full source from three angles.
The centre and height of each box are normalised. The source may include a
reconstruction floor. `formed.json` uses physical-scale outer envelopes
including yarn. With `--verify`, `model.glb` instead uses simulated stitch
positions and `silhouette.json` measures those outer envelopes.
`full.yarnify.txt` includes temporary garment pins. Use `pattern.ru.md`
for the removable scarf and finishing embroidery. Check a real gauge swatch
before crocheting. The sample 3.6 × 3.66 cm per ten stitches and ten rows
was chosen using editor measurements and has no physical validation.

For a regression run set `SEATED_SCAN` to the source file with `fox.png`
alongside it. Set `SEATED_BEAR` to the vertex-painted test GLB, which
can be generated with `python -m amikit.mesh.bear_fixture bear.glb`. Run
`python -m unittest amikit.mesh.test_scan amikit.mesh.test_scan_rgb`.

## Unlabelled single-piece input and calibration

Use an upright single-piece GLB with embedded buffers and images. The loader
reads baked vertex colours or an embedded base colour texture. The Y axis
is vertical, +Z faces the viewer. Arbitrary names are supported by the
compiler. Use one solid body with a single outer boundary on each horizontal
plane. Split branching limbs, clothing, disconnected pieces and deep cavities
beforehand. The radial sampler chooses the outermost intersection. It reports
the fraction of accepted rays and the fraction with multiple surfaces in
`plan.sections`. An unsupported shape can fail validation or lose hidden detail.
For the two labelled animals keep using the JSON job and segmentation.

```sh
python -m amikit.mesh example.glb out/first --size 14 --verify
python -m amikit.mesh example.glb out/second --size 14 --calibrate-from out/first --verify
```

Omit `--verify` to generate a direct GLB pattern and its constrained preview
offline. Only a verified first pass can feed calibration. Pass a different
output folder to retain both results. Calibration compares the simulated
height and combined transverse spans with the original, damping the
correction before selecting stitch counts and courses again. The same
geometry hash, gauge and target height are required. Always compare both
sets of measurements and the actual editor views. A smaller height error
can come at the cost of more tension in the shaped piece.

The direct preview links neighbouring posts as well as both daughters of
an increase or both parents of a decrease. Iterated position corrections
reduce link-length error under a soft template constraint. `elastic.json`
reports relative link error and displacement. It is an estimate of
deformation on a jig. It cannot certify stuffing pressure or yarn stretch.
The printable pattern includes width and depth checkpoints and can add
needle shaping for prominent periodic grooves. No image-to-mesh or neural
request is involved.

## Interactive hook

Run `node mesh/lesson/player.cjs OUTPUT/hook.html` from the engine package
with esbuild and Three.js on NODE_PATH. Open the file offline. Drag the
scene, seek, step by 40 ms, or switch to quarter speed. The player and video
share the same hand rig and solver. The cord uses 50 Hz updates and fixed
material nodes at 0.88 mm spacing on the active segment. It locks the
finished fabric and projects length, bending and approximate contact
constraints. The scripted captures and releases do not model free crochet
or a complete friction law. The MP4 uses 25 fps, a close-up and a pause at
the end of the draw. Each technique starts on its own swatch.

Build the site preview after generating the two animal folders. It detects
`hook.html` and the optional demonstration folders `avocado/` and `gourd/`
alongside their source GLBs in `input/`. The comparison page contains the
actual source geometry. For measured editor output, see `check_0.png` and
`silhouette.json`. For the blocked preview see `formed.glb` and `formed.json`.
Both metrics compare four exterior scan-line envelopes. They miss internal
gaps. The panda tail attachment now follows the top of the curled tube, so
the feet can reach the ground. The cap, feet and leaf placement are also
fitted locally to the measured surfaces.

## Face relief, paint and hollow ears

The two labelled animal layouts support local measurement without a vision
request. For the finer 14 cm examples use `--gauge 0.38 0.34` with the
matching concept. Use the same gauge and concept when reusing points.
The 10 by 10 gauge swatch measures 3.8 by 3.4 cm. Regenerate the editor
points whenever the full pattern changes.

* `colorfield.py` samples the segmented surface at nine locations per
  post. Both daughters of an increase share a yarn. The forehead, cheek
  islands and central bib appear in the row instructions and colour chart.
  The palette thresholds assume these warm animal coats.
* `relief.py` locates paired protrusions on the hamster after subtracting
  the broad head curvature. The panda uses paired dark vertex clusters for
  its eyes and eyebrows. A projected depth scan follows the raised snout
  and clips the lower edge to the cream chin. The measured loop drives
  the stitch count and individual seam addresses. Small needlework,
  including the smile, still uses the concept and construction rules.
* `ears.py` cuts the ear triangles in planes normal to each temple axis.
  Front and back are retained separately. A single phase and winding
  register all courses to the seam. An inner dip may add a tightening
  instruction. When the cuts are incomplete the existing ear pattern is
  retained. Inspect `forming.json` for possible winding reversals and
  degenerate rounds. This is a diagnostic, and a sharp bend can trigger it.
* The fitted GLB represents hand shaping, needle finishing and pinning.
  Yarnify simulates the exported stitches and joins. It does not perform
  all the finishing operations. The fitted result is a construction guide.

For the two 14 cm jobs, run `node compare.cjs INPUT PREVIOUS CURRENT`
from the fidelity preview tools. Each output folder needs both
`hamster/formed.glb` and `panda/formed.glb`. The comparison uses one
orthographic scale and ground plane. `paint-iou.json` measures the overlap
of light-coloured pixels in fixed frontal windows with lighting disabled.
This metric does not measure depth, eye placement or the physical result.

## Measured photographs and multi-part fitting

Use a clean white background and a single upright front view. For a
simple blue and cream bird or green fruit the silhouette tool writes
a closed mesh and facial measurements beside the input image. Use a
dedicated input directory as matching .glb and .portrait.json files
will be replaced. The default front-to-back depth is 85% of the width.
Change it with --depth if a side measurement is available.

    python -m amikit.mesh.portrait_input input/pear.png
    python -m amikit.mesh input/pear.glb pear --gauge .38 .34 --portrait input/pear.portrait.json
    python -m amikit.mesh.fox input/fox.png fox
    python -m amikit.mesh.verify fox --timeout 180

The fox is a separate worked example with hand-traced cross-sections
for the supplied image. Its profile guides, placement and inferred
depth are specific to the pose. The shared loft module converts
sections into rows spaced along the wall, distributes posts by arc
length, chooses legal increases and decreases and pairs seam positions
to distinct parent posts. The closed torso and head use an attachment
circle, the muzzle and feet use forward-facing sections. Satin stitches
are applied after assembly. The open scarf is independent. Temporary
pins in the full editor export are omitted from the toy and wear exports.
The proxy GLB shows the panels before eye fittings and embroidery.
Timing in timing.json excludes interpreter startup and online verification.

The seated panda uses a folded shoulder at the last torso round. The
two layers share a contiguous run of posts. Do not stuff the final three
arm rounds. The fitting stage spreads inner-arm tension and checks for
reversed winding on the way into the neck. Check compare-shoulder.png
and forming.json after regenerating with a matching editor run.
The neutral relief view separates the old eye paint from measured peaks.

### Studio photographs and seated scans

For a front-facing unpainted GLB, project the transparent front cutout before compiling.
Keep the source file. The first command requires a new GLB output path.

```sh
python -m amikit.mesh.scan_dye source.glb cutout.png yarn.glb
python -m amikit.mesh yarn.glb out/seated --concept cutout.png --size 16 --gauge .40 .40 --anatomy seated
python -m amikit.mesh.verify out/seated
```

This projection estimates up to ten yarn colours from lit samples. Shadows, the
back of the toy and markings hidden under clothing need visual review. The
compiler uses the painted scan and front image together to estimate sole width,
limits the shoulder circumference against the wrist and head, and compares both
sides. See `scan.limb_widths_cm` in the plan. On painted scans automatic scarf
detection requires a contrasting colour at the neck and on the hanging end.
For a matching-colour scarf use `seated-scarf` when the mesh supports it.
Compare the simulated garment and limb poses with the reference even when
all stitch IDs match. Changing the gauge requires a new swatch and simulation.

### Optional material guidance

For each photo, ask a vision model once for a JSON colour guide and cache it by image hash.
Do not send vertices, patterns, other views or API credentials. Reuse the same JSON to
try other stitch gauges. The test guides were annotated from the previews. Automatic
vision requests are not part of this offline command.

```sh
python -m amikit.mesh.scan_materials out/seated out/guided guide.json cutout.png
python -m amikit.mesh.verify out/guided
```

Suggested message for the vision model

> Return only JSON with yarn and parts. Name the fewest distinct yarns that explain
> the visible design, excluding shadow, light, eye hardware and embroidery. For
> each yarn key supply ["#rrggbb","Russian colour name"]. Use the lit midtone.
> Map default, Body, Head, Ear, Muzzle, Nose, Arm, Foot, Tail, Scarf and Scarf End
> to yarn keys. Omit absent parts. For two-tone parts use {"base":"key"} with
> optional sample (allowed additional yarn keys on the front), mask (true for a
> dark eye patch), cheeks or lining (one yarn key), end or pad ([key, fraction
> from first row]), toes (key), bib ([key, half width, top, bottom] in body
> fractions measured from the bottom). Use Arm L and Arm R only for an asymmetric
> design. Use the photographed colours, never transfer clothing dye to the toy.
> If the eyes sit inside dark markings, optionally include top-level eye_centres
> as [[x1,y1],[x2,y2]] from left to right. Divide x by the full cutout width
> and y by its height, measured from the top left including transparent margins.
> Omit uncertain landmarks.

Example for a pale muzzle, ear lining and a removable contrasting scarf

```json
{"yarn":{"f":["#e76126","оранжевый"],"w":["#fff2da","молочный"],"t":["#199fa3","бирюзовый"],"b":["#60321f","коричневый"]},"parts":{"default":"f","Head":{"base":"f","cheeks":"w"},"Ear":{"base":"f","lining":"w"},"Nose":"b","Muzzle":"w","Scarf":"t","Scarf End":"t"}}
```

The guide changes stitch colours in both exports. It does not update the source mesh
or the shaping. With eye_centres it also snaps the eyes to head stitches.
The optional eye_mm is the hardware diameter in millimetres (default 10).
The full Yarnify text includes temporary garment pins. Keep the
manually attached garment removable. Inspect the simulated result for tilt and
separation and check the original materials before releasing a pattern.
