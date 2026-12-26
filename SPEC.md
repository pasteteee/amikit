# amikit toy spec (v1)

One JSON file describes a toy completely: pieces (as crochet rounds), how they are sewn together, the face.
The engine derives everything else from it: the 3D shape of every piece from its stitch counts, the yarn relief,
the renders, the GLB, the written pattern. Edit the spec (by hand, through `amikit/edit.py` ops, or in the
editor) and rebuild; never edit a mesh.

```bash
# from amigurumi-lab/, with ../.venv
python -m amikit.build amikit/toys/teddy.json ../out/amikit/teddy --ref <concept.png> [--fast]
#  -> view_front/34/side/back.png, sheet.png (reference first), flags.txt, PATTERN_RU.md / PATTERN_EN.md
```
Build takes ~4 s (`--fast` ~3 s). Read `flags.txt` after every build.

## Frame and units

- Millimetres. World: **X = the toy's left** (viewer's right in the front view), **Y = up**, **Z = front**.
- Every piece has its own axis from its **start** (magic ring / chain, round 1) to its **end** (last round).
- `az` (degrees) is a direction around a piece, measured from that piece's front reference: 0 = front,
  +90 = toward the toy's left (+X), -90 = toward its right, 180 = back. For a piece whose axis points forward
  (a muzzle) the reference is "up": az 0 = top, 180 = bottom, +90 = toy's left.
- `round: r` = the middle of round r of that piece; `12.5` = between rounds 12 and 13; `"end"` / `"start"` =
  the centre of the last / first round (a pole for closed pieces, the opening's centre for open ones).

## name, title

`"name": "teddy"` (an id), `"title": "Teddy bear"`, optional `"title_ru": "Мишка Тедди"` (the Russian pattern's
title), optional `"subject": "bear"` (the animal for the library audit; default from the name). `"faceless": true`: a flower or
another thing without a face: its embroidery is written without the words about eyes, nose and mouth.

## yarn

```json
"yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
```
`stitch_mm` / `round_mm` are the gauge (width of one sc, height of one round). They scale the whole toy.

`"fibre"`: what the toy is crocheted from (`yarns.py`). The counts and the size stay the same; the pictures, the GLB
and the pattern's materials follow it. A part may name its own (part key `fibre`): a teddy bear with a smooth cotton
muzzle and ears, which is how such toys are really made.

| `fibre` | Looks like | Good for |
| --- | --- | --- |
| `cotton` (default) | crisp stitches, a few loose fibres | most toys, everything small |
| `wool` | softer stitches, a light fuzz, matt | sheep, winter clothes |
| `mohair` | a cloud of fine hairs, stitches only just seen | cats, bunnies, chicks |
| `teddy` | boucle: plump little curls, no stitch seen | bears, lambs, poodles |
| `plush` | fat velvet loops (chenille; the same as "chenille" in `weight`) | big cuddly toys |
| `fur` | a long silky pile, combed down | manes, monsters, a fluffy dog |

In `mohair`, `teddy` and `fur` the stitches can hardly be seen: the pattern tells the maker to count with a marker and
by touch. Keep the face (muzzle, eye patches) and the clothes in cotton there.

Part key `fluff`: a pile on one piece, or on some of its stitches - hair brushed out of the yarn, or a strand of fur or
boucle yarn worked in with it. It changes no stitch; the pattern lists the yarn, where it is held and how to comb it.
`{"amount": 0..1, "length_mm": 14, ...}` or just the amount.

| Key | What it does |
| --- | --- |
| `only`: [colours], `rounds`: [first, last] | only the stitches worked in these colours / in these rounds (a lion's mane, the tuft of a tail, a horse's fetlocks) |
| `comb` | `back` (from the nose, the default), `down`, `tip` (along the piece to its first round), `point` (gathered into a tip), `crown` (from the top of the head all round, over the forehead, trimmed above the eyes) |
| `lift`, `droop` 0..1 | how far the hair stands off the fabric; how much it hangs |
| `density` | 1 = a soft halo, 2-3 = no stitch seen |
| `locks` 0..1 | long hair gathered into locks (a Yorkie, a Highland's fringe) |
| `tips`: colour, `spiky` 0..1 | what the hairs end in; rolled to points (a hedgehog's spines) |
| `curl` | plump boucle curls in place of hair (a sheep, a poodle, a bichon) |

The hair takes the colour of the stitch it grows from, stays off the eyes, the nose and the mouth, and is short round
them. What wants a colour of its own (a mane) is a colour zone with the pile `only` on that colour.

## colours

`"colours": {"brown": "#9c5428", "tan": "#dcb488"}`: names used everywhere else. Use the colour as it looks in a
photo (the renderer is calibrated so a lit front surface shows that colour, in its own hue up to the white point;
`python -m amikit.calibrate` prints how true it is on this GL backend, `--write` measures the backend's own curve). `black` and `white` exist by default.
Common English names (brown, tan, pink, sage, ...) are translated in the Russian pattern; for others add
`"colour_names_ru": {"tabby": "серо-коричневый"}`.

## parts

```json
{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 6"],
 "colour": "brown", "end": "closed", "stuff": "firm",
 "colours": [{"rounds": [10, 14], "az": [-30, 30], "colour": "white"}],
 "flatten": 0, "squash": 0, "bend": {"deg": 60, "at": 5, "over": 2}}
```
- `name_ru` / `name_en`: the piece's name in the written pattern (otherwise taken from the id: head, ear, ...).
- `layer`: `"character"` | `"clothing"` | `"accessory"` - what the site's 3D viewer shows the piece with (its
  layer switcher: All / Character / Clothing & accessories / By parts). Optional; see "Viewer layers" below for
  what a part without it is taken for. A face item may carry `layer` too.
- `group`: the id of the thing the piece is a piece of (a pinafore's bodice -> `"dress"`), one line in the
  viewer's "By parts" list. Optional: `bandana_bib` already groups with `bandana` by its id.
- `rounds`: steps, expanded to stitch counts (checked: max +100% / -50% per round):
  `mr N` magic ring (any N; more than doubling in one round is allowed only as "3 sc in one stitch") ·
  `ch N` chain-oval start: round 1 has **2N** stitches (sc along both sides of the chain,
  3 in the turns); the straight part is N-2 stitches long and runs side to side unless `oval_axis: "front"`
  (front to back: a sitting body longer front-to-back, a foot); increases go around the two turns ·
  `inc K to M` (+K per round up to M) · `inc K xT` · `dec K to M` · `even T` · a bare number (one round with
  exactly that many) · `inc 6 to 36 every 2` (an even round after each increase round) · `blo N` / `flo N`
  (back/front loops only: a crisp fold line, e.g. the edge of a flat sole) · `popcorns every K [from O]` (a round of
  sc with a popcorn - 5 dc in one stitch closed together, a bobble on the right side - every K stitches, starting O
  stitches later; the count stays the same: fleece, berry seeds, textured bands; alternate `from` between rounds) ·
  `hdc N` / `dc N` / `tr N` (one round of tall stitches, 1.5 / 2 / 2.6 plain rounds high; N optional = same count) ·
  `mr N dc` (a magic ring of tall stitches) · `seed` (sc and dc by turns: a pebbled texture, keeps an even count) ·
  `loops N` (a round of loop stitch, N optional: a long loop hangs from every stitch; their length is the part's
  `loop_mm`, default 14).
- `rounds` that start with `panel N`: two equal halves worked flat in turned rows, sewn together round the edge and
  stuffed (an old side-view elephant, a cuddle cat). Row 1 has N sc; then `even k`, or changes at an edge as seen from the
  front of the piece: `L+1` left, `R-1` right, `B+1` both, `E+2` spread along the row, also together, `x3`, `every 2`
  (`"L+1 R-1 x3"` = three rows that lean to the left). 1-2 st are increases / decreases, 3 or more are chained on or left
  unworked. `"even 1 pop 6 from 2"` / `"R+1 pop 6"`: one even row with a popcorn every 6 stitches (a lamb's fleece). The
  flat sides look along az 0 and 180, the seams lie at az +-90; positions count rows as rounds. A colour
  zone with `az: [-90, 90]` colours the front half only. `end: open` leaves the last row unsewn (the top of a leg).
  Part key `seam_front: true`: the right edge lies at az 0 and the flat sides at az +-90 (an animal in side view with its
  head to the front; ears, legs and eyes can then be mirrored). Part key `gusset: 8`: a strip 8 stitches wide sewn between
  the halves all round (a thicker body).
- `end`: `closed` (finished by decreasing and pulling the hole shut) or `open` (left open and sewn on by the
  opening).
- `stuff`: `firm` | `medium` | `light` | `none` (default firm for closed, none for open). Stuffing is physics: a
  firm head bulges, an unstuffed open cup keeps its crochet shape.
- `colour` + `colours` zones (stitch-exact colour changes; later zones paint over earlier ones):
  `{"rounds": [first, last], "az": [from, to], "colour": c}` a band/rectangle; optional `"zigzag": {"teeth": 7, "amp": 1.3, "edge": "end"|"start"|"both", "phase": 0}` creates a furry/flame zigzag transition across 2-3 rounds (fox tail tips, fur borders);
  `{"shape": [[round, az], ...], "colour": c}` any polygon in (round, az) (V-shaped bibs, heart faces, blazes);
  vertices are literal (straight lines in round/az), so a shape across the back is written with az past 180;
  `{"ellipse": {"center": [round, az], "radii": [rounds, degrees]}, "colour": c}` (patches, eye masks).
  `{"stripes": {"every": E, "width": W, "rounds": [r0, r1], "az": [a0, a1], "phase": 0}, "colour": c}` periodic
  stripes on any piece: rounds r0 + phase + k*E ... + W-1 inside [r0, r1] (`every` default 2, `width` 1, `rounds`
  default the whole piece), all round or only between a0 and a1 (`az` optional: a tabby's dorsal stripes stop at
  the flanks with `[120, 240]`, leg bands go all round). On a body, a limb, a tail alike;
  `{"spots": [[round, az, r_round, r_az], ...], "colour": c}` any number of ellipses in (round, az) (hip, leg and
  back spots of a coat), each like an `ellipse` zone. Both are stitch-exact colour charts: the written pattern lists
  the colour runs of every round and `reverse` reads them back.
  `{"inner": true, "colour": c}` the inside of an ear, shaped like the ear: a spoon ear's whole hollow (the front
  wall between the side folds, `margin_st` 1 stitch of rim left, `width` 0..1 default 1), a dish ear's face rounds
  minus `margin_rounds` (1), a flattened ear's middle `width` (0.62): one steady band for the whole ear, which gets
  wider and narrower with it, never steps to the side and is round at its ends (`rounds` ends it above the seam);
  `from` (3) keeps the tip in the ear colour. The stitches of the inside narrow evenly to the tip, also where the ear
  itself goes on for some even rounds, and a small ear keeps its rim. Use it instead of an oval applique on pointed /
  long ears (a coloured inside wants a `spoon`, which the ear preset's `inner` key and the `inner_ears` op set). Part key
  `"inner": "pink"` works on an ear written round by round too (custom `rounds`, `soft: "ear"`, a traced ear): it becomes
  this zone, the same crocheted inside;
  `{"patch": {...}, "colour": c}` a patch placed in millimetres on the surface: `at` {round, az} on this piece
  or on `on` (another piece), or `eye`: "L"/"R" (follows the eye when it moves); `size_mm` [w, h] or d;
  `offset_mm` [out, up] (out = away from the toy's middle line, up = the toy's up along the surface); `rotate`;
  `wobble` 0..0.5 + `seed` (an irregular coat patch); `mirror: true` both sides; `exact: true` = the patch stays
  where its anchor says on both copies of a pair (a spot on one side). Several pieces can name the same patch:
  each colours the stitches the ellipse reaches (a spot under the eye spreads onto the muzzle). Made by the
  `spot` / `marking` ops (amikit/custom.py);
  `"side": "L"|"R"` on any zone: only on that copy of a mirrored pair;
  `"within": {"center": [round, az], "radii": [rounds, degrees]}` on any zone: only inside that oval (the marks of a face in
  the opening of a hood).
  Stitch centres inside get the colour - where the stitch really sits: stitch columns drift along the spiral
  (0.1 st per round), and zones take that into account, so a zone drawn at az 0 stays on the face's centre line
  in every round; the written pattern lists exactly the same stitches. On the right-hand copy of a mirrored pair,
  zones are mirrored (az flipped).
- `flatten` 0..1: the piece pressed flat along its front reference (unstuffed ears, flat arms, a tail).
  Width grows as it flattens (a flattened 12-st tube is ~6 st wide).
- `cleft` mm (closed pieces, with `flatten`): a stitch pulls the middle of the closed top down by so much, the rounds
  under it go along less and less: the two lobes of a puffy heart worked in one piece from its point
  (`mr 4, 6, 9, 12, 15, 18, even 1, 12, 6`, `flatten` 0.5, `cleft` 4.5). The pattern says how to pull it in.
- `spoon` 0..1 (open, unstuffed pieces; replaces `flatten`): the cup or cone is pressed side to side only partly — the
  front wall pushed into the back wall: two sc layers (~3 yarn thicknesses apart) with rounded folds at the sides, a
  hollow front (the sag grows with the amount) and a rounded back; the opening stays a curve and is sewn following
  the parent. Pointed ears 0.35, long ears 0.3, floppy ears 0.45. The pattern says «ложечка … (spoon N %)» with the
  depth, thickness and width in mm. **Plump ears:** `"stuff": "light"` on a spoon ear puts a thin layer of stuffing
  between the walls: the ear is ~1.9x as thick (DK: ~11 mm) with thick rounded edges and still hollow in front
  (`medium` 2.6x); the pattern says «Набейте слегка — тонким слоем… Затем сформируйте ложечку». Concept-style soft ears
  (puppy drops, lop bunny cups, big fox cones, kitten cups) look right this way; a bare two-layer spoon reads as a thin
  cup. A lightly stuffed pressed ear is still a soft piece: it lies on what it meets and does not hold other pieces off.
- A satin nose (`id` / `role` nose) is laid ALONG the surface: its `width_mm` x `height_mm` are walked over the piece from `at` (a nose as wide as a muzzle's tip wraps the tip like a button; projected flat it lost its lower half and lay on top like a lid).
- `cup` 0..1 (on a `spoon` ear): pinches/curves the lower ear corners forward into a deep 3D cup with thick rolled side rims (`cup: 0.65-0.85` for fox/cat ears).
- `curl` 0..1 (on a `spoon` ear): both side edges roll forward along the whole ear, its section a U instead of a flat spoon (1 = the edges turned 110° forward, rolled in): a deep hollow with thick rolled rims, the same fabric bent, not stretched. The pattern says to roll the edges, sew the base on in a U and catch each rolled edge with 2-3 hidden stitches («(curl N %)»). The service reads it from the front picture: a crown ear's middle darker than its lit edges.
- `sculpt` (opt-in list on stuffed pieces): localized amigurumi shaping domes/indents in `(round, az)`, e.g. `[{"at": {"round": 13.5, "az": 72}, "radii": [4.5, 42], "mm": 6.5, "mirror": true, "kind": "cheek"}, {"at": {"round": 13.0, "az": 0}, "radii": [3.5, 28], "mm": 4.5, "kind": "snout"}]` for sculpted puffy cheeks, gentle snout volume, or foot insteps (positive `mm` bulges out, negative indents).
- `soft`: `"head"` | `{"form": "head", "profile": [[u, rho], ...]}` (a head traced off a concept's outline:
  `presets.traced_head_rounds` - at a share `u` of its rounds the girth is a share `rho` of the widest) | `"ear"` |
  `{"form": "body", "profile": [[u, rho], ...]}` (an open body traced the same way, bottom up:
  `presets.traced_body_rounds`, rho at u = 1 is the open edge's share) | `"horn"` | `{"form": "muzzle", "w": 22}` — the piece keeps its v6 soft form through edits: after a
  resize (`custom` op `shape`) the rounds are written again as `presets.plush_head_rounds` / `soft_ear_rounds` / `horn_rounds` (one steady cone) /
  `snout_rounds` for the same number of rounds and the same width (`presets.reshape`). Set by the presets
  `cute_head` with `cheeks`, `muzzle`, `ear` kind `upright`; the rounds stay plain, real rounds.
  A muzzle's key may carry a measured form: `{"form": "muzzle", "w": 20, "profile": [[u, rho], ...], "span": 6}`
  (`presets.snout_profile` turns a snout's outline - depth behind the tip -> half height, mm - into `profile`: the
  half height as a share `rho` of the root's at a share `u` of the walk along the surface). `snout_rounds(w,
  length, chain, profile=, span=)` then counts the rounds off THAT form (the chain's own round first, never
  narrower, at most +6 a round); rounds past `span` are straight, so a lengthened snout keeps its form.
- An open stuffed piece whose last round(s) widen after straight rounds, or whose last two rounds widen faster
  than the ones before (a skirt: a soft muzzle's base), is seated following the parent's curve (as
  `seat: "curve"`) without being told, and its rim (or that of any entry with `seat: "curve"`) is eased onto the parent over as many rounds as the far side
  of the rim has to reach (up to 45 % of the piece, instead of `conform_span` 1.6: no lip folded under a muzzle
  sewn low on a round head): the rounds say it, so the written pattern alone gives the same model.
- `dish` 0..1 (unstuffed cups, open or closed): the cup is pressed along its axis — the magic ring becomes the centre
  of a concave front face (rounds up to the first widest round lie as a disc), the rounds after it roll back into a
  thick rounded rim (at least two layers + the fold; more rounds at full width = a fatter rim) and lie behind as a
  second layer (decreases pull it in). Place it with `attach: "edge"` (stood on its rim, sewn by the lower arc,
  `face` = where the hollow looks, `sink` ~0.55 x its radius). Round bear/quokka/capybara/otter ears, 0.5. The
  pattern says «тарелочка … (dish N %)», which rounds form the face and the rim, and how many rim stitches to sew.
- `preset` (expanded before anything else into plain rounds and keys; your own keys win; `"crown": "round"` on a
  cute_head gives a domed crown — counts following a sphere, fewer straight rounds — instead of the flat-topped one):
  `{"preset": "ear", "kind": "round"|"pointed"|"long"|"floppy", "max": N, "length": L}` — designer-consensus
  rounds (`max` default from the head's widest round x the library median for that kind) + `dish` 0.5 (round, with
  the edge-placement defaults on its assembly entries) or `spoon` 0.35 / 0.3 / 0.45;
  `{"preset": "cute_head", "max": 54, "oval": false}` — a head wider than tall with full low cheeks: +6 every round
  to max-12, the last two increases every other round, max/18 straight rounds, decreases every other round to
  max-12, then +6 decreases to close (`oval: true` starts from a chain: wider still).
  With `"cheeks": 0.6` (0..1; also `"chain": N` for an oval start, `"rows": N` for the rounds in all, `"oblate": 0..1`
  for fewer straight rounds) it is a baby-cheeked head (`presets.plush_head_rounds`): a domed forehead (the last
  two crown increases every other round), an upper band 6 (cheeks >= 0.75: 12) stitches narrower than the widest
  round, the cheek increases below it, the cheek band, then -6 every round — the widest round sits ~0.6 of the way
  down, not in the middle. Every change is a real increase / decrease round of the pattern.
  `{"preset": "muzzle", "max": 22, "length": 9, "chain": 5}` — a soft cone muzzle (`presets.snout_rounds`): a
  chain-oval tip whose increases thin out (a cushion end, not a flat lid) up to ~3/4 of the width, a body that
  widens a little every round up to `max` - 2 (a taper: no tube, no ball on a neck), a skirt of two rounds that
  widen faster (to ~1.17 x `max`) sewn `seat: "curve"` so the base runs out into the cheeks (`"flare": false` =
  a cushion tip and straight rounds, no skirt).
  `{"preset": "muzzle", "kind": "short_jowl" | "cat_cheeks" | "snout", "width": mm, "depth": mm,
  "split_cheeks": true}` — a sculpted short muzzle: `width` across the face (default short_jowl 0.50, cat_cheeks
  0.46, snout 0.40 of the head's width), `depth` out of the face (short_jowl 0.30, cat_cheeks 0.24 of its width);
  short_jowl / cat_cheeks start from a longer chain (an oval wider than tall) and with `split_cheeks` (default on)
  carry two stuffed lobes either side of the mouth line (`sculpt` kind `jowl` / `cheek`, mirror) and a shallow
  groove between them (an indent at az 180); a short jowl also a slight puff over the nose bridge (az 0). Pug,
  bulldog, persian and cat cheek pads get real 3D volume instead of a painted patch. `max` / `length` / `chain`
  (stitches, rounds) win over `width` / `depth`. `snout` is the soft cone above (`width` / `depth` optional);
  `{"preset": "ear", "kind": "upright", "max": 27, "length": 14}` — a standing ear with a soft round tip
  (`presets.soft_ear_rounds`: stitches ~ rounds^0.7, a rounded leaf — not a spike, not a square paddle), spoon 0.36,
  cup 0.78, sewn `seat: "curve"`.
  `{"preset": "horn", "max": 10, "length": 9}` — a smooth cone with a round tip: a ring of 5, one stitch more at a
  time spread evenly to `max` (no +2 steps: they bulged like stacked barrels); `"ribbed": true` works every other
  round in back loops.
  `{"preset": "skirt"|"dress", "waist": 42, "hem": 72}` — a chain ring at the waist, then +6 every other round
  (an A-line bell standing ~33° off the body; +6 every round lies flat like a tutu) to a hem >= 1.45 x the waist,
  a straight round and a shell ruffle (`"ruffle": false` without);
  `{"preset": "pinafore", "colour": "pink", "straps": true, "buttons": true}` with its assembly entry
  `{"part": "dress", "on": "body"}` (leave `at.round` out: the waist goes half way up the body) — a whole pinafore:
  the skirt worked down from the chain ring, a bodice `<id>_bodice` worked up from it whose rounds follow the body's
  counts + `ease` (4) up to the chest (0.78 of the body's rounds; a smaller `bodice` is raised to that, also with
  an explicit waist round), two flat shoulder straps (face `strap` with `width_mm`: ch + sc rows) from the bodice
  top in front over the shoulders to the back, and two buttons (`button_colour`) where they meet the bodice. The
  skirt flares to at most 1.2 x its waist (`hem` is the most it flares to) and, on a body standing on legs, ends
  above the knees: its hem stays at least 25% of the toy's height (and 55% of the legs below the body) off the
  floor, so the legs show below the ruffle; a skirt whose hem hangs lower than 18% of the toy's height is flagged.
  **A skirt on a toy without a waist** is fitted by the preset (no `at.round`, no `rounds` of its own): on a toy worked in
  one piece it hangs from a ring right under the face, as long as there is room over the table (a pinafore is only its
  skirt there: no bodice, no straps); on a short body it is short; on an animal on four legs it goes round its middle.
  Its feet and its tail come out through it, and what the toy holds is sewn on over it. A toy that lies on its belly
  ("needs a waist") or has no room under its face ("has no room") is refused.
  `{"preset": "bandana", "colour": "red"}` (optional `rows`, `ease`, `neck` 0.5, `bib_width`, `bib_depth` (the triangle's rows: a bib shallower or deeper than half its width), `tie`, `bib_on`) with ONE assembly entry on
  the neck — upright toy `{"part": "bandana", "on": "body", "at": {"round": "end"}}`, quadruped loaf (head on the
  withers) `{"part": "bandana", "on": "head", "at": {"round": "end"}}` — a whole bandana as one garment: this part
  is the neckband (`ring` of the neck's count + `ease` 2, at least `neck` x the piece's widest count, `rows`
  straight rounds, around the neck), `<id>_bib` a
  triangle motif (`bib_width` stitches, worked down to the point) sewn stitch to stitch along the band's lower
  front edge (entry key `hang`: the band's entry - the top edge follows the band's front arc, every column of
  stitches falls from it over the chest, 1.7 mm off it, and a tip that reaches the table lies on it in front of the
  toy: one cloth with the band, no stretched corners, on an
  upright toy, a sitting quadruped and a loaf alike; `bib_on` to choose the piece it is stated on), a small ball
  `<id>_knot` and two equal leaf ends (part `<id>_tie`, sewn twice: `<id>_tie`, `<id>_tie2`) in a V of 32 deg
  lying on the back - `tie_pos`: `"back"` (default: the knot at az 180) or `"side"` (the knot at the side of the
  neck with two short tips standing out from it, a kerchief's corners: the default with a backpack, which would lie on a
  knot at the back; `tie_len` = an end's chain, 7 at the back, 5 at the side; `"tie": false` without).
  A band stated on the body's last round goes round the same neck, lying on the shoulders under the head. Do not build band, bib and tie by hand;
  **neckwear on a toy in one piece** (no head part: a mochi, a keyring mini, a slice of toast, a penguin's family body):
  `bandana`, `scarf` and `collar` with `{"on": "body"}` and no round of their own (or `"end"`) go where its neck would be:
  the band's upper edge lies right under the face in front and rises to the nape (the entry's `at.round`, `dir` and the
  ring's count are written by the preset; the pattern says which rounds it follows in front and behind), it is narrower,
  and what stands in its way (`under`: arms, feet) is sewn on over it. The bandana is tied at the side, `"side": "right"`
  for the other one, and has its triangle only where 3 rounds of it have room over the table; the scarf's end is short
  and sewn on the band. A toy that lies on its belly (a loaf without a head part, a sprawl) wears the band behind its ears
  and the triangle on its back. A round given as a number is kept as it is written.
  What hangs from a neck fits the toy: the triangle and the ends of a scarf or a knot end over the feet and the table,
  a knot at the side and a scarf's end lie clear of the arms. On a lying body with a head sewn on it (a sleeper) the band
  goes round that head's neck, under the chin in front and up behind;
  `{"preset": "bow", "colour": "pink"}` (optional `max`, `loop` 5, `knot`) with its entry e.g.
  `{"part": "bow", "on": "head", "at": {"round": 3, "az": 0}}` — a puffy 3D bow: one closed lightly stuffed tube
  whose middle is pinched to a knot (`knot` stitches) between two loops (`max` stitches wide, `loop` straight
  rounds each), pressed a little flat front to back, ~0.3 of the head wide; the entry defaults `across: true`,
  `sink` 1.2 and (without its own `dir` / `face`) lies ON the head: on the crown (round 3, az 0) across it, its face
  turned up and forward; off the centre (az 55) diagonally along the slope - never a crest standing up (sewn in
  by the knot with no air gap)
  (`"flat": true` = the old flat bow of turned rows pinched in the middle). **An entry with only `on` makes the ready-made
  bow:** a strip worked in rows and wrapped in its middle (`flat` + `pinch` 0.85: two loops and a knot; the plump tube only
  with `max`, `loop` or `knot`), sized for the piece it is on and laid along its surface. Part key `where`: `"head"` (over
  the brow, above the eyes), `"ear_L"` / `"ear_R"` (in front of that ear, clear of the eye; an ear that hangs down stays
  where it hangs) or `"neck"` (under the chin; on a toy in one piece right under its face, on a flat cushion between its face
  and its rim). Where there is no room at the neck or on the brow - a face that ends at the table, a heart held under the
  chin, an animal in a cup - it goes by the left ear. `size` scales it;
  `{"preset": "beanie", "cuff": 2, "colour": "red"}` with `{"part": "hat", "on": "head", "at": {"round": 1}}` — a
  round, full hat worked from the crown with a ribbed cuff of `cuff` rounds, folded up (fewer on a small hat);
  `wear: true` puts it ON the head (it is not sunk into it). It is made for the head as that is built: its cuff goes
  snugly round it a round above the eyes and clear of the brows (`stitch` items whose id has "brow"; on a head
  without a face, 0.58 of its height down), its crown is a dome that stands 0.16-0.34 of its radius over the head on
  a little stuffing (the entry's `loft`, written by the preset). `max` (default head max + 6) is the most stitches it
  has: with fewer than the head needs there it is a small cap further up. Rounds written out as a flat lid on a
  cylinder (every increase in consecutive rounds, a wall, the ribbing) are taken as a hat of that girth and made
  round too. What is sewn on the head under the hat is whole on the hat, comes out of it, or is not there: no tips
  through the fabric. Long ears come out through its crown; short ears, horns, ossicones, antlers and antennae that it
  would hide by more than 15 % (ears that stand on their rim: 30 %) are sewn on the hat instead, right where they would
  come out, beside its pompom and clear of the crease of a cowboy hat. A bow or a flower under it, or across its edge, is
  sewn on it too, lying on its crown above the cuff or the brim, and so is a comb or a crest where the hat has room for it;
  on a point, under a pompom and on a graduation cap there is none: it is left off with all its lobes. Spikes, plates and
  leaves the hat lies on are left off, those below its edge stay. No hair, curls or mane grow through it.
  **Worn as measured:** `"depth": mm` (its top straight down to its edge at the forehead) and optionally
  `"depth_back": mm` (the same at the nape) make the hat for the head instead: the narrowest rounds whose dome
  lies on the skull with no air under it, as tall as asked, its ribbed edge round the head where it ends (`max`
  is honoured up to 6 stitches over what that edge needs). With `depth_back` different from `depth` the hat is
  worn back (or forward): the preset sets the entry's `dir` so the hat turns about the head's middle, and the
  pattern says by how many degrees it is pushed back. A worn piece seated at round 0 / 1 sits on the head's axis;
  `{"id": "hat", "preset": "hat", "kind": k, "colour": c}` with `{"part": "hat", "on": "head"}` — a ready-made hat,
  worked in one piece and made for the head as that is built: its edge goes round the head above the eyes and brows (a
  few rounds higher where a brim hangs from it), its height goes by the head too. `k`:
  - `witch` (a cone in one easy curve, a ribbon with a `buckle`, a wide level brim, the tip bent over twice), `santa` (the
    same cone, a folded ribbed cuff, a pompom on the tip that hangs over), `straw` (a round crown, a ribbon, a wide
    brim), `cowboy` (an oval lid, a ribbon, part key `"brim": "western"`), `bucket` (a flat top and a sloping brim);
  - `cap` (a peak in front, a `button`), `deerstalker` (the detective's: a peak in front and behind, the flaps' bow on
    top), `helmet` (a brim all round, a guard over the neck, a `badge`): the peak is sewn along the edge. Where the eyes
    are high up on the head a hat with a peak or a brim is pushed back (`dir`), just as far as they need: on a finger puppet
    and the tiniest heads it sits on the back of the head;
  - `mushroom` (a toadstool's cap: a sharp rim, `blo`, and its underside worked on inward in `trim_colour`; `spots` 9),
    `frog` (a round cap with two eyes on top), `grad` (a snug cap, a board in two layers held flat by card, `stiff`, and
    a cord with a `tassel` hanging over its edge). Ears that point up, horns and a bow are sewn on the board, toward a
    corner or an edge of it (`"at": {"corner": "left", "out_mm": 20}`, `{"edge": "front_left", ...}`); ears that stand
    out to the side are seen below it.
  `size` 1 = made to measure (a smaller hat sits higher), `depth_mm` = how far below the top of the head its edge is in
  front, `accent` / `trim_colour` / `band_colour` the second colour. On a toy in one piece it goes on the body. A hat finds
  the top of the head by itself: leave `at` out (`1`, `"start"` and `"end"` mean the same place). Ears that stand under it
  are treated as under a `beanie`; ears that hang from the side of the head are sewn on below its brim. Hair (a `fringe`, a
  mane) comes out from under its edge. A toy that lies (a loaf, a sprawl, a flat face) wears a beanie or a hat on its back,
  between the ears and over the eyes; eyes that stand out there (a frog's bumps, a monster's eyeballs) stay free;
  `{"id": "hat", "preset": "hat", "kind": "bonnet", "colour": "blue", "trim_colour": "white"}` on the head — a baby
  bonnet: a round cap made for the head as that is built, turned down over the back of it so that it lies right on it (no
  stuffing), its ribbed edge round the face clear of the eyes, a scalloped frill that stands round that, and a bow under
  the chin of a toy that has nothing at its neck and sits in no cup (`bow: true` / `false` either way; `ties: true` adds
  the two ribbon ends; `depth_rounds` how far it comes forward). A toy all in one piece has no neck to tie it at: it wears a
  mob cap, a full crown with the same ribbing and frill all round. One that lies has no head of its own for it (an error);
  **ready-made accessories** — one part with `preset` and `kind`, one entry with `on` (the head, the body; on a toy in one
  piece always the body); the place, the size and the pieces that go with it follow from the toy, `size` (1) scales it,
  an `at` or `dir` in the entry is kept:
  - `{"preset": "wings", "kind": "angel" | "fairy" | "bee" | "bat"}` on the body: a pair of flat motifs sewn on the upper
    back by their narrow end, spread out to where they show from the front beside the arms, never lower than the table.
    `rows` (angel, bat), `fingers` (bat), `length` (the chain of bee and fairy), `accent` the tips / the edge,
    `rib_colour`;
  - `{"preset": "head_top", "kind": "sprout" | "flower" | "halo" | "crown" | "orange"}` on the head: a flower lies by the
    left ear clear of the eye (`center_colour`), a crown (`points` 5, `gem_colour`) and a halo stand on the top, before the
    ears where these meet over it, or round eyes that are up there;
  - `{"preset": "backpack"}` on the body: a stuffed bag worked up from an oval base, its side on the back (a lying
    animal's too), a flap with a button (`flap_colour`, `button_colour`), two straps round the arms (`strap_colour`); a
    tail in its way is sewn on under it. A lying animal whose head or leaning ears are in its way has it behind them on the
    rump, a smaller one where there is little room. A flat cushion and an animal in a cup have no back for one (an error);
  - `{"preset": "headphones"}` on the head: two stuffed cups (`pad_colour`) at the ears and a band over the top
    (`band_colour`). On ears that hang down the cups are sewn on the ears, as headphones lie over them, and the band runs on
    to them; little ears folded over at the seam (a pug's) stay free above the cups;
  - `{"preset": "glasses", "kind": "round" | "sunglasses"}` before the eyes: a round rim of chain for each, a bridge over
    the muzzle and two arms to the ears, clear of the mouth. Without a `colour` the rim takes one that shows on the coat
    (gold on a black cat and on a panda). `lens`: `"satin"` (stitched) or `"felt"` for sunglasses;
  - `{"preset": "keychain", "kind": "loop" | "car_hanger"}` on the top;
  - `{"id": "heart", "preset": "held_prop", "kind": "heart" | "ball" | "strawberry" | "carrot" | "mushroom" | "acorn" | "fish" |
    "coffee" | "sign" | "knife"}` before the belly, sewn on by the middle of its back (`across: "body"`): the thing alone, in its
    own colours (`colour`, `leaf_colour`, `cap_colour`, `lid_colour` ...). The op `hold` (below) finds its place and turns the
    paws to it;
  `{"id": "floaty", "preset": "swim_ring", "kind": "lifebuoy" | "donut" | "watermelon" | "plain"}` with
  `{"part": "floaty", "on": "body"}` (optional `at.round`) — a stuffed tube closed into a ring round the belly
  (`hoop`, below), its length counted from the body at that round. `segments` 4 = a lifebuoy's accent blocks,
  `sprinkles` = a donut's thread colours, `size` the tube's thickness, `colour` / `accent`;
  `{"id": "swing", "preset": "swing", "rope_colour": "brown"}` with `{"part": "swing", "on": "body"}` — a flat
  stuffed plank under the seat and one long cord sewn to both its ends, tied into a hanging loop above the head
  (`width` in stitches, `height_mm`, `rise_mm`). Arms stretched out (`dir [1, 0.15, 0.35]`) then hold the ropes;
  `{"preset": "collar", "ring": 36, "rows": 3, "rib": true, "colour": "white"}` with `{"part": "collar", "on":
  "body", "at": {"round": "end"}}` — a chain ring and `rows` ribbed rounds, `around: true`; an entry on a lying
  body (a loaf) is moved round the head's base, as a bandana's band. Optional `"charm": "bell" | "heart" | "tag"` or
  `{"kind": "bell", "colour": c, "accent": c}`: part `<id>_charm` hung at the front (az 0) from the collar's lower edge,
  outside the neck - a bell is a small stuffed ball (`mr 6, 12, 12, 9, 6`, `accent` round its waist), a heart a
  heart motif (`accent` = a border round), a tag a round 2-round circle motif (`accent` = a third round). The heart and
  the tag hang by the top of their edge and lie along the chest; under a chin that is close to the table the bell is a
  small one, the heart is sewn flat on the band at the side and the tag on its front (at the side too where a muzzle hangs
  over it). On a little toy the charm is smaller. `size` scales the band and the charm; what a toy keeps (`KEEP_PRESETS`)
  is the one ready-made part, fitted when it is built;
  `{"preset": "sweater", "colour": c, "stripes": [{"colour": c2, "every": 4, "width": 1}], "collar": "rib" |
  "turtle" | "none", "sleeves": true, "hem_rib": true}` with ONE entry `{"part": "sweater", "on": "body"}` — a
  sweater as one garment, all crocheted: this part is a tube from a chain ring at the hem (`ring`, then `rib` when
  `hem_rib`) worked along the body toward its neck end (up an upright body, forward along a lying one: the entry's
  `dir` is the body's axis) whose rounds are the body's own counts + `ease` (4), so it lies on the body; it ends
  while the body is still >= 0.62 of its widest (an opening at the neck, never a cap closed over the chest) and,
  on a loaf, short of the head's seam. Its hem sits at 0.30 of the body's rounds (a loaf 0.24; `cover`: [from, to]
  shares to choose), higher where the body lies on the table or a sitting pet's hind foot is in the way.
  **A toy worked in one piece** keeps its face free: an upright one (mochi, mini, a slice of toast) wears a tube
  that starts under the face, runs up round the nape on a slant and is worked down to the table (`fall`), a lying
  one (a loaf) a tube that ends behind the ears with its last rounds ribbed, without a neckband. Where fewer than 4
  rounds fit under the face (a whale) the preset is refused, as is any garment where no body shows: a toy whose front
  is all face (`flatface`), a toy in a cup. Flat wings are sewn on over the garment.
  `collar`: part `<id>_neck` - a ring + 2 (rib) or 3 (turtle) ribbed rounds round the neck (an upright toy's body
  end; a loaf's head base, as a bandana's band); `sleeves`: part `<id>_sleeve` round every arm / front leg of at
  least 7 rounds: a chain ring at the shoulder, the limb's own rounds + 3 stitches along it (`fall`: a bent arm has
  a bent sleeve) and a ribbed cuff at the wrist, mirrored with its limb; the paw stays bare. A stubbier arm, or one
  that hugs something, has its sleeve worked into it: its rounds from the wrist up are in the sweater's yarn. `stripes`
  become `stripes` colour zones on the tube and the sleeves.
  Every garment piece is `around: true` and re-laid after all limbs (`_wrap_around_solids`), `layer` clothing; what
  the toy holds, a sitting pet's hind legs and the hood are sewn on over it (`under`);
  `{"preset": "hoodie", "colour": c, "hood": true, "strings": true, "string_colour": c, "pocket": true,
  "open_front": false, "sleeves": true, "buttons": 0, "button_colour": c, "trim_colour": c}` — the same tube (hem at
  0.28) with sleeves; `hood`: part `<id>_hood`, a pouch (`mr 6`, +6 to 0.65 of the body's widest round, 3 straight
  rounds) pressed flat, sewn by its rim along the back of the neckline (az 180; a loaf with a head of its own: on
  the back behind the head) and hanging down the back (`bend` drape), with its edge all round the neck (part
  `<id>_neck`, a ring and two rounds); none on a lying toy in one piece. `strings`: two cords with a knot at the
  front (not where a muzzle hangs over them); `pocket`: a patch worked in rows, sewn across the belly where the
  garment has 16 rounds or more and no front legs are in the way; `open_front`: part key `opening` {"from": 1,
  "stitches": ~14 % of the round} - after the hem round the garment is worked in turned rows that leave the centre
  front unworked, the two fronts stand apart (on a loaf the entry gets `roll` 180: it opens under the belly);
  `buttons`: N buttons down the left front, 1.6 st from the opening; `trim_colour` on the hem, the top round, the
  cuffs and the hood's rim;
  `{"preset": "vest", "colour": c, "trim_colour": c, "straps": true, "charm": {"kind": "heart", "colour": c,
  "accent": c}}` — a shorter tube (hem at 0.46 of the body, a loaf 0.32; it ends at the armpits) with no sleeves,
  the hem and top rounds in `trim_colour`; `straps`: two strap face items over the shoulders to the back (a loaf:
  forward round the chest under the head, a harness); `charm`: a heart / tag sewn as a badge on the vest's front
  (an applique that follows its fabric), a bell hung from the body just above the vest's front edge.
  **Clothes in layers**: name them in any order. A sweater or a hoodie goes on first; a skirt, a pinafore, a vest, a
  backpack, a collar, a scarf and a bandana go on over it, a little wider (`ease`), each laid on the cloth under it, straps
  and buttons too. Arms and sleeves hang over everything whose edge covers their seam, turned out a little (20 deg at the
  most) where two garments lie under them.
  `presets.CAPS` lists what this engine builds (garments, charm kinds, ear kinds, muzzle kinds, stripes / spots)
  for the service's `engine_caps()`;
  `{"preset": "dragon_wing", "colour": "purple"}` with `{"part": "wing", "on": "body", "mirror": true}` — a real
  bat wing, motif `bat_wing`: a fan of turned rows from a magic ring (the joint / elbow), its last row making
  `fingers` (3; 2..5) pointed tips (chain points worked back) with deep hollow arches between them (sl st, sc,
  hdc, dc, tr graded down and up again) and slip stitches along the sewn wedge; `rows` is the most it has,
  `rib_colour` (default: the body's colour) the colour of the arch row and of the ribs (part key `ribs`:
  {"colour", "edge": true, "arm": true} - raised surface-slip-stitch cords from the joint to every finger tip
  and along both straight edges, seen on both sides; the pattern tells the maker to work them). Sewn by its inner
  straight edge on the shoulder blade (az 135, round 0.74 x N unless the entry gives its own; an az nearer the
  front than 100 is moved there unless the entry sets `dir` / `face`), swept back `sweep` 48 deg and rising `rise`
  34 deg (entry keys): along the back in the side view, spread with the elbow and the lower points showing from
  the front and the back (`attach: "edge"`);
  `{"preset": "ear", "kind": "flop_triangle", "inner": "pink"}` — a small triangular ear folded down against the
  upper cheek (pug, puppy, terrier): `mr 4`, +2 every round to `max` (0.30 of the head's widest round; `length`
  rounds in all), a straight round, pressed flat (`spoon` 0.55), not stuffed; sewn high on the temple (default at
  0.30 of the head's rounds, az 70) standing out, a little up and forward (`dir` [0.74, 0.40, 0.36]), it folds
  over right at its seam (`bend` drape, `deg` 120, `over` 2, `relax_mm` 1.5: a crease, not an arch) and the flap lies flat
  down toward the cheek (`twist` 1) - not the sideways `folded` leaf, not a long `lop`. An ear that gives way so soon
  (`relax_mm` up to 2) keeps the direction it is sewn on with; the direction of one that hangs is brought close to the
  head (entry key `hug`: `true` / `false` to choose). The `lop` kind is a slim soft
  paddle: 0.31 of the head's widest round, `spoon` 0.22 (0.24 with `inner`), lightly stuffed; an entry with no
  `at` is sewn high on the side of the crown (`presets.LOP_AT`: 0.18 of the head's rounds, at least round 2.5,
  az 50), as `ears` kind `floppy` on a rabbit writes it;
  Breed ears (`presets.BREED_EARS`): a plain ear pressed and bent once where the breed's ear folds; `fold` (share
  of the rounds from the tip where it bends) and `fold_deg` override the bend, entry keys as usual.
  `{"preset": "ear", "kind": "fold"}` — Scottish Fold: pointed rounds (0.27 of the head), pressed FLAT
  (`flatten` 0.9: a spoon cannot fold flat, bent across its hollow it rolls into a tube), its upper half folded
  forward and down onto its own front (`bend` 165 deg over 1 round toward the front), the ear leaning forward
  (`dir` [0.5, 0.75, 0.42], at 0.24 of the head's rounds, az 60): the pair reads as a cap on a round head; no
  coloured inside (the flap covers it). `rose` — greyhound, whippet, bulldog: a flat triangle (0.38 of the
  head) that stands up at the corner of the head and falls over outward, its tip to the side and down. `curl` — American Curl: a cupped pointed ear whose upper 40 % arcs back. `side` —
  sheep, goat, calf: a flat teardrop sewn on the side of the head (0.32, az 84) sticking out sideways, its outer
  half drooping. `petal` — guinea pig, piglet: a small thin round ear sticking out from the top of the head and
  drooping. A dog's button ear (pug, terrier) is `flop_triangle`;
  `{"preset": "ear", "kind": "folded", "inner": "pink"}` — a folded leaf ear, motif `folded_leaf`: a flat pointed
  leaf round a chain (`chain` / `length` mm, `tall`), `border` rounds of dense sc with a picot at the tip, TWO
  layers (the front in `inner`, the back in the ear's colour) joined by the border round - a plump double rim -
  and the lower side edges folded inward toward each other (`fold` 0.4..0.95, default 0.78; `cup` 0.5: how deep
  the hollow) into a cone open to the front and side, pinched at the base and sewn by it on the side of the head
  (`attach: "edge"`, default at 0.36 x the head's rounds, az 80). The pattern (RU / EN) tells the maker to make
  the second layer, join, fold, pinch and sew; `fold` / `cup` / `layers` ride in a comment for reverse.py;
  `{"preset": "horn", "colour": "yellow"}` (optional `max`, `length`, `ribbed`: true = every other round BLO, the
  rings show; `bend` deg, default 18, back and out; `splay` deg, default 28; entry defaults at 0.2 x the head's
  rounds, az 42, `seat: "curve"`) — `mr 4` widening by 2 every other round to its base, open, stuffed firmly;
  `{"preset": "spine_spikes", "colour": "mint", "max": 8}` — small cones `mr 4 -> 6 -> 8`. Each assembly entry of
  the part is a RUN: `{"part": "spike", "on": "tail", "at": {"az": 0}, "rounds": [16, 5], "count": 5, "taper":
  true}` puts `count` spikes evenly between those rounds, each `seat: "curve"` along the piece's own normal (on a
  bent tail too); `taper` makes the far ones the smaller cones `<id>_m` (4 -> 6) and `<id>_s`;
  part key `toes`: `{"count": 3, "colour": "yellow", "kind": "bead"|"bobble"|"stitch"}` on a paw / leg / foot —
  bead: closed `mr 5` beads, bobble: open `mr 6` cups (parts `<id>_toe`, sewn on the front edge of every copy),
  stitch: three embroidered lines (face items); optional `round`, `az`, `spread`;
  part key `tip`: `"spade"|"heart"|"tuft"` on a tapering tail — a small heart motif `<id>_tip` sewn on the tail's
  start by its notch (spade: point outward) or by its point (heart), or a pompom tuft; `{"kind": "arrow"}`
  (`width` 5, `every` 2): an arrowhead - a small flat `triangle` motif sewn by the middle of its chain, point
  outward, its corners standing out either side of the tail as barbs;
  `{"preset": "scarf", "colour": "mustard", "stripe": "cream"}` (optional `ring`, `rows` 4, `tail` rounds, `width`,
  `fringe` strands, `fringe_mm`, `side`) with ONE entry `{"part": "scarf", "on": "body", "at": {"round": "end"}}`
  — a striped scarf as one garment: this part is the band (a chain ring round the neck, `rows` rounds, every other
  one in `stripe`, `around`), `<id>_tail` its hanging end (a chain ring of `width` stitches worked `tail` rounds
  with stripes, flattened, not stuffed, sewn under the band at the front side and hanging down the chest) and a
  yarn fringe knotted into its free edge (`edge: true` on that fringe: it hangs off the edge); on a toy in one piece see
  the neckwear above. On a toy that hugs something the end hangs down the back, and a bandana lies behind the arms;
  `{"preset": "foot", "colour": "orange"}` (optional `max`, `length` 3) — a plump paddle foot (penguin, duck,
  chick): mr 6, increases to 0.28 of the body's widest round, `length` straight rounds, one round of decreases,
  lightly stuffed, pressed half flat (an unstuffed cup pressed flat is a thin sliver and is flagged);
  preset beanie `"pompom": true` (or a diameter in mm, `pompom_colour`) ties a yarn pompom (face `pompom`, 0.44 of the
  hat's width, its `sink` tied down into the soft crown) on its crown - a pompom crocheted as a closed piece reads as a studded disc and is flagged.
  A skirt / dress entry may leave out `at.round`: the waist then goes at `waist_frac` (0.52) of the body's height,
  raised when the skirt would reach below the body. A waist set too low hangs a lampshade over the legs and the toy
  is flagged `skirt covers/swallows legs`.
- `squash` 0..1: only the opening is pinched into a slit as it is sewn (a duck bill, a bear ear sewn by a pinched
  edge), ramped over the last 3 rounds.
- `bend` + `"drape": true` (unstuffed open pieces sewn by their end: lop / floppy ears): the piece hangs from its seam under its own weight — its centre line leaves along the entry's `dir`, turns toward gravity (`relax_mm` 14: how soon it gives in, `min_radius_mm` 7: the tightest curve) and lies over the stuffed pieces it meets (`clear_mm`), its length kept; `lean_deg` (0): a lightly stuffed ear does not hang plumb - it comes to rest leaning that many degrees out from the toy's middle line (the pattern says so and `reverse` reads it back); `deg`/`at` only describe it in the pattern («складку не подшивайте, ушко само свисает»). Sew it pointing out from the head's upper side (`dir` ~[1, 0.2, -0.1]); preset `ear` kind `lop` (or `long`/`floppy` + `"hang": true`) writes it all, with a tapered oval-leaf ear. The centre line starts on the head and lifts off it over the fold at the seam (no arch above the head). A pressed ear (spoon, or flatten >= 0.3) folds only across its width, so below the seam it twists until its width lies across the fold: `twist` 0..1 = how far (1: flat against the head - a dog's ear; 0: it keeps facing where the entry's `front` says, its inside showing - a lop bunny's pink inside). Default: 0 when the ear has an `inner` colour zone, else 1; the pattern states it in the drape comment and, for 0, tells the maker to let the inside show.
  The drape is laid out again after every piece is placed (arms placed later included), keeping its clearance from
  all stuffed pieces; out of the seam it lifts off no faster than a step can (no jitter or crumpling), and it never
  turns more than 25° a step (60° when blocked). An entry `dir` that points up or straight out on a hanging ear is
  replaced by the hanging default (it would stand off like a wing), and `edit` drops the old `dir`/`front` when a part
  becomes a hanging ear (unless the same edit sets them).
- A stuffed piece with `bend` (a curled tail) whose curl ends up more than 10% inside the body is turned out about
  its seam (its `dir` / `bend_toward` tipped outward) or, if no turn frees it, sewn a few rounds further up; the
  entry states what was used (flags say so), and «tail buried inside body» is flagged when a third stays inside.
- Flat tie ends (motif or rows) sewn by their edge (`attach: "edge"`) on a stuffed piece, whose id/name says
  tie/bandana/scarf/ribbon/sash/kerchief, lie on the body (`lay`, default for those; `"lay": false` keeps them
  standing out): face against the surface, hanging down it along the chord to where the far end meets it. The
  pattern states `"lay": false` ("stands free, not laid on the body") and the reverse reader takes it back.
- `bend` + `"coil": q` (q > 1, `true` = 4): a spiral instead of one arc - from round `at` to the free tip the
  curvature grows q-fold, so the piece winds inward and may turn past 360° (a seahorse / chameleon tail, `deg`
  360-540); `pitch_mm` (default ~2 yarn thicknesses) moves each turn sideways. The pattern says to roll it up from
  the tip and tack the turns.
- `bend`: `{"deg": 60, "at": 5, "over": 2, "toward": [0, 0, 1]}` the axis bends by `deg` around round `at`.
  The section between `at` and the seam keeps the entry's `dir`; the free section bends toward `toward` (world
  vector, mirrored for pairs; default the piece's front reference). A foot, an elbow, a curled tail, an ear
  tip falling forward. `bend_toward` on the assembly entry overrides it per entry.
- `front` (on the assembly entry) chooses the piece's front reference, i.e. which way `flatten` presses and
  where its az 0 is: for a flipper or a flat arm seen face-on from the front, leave the default; to see it
  edge-on, set `front` to the side.

## assembly (order matters: parents first)

```json
{"part": "body", "axis": [0, 1, 0]}                                          // the root, start at the bottom
{"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 4}
{"part": "muzzle", "on": "head", "at": {"round": 15, "az": 0}, "dir": [0, 0.05, 1]}
{"part": "ear", "on": "head", "at": {"round": 5.5, "az": 68}, "dir": [0.75, 1, 0.1], "mirror": true}
{"part": "inner_ear", "on": "ear", "at": {"round": 4.6, "az": 0}, "applique": true, "mirror": true}
{"part": "arm", "on": "body", "at": {"round": 15, "az": 80}, "dir": [0.15, -1, 0.15], "mirror": true,
 "avoid": true, "contact": 0.6}
```
- `on` + `at`: where on the parent it is sewn. `dir`: the direction the piece extends **away** from the parent
  (world vector; default: the parent's surface normal there). `attach`: which end touches the parent (`end`
  default: the opening or the closing pole).
- Open pieces (`end: open`) are sewn by their opening: the opening is seated on the parent and follows its
  curvature (the seam). Closed pieces are pressed in by `sink` mm (default 12% of their radius).
- `mirror: true` makes a left/right pair: the entry describes the toy's **left** (+X, positive az, positive
  dir.x); the right copy is mirrored. Instances are named `<part>_L` / `<part>_R`; a mirrored child of a mirrored
  parent (`"on": "ear"`) follows the same side.
- `applique: true`: a flat piece (e.g. `["mr 6", "inc 6 to 12"]`, `end: open`) sewn flat onto the parent's
  surface, centred at `at` (inner ears, panda eye patches, a belly patch, a heart). Its own up is the world's
  up projected onto the surface (a chain-oval applique's long axis is horizontal); `roll` rotates it (mirrored
  for pairs).
  `pad: 6` (mm) stuffs it lightly so it domes out: thighs/haunches of sitting animals, puffy cheeks.
  `along: "parent"` lays its long axis (a chain-oval applique's chain) along the parent's length — an inner ear
  follows a leaning ear (use it instead of guessing `roll`). `inset: 1.4` (mm) sews it in flush: the parent's
  fabric gives way under it, leaving a rim of the parent's colour around it, as on a real ear.
  `offset_mm: [dx, dy]` moves it in its own plane (dx toward the toy's front/side, dy up; mirrored for pairs) — e.g.
  to centre an inner ear on a flattened ear.
  `lift` (mm, default 0.6) raises it off the parent. It is sewn down along its edge: the edge turns down to the fabric,
  the middle puffs up by half a mm (each petal of a flower by itself).
  A patch on a patch (`"on": "flower"`, `at: {"round": "start"}` for a flower's middle) lies on it and follows the piece
  both are sewn to. Where two patches of one piece overlap (a cheek on a face mask, a rose on its leaf) the one with the
  larger `lift` + 0.8 x `pad` lies on top, of two alike the later entry.
- `attach: "edge"`: a flat disc (two circles joined, or one folded) sewn by a short arc of its edge, standing
  out along `dir`, its face looking along `face` (default front `[0,0,1]`): round mouse ears, flat wings.
  Rendered with a back layer in the part's main colour (zones show on the front only).
- `sink_dir`: which way `sink` presses the piece in: the parent's surface normal (default), `"axis"` - back along
  the piece's own axis (a head on sloping shoulders sinks down into the body instead of sliding off backwards: use it
  against the "two stacked balls" look), or a world vector (the direction the piece moves).
- `rim_arc: [from, to]` (degrees on the piece's last round, az as everywhere): an open piece sewn by that part of its
  rim only, the rest of the edge free - a pelican's pouch under the beak, a shell opening, a pocket. The pattern
  says how many stitches to sew and which side.
- `avoid: true`: a limb swings outward about its seam until its free half stops passing through other pieces
  (`contact` = allowed press-in as a fraction of its radius, default 0.3). The flag says how far it turned.
  `avoid_toward` (world vector) swings it that way instead of outward (front legs in front of a round belly:
  `[0, 0, 1]`); `max_turn` (deg, default 90) limits the swing. `avoid: false` keeps an arm exactly where `dir` puts
  it, also over two garments, where arms are turned out on their own.
- `holds: "heart"` on an arm: the piece (its part id) that lies in the paw. Where the free half of the arm does not touch it the
  toy turns the arm about its seam, as little as it takes, until it does; an arm too short for it is flagged. The second of a
  pair goes the same way, and on to its own side of a thing that leans. The pattern says to catch the paw there with a few
  stitches.
- `across: "body"`: a closed piece laid on the parent by the middle of its underside, its own shape kept: `dir` = the
  way its length runs, `face` = its top (default the toy's front), `sink` mm. For a creature worked from side to side
  (a baby ray, a fish) riding on another. `across_round: 17` rests it by the underside of that round instead of the
  middle (a horse's head on its neck, the muzzle reaching forward); `dir` is then kept as written. `across: true` is the bow: sewn by its knot, loops following the parent.
- `front`: override the piece's front reference (world vector). `roll`: spin the piece about its axis (deg).
- `seam: "flat"`: the opening is pressed flat and sewn as a line — what designers do with most arms, legs of
  sitting toys, ears and tails (arms then hang along the body instead of sticking out as stubs). `seam_line`
  (world vector) is the direction of that line (default: front-to-back for limbs hanging down or out to the side,
  side-to-side for pieces pointing up/forward; precisely: along the parent's surface, across the direction the piece
  leans); `pinch` 0..1 (default 0.8) how flat; `pinch_rounds` over how many rounds (default 2.4 for a stuffed
  piece — stuffed to just below the seam, a soft shoulder instead of a flared box — and 1.3 for an unstuffed one:
  a long pinch turns wings into flat patches).
- `name`: instance name (default the part id) for entries using the same part twice; a mirrored entry with a name
  makes `<name>` and `<name>_R` (`name_r` overrides the right one). Children use the entry name (or the part id) in
  `on`; a mirrored child of a mirrored parent goes on the matching side.
- **A blanket the toy is built on** (a comforter): `drape: true` on the root entry of a flat motif lets it fall. It is
  held only by its middle, `drop_mm` (default 40) over the table, where the head is sewn on; the rest comes down in
  folds and its corners lie on the table (`cloth.py`: the cloth keeps its size, it does not stretch). It lies right
  side up; `front: [1, 0, 1]` turns a corner to the front. Counts and rows are those of the flat
  piece; the pattern says how to lay it out. What is sewn on it by its end (arms) lies on it: a fold in its way is
  pressed down, and a `dir` that would take it through the table is turned up until it lies on the blanket (the pattern
  states the direction used). A patch (`applique`) lies in the blanket's folds.
  ```json
  {"part": "blanket", "drape": true, "drop_mm": 34}
  {"part": "head", "on": "blanket", "at": {"middle": true}, "dir": [0, 1, 0.05], "sink": 3, "sink_dir": "axis"}
  {"part": "foot", "on": "blanket", "at": {"corner": "front_left", "in_mm": 6}, "dir": [0.3, 0.2, 1], "mirror": true}
  ```
- `at` on a flat motif may be said in words, and stays in words in the pattern: `{"middle": true}`; `{"corner": "front_left"}`
  (`front_right`, `back_left`, `back_right`; `front`, `back`, `left`, `right` when a corner is turned to the front);
  `{"edge": "front"}` = the middle of that side (any of the eight names on a round one). `in_mm` = how far from
  there toward the middle, `out_mm` = how far from the middle toward there (paws beside a head). A mirrored pair is described by its left one.
- Less common: `axis` / `pos` (root only: its axis and position), `dir_mode: "normal"` (dir = the parent's surface
  normal), `cup` (mm, edge discs: the rim comes forward), `front` (see `bend`).
- The front reference of a piece is the toy's front, turning smoothly into "up" as the piece points forward or
  back; az 0 is that reference. On the right copy of a pair every az is the mirror image of the left copy's.
- `conform` (default true for open pieces) / `conform_span` (rounds blended onto the parent, 1.6; a flared rim: as many as its reach needs) /
  `conform_parent` (an open parent rim follows a child pressed onto it, e.g. a body's neck onto the head).

### No-sew: pieces crocheted into the parent's rounds — toy key `construction`, entry key `join`

`"construction": "nosew"` on the toy crochets every open ear, arm, leg, tail, wing, paw, fin, horn... into its
parent instead of sewing it on (`amikit/nosew.py`; by the part id's words, see `nosew.JOIN_WORDS`). Per entry:
`"join": "crochet"` joins that piece, `"join": "sew"` keeps it sewn. A joined piece is open, sewn by its opening
(`attach: end`), on a parent worked in plain rounds that is not one of a mirrored pair, at a round (not a pole);
muzzles, appliques, worn pieces, collars, closed pieces and edge-sewn discs stay sewn (the build says why).
- The piece is made first; its opening (c stitches) is laid in two layers, and in parent round j (the round
  nearest `at.round`) ⌈c/2⌉ consecutive stitches are worked through both layers of the edge and the parent's
  stitch together — one new stitch per pair; increases / decreases of the round stay where they are (a run may
  begin or end inside an increase, and may pass the round-start marker into the first stitches of round j+1).
- The run is centred nearest the entry's `az`; `at` becomes that run's centre (whole stitches), the right copy of a
  pair is the mirror image of the left copy's run (within half a stitch: the spiral drift) and its built
  direction mirrored. The seam is a fully pinched flat seam along the round (`seam_line` = the round there), the
  piece hinges about it (its axis square to the round), and the pressed edge is laid on the run end to end.
- The pattern lists the piece before its parent, says "leave it open, cut the yarn short", and in round j of the
  parent: after how many stitches, which of the round's own ops go through the edge (`<!-- join ... -->`); the
  assembly step says it is already crocheted in (`<!-- join crochet -->`; `reverse.py` reads it back).
- `python -m amikit.nosew <spec> <out>` builds the toy sewn and no-sew: `nosew.json` (stitch checks, the edge's
  distance from its stitches, length and centre errors, change from the sewn design, the pattern round trip),
  `compare.png` (sewn above, no-sew below).

- `"hoop": true` with `around: true` (a tube with `bend.deg` 360): the tube closed into a ring lies round the parent at
  `at.round`, touching it by its inner side; az on the tube: 90 its top, 180 its outer side, 0 against the body. The
  pattern has it slid on and its two ends sewn together. Written by preset `swim_ring`.
- a `cord` entry with `"to": {"round", "az"}`: a rope sewn at both ends, from `at` to `to`; the cord's `rise_mm` = how far
  it runs straight up from each end, `loop_mm` = the hanging loop tied at its top (0: none). Written by preset `swing`.

### Wired limbs — `bend.then`

- `"bend": {"deg": 60, "at": 30, "over": 3, "toward": [0, -1, 0], "then": [{"deg": 110, "at": 16, "over": 3,
  "twist": 0}, {"deg": 40, "at": 5, "twist": 90}]}`: a chain of bends along one piece (shoulder, elbow, wrist; hip,
  knee; a heel and a curled toe). The first bend is the one nearest the seam and takes `toward` as before; each
  further bend has its own `at` / `over` / `deg` and a `twist` in degrees about the limb's own axis, measured from
  the first bend's direction in the frame the earlier bends have already turned (0 = same plane, 180 = back the
  other way). Mirrored copies mirror the twists. Children sewn to the piece follow it. Not combined with `drape`
  or `coil`. The pattern writes every bend of the chain and `reverse` reads it back.

### Pieces that are not worked in rounds

- **Chain cord** (`ch N`, sl st back): `{"id": "tail", "cord": {"length_mm": 60, "thickness_mm": 2.6,
  "curl_deg": 140, "slip_back": true, "link_mm": 3, "toward": [0, 1, 0]}, "colour": "pink"}` (`slip_back` only
  changes the written pattern); on the assembly entry `dir` = where it leaves the
  body, `toward` = which way it curls. Mouse tails, whiskers-free strings, hanging loops.
  `"ring": true` closes the cord into a ring of circumference `length_mm` (ch N joined with a sl st). Entry key `lift` (mm):
  the cord starts so far off the fabric (the rim of a pair of glasses lies on the face, not half in it).
  `"material": "wood"` or `"metal"` makes it bought hardware instead of yarn (in the materials list, no crocheting):
  with `ring` a wooden teether / rattle ring or a split key ring (`"metal": true` says the same), without it a
  straight stick or wire. `across_mm` = a ring's outer diameter, instead of `length_mm`. A bought ring faces the
  front unless the entry says `toward`; a toy may stand on it. Colours `wood` and `metal` exist by default.
  `"beads": [{"at": 0.2, "across_mm": 12, "colour": "wood"}, ...]` threads beads on the cord: `at` = the share of its
  length from the seam, wood unless `"material": "plastic"`.
  `"tassel": mm` ties a tassel of strands that long to its end. A cord sewn on a board (`stiff`, below) lies on it to its
  edge and hangs down over that.
  `{"id": "ring", "colour": "wood", "cord": {"ring": true, "material": "wood", "across_mm": 70, "thickness_mm": 9}}`
  with `{"part": "ring", "on": "head", "at": {"round": "end"}, "dir": [0, -1, 0], "sink": 5}` is a rattle.
- **Brims and peaks**: a `peak` or `half_circle` motif sewn by its straight edge to a round of a hat runs along that
  round stitch by stitch (entry key `"along": "round"`, the default when its id says brim, visor, peak or kokoshnik;
  `false` keeps the edge straight). `droop` (degrees) = how much further its ends turn down than its middle, `curl` =
  how much further its free edge turns than the seam: hat and brim are one piece, no corner stands off.
- **Frills and fans**: `"along": "over"` runs that edge over the piece from side to side instead, its middle at `at` (a
  triceratops' neck frill from cheek to cheek over the back of the head: a `fan` motif, `dir` = the normal there).
- **Flat rows** (ch W+1, W sc, turn; R rows): `{"id": "bow", "flat": {"width_st": 8, "rows": 5}, "colour":
  "red", "pinch": 0.85}`; placed on the parent at (round, az) facing outward, `lift` mm off it, `roll` turns
  it, `conform: true` lays it along the curve (scarf, bib, blanket) without stretching: every stitch keeps its
  distance from the centre along the surface, so a long strip wraps round as far as its length reaches (since
  2026-10-10; before, the flat rectangle was projected onto the surface and came out shorter than written);
  `pinch` gathers the middle (a bow). Its corners are drawn round and its edge rolls in under it, as worked yarn
  does.

### Shaped flat pieces (motifs) — opt-in part key `motif`

One layer of fabric worked flat (turned rows or rounds); the outline is made by the written rows (row length = its
stitches x stitch width, row height = sc 1 / hdc 1.5 / dc 2 / tr 2.6 x the round height, stitches worked along a
chain stand perpendicular to it, increases lengthen the outer edge). Written into the pattern row by row («Плоский
мотив — …»), read back by `reverse.py` (amikit/motif.py).
```json
{"id": "kerchief", "motif": {"kind": "triangle", "width": 26}, "colour": "sage"}         // ch 27, sc rows, dec both ends
{"id": "wing", "motif": {"kind": "triangle", "width": 8, "ends": "one", "sew": "side"}}  // right triangle, sewn by its straight side
{"id": "leaf", "motif": {"kind": "leaf", "chain": 7, "tall": "dc", "tip": "picot"}}      // pointed leaf / petal / scale
{"id": "cell", "motif": {"kind": "hexagon", "rounds": 3, "point_up": true}}              // sc rounds, 6 incs stacked on corners
{"id": "disc", "motif": {"kind": "circle", "rounds": 4, "edging": {"kind": "shell", "k": 5, "every": 4, "colour": "blue"}}}
{"id": "bag", "motif": {"kind": "half_circle", "rows": 5}}                                // D-shape: MR, turned rows, +3 per row
{"id": "moon", "motif": {"kind": "crescent", "chain": 12, "tall": "tr"}}                 // one row along a chain, incs in the middle
{"id": "heart", "motif": {"kind": "heart"}}                                               // into a MR: ch 3, 3 tr, 3 dc, ch 1, tr, ch 1, ...
{"id": "mask", "motif": {"kind": "mask", "chain": 15, "rounds": 3, "tall": "tr"}}        // chain oval + a lobe round: two lobes
{"id": "heart", "motif": {"kind": "heart", "rounds": 3}}                                  // + 3 sc rounds (2 incs per lobe, 3 sc in the point): ~2x
{"id": "star", "motif": {"kind": "star", "points": 5, "length": 5}}                       // MR 10 sc; (ch 5, sc/hdc/dc back along it, skip 1, sl st) x5
{"id": "visor", "motif": {"kind": "peak", "width": 20, "rows": 5}}                      // a cap's peak: turned sc rows, shorter at both ends
{"id": "frill", "motif": {"kind": "fan", "width": 24, "rows": 7, "grow": 2, "edging": {"kind": "shell", "k": 5, "every": 4}}}  // turned sc rows, each `grow` sts longer
{"id": "blanket", "motif": {"kind": "square", "rounds": 24}, "colours": [{"rounds": [22, 24], "colour": "pink"}]}  // from the middle out, 3 sc in each corner
{"id": "blanket", "motif": {"kind": "square", "width": 40, "stitch": "hdc"}}             // a chain and turned rows, as many as make it square
{"id": "clover", "motif": {"kind": "lobed", "lobes": 3, "tall": "dc", "stitches": 5}}    // MR: (ch 3, 5 dc, ch 3, sl st) x3, pull tight
{"id": "pad", "motif": {"kind": "lobed", "lobes": 5, "tall": "tr", "rounds": 2}}         // + sc rounds around the lobes: a bigger lobed disc
{"id": "petal", "motif": {"kind": "petal", "chain": 6, "tall": "dc"}}                     // graded up one side, 6 dc fan at the tip, back down
{"id": "wing", "motif": {"kind": "petal", "chain": 8, "tall": "tr", "border": 1}}         // + a sc round in the edge's colour: a bee's or a fairy's wing
{"id": "fin", "motif": {"kind": "half_circle", "rows": 5, "edging": {"kind": "point", "every": 5, "length": 5, "where": "curve"}}}  // a fan with points
{"id": "wing", "motif": {"kind": "bat_wing", "rows": 4, "fingers": 3, "stitch": "dc"}, "ribs": {"colour": "mint", "edge": true, "arm": true}}  // bat wing
{"id": "ear", "motif": {"kind": "folded_leaf", "chain": 7, "tall": "dc", "border": 1, "fold": 0.78, "cup": 0.5, "layers": 2}}  // folded leaf ear
{"id": "board", "motif": {"kind": "square", "rounds": 9, "layers": 2}}                   // two alike, joined all round: a board (`stiff` below)
```
Other keys: triangle `stitch` (sc/hdc/dc), `every` (decrease every k rows: taller), `rows` (the depth in rows, ends "both": 0, 1 or 2 stitches off each end a row, spread evenly; a shallow bib uses sc3tog); leaf `tall` (hdc/dc/tr);
heart `rounds` (0..8 sc rounds into the stitches only, the posts skipped: the notch stays); star `points` (3..8),
`length` (chain per point, >= 3; the stitches back along it are graded sc, hdc, dc... up to `tall`, default dc);
lobed `lobes` (3..6), `tall` (hdc/dc/tr; the posts are ch 2/3/4), `stitches` (tall stitches per lobe, 3..9),
`rounds` (sc rounds: sc in the chain spaces, sc/inc over the lobe, the sl st skipped; then a dec after each dent and 3
incs per lobe — the lobes soften as it grows); petal `chain` (>= 4), `tall` (sc/hdc/dc/tr; fan of 3/4/6/7 in the
last chain: a rounded tip, not a point), `border` (0..3 sc rounds all round it, 3 increases at the tip); fan `width`
(stitches of the edge it is sewn by), `rows` (2..24), `grow` (0..6 stitches more in each row); square `rounds` (round r has 8r sc; its last rounds are the border: colour
zones) or `width` with `stitch` (sc/hdc/dc/tr) and `rows` (default: square);
`edging` (circle, hexagon, half_circle, mask, fan, a square in rounds): `{"kind": "shell", "k": 5, "every": 4, "st": "dc"}` (skip, k st in one
st, skip, sl st per `every` stitches: scallops) or `{"kind": "picot", "every": 3}` or `{"kind": "point", "every": 4,
"length": 5, "st": "dc"}` (per `every` stitches one chain point worked back with graded stitches, skip 1, the rest sl
st: bat-wing spikes) or `{"kind": "feather", "every": 5, "st": "tr"}` (sc, hdc, ... rising to 2 `st` in one st, sl
st: a saw edge of feather tips); half_circle edging `"where": "curve"` says in the pattern that the edging row goes
along the curved edge only (it always does: the straight edge is the row ends); `colours`: whole-row zones only
(`{"rounds": [a, b], "colour": c}`; other zone kinds are flagged and ignored); `sew`: which edge is sewn for
`attach: "edge"` (triangle `base` = foundation chain | `side` = the straight row ends; leaf `base` = the 3-sc end;
petal `base` = the narrow start; half_circle `base` = the straight edge | `corner` = one end of it: an angel's wing that
rises from there, its curved edge of feathers below; a heart its point | `notch`; others the lowest point). A motif whose
`dir` goes down hangs from its sewn edge and lies along what is behind it (a charm on a collar).
Placement: `applique: true` (lies on the parent; flat x = the piece's up, `roll` turns it), `attach: "edge"` (stands
out along `dir`, its face along `face`; rendered as one fabric layer with a rounded edge; the right copy of a pair is
the mirror image — a one-sided triangle has its decreases on the other edge), or applique + `drape: true` (laid over
the parent like cloth: lengths along the rows are kept on the curved surface — a kerchief, `roll: 180` = tip down;
with `stiff: true` a flat motif is a board: card between its two layers (`layers: 2`) keeps it flat, it is sewn on by its
middle only and its edges stay free, `lift` mm over the point (the top of a graduation cap); for cloth
add `drape_over: true` to clear neighboring head/arms and `thick: 1.0` for plush 3D crocheted cloth thickness + edge;
what is longer than the piece it lies on, like a cape's top at the neck, goes in under the one sewn on there; a
half circle with its middle near the open end of its parent, a cape on a back, slides down until it hangs by its
straight edge or its hem is where the back turns in under the toy, and the pattern states the round used).

### Chain-ring pieces (collars, snoods) — round steps `ring`, `rib`, `shells`; entry key `around`

- `"ring 42"` (first step): ch 42 joined with a sl st, R1 = 42 sc, one in each chain; the piece is worked outward
  from a circle (not a point). Counts decide the shape as for any piece: +6 per round lies flat (a collar), fewer
  increases make a cone, none a tube, more a ruffle.
- `"rib 40 x3"`: rounds of (fpdc, bpdc) ribbing (two sc rounds tall, vertical ribs in the relief).
- `"shells 7 every 6"` (also `"shells 5 hdc every 4"`): an edging round of shells — scallops on the edge (works on
  any piece worked in rounds).
- part `"split": true` (with `ring`): worked in turned rows, not joined: each row covers only as much of the circle
  as its stitches reach, so too few increases open a V notch at the front.
- entry `{"part": "collar", "on": "body", "at": {"round": "end"}, "around": true}`: the ring sits around the
  parent's round, the rounds grow along `dir` (default down along the parent; `[0, 1, 0]` = a standing snood); the
  fabric lies on the parent and on pieces it meets; a round longer than the circle it lies on ruffles. `fall: true`:
  the fabric hangs from the ring along the parent's surface (a soft cape). `shift` (mm) moves the ring along the
  parent, `roll`/`front` turn the round start.

### Worn pieces (hair caps, hoods, hats, helmets, shells) — entry key `wear`, part key `opening`

- entry `{"part": "wig", "on": "head", "at": {"round": "end"}, "wear": true, "dir": [0, -1, 0], "pad": 3}`: an open
  piece worked from a magic ring at its top is put ON the parent like a hat. Its magic ring is centred over `at`; it
  is pulled down along its own axis (`dir`: from its start toward its opening, default into the parent) until its
  inside rests on the parent with `pad` mm (default 1) of stuffing between; then it keeps the shape its rounds make
  (it is not laid onto the parent like a soft flap). A cap wider than the head stands off the head's sides: the
  volume of a bob, a puffy beanie, a hood. It rests where it first touches (the crown, or the shoulders of a body
  that widens below the head). The pattern says: put it on like a hat, the stuffing on top and where it rests, which
  of its rounds to sew on (where it rests), and how long the loose tacking stitches at the lower edge are.
- a hat has a round crown: a worn piece that starts as a disc (4 or more rounds of increases from its magic ring) has
  a little stuffing under its crown, down to its `flo` / `blo` brim if it has one, so it is a soft dome and not a flat
  lid. The crown grows up from the hat's edge, which stays where the empty hat would have it. A lid that ends in a
  fold (`blo` right after the last increase: a top hat, a pillbox) stays flat, a cone (a wizard's hat) stays a cone.
- `"loft": mm` (optional, `beanie` writes it): the middle of its crown stands this far over the parent, on the stuffing
  under it (negative: lower than the parent there, between a flat frog's bumps); it is never pulled down further than it
  rests.
- `bend` on a worn hat bends its tip (the start), its edge stays round the head: a witch's or Santa's hat. The pointed
  top of a worn hat without a `bend` is empty and flops over to one side in pictures and GLBs (`soft.py`), with a
  pompom on it further; the pattern says to leave it empty.
- a brim (the rounds from the last `flo` round on, only wider ones after it) is soft cloth: in pictures and GLBs it
  hangs a little at the sides and behind and runs in a few easy waves, resting on what is under it (ears); the same
  goes for a flat tutu sewn `around` a body. The counts and the exact toy stay as they are (`soft.py`).
- part `"brim": "western"`: a hat with such a brim shaped by hand into a cowboy hat: a crease along the middle of its
  crown, the crown pinched in front, the brim turned up at the sides. A worn hat whose id or name says cowboy, sheriff
  or stetson (ковбой, шериф, стетсон) gets it by itself; `"brim": "flat"` keeps it as worked. The pattern tells how to
  shape it.
- part `"opening": {"from": k, "stitches": g}`: after round k the piece is worked in turned rows that leave the g
  stitches at the centre front (around the round-start marker, az 0) unworked — the face opening of a hood or a bob
  (bangs = round k across the forehead, the sides hang down), the neck opening of a cape. The `rounds` keep full
  counts (the circle the rows go round); the written rows have count - g stitches. Only sc may sit in the window
  (an increase there is flagged). Mesh, samples and the materials leave the window out.
- Bob wig recipe (seal in a wig, 2026-10-10): head 36 st -> wig `mr 6, inc 6 to 24, inc 6 to 42 every 2, 48,
  even 8`, `opening` from 11 with 16 st (eyes at az +-32 stay clear), `wear` + `pad` 3: a round dome with bangs over
  the eyes and sides to the jaw, 7 mm off the head.

### Appliques anchored to the eyes — entry key `anchor`

`"anchor": "eyes"` centres an applique between the eyes on its parent (a face mask), `"anchor": "eye"` on the eye of
its own side (mirrored patches). `offset_mm` then walks it along the surface (snapped to half rounds / 0.1 st, the
position the pattern states). The piece follows the eyes when they move (cute.py eye moves, edits). Colour-zone
masks stay where they are drawn — use a `mask` motif (or any applique) with `anchor` for a face mask that must
follow the eyes.

### Can the face be seen? (`visible.py`)

Every build measures how much of each face feature is visible from the front relative to the piece it is sewn on
(eyes one by one, the nose, the mouth embroidery, a muzzle / face piece sewn on the front of the head) and writes
`visibility.json`; below eye 60 %, nose 50 %, mouth 40 %, muzzle 20 % it flags "face: ... only N % visible": a muzzle
pressed into the head, eyes under ears or cheeks. The skill's quality check reports `face_visible` / `face_ok`.
`python -m amikit.visible <spec> [--fast]`.

### Ground

The toy stands on its lowest point. `flags.txt` says when something other than the body holds it up
("the toy rests on tail; the body is 9 mm above the floor"): a sitting toy should rest on its body and legs,
so turn a low tail up/back (`dir`) or shorten the legs.

## What the written pattern shows (and what it keeps for the engine)

The pattern is for a person: positions in rounds and whole / half stitches, sizes in cm, depths only from 3 mm,
counts, colours, shop sizes of safety eyes. The exact engine values (angles, mm, %, the tenth of a stitch, the steps
of grouped copies) stay in HTML comments next to the text (`<!-- Точно: ... -->`, `<!-- st 6.9 left -->`,
`<!-- step: ... -->`); the site and the PDF drop comments and `reverse.py` reads them, so the round trip still
rebuilds the identical toy. Five or more consecutive copies of one piece on one parent (bobbles, spots, spikes) are
one written step ("K pieces, rounds a-b, pin them against the picture"). Safety eyes go in after the round that
holds them. The engine's check and flags are a comment at the end (a real arithmetic error is still shown).

### Viewer layers (`pattern.json`: `layer`, `group`, `groups`)

`pattern_text.py` writes for the site's viewer (amigurumi `lib/models/contract.ts`, which holds the same word
lists for packages made before these keys - change both together):

- every `parts[]` entry: `layer`, `group`, `name_en`, `name_ru`, `instances` (GLB node names);
- every `face[]` entry: `layer`, `group`, `instances` - the node of a face item is `<kind>@<host instance>`
  (`eye@head`, `strap@body`, `button@body`, `thread@head`, `fringe@scarf_tail`, `pompom@hat`; beads are `bead@` + the
  cord they are on; a blush paints the host and has no node); the GLB repeats the name as `name#2`, `name#3` for the next mesh, so a reader strips
  `#k` before matching;
- `groups[]`: `{id, layer, name_en, name_ru, parts, instances}` - every GLB node of the toy in exactly one group
  (cords and flat pieces included). A group of several pieces is named by its id (`bandana`, `dress`).

The layer of a part (`part_layers`), first rule that applies: its own `layer`; the root piece and a piece that
carries safety eyes or a nose are the character (a mug with a face is the toy); the `layer` of the part its id
extends (`wing` says accessory -> `wing_tip` too); the id's words - clothing (dress, skirt, pinafore, bodice,
sweater, shirt, coat, hood, hat, beanie, scarf, bandana, collar, pants, shorts, cape, apron, sock, shoe, boot ...)
before accessory (bow, bag, flower, prop, mug, cup, heart, star, crown, glasses, ribbon, tie, button, strap,
pocket ...) before character (head, body, ear, arm, leg, paw, tail, muzzle, snout, beak, horn, fin, flipper,
wing, shell, mane ...); a piece put on with `wear` / `around` is clothing; anything else is the character.
`wing` reads as the character (birds, bees, dragons: 216 parts in the catalogue); fairy or costume wings need
`"layer": "accessory"`.

The layer of a face item (`face_layer`): its own `layer`; on a garment or accessory it goes with it (a hat's
pompom); on the character an item whose id names a garment or its strap / button / pocket (`dress_strap`,
`dress_button`) is clothing and groups with the part its id extends, an accessory's detail is an accessory, and
eyes, nose, mouth, brows, blush, spots stay with the character.

## face

```json
{"type": "safety_eye", "on": "head", "at": {"round": 13.5, "az": 26}, "size_mm": 8, "mirror": true,
 "aspect": 1.0, "sink": 0.45, "sculpt_mm": 2.5, "iris": "green", "pupil": 0.55}      // iris/pupil optional; sculpt_mm = eye-socket needle sculpting (утяжка)
{"type": "safety_nose", "on": "muzzle", "at": {"round": 1.6, "az": 0}, "size_mm": [9, 6.5], "shape": "oval"|"triangle"}
{"type": "stitch", "on": "muzzle", "points": [[0.9, 180], [2.8, 180]], "colour": "black", "thickness_mm": 1.2}
{"type": "satin", "on": "muzzle", "at": {"round": 1.5, "az": 0}, "width_mm": 8, "height_mm": 5,
 "shape": "triangle"|"oval"|"heart"|"rounded_triangle"|"soft_oval", "thickness_mm": 1.4, "rotate": 0}
                      // horizontal strands, toy's up = up. A nose (`"id": "nose"` or `"role": "nose"`) is a padded
                      // cushion (`pad_mm`, default ~0.24 x its smaller side) in its soft form: "oval" builds as
                      // soft_oval (a bean a little wider above its middle), "triangle" as rounded_triangle (every
                      // corner round, a blunt chin); the pattern says "over 2-3 padding stitches"
{"type": "strap", "on": "body", "points": [[16, 105], [12, 78], [3, 52]], "colour": "green", "thickness_mm": 3.4,
 "mirror": true}      // a crocheted chain sewn along the surface: backpack straps, headbands, collars, belts
                      // + "name_en", "name_ru": what the pattern calls it ("**Strap, side arm of the glasses**")
                      // + "width_mm": 6 (> thickness): a flat strip (ch N + width/round_mm rows of sc) sewn flat
{"type": "blush", "on": "head", "at": {"round": 16, "az": 40}, "size_mm": 9, "colour": "pink", "mirror": true}
{"type": "felt", "on": "head", "at": {"round": 13, "az": 25}, "size_mm": [12, 9], "rotate": -20, "colour": "black"}
{"type": "button", "on": "body", "at": {"round": 18, "az": 20}, "size_mm": 9, "colour": "red", "holes": 4, "material": "plastic"|"wood",
 "thread": "white", "rotate": 15}      // a real button (2 or 4 holes, its thread), on whatever cloth is topmost there
```
{"type": "pompom", "on": "hat", "at": {"round": 1, "az": 0}, "size_mm": 38, "colour": "mustard"}   // a yarn pompom: wound, tied, cut, trimmed to a ball; sewn by its tie (count = strands, seed)
{"type": "fringe", "on": "head", "points": [[2, 0], [8, 0], [14, 0]], "count": 14, "length_mm": 22,
 "colours": ["pink", "yellow", "mint"], "droop": 0.7, "curl": 0, "spread": 0.25}
     // yarn strands knotted along a line (lark's head, both ends hang): manes, cow fringe, hair; curl > 0 curls them
{"type": "fringe", "on": "head", "points": [[4, 40], [7, 120], [16, 170]], "count": 6, "length_mm": 40, "ringlet": 9,
 "colours": ["light_pink", "sky", "lemon"], "fall": "left"}
     // crocheted corkscrew curls, `ringlet` mm across, one after another in these colours: a chain with 2 sc in every stitch
     // back, sewn on by one end and laid to the toy's `fall`: left | right | front | back
`points` are `[round, az]` on the piece (embroidery follows the surface, taking the short way round between
points). Mirrored items flip az (and `rotate`). Also read: eye `colour` (default black), satin `strands`
(default from the height), legacy satin `width_st` / `height_rounds`, fringe `seed` / `doubled` / `spread`,
`safety_eye` also takes `white_mm` (the diameter of a white felt disc on the eye's post under the bead, bigger than `size_mm`: an eye white showing round the bead) with `white_at` `[out, up]` mm (the disc's shift, out = away from the toy's middle line: a crescent on that side) and `glints` (2 = a second small catchlight); the pattern lists the felt and names all three. type aliases `eye` (= safety_eye) and `embroidery` / `line` (= stitch). Undefined colour names are flagged. `blush` takes `strength` (0..1, default 0.55); `felt` takes `rotate` (deg) and `shape: "teardrop"` (an egg drawn out to a soft point at the bottom before the tilt); a felt shape that reaches an eye on the same piece is drawn with a hole for the bead (the eye goes on through the felt).
A `safety_nose` with `shape: "triangle"` is a flat-topped rounded triangle pointing down.

## The designers' library (use it for every part)

~22,000 designer parts (learn-only statistics, `amikit/library.py`) tell what a part of a given animal normally
looks like relative to its head: width, length, how many rounds at full width (volume), the opening, and the
construction kind (ears: long / floppy / round / pointed; arms and legs: paw / tube / long_tube).
- Every build writes `library_audit.txt`: each part vs designers of that animal ("!!" = outside the 15-85%
  range) with a consensus suggestion.
- `python -m amikit.library stats ear bunny` (percentiles + kinds), `python -m amikit.library suggest arm bear 48 paw`
  (our own rounds synthesised from the median shape of hundreds of designers' parts; never a copy of one).
- Designers' arms and legs are mostly `paw` kind: widest at the start (the hand/foot), narrowing toward the seam,
  then a long narrower part; ears are short cups for bears/mice, slow cones from mr 4 for cats/foxes, long tubes
  with a widest point a quarter of the way for bunnies. A part that is a plain cylinder of equal rounds is
  usually wrong.
- The library is advice: the picture decides. If the picture's part is clearly longer/shorter, follow the
  picture, but keep the designer's construction kind.

## Making it look like the picture and cute (rules that held so far)

- Compare the four views with the concept every iteration; fix the biggest visual difference first
  (silhouette and proportions, then the placement of ears / muzzle / eyes, then colour, then details).
- Chibi proportions: head 1.3-1.5x the body's width; eyes on or just below the head's middle
  (~0.55-0.62 of the head's rounds from the crown), wide apart (6-8 st between them on a 42-48 st head), small
  (7-9 mm on a 48-st head); the muzzle low on the face; short limbs.
- Construction decides the look (from designers' patterns): bear ears = a `dish` stood on its rim (or the
  `ear` preset, kind round) with an applique inner ear at `{"round": "start"}` — a `flatten` ~0.85 plate reads as
  paper; cat/fox ears = a `spoon` cone; bunny ears = long open tubes, unstuffed, flattened; muzzles = open, lightly stuffed, sewn
  by the opening, often a chain oval; sitting legs = open tubes sewn on the front of the body pointing forward
  (the magic ring is the sole); arms = open tubes sewn just under the head, `avoid: true`; the body worked from
  the bottom, open at the neck, the head pressed onto it (`sink`).
- Round heads: stuffing flattens a ball made with +6 every round and a long run of equal rounds (a "box" or
  a "bun"). Designers grow the last increases every other round and shrink the first decreases the same way:
  `["mr 6", "inc 6 to 42", "inc 6 to 60 every 2", "even 5", "dec 6 to 42 every 2", "dec 6 to 6"]` (height/width
  0.83 vs 0.74 for `inc 6 to 60, even 7`).
- Measure it: every build writes `cute.txt` (amikit/cute.py: baby-schema features measured on the built geometry,
  score, out-of-range features and edit ops). `python -m amikit.cute <spec> [--ref concept.png] [--out DIR]
  [--pick 1,3]` adds the predicted effect of each op (applied, rebuilt, re-measured); `python -m amikit.cute_llm`
  lets Claude choose among them with the renders in view. The concept wins over the generic targets.
- Rounds are the only way to change a shape: more even rounds = longer, a bigger max count = wider, `ch N` for
  oval pieces. Don't fake shapes the pattern cannot make.

## Customising a toy (a user's own pet)

`amikit/custom.py` ops speak the owner's words and write everything above for you; they go through
`edit.apply` like any op, so a text command (`llm_edit.py`), a pet photo (`pet_llm.py`) or the editor can use them:
```json
{"op": "colour", "target": "all", "colour": "#b8742f"}                 // clean coat (markings removed)
{"op": "spot", "near": "eye_L", "place": "under", "colour": "#3a2a20"}   // a spot under the toy's LEFT eye
{"op": "spot", "on": "body", "where": "back", "colour": "black", "size_mm": [26, 20]}
{"op": "marking", "kind": "blaze" | "mask" | "eye_patch" | "eyebrows" | "tan_points" | "socks" | "tail_tip" |
                  "ear_tips" | "chest" | "belly" | "saddle" | "spots" | "stripes" | "muzzle" | "inner_ears" | "half_face" |
                  "collar", "colour": "white", "amount": 0.5, "side": "L" | "R" | "both"}
{"op": "marking", "kind": "points" | "van" | "calico" | "bicolor", "colour": C, "dark": C}                    // cats (cats.py)
{"op": "marking", "kind": "tiger" | "giraffe" | "fawn" | "monkey" | "raccoon" | "red_panda" | "otter" | "wolf" | "puff" |
                  "koala" | "panda" | "sloth" | "tear_lines" | "rings", "colour": C}                          // wild.py
{"op": "marking", "kind": "belly", "amount": 0}                          // takes it off
{"op": "ears", "kind": "pointed" | "upright" | "round" | "floppy" | "long" | "folded" | "pendant" | "button" | "rose" | "curl" |
                "side" | "petal" | "fan" | "cup" | "koala" | "small" | "none", "size": 1.2, "inner": "pink", "length": 1.5}
{"op": "tail", "kind": "curled" | "straight" | "up" | "stub" | "long" | "bushy" | "tuft", "add": true}   // add: sew one on
{"op": "animal", "kind": "horse" | "sheep" | "goat" | "cow" | "pig" | "guinea_pig" | "hamster"}               // farm.py
{"op": "shape", "target": "legs", "length": 0.7}                         // size / length / width factors
{"op": "eyes", "colour": "amber"}  {"op": "nose", "colour": "pink"}
{"op": "muzzle", "length": "flat" | "short" | "medium" | "long" | "very_long", "width": 1.0}
```
Muzzle length (`custom.op_muzzle`): the toy's own sewn muzzle (a chain oval or a magic ring worked from the tip)
regrown in place. `flat` (pug, Persian, French bulldog) = the style's rounds kept (at least 3) on a longer chain:
a wider, shallower pad; `long` (collie, shepherd) grows 4 a round to a taper and goes on straight, and the seam
drops a little (dir) and moves up between the eyes; `very_long` (horse, borzoi) more so. Lengths are relative to
the style's own muzzle and capped by the head (`MUZZLE_CAP`: a realistic toy's muzzle is already long). The nose
and mouth stay at the tip; zones and stitches further back are renumbered. A pig's snout keeps its back-loop face
and changes its side rounds (`SNOUT_GROW` 4 more per unit of length past 1: `long` is a short cylinder 3-4 rounds
deep that sticks out). `shape` with target `muzzle` and `length` / `width` goes the same way (a length
below 1 widens the pad unless `width` is given). `width` (0.6..1.6) changes the chain, 2 stitches a round per
chain stitch; a chain is never under 3 (a chibi's ch 3 muzzle asked narrower loses the 2 a round off its rounds).
A face without a muzzle piece (fox, cat on chibi / mochi / classic) asked `medium` or longer gets one
(`custom.add_muzzle`): the chibi dog's chain oval, about 0.3 of the host's widest round (ch 3, 12, 18, even 1 on a
60-stitch head), in the colour of the face there, sewn one eye diameter below the eyes (whichever way the host's rounds
run: a one-piece body is worked from the bottom); the nose moves onto its tip, the head's mouth becomes the dog's
line and smile on it, and eyes nearer the middle than az 28 move out to it. `flat` / `short` there stay flat
(an error: nothing to regrow).
One of a kind (`custom.ONE_OF_A_KIND`): a blaze, chest, belly, bib, saddle, back patch, tail tip, pair of ear tips and set of
socks are zones (or pieces) with the marking's name as their `id`; a new one takes the place of the old one, the style's own
included, and `amount` 0 only takes it off. Socks also take the place of a style's paw pads and cover at least their rounds.
Ears that are of the asked kind already stay the toy's own, only their size and colours change; `fresh: true` draws new ones
(a hand-made pair goes back to the kind's own shape).
Upright ears (`kind: "upright"`, the preset's spoon ear on a head): French bulldog, Boston terrier; `custom.UPRIGHT_SHARE` of
the head's widest round, seated at `custom.EAR_PLACE`. `op_ears` keeps the lining, and ear tips in a colour of their own on
every kind worked from the tip (`custom.TIPPED_EARS`), scaled to the new number of rounds.
`long` on a rabbit whose own ears stand (mochi, jumbo, micro) makes those longer, their lining with them, instead of putting
new ones in their place (`custom.LONG_EAR` of the head's widest round, in rounds).
`shape` width on a piece begun as a flat circle (nearly every body): a bigger or smaller circle, the same wall on it, its round
in back loops still at the edge and a closed top closed the same way (`custom._widen_from_the_base`); zones and seats go along.
The front paws of a toy that sits are seated again so that they stand on the table (`custom._stand_on_paws`).
A face whose pupils are on eyeballs (the ugly-cute animals): muzzles, brow dots and patches by an eye go on the piece the
eyeballs are sewn to, beside the whole eyeball (`custom._eyeball`); a lid is skin and takes the coat's colour.
Pendant ears (`kind: "pendant"`, `presets.pendant_ear_rounds`): spaniel, springer, cavalier, setter, basset,
bloodhound. Worked from the free end: a broad round end (+6 a round), a long flat leaf, narrowing to a seam about
0.6 as wide (`PENDANT_SEAM`); pressed flat (0.7), sewn low on the side of the head (`custom.PENDANT_AT`) and hanging
snug along the cheek like a lop ear. Default length `PENDANT_REACH` of the head's rounds (seam to about the jaw);
`length` below 3 is a factor (1.5 = a basset's, past the chin), 3 and up counts rounds.
Muzzle colour (`colour` target `muzzle`, `marking` kind `muzzle`) on a face without a muzzle piece: a cat, a dog, a bear
or a mouse (`custom.MUZZLED`) gets a small plump one sewn on, its nose and mouth on it; any other animal a patch of colour
round the nose (`coats.muzzle_patch`).
Dog mask (`marking` kind `mask`, `custom._dog_mask`): the muzzle in the mask colour, the eyes in a plain, friendly face.
`amount` from 0.7, or a `method`, puts a patch round each eye as well, with the coat between the two (from 0.85 they may
meet over the nose): under 9 stitches wide a felt oval put on under the eye (the pattern says to snip a hole for the eye's
post), wider or with `method: "yarn"` a colour change. A dark patch round a dark eye gives it a white felt rim
(`white_mm`); `eye_rim: false` keeps it plain. On a white dog the mask is its coloured head (a Cavalier, a Papillon, a
hound: both eyes and both ears, the muzzle and a blaze left white); a white mask is a husky's face. Cats use `points`.
Blaze (`coats.blaze`): a long drop of crochet (motif `petal`) sewn on between the eyes, its round end under the muzzle,
which takes its colour; `amount` = its width, `length` = how far up it goes (1 = to the crown), `method: "yarn"` = worked
in as a colour change.
Spots (`coats.spots`): `count` from 12 (`coats.DOTS`) up = round embroidered dots of a few sizes on the head, the body and
the legs, closer together on the side the toy is looked at from (`coats.DOTS_FRONT`) and none on a stitched brow; fewer =
patches of crochet sewn on, on the head only where it is still plain. In a long or curly coat they are
worked in, since the hair takes the colour of the stitch it grows from.
Bases: `toys/pets/dog.json`, `toys/pets/cat.json`. Photo -> toy: `python -m amikit.pet_llm photo.jpg out
--base dog [--notes "..."]` (Claude vision, needs ANTHROPIC_API_KEY) or `--ops ops.json` (an agent wrote the ops).
Left / right are the toy's (= the pet's own): its left eye is on the viewer's right in a front photo.


### A face as a flat sheet (`amikit/facemap.py`, `wild.py`, `cats.py`, `farm.py`)

The marks and the pieces of a face are drafted the way a designer drafts them: on a flat sheet laid over it. `Face(spec)`
is that sheet for any style - a chibi head worked from the crown, a mochi worked from its base, a loaf lying on the
table, a cushion worked from the middle of the face: mm to the toy's left and down from the middle between the eyes, along
the surface. `u` = half the distance between the eyes and `d` = the size of an eye, the two lengths a drawing is made in;
`lid` = how far down an eye reaches, `nose`, `mouth`, `snout` (half a sewn muzzle's width), `chin()` = where the face turns
under or reaches the floor. `paint` and `patch` turn an outline into a colour zone, `sew` and `line` into satin and back
stitches, `places` gives the round and the az of its points.
- Wild animals (`wild.py`): the kinds above paint the whole face and back over the coat's own colour. Large areas are
  colour changes, narrow marks are embroidered, a panda's eye patch and a big cat's muzzle are pieces.
- Cats (`cats.py`): `stripes` on a cat is a tabby (three stripes over the eyes, two on each cheek, a ringed tail).
- Farm animals (`farm.py`, op `animal`): a snout, a hamster's cheeks (a stuffed dome on each side of the mouth) and an
  elephant's trunk are made as big as the face has room for, clear of the eyes and off the floor; an eye above 0.68 of the
  face (`farm.EYE_LINE`) comes down for a long face, keeping its distance from the other.
- Plain animals a style has no class for start from the nearest one it has and the ops in `starter.PLAIN` (see
  "Creatures without fur").

### Something in its paws (`amikit/held.py`)

`{"op": "hold", "kind": "heart" | "ball" | "strawberry" | "carrot" | "mushroom" | "acorn" | "fish" | "coffee" | "sign" | "knife",
"colour": C, "size": 1.0}`: the toy holds the thing before its belly, a paw on each side of it, or at its side with one paw.
- The thing goes where the head, the legs and the table leave it room, under the chin rather than in the lap, its middle before
  the middle of the belly. It covers neither the eyes nor the mouth, and most of it stays in sight. Where it has no room at its
  usual size it is made smaller; a carrot, a fish and a knife are held across then.
- The arms are turned to it. Where that does not do, they are sewn on nearer to the front, get two or four rounds more, or are
  bent at the elbow (a long arm).
- **At the side.** A toy with its face low on its only ball (a keychain, a blind-box toy, an animal on toast) has no room under
  its smile. There the thing stands upright beside the toy, on its left, no higher than the paw, and the left paw lies on it. The
  eyes and the mouth stay in sight from the front and from where the card looks. The other arm hangs as it did, so the pair
  becomes two entries, `arm_L` and `arm_R`. What does fit before the belly is held there (a heart on a frog, whose eyes are on
  top). A toy with a head does it only where that is much better: a mother bear with a cub between her feet.
- It takes the place of what the toy held before (the heart of a pocket hug, style 10) and of a bow on its chest. Taken off
  (`remove`), it leaves the arms where they are.
- Refused: a toy with no arms (a mochi, a loaf, a bird with flat wings), one that lies or stands on four legs, and a thing that
  has room neither under the face nor beside the toy.

### An animal in a suit, an animal on toast (`amikit/suits.py`, `amikit/snack.py`)

An op changes the animal, not what it wears or sits on. In a costume (style 11) a breed dyes the face in the opening of the
hood, the snout and the paws, and sews its blaze and its ears where they show; the suit keeps its colours. On toast, sushi or
a strawberry (style 05) the bread, the rice and the berry stay food: the breed shows in the ears, the horns, the muzzle, the
tail and the marks of the face; hair a breed has grows from the crust. An op with nothing left to change is reported as
skipped.
The costume itself is of any animal of `starter.costumes()` (shark, frog, dino, dragon, whale, octopus, axolotl, turtle,
clownfish ...): `starter.make("bunny", "costume", options={"costume": "dragon"})`. An animal of that list which is not drawn
as a wearer is worn by a kitten: `starter.make("dragon", "costume")`.


### Birds (`amikit/birds.py`)

Ops that turn a furry starter into a bird; they write plain pieces (rounds, `flatten`, `bend`, motifs, felt, zones)
sized from the toy's own face piece and body, so one op fits a keychain, a chibi and a mochi ball. Full key list in
the module doc.
```json
{"op": "beak", "kind": "small" | "cone" | "pointed" | "hooked" | "owl" | "duck" | "long" | "toucan" | "flamingo",
               "colour": "orange", "tip": "black", "lower": "charcoal", "size": 1.0}
{"op": "bird", "wings": "folded" | "long" | "flipper" | "stub" | "spread" | "none", "colour": C, "tip": C, "bar": C,
               "tail": "fan" | "feathers" | "long" | "duck" | "penguin" | "none", "tail_colour": C, "tail_tip": C,
               "feet": "toes" | "webbed", "feet_colour": C}
{"op": "crest", "kind": "cockatiel" | "cockatoo" | "tuft" | "punk"}   {"op": "comb", "lobes": 4}   {"op": "wattle"}
{"op": "tufts", "tip": "chocolate"}   {"op": "eye_discs", "colour": "white"}
```
- Beak: replaces the muzzle / bill (or a flat face's embroidered nose and mouth) at the same height. A hooked beak
  is a slow cone bent 120 deg down at 0.62 of its length; a duck bill starts on a chain (a wide oval) and is
  pressed flat; owl = a small hook between the eyes. A beak has no colour role, so `colour all` keeps it.
- Wings: the paw arms go (role `front_leg`) and a flattened unstuffed teardrop is sewn flat at the shoulder (just
  under the head; half way up a one-piece toy, bent in along the round side), tip down and back. `long` = longer
  and more swept back; `flipper` hugs the side; `spread` = a half-circle motif with a feather edging, sewn by its
  edge. Wing role: `wing`. A bird in a cup leans them out over its rim.
- Tail: `fan` = an upright half-circle motif (profile); others are flattened tubes sewn flat at the rump. A long tail
  is capped by the body's height so it reaches the floor behind without lifting the toy.
- Feet: a short-legged toy's paws become flat three-toed `lobed` motifs sewn under the front (webbed = one more
  round fills the webs); a long-legged doll keeps its legs: bare shins in the feet colour, the top third feathered
  in the body colour, three bead toes.
- Comb (lobed motif) and wattles go on a chicken; tufts = narrow flattened cones far out on the crown; eye discs =
  felt ovals 1.75 x the eye listed before the eyes (the eye goes through the felt).

### Fish and reptiles (`amikit/fish.py`, `amikit/reptiles.py`)

Same idea as the bird ops: plain pieces sized from the toy's face piece and body. Full key lists in the module docs.
```json
{"op": "fish", "tail": "fan" | "heart" | "veil" | "double" | "crescent" | "fluke" | "none",
               "dorsal": "sail" | "shark" | "long" | "none", "fins": "small" | "long" | "paddle" | "none",
               "colour": C, "tip": C, "belly": C, "grooves": C, "bands": C, "mouth": "o" | "smile" | "none", "gills": true}
{"op": "shell", "colour": C, "scute": C, "rim": C, "flippers": true}
{"op": "spines", "kind": "spikes" | "plates" | "sail" | "ridge" | "none", "colour": C, "count": 5}
{"op": "frill", "colour": C}   {"op": "horns", "kind": "three" | "brow" | "nose" | "dragon"}
{"op": "snout", "kind": "croc" | "lizard" | "dragon", "teeth": true}
```
- Fish: ears, paws, legs, the animal's tail, a muzzle / bill and back spikes go. A toy with a separate head keeps
  only the head, which becomes the root piece (`axis [0, -1, 0]`: worked from the crown, the face stays upright)
  and the whole round fish. Fins have the role `fin` (ids `caudal`, `dorsal`, `pectoral`; never `tail_...`, which
  would read as the tail role). The end of the body is a stalk (id `tail`: a cone sewn to the back by its wide end) that
  swings to the toy's left and rises, so that the fin at its tip is seen from the front. Fans and the dorsal are
  `half_circle` motifs sewn by their straight edge (`double` = two of them on the back itself, high enough that the lower
  half stays off the floor); `heart` = a heart motif sewn by its point (two lobes); `crescent` = two plump flattened cones
  one over the other, the upper one longer; `fluke` = two side by side; side fins = `leaf` motifs, `paddle` = stuffed
  flippers. Mouth `o` = a small dark satin oval where the bill / nose was; `gills` = three stitched slits behind each eye.
- Eyes on a frog's bumps count as on the piece the bumps are sewn to (`birds.face_host`); an op that removes the
  bumps moves the eyes onto that piece.
- Shell: a dome with a centre plate and a ring of six plates as colour zones and a BLO rim round. A toy that sits has it
  sewn to its back as a cushion wider than the body, whose edge shows all round behind it; what lies on its belly or is one
  ball looks out of a bowl worn over its top and its back (`wear`, `pad` 2). Clothes go under the shell.
- Plates: plump kites (`flatten` 0.45), up to four on the head and `count` on the body, to the left and to the right of the
  middle line by turns, each turned half to the front (edge on, a kite is a thin horn), and two flat ones on the tail;
  spikes: small firm cones in one row; ridge: low bumps in two rows in the body colour; sail: a half-circle motif with
  points. The row follows the middle line over the top of the head and the body (`reptiles._over_the_top`), which on a lying
  toy is not its `az` 180; it has as many spikes as fit with a third of their width between them. Those on the tail are
  separate entries along its top (a RUN entry only works for presets).
- Snouts of a crocodile, a lizard, a hippo and a rhino (`farm.SNOUTS`, `farm.WIDE_MOUTHS`): worked from the tip on a chain,
  as long and as wide as the head has stitches for, with a wide mouth along the lower edge of the front; `teeth` = white
  satin triangles that hang from it. A crocodile's nostrils are two bumps. A nose horn goes on the snout when there is one. A
  dragon's snout is a plump round one, a little paler than its coat, with nostrils and a smile; its horns are two short plump
  ones, wide apart. What is in the yarn of a costume stays: the eyes of a frog on its hood.
- Frill: a `fan` motif with a scalloped edge, sewn `along: "over"` just behind the top of the head from cheek to cheek. On a
  slice of toast it goes along the top edge only.

### Creatures without fur (`amikit/creatures.py`)

A style draws only some of the animals. For any other one of its own stands in (`starter.NEAREST`: a cat, a bear, a frog) and
the ops in `starter.PLAIN` make the animal of it: `starter.make("octopus", "loaf")`.
```json
{"op": "smile", "width": 1.0, "colour": C, "tooth": true}   {"op": "eye_bumps", "colour": C}   {"op": "gills", "colour": C}
{"op": "tentacles", "under": C}   {"op": "ghost", "colour": C}   {"op": "spout", "colour": C}   {"op": "dragon_wings", "colour": C}
{"op": "marking", "kind": "penguin", "colour": C}   {"op": "tail", "kind": "thick", "add": true}
{"op": "animal", "kind": "unicorn", "mane": [C, C, C]}   {"op": "mane", "kind": "curls", "colours": [C, C, C]}
```
- What is put on the face is drawn on its sheet (`facemap.Face`), so the same op fits a chibi, a loaf and a flat face. `smile` =
  a plain curve of thread in place of the nose, the snout and the whiskers; `eye_bumps` = a frog's: the eyes on two half balls
  on top of the head (closed ones too) and a wide smile; `gills` = three plump leaves on each side of the head.
- `tentacles`: the head is the whole octopus, on a ring of eight arms that curl up at the tips; one in a cup hangs them over the
  rim. `ghost`: a bell with a scalloped hem and two little arms; one in a cup or a costume only gets the plain smile, and what
  the toy held it holds again. `spout`: two jets that part on top of the head and curl down to its sides.
- A unicorn has a slender golden horn, pink hooves, a plain smile instead of a horse's snout and a mane and a tail of crocheted
  curls (see `ringlet` under "face"): a forelock that ends over the eye and a crest down the nape, laid to the toy's left.
- Colours by word (`colourways.SKINS`): "mint dragon", "розовый единорог", "blue axolotl". Such an animal comes in any colour of
  yarn, not in the coats of a breed; its belly, its fins and its gills stay as they are.
