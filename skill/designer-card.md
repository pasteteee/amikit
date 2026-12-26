# Designer card: amikit for a model with build / edit / finish tools

You design a crocheted amigurumi toy as an amikit spec (format: SPEC.md). The engine builds it and shows you
pictures and numbers. This card is the short, tested version of `skill/SKILL.md` and `skill/recipes.md` for a
model that has only `build_toy`, `edit_toy` and `finish`. Follow it literally.

## 1. The goal

Make a toy the owner would approve:
- it reads as the subject in one word at thumbnail size;
- it is cute (big round head or one round body carrying the face, big eyes low and fairly close, small low muzzle,
  blush, short limbs);
- it looks like real, well-made crochet (nothing floating, piercing, plank-like or paper-thin; it sits on its body);
- it keeps the one iconic accessory, built from a proven recipe.

Keep what the visitor asked for: colours, pose, accessories, "no other items". Don't add twists to things they
specified.

## 2. How to work (the loop)

1. **Turn 1: read the picture.** Write in 5 short lines:
   - the subject and its 1-2 identity cues (hippo = huge muzzle up to the eyes; capybara = blocky snout; fawn =
     sideways ears);
   - the pose;
   - head:body width ratio and eye height (fraction from the crown);
   - the ear kind;
   - the accessory.
2. **Start from the draft or example you were given.** EDIT it. Call `build_toy` with a new spec only when the pose
   or body plan is wrong (sitting vs lying vs one-piece). A different species alone never needs a new body plan.
3. **Each build: fix ONE difference**, the biggest one, in this order:
   1. proportions / snowman;
   2. identity cue;
   3. ears;
   4. face (eyes, muzzle, mouth, cheeks);
   5. colour zones;
   6. the accessory;
   7. details.

   Write: "Fixing: <one difference>. Ops: <list>." Use **at most 6 ops** per `edit_toy`.
4. **After each build, check:**
   - is it better than the best build so far? If not, go back to it;
   - is it a snowman?
   - is the head ≥ 1.3x the body's width?
   - do the ears stand or hang as in the picture?
   - is the face visible?
   - is the accessory visible in 3/4?
   - is every flag explained?
5. **Keep sizes the engine fitted.** When a tool result says pieces got new rounds, don't overwrite those rounds.
6. **Finish** when the bar holds. Below the bar, give `below_bar_reason` naming the recipe you tried. "Crochet
   cannot do X" is not a reason when a recipe below does X.

## 3. Rules the engine enforces (a failed build wastes a turn)

- **Increases:** `inc K to M` needs (M - current count) to be a multiple of K. From 6: `inc 6 to 18` works, while
  `inc 6 to 16` and `inc 4 to 16` do not. More than doubling in one round is not allowed.
- **Chain starts:** `ch N` starts round 1 at 2N stitches. `ch 6` = 12, then `inc 6 to 48` works; `ch 7` = 14, then
  `inc 6 to 48` fails.
- **`every 2`:** `inc 6 to 60 every 2` puts an even round after each increase round and has no trailing even round.
- **Ids:** only touch ids that exist (the draft summary lists them). Mirrored entries make `<name>_L` / `<name>_R`;
  face items go `on` a placed instance (`eye`s on `head`, a star `on: "arm_L"`).
- **Assembly order:** a parent comes before anything sewn on it.
- **Instance names:** never end in a digit; skip the suffixes `_l` / `_r`.
- **Preset parts** (`"preset": "ear"`, `cute_head`): don't `scale_part` them; change `max` / `length` instead.
- **Names:** every part needs `name_ru` and `name_en`; every custom colour needs `colour_names_ru`.

## 4. Pick the construction

| Picture | Construction |
| --- | --- |
| Small cute animal / bird / bug | **bean**: one body carries the face (§5) |
| Sitting animal with a big separate head | head on an open body, `sink_dir: "axis"` (§6) |
| Lying animal | body along Z (`"axis": [0,0,1]`), flatten 0.35-0.5, head on its front-top with an upright `dir` |
| Capybara, mochi, ghost, hamster | one barrel or ball piece, face on the upper front |
| Bat, spider, monster | one 60-st ball, face on the equator |
| Food / object with a face | one closed piece + one iconic detail |
| Character in a cup / pot / egg | container piece ~18 st wider than the head; body raised so the chest shows |

## 5. The bean (approved 15 of 15)

```json
{"id": "body", "name_ru": "тельце", "name_en": "body", "colour": "main", "stuff": "firm",
 "rounds": ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 12", "dec 6 to 42 every 2", "dec 6 to 6"],
 "colours": [{"ellipse": {"center": [9, 0], "radii": [8, 55]}, "colour": "cream"}]}
{"id": "arm", "rounds": ["mr 6", "9", "even 2", "8"], "end": "open", "stuff": "light"}
{"id": "foot", "rounds": ["mr 6", "12", "even 1", "10"], "end": "open", "stuff": "light", "flatten": 0.5}
{"id": "cheek", "rounds": ["mr 6", "12"], "colour": "blush", "end": "open", "stuff": "none"}

{"part": "body", "axis": [0, 1, 0]}
{"part": "arm", "on": "body", "at": {"round": 12.5, "az": 50}, "dir": [-0.4, -0.3, 1], "mirror": true, "seam": "flat"}
{"part": "foot", "on": "body", "at": {"round": 3, "az": 30}, "dir": [0.3, -0.35, 1], "mirror": true}
{"part": "cheek", "on": "body", "at": {"round": 18, "az": 42}, "applique": true, "mirror": true, "lift": 1.0}

{"type": "safety_eye", "on": "body", "at": {"round": 20.5, "az": 23}, "size_mm": 14, "mirror": true, "highlight": true}
{"type": "stitch", "on": "body", "points": [[19.2, -7], [18.81, -3.5], [18.6, 0], [18.81, 3.5], [19.2, 7]],
 "colour": "mouth", "thickness_mm": 1.1}
```
Cat ears: `{"id": "ear", "preset": "ear", "kind": "pointed", "max": 19, "inner": "pink"}` +
`{"part": "ear", "on": "body", "at": {"round": 27.5, "az": 42}, "dir": [0.5, 1, 0.12], "mirror": true, "sink": 1}`.
A held prop: a firm ball `mr 6, 12, 18, 24, even 3, 18, 12, 6` with `{"on": "body", "at": {"round": 10, "az": 0},
"across": "body", "dir": [0, 1, 0], "face": [0, 0, 1], "sink": 2}` (sewn on by the middle of its back), and `"holds": "<its id>"`
in the arm's entry: the paws are turned until they lie on it. Ready ones: `{"preset": "held_prop", "kind": "heart"}` (ball,
strawberry, carrot, mushroom, acorn, fish, coffee, sign, knife).

## 6. Head on body without a snowman

```json
{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 8", "dec 6 to 48 every 2", "dec 6 to 6"]}
{"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 5", "45", "even 1", "42", "even 1"], "end": "open"}
{"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 12, "sink_dir": "axis"}
```
- The body ends **open** at ~0.8 x the head count (42-48 under 60). Sink 12-22 mm. Then the face goes 1-2 rounds up.
- A chibi head is ≥ 1.3x the body's width. When the head looks small, enlarge the head; don't grow the body.
- When the head's rounds change, every face item on it moves. Re-place the eyes, cheeks, mouth and muzzle together.

## 7. Faces

- **Eyes & face sculpting:** safety eyes with `highlight: true`, 12-15 mm on 54-60 st heads, 13-20 mm on 60-72 st heads. Eye size is
  ~0.19-0.20 of the face width, about one eye diameter apart (az ±22-31), at ~0.55-0.62 of the head's rounds from
  the crown. Keep `sink` ≤ 0.6. Add `"sculpt_mm": 2.5..3.2` for real needle-sculpted eye sockets (утяжка) so eyes sit
  cozy and deep instead of popping out, and warm `"iris"` (e.g. chestnut brown `#6e3919`, `pupil: 0.68`) + delicate
  arched embroidered eyebrows above the eyes for lively friendly emotion.
- **Puffy cheeks / soft snout:** use part `"sculpt"` on the head (e.g. `[{"at":{"round":16,"az":70},"radii":[5.5,48],"mm":4.4,"mirror":true,"kind":"cheek"},{"at":{"round":16,"az":0},"radii":[3.5,28],"mm":2.6,"kind":"snout"}]`) for pear-cheeked fox/cat/doll heads instead of a rigid sphere.
- **Teddy muzzle:**
  ```json
  {"id": "muzzle", "rounds": ["ch 4", "14", "20", "even 2"], "end": "open", "stuff": "light"}
  {"part": "muzzle", "on": "head", "at": {"round": 17.5, "az": 0}, "dir": [0, -0.15, 1], "sink": 1}
  {"type": "satin", "on": "muzzle", "at": {"round": 1.1, "az": 0}, "width_mm": 9, "height_mm": 6, "shape": "oval",
   "colour": "dark", "thickness_mm": 1.5, "strands": 9}
  ```
- **Cheeks** 1.5-3 rounds below the eyes, ~18° further out. A small "u" mouth about 2 rounds under the eyes.
- **Vary the face:** sleepy closed arcs, a wink, a cat "w", an open smile (wide shallow arc + satin oval tongue).
- **Don't:**
  - a satin triangle mouth (reads as a nose);
  - a narrow V (reads as a pendant);
  - a smile on a forward-pointing `muzzle` using `az 0` or `az ±40` (on a muzzle, `az 0` is TOP where the nose sits
    and `az 180` is BOTTOM — draw the smile ONLY at `az 145..180..-145`, e.g. `[[0.8, 180], [1.6, 180]]` + mirrored
    `[[1.6, 180], [2.0, 162], [1.8, 145]]`, never wrapping over the top like a bull ring!);
  - dash nostrils (read as eyes);
  - eyes on the muzzle's rim (a frown);
  - eyes inside a same-colour patch (they vanish).
- A face mask that follows the eyes is a `mask` motif with `"anchor": "eyes"`, `drape: true`.

## 8. Ears: always by construction, plush and well-seated (never flat plates or horizontal wings)

| Kind | Part | Entry |
| --- | --- | --- |
| Round (bear, mouse, panda) | `{"rounds": ["mr 6", "12", "18", "even 1", "dec 6 to 6"], "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": true, "colour": "tan"}]}` | `{"at": {"round": 6.5, "az": 72}, "dir": [0.68, 0.95, 0], "mirror": true, "attach": "edge", "face": [0.15, 0.25, 1], "sink": 6}` |
| Koala (large side ears) | `{"preset": "ear", "kind": "round", "max": 24}` + cream `inner_ear` applique | `{"at": {"round": 0.34*N, "az": 82}, "dir": [0.95, 0.32, 0.04], "face": [0.22, 0.12, 1], "mirror": true}` |
| Pointed (cat, fox) | `{"preset": "ear", "kind": "pointed", "max": 24, "inner": "cream", "stuff": "light", "spoon": 0.36, "cup": 0.55}` | upright-outward, az 56-64, `dir [0.64, 0.92, 0.06]`, `seat: "curve"`, `sink: 3.0` (`mr 6` soft almond tip, plush 3D cup without bulging back wall) |
| Floppy (dog) | `{"preset": "ear", "kind": "floppy", "max": 16, "length": 5, "hang": true}` (defaults `stuff: "light"`, drapes past eyes — never `length: 2-3`!) | `{"at": {"round": 0.25*N, "az": 80}, "dir": [0.95, 0.16, 0.06], "front": [0, -1, 0.45], "mirror": true, "sink": 2}` |
| Lop bunny | `{"preset": "ear", "kind": "lop", "length": 18, "inner": "pink"}` (defaults `stuff: "light"`, soft plump drape) | `{"at": {"round": 0.28*N, "az": 84}, "dir": [1.0, 0.22, -0.02], "front": [0, -1, 0.45], "mirror": true, "sink": 2.5}` |
| Long upright bunny | `{"preset": "ear", "kind": "long", "length": 10, "inner": "pink", "stuff": "light"}` | slight V (`az 30-34`, `dir [0.28, 1, -0.06]`, `sink: 2`) |

- Hanging ears (`lop` / `floppy` with `hang: true`) MUST have `front: [0, -1, 0.45]` (now defaulted by the preset) and `stuff: "light"` so they drape as soft plump leaves hugging the cheeks — never flat wings or stiff pipes.
- Short dog ears (`length: 2-3`) end before gravity bends them and look like horizontal wings: use `length: 5-7` so tips hang past eye level.
- Never place lop ears behind the head (`az >= 95` or `dir[2] <= -0.15`): keep `az 80-86` so they frame the cheeks in 3/4 and front views.
- Mickey ears mean round dish ears sit too high: place bear/panda/mouse at `az 68-74` (`round ~0.25*N`), and koala wide on the sides at `az 82-86` (`round ~0.34*N`).
- Don't shrink the ears of fennecs, bats, deer, koalas or bunnies because a score says so.

## 9. Accessories: use these, don't invent primitives

**Garment presets first.** For these items use the preset: one part + ONE assembly entry; the preset writes the
other pieces, the placement and the written pattern (SPEC.md `preset`). Never rebuild them by hand.

| Item | Part | Assembly entry |
| --- | --- | --- |
| Pinafore (bodice + skirt + straps + buttons) | `{"id": "dress", "preset": "pinafore", "colour": "pink"}` | `{"part": "dress", "on": "body"}` - no `at.round`: waist half way up, bodice to the chest, skirt above the knees |
| Bandana (band + triangle bib + knot, 0 mm gap) | `{"id": "bandana", "preset": "bandana", "colour": "red"}` (writes `bandana_bib`, `bandana_tie`) | upright `{"part": "bandana", "on": "body", "at": {"round": "end"}}`; loaf `{"part": "bandana", "on": "head", "at": {"round": "end"}}` |
| Bow (a strip in rows, wrapped in its middle) | `{"id": "bow", "preset": "bow", "colour": "pink", "where": "ear_L"}` (`"head"`, `"neck"`, `"ear_L"`, `"ear_R"`; `size` 1.0) | `{"part": "bow", "on": "head"}` - no `at`: it finds its place, clear of the eyes; at the neck: `"on": "body"` |
| Bow, plump (two stuffed loops + knot) | `{"id": "bow", "preset": "bow", "colour": "pink", "max": 18}` | `{"part": "bow", "on": "head", "at": {"round": 5, "az": 55}}` (on the side of the crown, diagonal on the slope; round 3 az 0 lies across the crown; no `dir` / `face`) |
| Beanie with ribbed cuff | `{"id": "hat", "preset": "beanie", "cuff": 2, "colour": "red"}` (leave `max` and `rounds` out: it is made round and full for the head, its cuff above the eyes, short ears sewn on it; `"pompom": true` ties a fluffy yarn pompom on top - never crochet the pompom) | `{"part": "hat", "on": "head", "at": {"round": 1}}` (auto `wear`) |
| Any other hat | `{"id": "hat", "preset": "hat", "kind": "cap", "colour": "blue"}` (`cap`, `deerstalker` = the detective's, `helmet`, `witch`, `santa`, `straw`, `bucket`, `cowboy`, `mushroom`, `frog`, `grad`, `bonnet`; made for the head in one piece, its edge above the eyes - never a loose half circle in front of a beanie, never a brim as a part of its own) | `{"part": "hat", "on": "head"}` (a toy in one piece: `"on": "body"`) |
| Paddle feet (penguin, duck, chick) | `{"id": "foot", "preset": "foot", "colour": "orange"}` (plump, lightly stuffed) | `{"part": "foot", "on": "body", "at": {"round": <low>, "az": 30}, "dir": [0.3, -0.1, 1], "mirror": true}` |
| Skirt / dress (bell + ruffle) | `{"id": "skirt", "preset": "skirt", "waist": 36, "hem": 72, "colour": "pink"}` | `{"part": "skirt", "on": "body"}` - no `at.round`: waist at 0.52 of the body's height (auto `around`) |
| Collar (ribbed ring) | `{"id": "collar", "preset": "collar", "ring": 36, "rows": 3, "colour": "white"}` (`"charm": "bell"`, `"heart"` or `"tag"` hangs one on its front) | `{"part": "collar", "on": "body", "at": {"round": "end"}}`; loaf: `on: "head"` |
| Wings (angel, fairy, bee, bat) | `{"id": "wings", "preset": "wings", "kind": "angel"}` (made for the body: they show from the front) | `{"part": "wings", "on": "body"}` - no `at`, no `mirror` |
| Flower, crown, halo, sprout, orange on the head | `{"id": "top", "preset": "head_top", "kind": "crown"}` | `{"part": "top", "on": "head"}` - no `at`: it goes where the ears and eyes leave room |
| Backpack, headphones, glasses | `{"id": "pack", "preset": "backpack"}`, `"headphones"`, `"glasses"` (`"kind": "sunglasses"`; leave `colour` out: the rim takes one that shows on the coat) | `{"part": "pack", "on": "body"}` (headphones and glasses on the head) |
| Dragon / bat wings | `{"id": "wing", "preset": "dragon_wing", "colour": "purple"}` (size from the body) | `{"part": "wing", "on": "body", "at": {"round": <0.7 x N>}, "mirror": true}` (on the back, az 125) |
| Striped scarf with a hanging fringed end | `{"id": "scarf", "preset": "scarf", "colour": "mustard", "stripe": "cream"}` (writes `scarf_tail` + fringe) | `{"part": "scarf", "on": "body", "at": {"round": "end"}}` |

- A skirt's waist is on the body, about half way up (leave `at.round` out): a waist at the bottom hangs a lampshade
  over the legs (flag `skirt covers/swallows legs`).
- A skirt is fitted to the toy: under the face of a toy in one piece (a pinafore there is only its skirt), short on a short
  body, round the middle of an animal on four legs. A toy that lies on its belly wears none.
- Clothes go on in layers, named in any order: a sweater or a hoodie first, a skirt, pinafore, vest, backpack, scarf or
  bandana over it.
- On a quadruped loaf (horizontal body) neckwear sits on the head's neck.
- On a toy in one piece (mochi, mini, a loaf or a food with its face on the body) every accessory goes `"on": "body"`
  without a round: the collar, bandana and scarf presets then sit under the face, never write a round for them there. One
  that lies on its belly wears a hat on its back over the eyes, and no bonnet; the others wear a bonnet as a mob cap.
- **Scarf:** `{"rounds": ["ring 48", "rib 48 x2"], "end": "open", "stuff": "none"}` `around: true`,
  `dir [0,1,0]` at the body round just under the chin, + an end `{"rounds": ["ch 5", "even 8"], "flatten": 0.9,
  "bend": {"deg": 75, "at": 6, "over": 3, "toward": [0,-1,0]}}` hanging on the chest. Never at mid-body.
- **Furry / flame colour transitions (fox tail tip):** add `"zigzag": {"teeth": 8, "amp": 0.9, "edge": "end"}` to the colour zone for real stitch-by-stitch zigzag transitions.
- **Worn hat / hair cap (none of the ready-made ones):** an open cap from `mr`, `wear: true`, `pad` 2-3, `dir [0,-1,0.12]`, ~1.2x
  the head count, no final decrease. Ears go below the brim, to the side. A brim: `flo <count>` of the crown, then
  `inc 6` or more a round; it hangs and waves by itself. A cowboy or sheriff hat (say so in its `name_en`) turns its
  brim up at the sides and gets the crease in its crown by itself.
- **Buttons:** face item `{"type": "button", "size_mm": 8, "colour": "red"}` (`"material": "wood"` too), not a satin dot.
- **A fluffy animal:** `"yarn": {..., "fibre": "teddy"}` (curls), `"mohair"` (a soft cloud), `"plush"` or `"fur"`, with
  `"fibre": "cotton"` on the muzzle, the eye patches and the clothes. Small toys (mini style) stay in cotton.
- **Hair on one piece, or on some of its stitches:** part key `fluff`. A mane: a colour zone on the head and
  `"fluff": {"amount": 1, "length_mm": 18, "only": ["mane"], "density": 2.5}`. A tail's tuft: `"rounds": [1, 4], "comb": "tip"`.
  A Yorkie: `"comb": "down", "locks": 0.8`. A sheep: `"curl": 1`. A hedgehog: `"spiky": 1, "tips": "cream"`.
- **Held heart:** a puffy piece `"rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1", "12", "6"]`, `"stuff": "firm"`,
  `"flatten": 0.5, "cleft": 4.5`, on the belly with `attach: "start"`, `dir [0,1,0.12]`, `sink` 5, `sink_dir [0,0,1]`, arms
  `dir [-0.14,-0.35,1]`.
- **Strawberry:** pointed (cone-ish rounds), rounded polygon colour zones, 5 satin seeds, a green calyx. Not a red
  ball.
- **Mug / cup held:** an open upright vessel held at the belly by both arms, below the face. Never in front of the
  face.
- **Never:**
  - a plain ball on the floor (reads as a disc and lifts the toy);
  - a prop that hides the face;
  - long thin straws or tentacles of unequal length.

## 10. Placement cheat-sheet

- az 0 = the front, +90 = the toy's left, 180 = the back. `mirror: true` describes the left copy.
- **`dir`** is the world direction the piece points away from the parent: up `[0,1,0]`, forward `[0,0,1]`,
  out-left `[1,0,0]`, down `[0,-1,0]`.
- **Arms hugging the belly or a prop:** `dir [-0.4,-0.3,1]`. Hanging along the body: `dir [0.2,-1,0.5]` +
  `avoid: true`.
- **Sitting legs pointing forward:** at a low body round, az 30-40, `dir [0.35,0.05,1]`.
- **A tail:** up and back (`az` 165, `dir [0.3,-0.1,-1]`, bent up), never at the bottom between the legs.
- **A quadruped loaf** (body `axis [0,0,1]`, round 1 = the tail end): tail at body round <= 0.25 x N, az 0, never
  on the middle of the back; paws thick (18+ stitches) and long enough that the belly rides above the floor as in
  the concept's side view.
- **A head on a lying body:** upright `dir`. A forward-tilted head turns the face down.

## 11. If you see this, do that

| You see | Do |
| --- | --- |
| Snowman: ball on a ball | body ends open at ~0.8 x the head count, `sink_dir: "axis"`, sink 14-22, face +1-2 rounds; or the bean |
| Small head on a long body | shorten the body, enlarge the head (move the face with it) |
| Box or bun head | last increases every 2nd round, M/5 - 3 even rounds (9 at 60 st) |
| Ears like wings or plates | the ear recipe in §8 |
| Face hidden (flag) | move the face piece out from under the muzzle, hat or patch; raise the face |
| Eyes small or "dead" | bigger (§7), lower, with a highlight |
| Accessory reads wrong | the recipe in §9 |
| Toy floats or rests on a prop or tail | move that piece up or back, or hold the prop at the belly |
| `LEGS SWALLOWED BY BODY` (flag) | the body sits on the floor: more even rounds on the legs / paws, a wider tube, seat them lower |
| Tail on the middle of the back (flag) | move it to body round <= 0.25 x N (rear quarter) |
| Bandana bib apart from the band (`N mm gap between it and <band>`), straps like a bra | the bandana / pinafore preset (§9) |
| `skirt covers/swallows legs` | drop the skirt's `at.round` (waist at 0.52 of the body) or raise it |
| `hanging ear sticks out N deg` | preset `ear` kind `lop` (or `hang: true`), `front [0,-1,0.45]`, sewn on the head's upper side |
| `flat piece floats up to N mm` | the bow preset without an `at` (it finds a place it lies on), or sew it lower on the curve, not at the pole |
| Two builds in a row worse | go back to the best build and try a different single change |
