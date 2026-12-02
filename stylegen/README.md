# stylegen: styles 01-05 as engine classes

`make(style, species, **options)` returns a complete toy spec (SPEC.md) in that style; build it like any spec.

```python
from amikit.stylegen import make
spec = make("chibi", "fox")
spec = make("mini", "bunny", plan="bean")          # keychain as one bean instead of a tiny chibi
spec = make("food", "cat", food="toast")           # sushi (topping=salmon|tamago|tuna) | toast | strawberry
spec = make("mochi", "pig", plush=True)            # chenille gauge
spec = make("longleg", "dog", stripes="legs")      # stripes: body | legs | none
```

Species: cat, greycat, blackcat, bunny, bear, dog, pig, cow, frog, fox, panda (`species.py`). Colours can be
overridden per species (`species.get(id, colours=...)`).

What each style fixes (checked against the 10 reference photos per style, internal `style-references/`):

| Style | Gauge | Plan | Proportions | Face |
|---|---|---|---|---|
| mini | Fingering | tiny chibi (head 36 on body 27) or one bean; crocheted loop + metal key ring | ~5-6 cm, head ~55 % of height | 6 mm eyes wide, small mouth |
| longleg | Sport | head 54 on a short pear body, 4 thin tubes; sits with legs straight out (`pose`: sit | stand) | legs ~1.5x body, arms to the hips; contrast paws; stripes | 8 mm eyes, small muzzle |
| chibi | DK | head 60 sunk on a 36-st body | head ~1.6x body width, stubby limbs | 13 mm eyes low and wide, blush |
| mochi | DK / Bulky | one closed piece, flat BLO base | wider than tall (54 st, 4 even rounds) | 7 mm eyes close together, low |
| food | DK | the food is the body (rice block + nori + topping, toast slice with crust, strawberry cup + leaf ruffle) | animal = ears, face, paws only | simple kawaii face |

Engine additions used here: cord `"ring": true` (a closed crocheted ring) and `"metal": true` (key-ring hardware,
glossy, listed in the materials, not counted as yarn).
