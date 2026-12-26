"""Construction presets: a few keys on a part expand into designer-style rounds and the ear/head constructions that
make a toy cute by construction. Opt-in: a spec without "preset" keys is untouched.

    {"id": "head", "preset": "cute_head", "max": 54}                    # wider-than-tall head, low full cheeks
    {"id": "head", "preset": "cute_head", "max": 54, "oval": true}      # chain-oval start: an even wider head
    {"id": "ear", "preset": "ear", "kind": "round"}                     # bear/quokka ear: a dish, ring in front
    {"id": "ear", "preset": "ear", "kind": "pointed", "max": 16}        # cat/fox/red panda: a cone pressed to a spoon
    {"id": "ear", "preset": "ear", "kind": "long", "length": 10}        # bunny: a long tube pressed to a shallow spoon
    {"id": "ear", "preset": "ear", "kind": "floppy"}                    # dog/calf: a hanging spoon
    {"id": "ear", "preset": "ear", "kind": "lop", "inner": "pink"}      # lop bunny: long soft ear over the head, hanging
    {"id": "ear", "preset": "ear", "kind": "floppy", "hang": true}      # soft dog ear that lies on the head and hangs
    {"id": "ear", "preset": "ear", "kind": "pointed", "inner": "pink"}  # + the inside in pink, shaped like the ear
    {"id": "bow", "preset": "bow", "where": "neck"}                     # a strip wrapped in its middle (BOW_PLACES)
    {"id": "bow", "preset": "bow", "max": 18}                           # a plump one: two stuffed loops + knot
    {"id": "bandana", "preset": "bandana", "colour": "red"}             # neckband + triangle bib + tie, no gap
    {"id": "skirt", "preset": "skirt", "waist": 42}                     # bell skirt; its waist round is chosen
    {"id": "scarf", "preset": "scarf", "colour": "mustard", "stripe": "cream"}  # band + long hanging end + fringe
    {"id": "sweater", "preset": "sweater", "colour": "red", "collar": "turtle", "stripes": [{"colour": "cream", "every": 4}]}
    {"id": "hoodie", "preset": "hoodie", "colour": "yellow", "hood": true, "open_front": true, "buttons": 3}
    {"id": "vest", "preset": "vest", "colour": "navy", "trim_colour": "white", "charm": {"kind": "heart"}}
    {"id": "collar", "preset": "collar", "charm": {"kind": "bell", "colour": "gold"}}  # + a bell at the front
    {"id": "hat", "preset": "hat", "kind": "cowboy"}                    # hats made for the head (HAT_KINDS)
    {"id": "wings", "preset": "wings", "kind": "angel"}                 # a pair on the upper back (WING_KINDS)
    {"id": "top", "preset": "head_top", "kind": "crown"}                # on the top of the head (HEAD_TOP_KINDS)
    {"id": "pack", "preset": "backpack"}                                # a bag with a flap and straps on the back
    {"id": "ear", "preset": "ear", "kind": "flop_triangle"}            # pug/puppy: a triangle folded down to the cheek
    {"id": "muzzle", "preset": "muzzle", "kind": "short_jowl"}          # pug/bulldog: wide, short, sculpted jowls
    {"id": "ear", "rounds": [...], "inner": "pink"}                     # `inner` on an ear written round by round

Expansion happens before anything else (Toy, pattern, library audit), so the written pattern lists the plain rounds
and constructions (`spoon`, `dish`) and the reverse reader rebuilds the same toy without knowing about presets.
Explicit keys on the part win over the preset (e.g. your own "rounds" with "preset": "ear" only adds the
construction). For a `round` ear the assembly entries of that part get the dish placement defaults (stand it on its
rim: `attach: "edge"`, face forward and a little up, its lower rim pressed in ~0.55 x the dish radius) unless they
say otherwise.
"""
from __future__ import annotations
import copy
import functools
import json
import re

import numpy as np

from .held import KINDS as HELD_PROP_KINDS, held_prop as held_prop_preset

PRESET_KEYS = ("rope_colour", "height_mm", "rise_mm", "segments", "sprinkles", "ties", "bow", "depth_rounds",
               "preset", "kind", "max", "length", "oval", "crown", "inner", "hang", "cuff", "waist", "hem", "ruffle", "ring", "rows", "rib", "width", "pinch",
               "bodice", "straps", "buttons", "strap_colour", "button_colour", "ease", "knot", "loop", "bib_width", "bib_depth",
               "tie", "bib_on", "waist_frac", "neck", "stripe", "tail", "fringe", "fringe_mm", "side", "pompom",
               "pompom_colour", "depth", "depth_back", "size", "ribbed", "splay", "fingers", "rib_colour", "tie_pos",
               "stripes", "collar", "collar_colour", "sleeves", "hem_rib", "hood", "open_front", "trim_colour",
               "strings", "string_colour", "pocket", "charm", "cover", "split_cheeks",
               "accent", "accent_colour", "spot_colour", "band_colour", "tassel_colour", "eye_colour",
               "lens_colour", "lens", "pad_colour", "pocket_colour", "leaf_colour", "stem_colour",
               "center_colour", "metal_colour", "sleeve_colour", "lid_colour", "cap_colour", "handle_colour",
               "seed_colour", "length_mm", "bead", "sign_detail", "spots", "depth_mm", "button", "badge", "points",
               "gem_colour", "flap_colour", "buckle", "tie_len", "fold_deg", "where", "over")

# designers' library medians (amikit.library stats ear <kind>): widest round / head's widest round
EAR_MAX_REL = {"round": 0.36, "pointed": 0.31, "upright": 0.42, "long": 0.33, "floppy": 0.35, "lop": 0.31,
               "flop_triangle": 0.30,
               # breed ears (BREED_EARS): a folded ear is small (it shows half its length), a side ear a leaf
               "fold": 0.27, "rose": 0.38, "curl": 0.31, "side": 0.24, "petal": 0.25,
               # a spaniel / basset ear: broad at its round end, narrower at the seam
               "pendant": 0.36}
# how far each ear construction is pressed (spoon / dish amount)
# a lop ear is pressed only lightly (0.2): lightly stuffed it stays a plump soft ear seen from the front AND the side,
# not a thin stick in front view and a flat pancake in profile (blind look 2026-12-07, 0.35-0.42 did both)
EAR_PRESS = {"round": ("dish", 0.5), "pointed": ("spoon", 0.35), "upright": ("spoon", 0.36), "long": ("spoon", 0.3), "floppy": ("spoon", 0.35), "lop": ("spoon", 0.22),
             "flop_triangle": ("spoon", 0.55), "pendant": ("flatten", 0.7)}
# spoon depth of an ear with a coloured inside: deep enough that the inside sits in a visible hollow
INNER_SPOON = {"pointed": 0.55, "upright": 0.5, "long": 0.45, "floppy": 0.42, "lop": 0.24, "flop_triangle": 0.55}
# a small triangular ear folded down against the upper cheek (pug, puppy, terrier: `kind: "flop_triangle"`): sewn
# high on the temple standing out and a little up and forward, it folds over right at its seam (a crease, not an
# arch) and its flap lies flat down toward the cheek - not a sideways elf/dragon leaf (`folded`), not a long lop
FLOP_AT = (0.30, 70)            # sewn at this share of the head's rounds, this far round from the front
FLOP_DIR = [0.74, 0.40, 0.36]   # ... pointing out, up and a little forward from the temple before it folds
FLOP_BEND = {"drape": True, "deg": 120, "over": 2, "relax_mm": 1.5, "toward": [0.2, -1.0, 0.45], "twist": 1.0}
# breed ears (2026-12-19): a plain ear (rounds of a known kind), pressed (flatten or spoon) and bent once where the
# breed's ear folds - what a crocheter does: press the ear, fold it and tack the fold with two stitches.
#   fold   Scottish Fold, terrier button ear, pug: a small ear pressed FLAT (a spoon cannot fold flat: bent across
#          its hollow it rolls into a tube), its upper half folded forward and down onto its own front, the tip
#          toward the eye; the ear leans forward, so the pair reads as a cap on a round head
#   rose   greyhound, whippet, bulldog: a flat triangle that stands up at the corner of the head and falls over outward, its
#          tip to the side and down (folded back against the head it was a round nub: a bear's ear)
#   curl   American Curl: a cupped pointed ear whose upper half arcs smoothly back
#   side   sheep, goat, calf: a flat leaf sewn low on the side of the head, sticking out sideways and a little down
#   petal  guinea pig, piglet: a small thin round ear drooping forward and out from the top of the head
# kind: (rounds kind, (press key, amount), bend at as a share of the rounds from the tip, bend {deg, over (rounds;
#        a share when < 1), toward}, placement (share of the head's rounds from the crown, az), dir, front)
BREED_EARS = {
    "fold": ("pointed", ("flatten", 0.9), 0.5, {"deg": 165, "over": 1, "toward": [0.0, -0.2, 1.0]},
             (0.24, 60), [0.5, 0.75, 0.42], [0.0, 0.35, 1.0]),
    "rose": ("flop_triangle", ("flatten", 0.85), 0.6, {"deg": 100, "over": 2, "toward": [0.8, -0.75, 0.0]},
             (0.27, 68), [0.5, 0.85, 0.1], [0.0, 0.2, 1.0]),
    "curl": ("pointed", ("spoon", 0.4), 0.6, {"deg": 115, "over": 0.5, "toward": [0.0, 0.15, -1.0]},
             (0.22, 56), [0.48, 1.0, 0.04], None),
    "side": ("floppy", ("flatten", 0.7), 0.5, {"deg": 55, "over": 3, "toward": [0.0, -1.0, 0.1]},
             (0.32, 84), [1.0, 0.25, 0.2], [0.0, 0.6, 1.0]),
    "petal": ("round", ("flatten", 0.6), 0.5, {"deg": 70, "over": 2, "toward": [0.0, -1.0, 0.0]},
              (0.22, 62), [0.85, 0.5, 0.1], [0.0, 1.0, 0.5]),
}
BREED_EAR_SINK = 1.4
EAR_PRESS.update({k: v[1] for k, v in BREED_EARS.items()})
INNER_SPOON["curl"] = 0.55
# a soft ear that hangs (bend.drape, toy.py _drape): sewn pointing out from the head's upper side, it arches gently
# off the head and drapes smoothly alongside the cheek without flaring like wings or pinching at the seam
HANG_BEND = {"drape": True, "deg": 90, "over": 3, "relax_mm": 5.5, "toward": [0.12, -1.0, 0.04]}
HANG_DIR = [0.72, -0.68, 0.02]
HANG_FRONT = [0, -1, 0.45]      # ... its face turned down and to the front
HANG_LEAST = -0.25              # ... a direction that points down less than this (of its length) is a stale one: replaced
LOP_DIR = [0.38, -0.92, 0.04]   # a lop ear is sewn pointing ~22 deg off straight down (it falls along the cheek)
LOP_DIR_MIN_DOWN = -0.85        # a designer's lop dir less steep than this (~32 deg) is replaced by LOP_DIR
BOW_MIN_MAX = 18          # stitches round a bow loop at its widest, at least
BOW_MAX_REL = 0.34        # ... by default this share of the head's widest round: the bow about 0.4 of the head wide
BIB_LOW_ROUND_FRAC = 0.55 # a quadruped's bandana round the head from this share of its rounds down: bib on the chest
PINAFORE_WAIST_FRAC = 0.50  # a pinafore's waist (when at.round is not given): half way up the body
PINAFORE_CHEST_FRAC = 0.74  # ... its bodice reaches this share of the body's rounds (the armpits)
BOW_SPAN_REL = 0.56       # a bow at most this share of the head's width from loop end to loop end
BOW_FLATTEN = 0.25        # pressed only a little: front-to-back depth >= 0.4 of the bow's width
BOW_PLACES = ("head", "neck", "ear_L", "ear_R")          # where one without a place of its own is sewn on (part key `where`)
BOW_WIDE = {"neck": 0.54, "head": 0.5, "ear_L": 0.42, "ear_R": 0.42}     # a ready-made one: a strip worked in rows, so much
BOW_WIDE_LEAST = 5        # of the width of the piece it is on (no fewer stitches than this), ...
BOW_HIGH = 0.6            # ... so high for its width, ...
BOW_PINCH = 0.85          # ... its middle wrapped with yarn: two loops and a knot
BOW_LOOKS_UP = 50.0       # on a head it lies where that looks up so steeply (degrees): seen from the front and from above
BOW_BY_LOP = (-0.6, 0.0, 0.8)       # by an ear that hangs down it lies this way from its foot: to the middle, up, to the front
BOW_SEEN = (0.5, 3.0)     # ... and where the head looks forward (this much of its normal): that counts so much against the way
BOW_OVER_TABLE = 3.0      # ... and on a toy in one piece there is so much room (mm) under one at its chin
BOW_LYING = 6             # a lying toy has no more room than for this many stitches under its chin
BOW_EYE_GAP = 1.0         # on the forehead a bow ends at least this far (mm) above the eyes
BOW_BEHIND = 2.0          # ... between the ears of a lying toy it finds room up to so many rounds behind them
BOW_UNDER_MOUTH = 2.6     # the bow of a bonnet is so many rounds under the smile, under a high chin farther
BOW_STANDS = 2.0          # its loops stand off the head: seen from a little above they reach so much (mm) lower
LOP_REACH = 0.95          # a lop ear has at least this share of the head's rounds: sewn high on the side of
                          # the head it hangs down to about the chin (a shorter one is a stubby bear ear)
LOP_RELAX_MM = 3.5         # a lop ear gives in to gravity this soon after its seam
LOP_INNER_TWIST = 0.5      # a lop ear with a coloured inside turns half way below the seam
LOP_AT = (0.18, 50)        # a lop ear written without a seat: sewn at this share of the head's rounds (at least
                           # round 2.5), this far round from the front - high on the side of the crown, as the
                           # designers' lop rabbits (stylegen species "lop"). Without it the seat fell back to the
                           # head's last round and the ears hung from the neck to the floor


# what a toy wears is no piece of its body, whatever its name begins or ends with: HEADphones, a chARM, the TAIL of a scarf
WORN_NAME = re.compile(r"head_?(phones?|sets?|top|bands?|scarf)|charm|scarf|bandana|collar|backpack|glasses|(?<![a-z])wings(?![a-z])")


def is_head(pid):
    """Whether a piece is a head by its name (`head`, `mama_head`, `head1`), not one worn on it (`headphones`, `head_top`)."""
    name = str(pid).lower()
    return "head" in name and not WORN_NAME.search(name)


def _mult(x, k, lo):
    return max(lo, int(round(x / k)) * k)


def head_rounds(M, oval=False):
    """A cute head of widest round M: fast increases to M-12 (a broad crown), the last two increases every other
    round, a short straight band, then slow decreases (every other round, full low cheeks) and a quick close.
    Stuffed, its width / height is ~1.25-1.35 (measured: amikit.cute, test_engine); the visible part above the
    neck ~1.15-1.3, like the cute concepts."""
    M = _mult(M, 6, 36)
    even = max(1, int(round(M / 18)))
    if oval:
        ch = max(4, int(round(M / 9)))
        n0 = 2 * ch
        # chain-oval rounds keep +6 per round; the widest count must stay on that ladder
        top = n0 + 6 * max(2, (M - 12 - n0) // 6)
        M2 = top + 12
        r = (M2 - 12) % 6
        last = r + 6 * max(1, -(-(8 - r) // 6))           # the smallest count >= 8 on the +6 ladder: pull shut
        return [f"ch {ch}", f"inc 6 to {top}", f"inc 6 to {M2} every 2", f"even {even}",
                f"dec 6 to {M2 - 12} every 2", f"dec 6 to {last}"]
    return ["mr 6", f"inc 6 to {M - 12}", f"inc 6 to {M} every 2", f"even {even}", f"dec 6 to {M - 12} every 2",
            "dec 6 to 6"]


def plush_head_rounds(M, chain=0, rounds=None, cheeks=0.6, oblate=0.0):
    """A baby-cheeked head, crown to neck, every shape change a real increase / decrease round (v6):

    - a domed forehead: +6 a round near the start, the last two crown increases every other round (a gentle,
      round brow - not a flat lid with a corner);
    - an upper band `drop` stitches narrower than the widest round (`cheeks` < 0.75: 6 stitches, else 12);
    - the cheek increases: +6 every other round down to the widest count M, which therefore sits LOW (about 0.6 of
      the height from the crown instead of the middle), then the cheek band;
    - a quick close under the cheeks (-6 every round): full low cheeks over a short chin.

    `chain`: stitches of a foundation chain worked round (a side-to-side oval start: a head wider than deep);
    0 = a magic ring of 6. `rounds`: the rounds in all (the straight rounds are fitted to it; default: a head about
    as wide as tall, or wider). `oblate` 0..1 takes straight rounds out (a lower, wider head). `cheeks` 0 gives the
    plain symmetric head of the same counts."""
    n0 = 2 * int(chain) if chain else 6
    M = n0 + 6 * max(3, int(round((int(M) - n0) / 6.0)))
    c = float(np.clip(float(cheeks), 0.0, 1.0))
    drop = 0 if c <= 0 else (12 if (c >= 0.75 and M - 12 >= n0 + 24) else 6)
    if M - drop < n0 + 18:
        drop = 0
    U = M - drop
    first = f"ch {int(chain)}" if chain else "mr 6"
    crown = [first]
    n_crown = 1
    if drop:
        # (the dome: the last two crown increases every other round)
        if U - 12 > n0:
            crown.append(f"inc 6 to {U - 12}")
            n_crown += (U - 12 - n0) // 6
        crown += [f"inc 6 to {U} every 2"]
        n_crown += 3                                   # (increase, even, increase)
        n_cheek = 2 * (drop // 6) - 1                  # (the cheek increase rounds, an even round between two)
    else:
        crown.append(f"inc 6 to {U}")
        n_crown += (U - n0) // 6
        n_cheek = 0
    n_close = (M - n0) // 6
    k_ob = float(np.clip(float(oblate), 0.0, 1.0))
    if rounds:
        even = int(rounds) - n_crown - n_cheek - n_close
    else:
        even = int(round((1.0 - 0.45 * k_ob) * M / 9.0)) - (1 if drop else 0)
    even = max(3 if drop else 2, even)
    if not drop:
        return crown + [f"even {even}", f"dec 6 to {n0}"]
    a = max(1, int(round(0.45 * even)))                # (straight rounds above the cheek increases ...)
    b = max(2, even - a)                               # (... and the cheek band below them)
    steps = crown + [f"even {a}"]
    n = U
    while n < M:
        if n > U:
            steps.append("even 1")
        n += 6
        steps.append(str(n))
    steps += [f"even {b}", f"dec 6 to {n0}"]
    return steps


SMOOTH_TIGHT = 3.0   # a traced piece's tightest curve: this many times a ball's own curvature (a third of its radius)


def smooth_kink(top):
    """How much a piece's increase (or decrease) per round may change from one round to the next so its tightest
    curve is SMOOTH_TIGHT x a ball's of its widest round: a meridian bends by ~(2 pi)^2 (h / w)^2 / top per round of
    a ball worked to `top` stitches (h / w ~ 0.9: a round is a little shorter than a stitch is wide). A big body
    turns gently (1 a round), a small muzzle may turn faster; never more than a flat disc's 6."""
    return int(np.clip(round(SMOOTH_TIGHT * (2.0 * np.pi) ** 2 * 0.8 / max(float(top), 6.0)), 1, 6))


def smooth_counts(start, want, top, weight=None, kink=None, free=(), lo=6, peak=None):
    """Stitch counts that follow `want` (one per round, want[0] is the start round itself = `start`) as a SMOOTH
    curve, the way a designer rounds a shape off: the increases thin out one stitch a round (6, 6, 5, 4, 3, 2, 1, 0)
    instead of stopping dead, so a widest round, a shoulder or a cushion end is built by more rounds of gradually
    fewer increases - never a crease where a run of +6 rounds meets a straight one, and never a stitch stretched to
    fake a curve the rounds do not make. No round grows or narrows by more than 6 (a flat disc is +6); none is
    wider than `top` or narrower than `lo`. `weight`: how much each round's match counts (the open edge, the widest
    round); `kink`: the most the change may change from one round to the next (default smooth_kink(top));
    `free`: round indices where the change may jump (a flat base's back-loop turn: a crisp edge on purpose);
    `peak`: truthy = some round is exactly `top` stitches (the widest round is reached, where the smooth curve can
    reach it; without any such path, the closest curve).

    A least-squares path over (reached top, count, change) states, exact (dynamic programming)."""
    key = (int(start), tuple(round(float(x), 3) for x in want), int(top),
           None if weight is None else tuple(float(x) for x in weight), kink, tuple(free), int(lo), bool(peak))
    hit = _SMOOTH_CACHE.get(key)
    if hit is None:
        hit = _SMOOTH_CACHE[key] = _smooth_path(*key)
    return list(hit)


_SMOOTH_CACHE: dict = {}


def _smooth_path(start, want, top, weight, kink, free, lo, peak):
    L = len(want)
    w = np.ones(L) if weight is None else np.asarray(weight, float)
    D = np.arange(-6, 7)
    nd = len(D)
    C = top + 1
    INF = 1e18
    cost = np.full((2, C, nd), INF)
    cost[int(start == top), start, :] = 0.0
    back = []
    cs = np.arange(C, dtype=float)
    for i in range(1, L):
        k = 12 if i in free else int(kink if kink is not None else smooth_kink(top))
        # the best previous change within k of each new change (a sliding minimum along the change axis)
        win = np.full_like(cost, INF)
        arg = np.zeros(cost.shape, int)
        for sh in range(-k, k + 1):
            lo_, hi_ = max(0, -sh), min(nd, nd - sh)
            cand = np.full_like(cost, INF)
            cand[:, :, lo_:hi_] = cost[:, :, lo_ + sh:hi_ + sh]
            better = cand < win
            win[better] = cand[better]
            idx = np.broadcast_to(np.arange(nd) + sh, cost.shape)
            arg[better] = idx[better]
        new = np.full((2, C, nd), INF)
        bj = np.zeros((2, C, nd), int)
        bf = np.zeros((2, C, nd), int)
        fit = w[i] * (cs - float(want[i])) ** 2
        for jd, d in enumerate(D):
            d = int(d)
            if i == 1 and d < 0:
                continue
            a, b = max(0, lo - d), min(C, C - d)              # previous counts whose next one is in [lo, top]
            if a >= b:
                continue
            for f in (0, 1):
                val = win[f, a:b, jd] + fit[a + d:b + d]
                dst = np.arange(a + d, b + d)
                f2 = np.where(dst == top, 1, f)
                for ff in (0, 1):
                    m = (f2 == ff) & (val < new[ff, dst, jd])
                    new[ff, dst[m], jd] = val[m]
                    bj[ff, dst[m], jd] = arg[f, a:b, jd][m]
                    bf[ff, dst[m], jd] = f
        cost = new
        back.append((bj, bf))
    if peak and float(cost[1].min()) < INF:
        fin = 1
    else:
        fin = int(np.argmin([cost[0].min(), cost[1].min()]))
    c, jd = np.unravel_index(int(np.argmin(cost[fin])), cost[fin].shape)
    f = fin
    out = [int(c)]
    for i in range(L - 1, 0, -1):
        bj, bf = back[i - 1]
        jp, fp = int(bj[f, c, jd]), int(bf[f, c, jd])
        c = int(c - D[jd])
        jd, f = jp, fp
        out.append(c)
    return tuple(out[::-1])


def traced_head_rounds(M, rounds, chain=0, profile=None):
    """A closed head whose FORM is traced off the concept's outline: `profile` = [[u, rho], ...] - at a share `u`
    of the way from the first round (the crown) to the last (the closing under the chin) the head's girth is a
    share `rho` of its widest (the form alone, whatever the size; scene_graph measures it on the concept's front
    and profile views: how high the crown is, where the widest row lies, how full the cheeks stay down to the
    neck). `M` stitches at the widest, `rounds` rounds in all, `chain`: a foundation chain worked round (an oval,
    wider than deep), 0 = a magic ring of 6.

    Real crochet: the first round is the ring / the chain's own round, no round grows or narrows by more than 6
    stitches (a flat disc is +6 a round), the widest count is reached, the last round is small enough to gather.
    The chain's straight sides (2 x (chain - 1) stitches of every round) do not follow the form, only the rest."""
    n0 = 2 * int(chain) if chain else 6
    flat = 2 * (int(chain) - 1) if chain else 0
    L = max(8, int(rounds))
    M = max(n0 + 12, int(M))
    us = [float(q[0]) for q in profile]
    rs = [float(q[1]) for q in profile]
    # (round i ends one round height further down the surface than it starts: its count is the girth THERE)
    want = [flat + (M - flat) * float(np.interp(min(1.0, (i + 1) / float(L)), us, rs)) for i in range(L)]
    end = max(6, n0)                                     # (the closing round: gathered)
    want[0], want[-1] = n0, end
    wt = np.ones(L)
    wt[-1] = 500.0                                        # (it closes)
    k = int(np.argmax(want))
    cnt = smooth_counts(n0, want, M, wt, lo=min(6, n0), peak=True)   # (the widest is reached)
    first = f"ch {int(chain)}" if chain else "mr 6"
    steps, i = [first], 1
    while i < len(cnt):
        j = i
        while j < len(cnt) and cnt[j] == cnt[i - 1]:
            j += 1
        if j > i:
            steps.append(f"even {j - i}")
            i = j
        else:
            steps.append(str(cnt[i]))
            i += 1
    return steps


def traced_body_rounds(M, rounds, profile=None, flat=False):
    """An open body whose FORM is traced off the concept's outline, worked from the bottom up: `profile` =
    [[u, rho], ...] - at a share `u` of the way from the first round (the magic ring under the toy) to the last
    (the open edge the head is sewn into) the body's girth is a share `rho` of its widest; rho at u = 1 is the
    opening's own share (a wide soft neck, not a pinched one). `M` stitches at the widest, `rounds` rounds in all.

    `flat`: the toy sits on its bottom - the round after the base's last full increase round is worked in back
    loops only (a crisp edge the wall turns up at: a flat base, not a bowl).

    Real crochet: a magic ring of 6, no round grows or narrows by more than 6 stitches (a flat bottom is +6 a
    round), the widest count is reached, the last round is the opening."""
    L = max(6, int(rounds))
    M = max(18, int(M))
    us = [float(q[0]) for q in profile]
    rs = [float(q[1]) for q in profile]
    want = [M * float(np.interp(min(1.0, (i + 1) / float(L)), us, rs)) for i in range(L)]
    want[0] = 6
    wt = np.ones(L)
    wt[-1] = 6.0                                          # (the open edge the head goes into)
    if flat:
        # a flat base: +6 a round as far as the outline's base reaches, then one back-loop round where the wall
        # turns up (the one place a crisp edge is wanted)
        base = next((i for i in range(1, L) if want[i] < 6 * (i + 1) - 3), L - 1)
        cnt = smooth_counts(6, want, M, wt, free=(base,), peak=True)
        turn = next((i for i in range(2, L) if cnt[i] - cnt[i - 1] < 6), None)
    else:
        cnt = smooth_counts(6, want, M, wt, peak=True)
        turn = None
    steps, i = ["mr 6"], 1
    while i < len(cnt):
        if i == turn:
            steps.append(f"blo {cnt[i]}")
            i += 1
            continue
        j = i
        while j < len(cnt) and cnt[j] == cnt[i - 1] and j != turn:
            j += 1
        if j > i:
            steps.append(f"even {j - i}")
            i = j
        else:
            steps.append(str(cnt[i]))
            i += 1
    return steps


def snout_profile(curve):
    """A snout's measured outline as the form of a crocheted piece. `curve`: [[s, half], ...] - at depth `s` (mm
    behind the tip) the snout is 2 x `half` mm tall (read off the concept's profile view). A piece worked in rounds
    from the tip grows along its own SURFACE, one round per round height, so the outline is walked along its arc
    (the tip's flat end first, then down the side):

      arc_mm    the walk from the middle of the tip to the root: the piece's length (rounds x round height)
      half_mm   the half height at the root: the last round's size
      profile   [[u, rho], ...]  the half height (a share `rho` of the root's) at a share `u` of the walk - the
                form alone, whatever the size: a cone is a straight line, a cushion rises fast and levels off,
                a skirt into the cheeks rises again at the end. This is what `snout_rounds(profile=...)` and the
                part key `soft` carry, so a resize keeps the form.

    None for an outline too short to walk."""
    pts = [(float(a), float(b)) for a, b in (curve or [])]
    if len(pts) < 3 or pts[-1][0] <= pts[0][0]:
        return None
    half = np.maximum.accumulate(np.array([b for _, b in pts]))
    s = np.array([a for a, _ in pts])
    arc = half[0] + np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s), np.diff(half)))])
    if half[-1] <= 0.0 or arc[-1] <= 0.0:
        return None
    n = int(np.clip(len(pts), 6, 12))
    us = np.linspace(0.0, 1.0, n)
    rho = np.interp(us * arc[-1], np.concatenate([[0.0], arc]), np.concatenate([[0.0], half])) / half[-1]
    return {"arc_mm": round(float(arc[-1]), 2), "half_mm": round(float(half[-1]), 2),
            "profile": [[round(float(u), 3), round(float(r), 3)] for u, r in zip(us, rho)]}


def _profile_counts(w, L, chain, profile, span=None):
    """The stitch counts of `L` rounds from a chain-`chain` tip to a seam of `w` stitches that follow `profile`
    ([[u, rho], ...], see snout_profile). The chain makes the piece an oval: 2 x (chain - 1) of every round's
    stitches lie along its straight sides and the rest go round its ends, so only the rest follows the form.
    Real crochet: the tip is the chain's own round, no round is narrower than the one before, none grows by more
    than 6 (a flat disc is +6 a round: more would ruffle). `span`: the rounds the form takes (default: all `L`);
    a piece made longer than that keeps its form and goes on straight at `w` (a lengthened snout is the same
    snout standing further out, not a thinner one)."""
    n0, flat = 2 * int(chain), 2 * (int(chain) - 1)
    span = float(np.clip(span or L, 2.0, L))
    us = [float(p[0]) for p in profile]
    rs = list(np.maximum.accumulate([float(p[1]) for p in profile]))
    want = [float(n0)] + [flat + (w - flat) * float(np.interp(min(1.0, (i + 0.5) / span) if i < L - 1 else 1.0, us, rs))
                          for i in range(1, L)]
    wt = np.ones(L)
    wt[-1] = 20.0                                         # (the seam is the width it is sewn at)
    cnt = smooth_counts(n0, want, max(int(w), n0), wt, lo=n0)
    return list(np.maximum.accumulate(cnt))


def snout_rounds(w, length=None, chain=4, flare=True, profile=None, span=None):
    """A sewn-on muzzle from its tip to its open seam (v6): a soft cone that grows out of the face, not a tube
    (or a ball on a neck) stuck onto it.

    - a chain-oval tip whose increases thin out (+6, then smaller steps: a round cushion end, not a flat lid),
      up to ~3/4 of the body's width;
    - a body that keeps widening a little every round up to `w` - 2 (`w`: the muzzle's nominal width): a taper, so the
      tip is slimmer than the base and no run of equal rounds bulges into a barrel between two grooves;
    - `flare`: the last two rounds widen faster, to ~1.17 x `w` (a skirt): sewn following the head's curve, the
      base spreads into the cheeks and the muzzle's side runs into the face in one line instead of meeting it at
      a right angle.

    `length`: the rounds in all (default: the tip, three body rounds and the skirt). Without `flare`: the cushion
    tip and straight rounds at `w` (a plain pad).

    `profile` ([[u, rho], ...] from snout_profile: the form measured off the concept's profile view): the rounds
    follow THAT form instead of the built-in one, from the chain's own round to `w` stitches at the seam, over
    `span` rounds (default: all of them; the rounds past `span` are straight)."""
    n0 = 2 * int(chain)
    w = max(n0 + 4, int(w))
    if profile:
        L = max(3, int(length) if length else int(round((w - n0) / 4.0)) + 2)
        return _steps(chain, _profile_counts(w, L, chain, profile, span))
    if not flare:
        steps, n, k = [f"ch {int(chain)}"], n0, 1
        while n < w:
            g = w - n
            n += 6 if g >= 10 else max(2, min(g, 2 * int(round(0.3 * g))))
            steps.append(str(n))
            k += 1
        steps.append(f"even {max(1, (int(length) if length else k + 2) - k)}")
        return steps
    if w - 2 >= n0 + 4:
        w -= 2                    # (the skirt is shared: the body a touch slimmer, the seam wider than w)
    # the tip: +6 while far from ~3/4 of the width, then one smaller step (a plump cushion, not a point)
    top = max(n0 + 2, int(round(0.78 * w / 2.0)) * 2)
    cnt = [n0]
    while cnt[-1] < top:
        g = top - cnt[-1]
        cnt.append(cnt[-1] + (6 if g >= 8 else max(2, g // 2 * 2)))
    k = len(cnt)
    L = int(length) if length else k + 5
    n_fl = 2 if L - k >= 3 else (1 if L - k >= 1 else 0)
    body = max(0, L - k - n_fl)
    while body == 0 and len(cnt) > 2 and L - (len(cnt) - 1) - n_fl >= 1:
        cnt.pop()                     # (a short pad: the tip gives a round to the body)
        body = L - len(cnt) - n_fl
    k = len(cnt)
    # the body: from the tip's last round up to w in equal steps (never narrower than the round before)
    for i in range(1, body + 1):
        n = cnt[k - 1] + (w - cnt[k - 1]) * i / float(body)
        cnt.append(max(cnt[-1], int(round(n))))
    if body:
        cnt[-1] = max(cnt[-1], w)
    base = max(w, cnt[-1])
    f = max(5, int(round(0.27 * base)))
    if body >= 2:
        f = max(f, 2 * (cnt[-1] - cnt[-2] + 1))       # (the skirt always widens faster than the body before it)
    f = max(4, min(f, int(1.2 * (base + 2) + 1) - base))   # (... and stays a skirt, not a brim)
    if n_fl == 2:
        cnt += [base + f // 2, base + f]
    elif n_fl == 1:
        cnt.append(base + max(3, f // 2))
    return _steps(chain, cnt)


def _steps(chain, cnt):
    """Round counts from a chain start as round steps (equal rounds in a row as `even n`)."""
    steps, i = [f"ch {int(chain)}"], 1
    while i < len(cnt):
        j = i
        while j < len(cnt) and cnt[j] == cnt[i - 1]:
            j += 1
        if j > i:
            steps.append(f"even {j - i}")
            i = j
        else:
            steps.append(str(cnt[i]))
            i += 1
    return steps


def soft_ear_rounds(M, length=None, tip=0.7):
    """An upright ear (corgi, fox, kitten) with a soft round tip, tip to base: the counts follow a gentle curve
    (stitches ~ rounds ** `tip`: 1.0 would be a straight-sided spike, 0.5 a blunt paddle), so the pressed ear's
    outline is a rounded leaf - neither a needle point nor a square shovel end with corners - then straight rounds
    to the base. `M`: the widest round; `length`: the rounds in all (default ~ M / 2)."""
    M = max(12, int(M))
    L = int(length) if length else max(6, int(round(M / 2.0)))
    L = max(5, L)
    k = int(np.clip(round(0.64 * L), 4, max(4, L - 2)))            # the rounds that widen
    cnt = [6]
    for i in range(2, k + 1):
        n = int(round(M * (i / float(k)) ** float(tip)))
        n = int(np.clip(n, cnt[-1] + 1, cnt[-1] + 6))             # (at most +6 a round: it stays a cone, not a disc)
        cnt.append(min(n, M))
    cnt[-1] = M
    for i in range(len(cnt) - 2, 0, -1):                          # (never more than +6 into the last round either)
        cnt[i] = max(cnt[i], cnt[i + 1] - 6)
    return ["mr 6"] + [str(n) for n in cnt[1:]] + [f"even {max(1, L - k)}"]


SOFT_FORMS = ("head", "muzzle", "ear", "horn", "body")


def reshape(part, factor=1.0):
    """Part key `soft` ("head" | "muzzle" | "ear" | "horn", or {"form": ..., "w": N}): the piece keeps its v6 soft form
    through edits. A resize (custom.op_shape: scale_part resamples the counts, change_length adds straight rounds)
    leaves rounds of the new size but of a plain or mangled profile; this writes the soft form again for the SAME
    number of rounds and the same width (head / ear: the widest round; muzzle: its nominal width `w`, kept in the
    key and scaled by the edit's `factor`), so face items placed by round stay where they are. True when the rounds were
    rewritten."""
    soft = part.get("soft")
    kind = soft.get("form") if isinstance(soft, dict) else soft
    if kind not in SOFT_FORMS or "rounds" not in part:
        return False
    from .rounds import counts, expand as _exp
    try:
        c = counts(part["rounds"])
        first = _exp(part["rounds"])[0]
        ch = int(first.chain) if first.start == "ch" else 0
        if kind == "head" and isinstance(soft, dict) and soft.get("profile"):
            new = traced_head_rounds(max(c), len(c), ch, soft["profile"])    # (the form traced off the concept)
        elif kind == "body":
            if not (isinstance(soft, dict) and soft.get("profile")) or ch:
                return False
            new = traced_body_rounds(max(c), len(c), soft["profile"], bool(soft.get("flat")))   # (traced off the concept)
        elif kind == "head":
            new = plush_head_rounds(max(c), chain=ch, rounds=len(c), cheeks=float(part.get("cheeks", 0.6)))
        elif kind == "muzzle":
            if not ch:
                return False
            prof = soft.get("profile") if isinstance(soft, dict) else None
            if isinstance(soft, dict) and soft.get("w"):
                # (`factor`: the size / width factor of the edit just made - the resampled counts of a short
                # flared piece are no measure of it)
                w = max(2 * ch + 4, int(round(float(soft["w"]) * float(factor) / 2.0)) * 2)
            else:
                w = int(round(max(c) / 1.17 / 2.0)) * 2 if c[-1] > c[-2] else max(c)
            span = soft.get("span") if prof else None
            new = snout_rounds(w, len(c), ch, profile=prof, span=span)
            part["soft"] = {"form": "muzzle", "w": w, **({"profile": prof} if prof else {}),
                            **({"span": span} if span else {})}
        elif kind == "horn":
            # (a longer horn stays one steady cone: resampled, it was a short cone on a tube)
            new = horn_rounds(max(c), len(c), any(str(q).startswith("blo") for q in part["rounds"]))
        else:
            new = soft_ear_rounds(max(c), len(c))
        if len(counts(new)) != len(c) or new == list(part["rounds"]):
            return False
        part["rounds"] = new
        return True
    except Exception:                                  # (an edit never fails over a nicer shape)
        return False


def round_crown_rounds(M, w=4.0, h=3.6):
    """A cute head with a round (domed, not flat-topped) crown, for big heads too: the counts follow a sphere of
    the widest round's size from the magic ring (+6 rounds only near the ring, then the increases thin out as the
    sides turn down), one or two straight rounds (fewer for a big head, so it does not get a box-like band), the
    first decreases every other round (full low cheeks), then +6 decreases to close. Opt-in: preset cute_head with
    "crown": "round"."""
    M = _mult(M, 6, 36)
    R = M * w / (2 * np.pi)
    cnt = [6]
    k = 1
    while cnt[-1] < M:
        k += 1
        want = M * np.sin(min(np.pi / 2, k * h / R))
        n = int(round(want / 6.0)) * 6
        n = min(max(n, cnt[-1]), cnt[-1] + 6, M)
        if k > 3 and n == cnt[-1] == cnt[-2] == cnt[-3] and n < M:
            n += 6                                   # never more than two straight rounds before the widest
        cnt.append(n)
        if k > 60:
            break
    even = 1 if M >= 60 else 2
    steps = ["mr 6"] + [str(n) for n in cnt[1:]] + [f"even {even}", f"dec 6 to {M - 12} every 2", "dec 6 to 6"]
    return steps


def ear_rounds(kind, M, length=None, min_len=0):
    if kind in BREED_EARS:
        # a breed ear is worked as its base kind (a side ear: a floppy teardrop 4 even rounds long by default)
        base = BREED_EARS[kind][0]
        return ear_rounds(base, M, length if length or base != "floppy" else 3, min_len)
    if kind == "round":
        # (a small toy's round ear may be 12 wide: an 18 floor made size 0.5 on a mini as big as size 1; a baby's 10)
        if M < 10.5:
            return ["mr 5", "10", "8"]
        M = _mult(M, 6, 12)
        return ["mr 6", f"inc 6 to {M}", "even 1", str(M * 7 // 8), str(M * 3 // 4)]
    if kind == "pointed":
        # Soft rounded-tip almond/triangular ear (fox, cat): starts at mr 6 (never needle-sharp lynx spike),
        # with alternating even rounds in the middle so height matches ~1.05-1.15x spoon-pressed base width.
        M = max(12, 6 + 3 * int(round((M - 6) / 3)))
        steps = ["mr 6"]
        n = 6
        while n + 3 <= M:
            n += 3
            steps.append(str(n))
            if n < M and n in (12, 18, 24):
                steps.append(str(n))
        if n < M:
            steps.append(str(M))
        steps.append("even 1")
        return steps
    if kind == "upright":
        return soft_ear_rounds(M, length)
    if kind == "long":
        M = _mult(M, 6, 12)
        L = int(length or 9)
        k = max(1, M // 6)
        return ["mr 6", f"inc 6 to {M}", f"even {L}", str(M - k), f"even 2", str(M - 2 * k)]
    if kind == "lop":
        # a soft plush lop ear: rounded tip (+3/+4 per round), widest a third down, tapering gently to the seam
        # (default 18 rounds: drapes down to chin/shoulder cleanly without crashing into arms like 26-round wings)
        M = max(14, int(round(M)))
        L = max(int(length or 18), int(min_len or 0))     # (a lop ear always reaches about the chin)
        up = [6]
        while up[-1] < M:
            up.append(min(M, up[-1] + (4 if up[-1] < 12 else 3 if up[-1] < M - 3 else 1 if M - up[-1] == 1 else 2)))
        steps = ["mr 6"] + [str(n) for n in up[1:]]
        rest = max(L - len(up), 5)
        flat = max(2, rest // 3)
        steps.append(f"even {flat}")
        n, left = M, rest - flat
        lo = max(9, int(round(M * 0.55)))
        nsteps = max(1, (M - lo) // 2)
        gap = max(1, (left - nsteps) // nsteps)
        while n - 2 >= lo and left > 0:
            n -= 2; steps.append(str(n)); left -= 1
            g = min(gap, left - (1 if n - 2 >= lo else 0))
            if g > 0:
                steps.append(f"even {g}"); left -= g
        if left > 0:
            steps.append(f"even {left}")      # (the rounds still owed: the ear is as long as asked, to the chin)
        return steps
    if kind == "floppy":
        # a dog floppy ear: soft teardrop long enough to drape down past eye level (default 5 even rounds, not 3)
        M = _mult(M, 6, 12)
        L = int(length or 5)
        k = max(1, M // 6)
        return ["mr 6", f"inc 6 to {M}", f"even {L}", str(M - k), "even 1", str(M - 2 * k), "even 1"]
    if kind == "pendant":
        return pendant_ear_rounds(M, length or min_len or None)
    if kind == "flop_triangle":
        # a small triangle: a ring of 4, +2 every round (two increases: the cone stays a narrow wedge, pressed
        # flat it is a triangle with a softly rounded tip), a straight round at the base
        M = max(10, 4 + 2 * int(round((M - 4) / 2.0)))
        steps = ["mr 4"] + [str(n) for n in range(6, M + 1, 2)]
        if length:
            steps.append(f"even {max(1, int(length) - len(steps))}")
        else:
            steps.append("even 1")
        return steps
    raise ValueError(f"ear preset: unknown kind {kind!r} (round, pointed, upright, long, floppy, lop, "
                     f"flop_triangle, folded)")


PENDANT_SEAM = 0.6      # a pendant ear's seam is this share of its widest round
PENDANT_REACH = 0.62    # ... and it has this share of the head's rounds by default (from its seam to about the jaw)
PENDANT_TAPER = 0.45    # ... and it narrows to the seam over this share of its length after the round end


def pendant_ear_rounds(M, length=None):
    """A spaniel / basset / bloodhound ear, worked from its free end: a broad round end (+6 a round, flat circle
    rounds), a long straight flap, then narrowing to a seam about 0.6 as wide (`length` = all its rounds, default
    12). Pressed flat it is a long leaf, widest low down, as the breed's ear hangs."""
    M = _mult(M, 6, 12)
    L = max(int(length or 12), M // 6 + 4)
    lo = max(8, int(round(PENDANT_SEAM * M / 2.0)) * 2)
    step = max(2, M // 8)
    decs = []
    n = M
    while n - step >= lo:
        n -= step
        decs.append(n)
    if n > lo:
        decs.append(lo)
    steps = ["mr 6", f"inc 6 to {M}"]
    left = L - 1 - (M // 6 - 1)                 # rounds after the round end
    taper = max(len(decs), int(round(PENDANT_TAPER * left)))
    flat = max(1, left - taper)
    steps.append(f"even {flat}")
    gaps = taper - len(decs)
    for i, k in enumerate(decs):
        steps.append(str(k))
        g = gaps // len(decs) + (1 if i < gaps % len(decs) else 0)
        if g:
            steps.append(f"even {g}")
    return steps


MUZZLE_KINDS = ("snout", "short_jowl", "cat_cheeks")
# (width as a share of the head's width, depth as a share of the muzzle's own width) by kind: a snout reaches out,
# a short jowl (pug, bulldog, persian) is a wide low cushion, cat cheeks two round pads under the nose
MUZZLE_FORM = {"snout": (0.40, 0.55), "short_jowl": (0.50, 0.30), "cat_cheeks": (0.46, 0.24)}


def muzzle_shape(kind, head_max, yarn, p):
    """(width M stitches, rounds L or None, foundation chain, sculpt list) of a muzzle preset. `width` / `depth`
    (mm) are the muzzle's width across the face and how far it stands out of it; `max` / `length` / `chain` say
    the same in stitches and rounds and win. A short jowl and cat cheeks start from a longer chain (an oval wider
    than tall) and, with `split_cheeks` (default on for them), carry two stuffed lobes either side of the mouth
    line and a shallow groove between them (sculpt, kinds `jowl` / `cheek` + an indent), a short jowl also a
    slight puff over the nose bridge: real 3D crochet volume, stuffed and shaped, not a painted patch."""
    sw, rh = float(yarn.get("stitch_mm", 4.0)), float(yarn.get("round_mm", 3.6))
    head_w = head_max * sw / np.pi
    wf, df = MUZZLE_FORM[kind]
    W = float(p.get("width") or wf * head_w)                 # mm across the face
    if p.get("max"):
        M = int(p["max"])
    elif kind == "snout" and not p.get("width"):
        M = max(14, int(round(0.4 * head_max / 2.0)) * 2)   # (the v6 default)
    else:
        # (the skirt flares to ~1.17 x the width: seen from the front the muzzle is about that wide)
        M = max(14, int(round(np.pi * W / (1.17 * sw) / 2.0)) * 2)
    if kind == "snout":
        ch = int(p.get("chain", 4))
        L = p.get("length")
        if L is None and p.get("depth"):
            L = max(4, int(round(float(p["depth"]) / rh)) + 2)
        return M, L, ch, []
    ch = int(p.get("chain") or max(4, int(round(M / (5.0 if kind == "short_jowl" else 4.4)))))
    D = float(p.get("depth") or df * W)                      # mm out of the face
    L = int(p.get("length") or max(4, int(round(D / rh)) + 2))
    M = max(M, 2 * ch + 6)
    sc = []
    if p.get("split_cheeks", True):
        lobe = "jowl" if kind == "short_jowl" else "cheek"
        az = 118 if kind == "short_jowl" else 104
        r0 = round(0.42 * L, 1)
        sc.append({"at": {"round": r0, "az": az}, "radii": [round(0.32 * L, 1), 42], "mm": round(0.11 * W, 1),
                   "mirror": True, "kind": lobe})
        sc.append({"at": {"round": round(0.36 * L, 1), "az": 180}, "radii": [round(0.36 * L, 1), 14],
                   "mm": -round(0.035 * W, 1), "kind": "indent"})
    if kind == "short_jowl":
        sc.append({"at": {"round": round(0.62 * L, 1), "az": 0}, "radii": [round(0.3 * L, 1), 36],
                   "mm": round(0.05 * W, 1), "kind": "muzzle"})
    return M, L, ch, sc


def horn_rounds(M=10, length=None, ribbed=False):
    """A conical horn with a soft round tip (v6): a magic ring of 5, then ONE stitch more at a time, the increase
    rounds spread evenly down the horn to the base's M - a smooth taper. (+2 every other round, the old horn, made
    a stack of bulging steps: each pair of rounds a little barrel.) `ribbed`: every other round is worked in back
    loops only, so the free front loops stand out as fine rings round the horn (the taper under them stays
    smooth). `length`: rounds in all; the last one or two are straight (the base that is sewn on)."""
    M = max(6, int(round(M / 2.0)) * 2)
    L = int(length) if length else (M - 5) + 3
    L = max(4, L)
    base = 1 if L < 7 else 2                              # straight rounds at the base
    k = L - base                                          # rounds from the ring to the first full round
    cnt = [5]
    for i in range(1, k):
        want = 5 + (M - 5) * (i / float(k - 1)) ** 0.9 if k > 1 else M
        n = int(np.clip(int(round(want)), cnt[-1], cnt[-1] + 2))
        cnt.append(min(n, M))
    cnt[-1] = M
    for i in range(len(cnt) - 2, 0, -1):                  # (a short horn: never more than +2 into a round)
        cnt[i] = max(cnt[i], cnt[i + 1] - 2)
    cnt += [M] * base
    steps = ["mr 5"]
    for i, n in enumerate(cnt[1:], start=1):
        steps.append(f"blo {n}" if (ribbed and i % 2 == 0) else str(n))
    return steps


def _toes(p, spec, new_parts, new_entries, face):
    """Part key `toes` ({"count": 3, "colour": c, "kind": "bead" | "bobble" | "stitch"}): toes / claws along the
    front edge of a paw, on every copy of the part - small crocheted balls ("bead": mr 5 closed), half domes
    sewn by their rim ("bobble": mr 6, open) or embroidered straight stitches ("stitch"). Optional `round` (default
    the round after the piece's first widest one: the edge of the sole), `az` (the middle toe, default 0: the
    piece's front) and `spread` (degrees between toes)."""
    from .rounds import counts
    tz = p.pop("toes")
    if not tz:
        return
    if tz is True:
        tz = {}
    kind = tz.get("kind", "bead")
    if kind not in TOE_KINDS:
        raise ValueError(f"part {p.get('id')}: toes kind {kind!r} (one of {', '.join(TOE_KINDS)})")
    if "rounds" not in p:
        raise ValueError(f"part {p.get('id')}: toes need a piece worked in rounds")
    pid = p["id"]
    # (another set of toes takes the place of the one it has; in place: the caller goes on with these lists)
    spec["parts"][:] = [q for q in spec["parts"] if q.get("id") != f"{pid}_toe"]
    spec["assembly"][:] = [e for e in spec["assembly"] if e.get("part") != f"{pid}_toe"]
    n = max(1, min(5, int(tz.get("count", 3))))
    col = tz.get("colour", "black")
    c = counts(p["rounds"])
    y = spec.get("yarn", {})
    w = float(y.get("stitch_mm", 4.0))
    k = c.index(max(c))
    rr = float(tz.get("round", min(k + 2, len(c))))
    rad = c[min(int(rr), len(c)) - 1] * w / (2 * np.pi)
    m_toe = 5 if kind == "bead" else 6
    d_toe = m_toe * w / np.pi
    step = float(tz.get("spread", np.degrees(min(1.02 * d_toe / max(rad, 1e-6), 2 * np.pi / max(n, 3)))))
    a0 = float(tz.get("az", 0.0))
    if kind != "stitch":
        toe = {"id": f"{pid}_toe", "name_en": "Toe", "name_ru": "Пальчик", "colour": col,
               "rounds": ["mr 5", "even 1"] if kind == "bead" else ["mr 6", "even 1"],
               "end": "closed" if kind == "bead" else "open", "stuff": "light"}
        new_parts.append(toe)
    for e in [e for e in spec.get("assembly", []) if e.get("part") == pid]:
        nm = e.get("name", pid)
        face[:] = [f for f in face if not str(f.get("id", "")).startswith(f"{nm}_toe")]
        for i in range(n):
            az = round(a0 + (i - (n - 1) / 2.0) * step, 2)
            if kind == "stitch":
                face.append({"id": f"{nm}_toe{i + 1}", "type": "stitch", "on": nm,
                             "points": [[round(max(1.0, rr - 1.3), 2), az], [round(min(len(c), rr + 0.9), 2), az]],
                             "colour": col, "thickness_mm": 1.5, **({"mirror": True} if e.get("mirror") else {})})
                continue
            te = {"part": f"{pid}_toe", "name": f"{nm}_toe" + (str(i) if i else ""), "on": nm, "at": {"round": rr, "az": az},
                  "sink": 1.0 if kind == "bead" else 0.6}
            if e.get("mirror"):
                te["mirror"] = True
            new_entries.append((None, te))


def _tail_tip(p, spec, new_parts, new_entries, face):
    """Part key `tip` ("spade" | "heart" | "tuft" | "arrow", or {"kind", "colour", "rounds"}): what a tapering tail
    ends in - a small flat heart motif sewn on its tip by the notch, point outward (a spade: a round leaf), or by
    the point, lobes outward (a heart), a yarn tuft tied on (a small pompom), or an arrowhead (a small flat
    triangle sewn by the middle of its chain, point outward: {"kind": "arrow", "width": 5, "every": 2})."""
    from .rounds import counts
    tp = p.pop("tip")
    if not tp:
        return
    if isinstance(tp, str):
        tp = {"kind": tp}
    kind = tp.get("kind", "spade")
    if kind not in TIP_KINDS:
        raise ValueError(f"part {p.get('id')}: tip {kind!r} (one of {', '.join(TIP_KINDS)})")
    if "rounds" not in p:
        raise ValueError(f"part {p.get('id')}: a tip needs a piece worked in rounds")
    pid = p["id"]
    col = tp.get("colour", p.get("colour", "main"))
    c = counts(p["rounds"])
    y = spec.get("yarn", {})
    for e in [e for e in spec.get("assembly", []) if e.get("part") == pid]:
        nm = e.get("name", pid)
        if kind == "tuft":
            d = float(tp.get("size_mm", 2.2 * c[min(1, len(c) - 1)] * float(y.get("stitch_mm", 4.0)) / np.pi))
            face.append({"id": f"{nm}_tuft", "type": "pompom", "on": nm, "at": {"round": 1, "az": 0},
                         "size_mm": round(d, 1), "colour": col, **({"mirror": True} if e.get("mirror") else {})})
            continue
        tid = f"{pid}_tip"
        if kind == "arrow" and not any(q.get("id") == tid for q in new_parts):
            # an arrowhead: a small flat triangle (turned rows of sc from a chain, a decrease at both ends of every
            # `every`-th row down to one stitch), sewn by the middle of its chain on the tail's tip, point outward;
            # its corners stand out either side of the tail as the arrow's barbs
            new_parts.append({"id": tid, "colour": col, "name_en": "Tail tip (arrow)",
                              "name_ru": "Кончик хвоста (стрелка)",
                              "motif": {"kind": "triangle", "width": int(np.clip(int(tp.get("width", 5)), 3, 9)),
                                        "every": int(np.clip(int(tp.get("every", 2)), 1, 3)), "sew": "base"}})
        if not any(q.get("id") == tid for q in new_parts):
            new_parts.append({"id": tid, "colour": col,
                              "name_en": "Tail tip (spade)" if kind == "spade" else "Tail tip (heart)",
                              "name_ru": "Кончик хвоста (пика)" if kind == "spade" else "Кончик хвоста (сердечко)",
                              "motif": {"kind": "heart", "rounds": int(tp.get("rounds", 1)),
                                        "sew": "notch" if kind == "spade" else "base"}})
        te = {"part": tid, "name": f"{nm}_tip", "on": nm, "at": {"round": "start"}, "attach": "edge",
              "face": list(tp.get("face", [1, 0, 0])), "sink": 1.0}
        if e.get("mirror"):
            te["mirror"] = True
        new_entries.append((None, te))


def _spine_spikes(p, spec, new_parts):
    """Preset `spine_spikes`: a crest of small cones (mr 4 -> 6 -> 8 ...) seated on the curve along the back and
    the tail. Each assembly entry of the part is a RUN: {"part": "spike", "on": "body", "at": {"az": 180},
    "rounds": [16, 4], "count": 4} puts `count` spikes evenly from round 16 to round 4 of that piece (`taper`:
    the last ones of the run are the smaller cones `<id>_m`, `<id>_s`). The part itself is the biggest cone."""
    pid = p["id"]
    M = max(6, int(round(int(p.get("max", SPIKE_SIZES[1])) / 2.0)) * 2)

    def cone(m):
        return ["mr 4"] + [str(n) for n in range(6, m + 1, 2)]
    p.setdefault("rounds", cone(M))
    p.setdefault("end", "open")
    p.setdefault("stuff", "light")
    sizes = {pid: M}
    asm = spec.get("assembly", [])
    out = []
    k = 0
    for e in asm:
        if e.get("part") != pid or not ("count" in e or "rounds" in e):
            out.append(e)
            continue
        n = max(1, int(e.get("count", 3)))
        at = dict(e.get("at") or {})
        r0, r1 = (e.get("rounds") or [at.get("round", 2), at.get("round", 2)])[:2]
        taper = e.get("taper")
        for i in range(n):
            f = i / (n - 1) if n > 1 else 0.0
            part = pid
            if taper and M > 6:
                # the run shrinks toward its far end: the last third the small cone, the middle the middle one
                m_i = M - 2 * int(round(f * min(2, (M - 6) // 2)))
                if m_i != M:
                    part = f"{pid}_{'m' if m_i == M - 2 else 's'}"
                    if part not in sizes:
                        sizes[part] = m_i
                        new_parts.append({"id": part, "rounds": cone(m_i), "end": "open", "stuff": "light",
                                          "colour": p.get("colour", "main"),
                                          "name_en": ("Medium " if part.endswith("_m") else "Small ")
                                          + str(p.get("name_en", "spike")).lower(),
                                          "name_ru": str(p.get("name_ru", "Шип"))
                                          + (" поменьше" if part.endswith("_m") else " самый маленький")})
            k += 1
            ne = {kk: vv for kk, vv in e.items() if kk not in ("count", "rounds", "taper", "at", "part", "name")}
            # (copies are numbered from the plain name on: spike, spike1 = no. 2 ...)
            ne.update({"part": part, "name": pid if k == 1 else f"{pid}{k - 1}",
                       "at": dict(at, round=round(float(r0) + (float(r1) - float(r0)) * f, 2))})
            ne.setdefault("seat", "curve")
            ne.setdefault("dir_mode", "normal")
            out.append(ne)
    spec["assembly"][:] = out


def _head_rounds(spec):
    from .rounds import expand as _exp
    for p in spec.get("parts", []):
        if p.get("id") == "head" and "rounds" in p:
            return len(_exp(p["rounds"]))
    return 22


def _head_max(spec):
    from .rounds import counts
    for p in spec.get("parts", []):
        if p.get("id") == "head" and "rounds" in p:
            return max(counts(p["rounds"]))
    return 48


def beanie_rounds(M, cuff=2, even=None, fold=False):
    """A cozy rounded-dome knit beanie hat (`wear: true`): never a flat pancake plate! Starts mr 6 -> increases every
    round to ~0.6 of its girth, then every other round (the crown rounds over into the walls: a dome, not a flat
    lid on a cylinder) -> straight wall rounds -> ribbed cuff. fold: the cuff is worked twice as long and its
    lower half turned up to the outside (a thick folded brim standing proud of the crown; part key `fold`)."""
    M = _mult(M, 6, 36)
    top = max(24, _mult(int(round(BEANIE_DOME_FROM * M)), 6, 24))
    even = (4 if M >= 48 else 3) if even is None else int(even)
    steps = ["mr 6", f"inc 6 to {top}"] + ([f"inc 6 to {M} every 2"] if M > top else []) +         ([f"even {even}"] if even > 0 else [])
    if int(cuff or 0) > 0:
        steps.append(f"rib {M} x{int(cuff) * (2 if fold else 1)}")
    return steps


def _beanie_lid(rounds):
    """(girth, wall rounds, cuff rounds) of beanie rounds written as a flat lid on a cylinder - exactly
    mr 6 / inc 6 to M / [even W] / rib M xC - else None."""
    import re
    if not isinstance(rounds, list) or len(rounds) not in (3, 4) or str(rounds[0]).strip() != "mr 6":
        return None
    m1 = re.fullmatch(r"inc 6 to (\d+)", str(rounds[1]).strip())
    m3 = re.fullmatch(r"rib (\d+) x(\d+)", str(rounds[-1]).strip())
    m2 = re.fullmatch(r"even (\d+)", str(rounds[2]).strip()) if len(rounds) == 4 else None
    if not m1 or not m3 or (len(rounds) == 4 and not m2) or m1.group(1) != m3.group(1) or int(m1.group(1)) < 36:
        return None
    return int(m1.group(1)), int(m2.group(1)) if m2 else 0, int(m3.group(2))


BEANIE_LOFT = (0.16, 0.34)   # how high a beanie's crown stands over the head, in its radii: at least, at most
BEANIE_TALL = 1.05      # from its top to its edge a beanie is this many of its radii tall (a half ball: 1), if it can be
BEANIE_LOW = 0.75       # ... and never lower than this many of them (a little cap high on the crown stands further off it)
BEANIE_LINE_MIN = 1.5   # its edge comes down over the head's top by at least this many rounds
BEANIE_OUTLINE = 2.3    # its outline is a superellipse of this power (2: an ellipse; more: fuller shoulders)
BEANIE_GRIP = 1.06      # its cuff stretches round the head by this much
BEANIE_CUFF = 0.42      # ... and is at most this share of the hat's height
BEANIE_FACELESS = 0.58  # on a head without a face its edge goes round this share of the head's height
BEANIE_EAR = 0.15       # an ear comes out through a hat's crown if that hides no more than this share of it (of a round
BEANIE_EAR_ROUND = 0.3  # one that stands on its rim: this) ...
BEANIE_EAR_OUT = 0.6    # ... or if so much of it (of the head's radii) is still to be seen ...
BEANIE_EAR_SHOWS = 0.36  # ... and at least this share of its face (of a pointed ear only the tip was); others are sewn on the hat
BEANIE_EAR_LEAST = 0.22  # (a hedgehog's, shorter than this many of the head's radii, are just left out of sight under it)
BEANIE_ON_TOP = {"ear", "ears", "horn", "horns", "antler", "antlers", "antenna", "antennae", "ossicone", "ossicones", "bow",
                 "flower", "gill", "gills", "bump", "bumps"}    # (a frog's eyes: half under a hat they peeped out through slits)
BEANIE_ON_TIP = {"crest", "comb", "tuft", "tufts", "spout", "sprout", "dorsal"}      # these too, where the hat has room for them
BEANIE_COVERS = {"spike", "spikes", "spine", "spines", "plate", "plates", "ridge", "ridges", "scute", "scutes", "leaf",
                 "leaves", "stem"}         # what goes along a back or round a stalk: left off where a hat lies on it
BEANIE_TOUCH, BEANIE_NEAR = 0.03, 2.0    # ... if this share of it is in the hat or came up through its brim, or it is so near (mm)
BEANIE_IN_SIGHT = 0.7   # a short horn on a hat is sewn where so much of it is seen from the front, over the hat's own front
BEANIE_STEEP = 1.2      # no room for a crest on a point: a crown that goes down more steeply than this ...
BEANIE_POINT = 0.42     # ... so near to its tip (of the head's radii) ...
BEANIE_CREASE = 0.6     # ... nor in the crease of a cowboy hat for one shorter than this (of the head's radii)
BOARD_UP = 0.5          # ears that go up at least so steeply are sewn on the board of a graduation cap; others come out below it
BOARD_SHOWS = 0.35      # ... so are those that stand beside the cap and are seen over the board by less than this share of them
BOARD_THICK = 3.0       # (its two layers with card between them, mm)
BOARD_BUTTON, BOARD_REACH = 7.0, 0.62    # ... so far (mm) from its middle, up to so much of the way to its edge
BOARD_LEAN = 25.0       # ... and they lean no more than this (degrees) out over it
BEANIE_DEPTH_MM = (12.0, 90.0)   # a beanie's `depth` key is kept within this (mm)
BEANIE_DOME_FROM = 0.6  # a beanie's crown increases every round up to this share of its girth, then every other
BEANIE_POMPOM_REL = 0.44  # a beanie's pompom: this share of the hat's width (pompom: true) ...
BEANIE_POMPOM_MIN = 0.36  # ... and a size given in mm is at least this share (a marble on a hat reads as a button)
BEANIE_POMPOM_SINK = 0.16   # ... tied down so much of its width into the soft crown: it nestles there, no ball stood on a hat
SIZE_KEY_RANGE = (0.75, 1.35)   # a toy-sized preset's `size` key (what a resize op changes) stays in this range
BEANIE_EYE_GAP = 1.0    # a beanie's cuff ends this many round heights above the eyes' tops
BEANIE_DIR = (0.0, -1.0, 0.08)   # a worn piece's default axis (start -> opening)
BEANIE_BROW_GAP = 0.7   # ... and above the brows' highest stitch
EYEBALL_TOP = 0.8       # ... and as high as this share of an eyeball's radius over its middle
EYE_GROUNDS = ("ball", "patch")          # pieces sewn on a face with an eye on them: an eyeball, a panda's patch
EYE_MM = 9.0            # an eye's size where nothing says it
FACE_BELOW_EYES = ("mouth", "smile", "nose", "beak", "blush", "cheek", "tooth", "teeth", "tongue", "whisker")
COAT_MARKS = ("tabby_", "tiger_", "fawn_")      # stripes and dots drawn on the face: a hat or a collar may cover them


def _face_name(f):
    """What tells an eye from a mouth: a face item's id and type. Empty for the marks of the coat."""
    name = f"{f.get('id', '')} {f.get('type', '')}".lower()
    return "" if name.startswith(COAT_MARKS) else name


def _size_key(p):
    """A toy-sized preset's `size` factor (a resize op on it changes this key: its rounds are made at the build)."""
    try:
        return float(np.clip(float(p.get("size", 1.0)), *SIZE_KEY_RANGE))
    except (TypeError, ValueError):
        return 1.0


def resize_preset(spec, pid, factor):
    """A resize op on a toy-sized preset still kept as a preset (no rounds yet): its `size` key takes the factor
    (within SIZE_KEY_RANGE) and the build makes its rounds for the toy as it is then. False: not such a part."""
    for p in spec.get("parts", []):
        if p.get("id") == pid and p.get("preset") in TOY_SIZED_PRESETS and "rounds" not in p:
            p["size"] = round(float(np.clip(_size_key(p) * float(factor), *SIZE_KEY_RANGE)), 3)
            return True
    return False


def _beanie_fit(spec, entry, M, cuff):
    """(M, even, cuff) for a beanie worn on the head so its cuff ends above the eyes: where the hat comes to rest
    is modelled along the head's axis (it sinks until a crown round meets a head round as wide, as the build
    pulls it down), and straight rounds, then cuff rounds, are taken off until its edge clears the top of the eyes
    (a head max + 6 beanie with 4 straight rounds came down over the eyes). None: nothing to fit to."""
    from .rounds import counts
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    on = (entry or {}).get("on", "head")
    head = parts.get(on)
    rr = ((entry or {}).get("at") or {}).get("round", 1)
    if head is None or "rounds" not in head or rr not in (1, "start", 1.0):
        return None
    eyes = [f for f in spec.get("face", []) if f.get("on") == on and f.get("type") in ("safety_eye", "eye")
            and isinstance((f.get("at") or {}).get("round"), (int, float))]
    if not eyes:
        return None
    y = spec.get("yarn", {})
    h, w = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
    ch = counts(head["rounds"])
    zh = body_profile(head["rounds"], h, w)
    k = int(np.argmax(ch))
    top_eye = min(float(np.interp(float(f["at"]["round"]) - 1, range(len(zh)), zh))
                  - 0.5 * float(f.get("size_mm", 10)) for f in eyes)
    lim = top_eye - BEANIE_EYE_GAP * h              # the cuff's edge this far above the eyes' tops
    # ... and above the brows (stitched lines over the eyes): the cuff covered them
    for f in spec.get("face", []):
        if (f.get("on") == on and f.get("type") == "stitch" and "brow" in str(f.get("id", "")).lower()
                and f.get("points")):
            r0 = min(float(q[0]) for q in f["points"])
            lim = min(lim, float(np.interp(r0 - 1, range(len(zh)), zh)) - BEANIE_BROW_GAP * h)
    # its edge goes round the head there, snugly (a little ease): a wider hat (head max + 6) slid down the dome
    # onto the eyes, or sat on it as a flat cap
    c_lim = float(np.interp(lim, zh[:k + 1], ch[:k + 1]))
    M = min(int(M), _mult(int(round(c_lim)) + 2, 6, 36))

    def depth(steps):
        ct = counts(steps)
        zt = body_profile(steps, h, w)
        crown = max(1, int(round(0.65 * len(ct))))
        rest = []
        for i in range(crown):
            # the head's rounds from its top (round 1) to its widest: where it is as wide as this hat round
            j = next((jj for jj in range(k + 1) if ch[jj] >= ct[i]), None)
            if j is not None:
                rest.append(zh[j] - zt[i])
        off = min(rest) if rest else zh[k] - zt[min(crown, len(zt)) - 1]
        return off + zt[-1]
    even0 = 4 if _mult(M, 6, 36) >= 48 else 3
    for c in range(int(cuff), 0, -1) if int(cuff) > 0 else [0]:
        for ev in range(even0, -1, -1):
            if depth(beanie_rounds(M, c, ev)) <= lim:
                return M, ev, c
    return M, 0, min(1, int(cuff))


BEANIE_CLEAR_MM = 2.0   # a worn hat's fabric and the air under it: its inside stands this far off the skull
BEANIE_LOOSE = 6        # a hat's `max` is honoured up to this many stitches over what its edge needs
BEANIE_STRETCH = 1.35   # a ribbed cuff stretches round the head by at most this
BEANIE_HOVER_MM = 0.5   # a fitted hat's crown may stay this far over the skull's (the fabric's own give)
BEANIE_TILT_MIN = 2.0   # a hat's axis leans only when its front and nape edges ask for at least this many degrees


def _beanie_line(spec, on, z_at, h, gap=BEANIE_EYE_GAP, brows=True):
    """How far below the head's top (mm) a hat's edge may come at the forehead: `gap` rounds above the eyes, clear of the
    `brows`. A head whose eyes are elsewhere (a frog's, on its bumps): above its mouth and cheeks. `z_at(round)`: how far
    below the top a round of the head is. None: no face on this head."""
    eyes, others = [], []
    for f in spec.get("face", []):
        name = _face_name(f)
        ours = next((q for q, keys in ((eyes, ("eye", "brow", "lash", "lid")), (others, FACE_BELOW_EYES))
                     if any(k in name for k in keys)), None)
        if f.get("on") != on or ours is None or "brow" in name and not brows:
            continue
        rnd = (f.get("at") or {}).get("round")
        if f.get("points"):
            top = min(z_at(float(q[0])) for q in f["points"])
        elif isinstance(rnd, (int, float)):
            size = [f.get(k) for k in ("height_mm", "white_mm", "size_mm")]
            top = z_at(float(rnd)) - 0.5 * max([float(q) for q in size if isinstance(q, (int, float))] or [8.0])
        else:
            continue
        ours.append(top - h * (BEANIE_BROW_GAP if "brow" in name else gap))
    for e, q in _sewn_on_piece(spec, on):
        if str(q["id"]).endswith("ball"):                                   # (an eyeball: the hat ends over the top of it)
            half, d = _seam_half(q, float(spec.get("yarn", {}).get("stitch_mm", 4.0))), np.asarray(e.get("dir") or [0, 0, 1], float)
            eyes.append(z_at(float(e["at"]["round"])) - half * (float(d[1] / np.linalg.norm(d)) + EYEBALL_TOP) + float(e.get("sink", 0.0)))
    return min(eyes or others, default=None)


def _on_top(entry):
    """Is a hat worn right on top of the head, as far as its entry says where (`at`: nothing, or one end of the rounds of the
    piece it is worn on, whichever of the two is up there)?"""
    return (entry.get("at") or {}).get("round", "start") in (0, 1, "start", "end")


def _beanie_dome(spec, entry, M, cuff, fold=True, size=1.0):
    """A beanie for the head it is worn on, as it is built: a round, full dome that stands a little over the head on
    its stuffing, its (folded) cuff snug round the head above the eyes. -> (rounds, cuff, loft mm: the entry's `loft`).
    None: nothing to fit it to (it is not on a head's crown). `M`: at most so many stitches; `size`: a resize op."""
    on = (entry or {}).get("on", "head")
    head = next((q for q in spec.get("parts", []) if q.get("id") == on), None)
    if entry is None or head is None or "rounds" not in head:
        return None
    crown = _crown_of(spec, {"part": head, "on": on})
    if crown is None or len(crown["r"]) < 4 or crown["z"][-1] <= 0 or not _on_top(entry):
        return None
    if crown["at"] == "end" or (entry.get("at") or {}).get("round") != 1:
        entry["at"] = {"round": crown["at"]}
    y = spec.get("yarn", {})
    h, w = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
    r, z = crown["r"], crown["z"]
    d = np.asarray(entry.get("dir", BEANIE_DIR), float)
    lean = float(np.arctan2(np.hypot(d[0], d[2]), max(-d[1], 1e-6)))
    front = float(np.sign(d[2]) or 1.0) if abs(d[2]) >= abs(d[0]) else 0.0

    line = _beanie_line(spec, on, crown["depth"], h)
    # (eyes at the very top of the head leave no room for a hat: a little one, down to them)
    line = max(min(BEANIE_FACELESS * crown["tall"] if line is None else line, z[-1] + 0.5 * h), BEANIE_LINE_MIN * h)

    def at(depth):
        return float(np.interp(depth, z, r))
    # its edge, along its own axis: that leans back, so its front edge is higher than its middle
    mid = min((line + front * at(line) * np.sin(lean)) / np.cos(lean), z[-1] + 0.5 * h)
    grip = 2 * np.pi * (at(mid) + 0.5 * BEANIE_CLEAR_MM) / (w * BEANIE_GRIP)
    fit = max(24, 6 * int(round(grip / 6.0)))
    M = min(int(M), fit)
    if M < fit:
        # (a smaller hat than the head asks for sits on its crown, where the head is as wide as that)
        r_in = M * w * BEANIE_GRIP / (2 * np.pi) - 0.5 * BEANIE_CLEAR_MM
        mid = max(float(np.interp(r_in, r, z)), 1.5 * h)
    M = max(24, 6 * int(round(M * size / 6.0)))
    R = M * w * BEANIE_GRIP / (2 * np.pi)
    loft = float(np.clip(BEANIE_TALL * R - mid, BEANIE_LOFT[0] * R, max(BEANIE_LOFT[1] * R, BEANIE_LOW * R - mid)))
    cuff = int(cuff or 0)
    while cuff > 1 and 2 * h * cuff > BEANIE_CUFF * (mid + loft):
        cuff -= 1
    steps, tall = _beanie_rounds_for(R, mid + loft, M, cuff, bool(fold), h, w, json.dumps(y, sort_keys=True))
    return steps, cuff, round(float(max(tall - mid, BEANIE_CLEAR_MM)), 1)


@functools.lru_cache(maxsize=256)
def _built_piece(key):
    """The piece `key` (its part and the yarn, as JSON) as it is built on its own, None when it cannot be."""
    from .piece import PieceDef
    d, y = json.loads(key)
    try:
        return PieceDef("piece", d, y)
    except Exception:  # noqa: BLE001 - rounds that cannot be built are reported where the piece itself is made
        return None


@functools.lru_cache(maxsize=256)
def _built_outline(key):
    """(t, radius, depth below its start) along a piece's rounds as it is built, None when it cannot be."""
    pd = _built_piece(key)
    if pd is None:
        return None
    t = np.linspace(0.0, float(pd.N), 4 * int(pd.N) + 1)
    return t, np.asarray(pd.r_t(t), float), np.abs(np.asarray(pd.z_t(t), float) - float(pd.z_t(0.0)))


@functools.lru_cache(maxsize=256)
def _beanie_rounds_for(R, tall, M, cuff, fold, h, w, yarn_key):
    """The rounds of a beanie with a round outline: `R` wide at its edge and `tall` from its top to it, the last of that
    the cuff (worked twice as long when it is folded). -> (rounds, how tall it is as built). The increases (6 a round,
    the crocheter's way) go where the outline asks for them; of a few such hats the one that comes out nearest to it
    when built is taken."""
    from .library import counts_to_steps
    y = json.loads(yarn_key)

    def outline(power, n=241):
        q = np.linspace(0.0, 0.5 * np.pi, n)
        r_, z_ = R * np.sin(q) ** (2.0 / power), tall * (1.0 - np.cos(q) ** (2.0 / power))
        return r_, z_, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r_), np.diff(z_)))])
    r0, z0, _ = outline(BEANIE_OUTLINE)
    best = None
    seen = set()
    for power in (BEANIE_OUTLINE - 0.3, BEANIE_OUTLINE, BEANIE_OUTLINE + 0.4, BEANIE_OUTLINE + 0.9):
        r_, _, s_ = outline(power)
        n0 = int((s_[-1] - 2 * h * cuff) / (1.03 * h))
        for n in sorted({max(3, n0 - 1), max(3, n0), max(3, n0 + 1)}):
            want = 2 * np.pi * np.interp(np.arange(1, n + 1) * (s_[-1] - 2 * h * cuff) / n, s_, r_) / (1.03 * w)
            c = [6]
            for q in want[1:]:
                c.append(int(min(M, np.clip(6 * round(q / 6.0), c[-1], c[-1] + 6))))
            while c[-1] < M:
                c.append(c[-1] + 6)
            if tuple(c) in seen:
                continue
            seen.add(tuple(c))
            steps = counts_to_steps(c) + ([f"rib {M} x{cuff * (2 if fold else 1)}"] if cuff else [])
            shape = _built_outline(json.dumps([{"rounds": steps, "end": "open", "stuff": "none", "_worn": True}, y],
                                              sort_keys=True))
            if shape is None:
                continue
            t, r, z = shape
            on = t <= len(c) + cuff
            built = float(z[on][-1])
            miss = float(np.sqrt(np.mean((r[on] - np.interp(z[on] * tall / built, z0, r0)) ** 2))) + 0.6 * abs(built - tall)
            if best is None or miss < best[0]:
                best = (miss, steps, built)
    if best is None:
        return beanie_rounds(M, cuff=cuff, fold=fold), tall
    return best[1], best[2]


def _flat_half(part, yarn):
    """Half the height (mm) of a piece that lies flat on another: a strip worked in rows, a motif, a bow in the round."""
    h = float(yarn.get("round_mm", 3.6))
    if part.get("flat"):
        return 0.5 * int(part["flat"].get("rows", 3)) * h
    if part.get("motif"):
        from .motif import MotifDef
        return float(MotifDef(part["id"], {"motif": part["motif"]}, {"stitch_mm": 4.0, "round_mm": h, **yarn}).R_out)
    return max((q.n for q in expand_rounds(part["rounds"])), default=0) * float(yarn.get("stitch_mm", 4.0)) / (2.0 * np.pi)


def _called(e, part, words):
    """Is a piece (its entry and its part) called by one of these words?"""
    import re
    return bool(words & set(re.split(r"[^a-z]+", f"{e.get('part')} {part.get('name_en')}".lower())))


def _standing(spec, on, crown, laid=None, words=BEANIE_ON_TOP | BEANIE_ON_TIP):
    """What stands on the head `on` under a hat - ears, horns, a bow, all that is called by one of `words` (not what hangs
    from the side of it): (entry, how far from the axis and how far below the top it is sewn on, the way it goes from there
    (outward, down), how long it is, how wide its seam is (half the height of one that lies flat), how high its tip stands
    over the head's top), in mm. On a toy that lies all this is seen from the hat (`laid`, see _lay_hat): from its axis,
    below its top."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    y = spec.get("yarn", {})
    for e in spec.get("assembly", []):
        at, part = e.get("at") or {}, parts.get(e.get("part"), {})
        if (e.get("on") != on or e.get("hang") or part.get("hang") or (part.get("bend") or {}).get("drape")
                or not _called(e, part, words) or not isinstance(at.get("round"), (int, float))):
            continue
        flat = bool(e.get("applique") or e.get("across") or part.get("flat"))
        if laid is None:
            r0, z0 = crown["wide"](at["round"]), crown["depth"](at["round"])
            az, up = np.radians(float(at.get("az", 0.0))), np.array([0.0, 1.0, 0.0])
            side = np.array([np.sin(az), 0.0, np.cos(az)])
            out = side * r0 + up * (float(crown["z"][-1]) - z0)
        else:
            seat, up, (r0, z0, side) = laid["point"](at["round"], abs(float(at.get("az", 0.0)))), laid["up"], laid["from_hat"](at)
            out = seat * [np.sign(float(at.get("az", 0.0))) or 1.0, 1.0, 0.0]
        d = out if flat else np.asarray(e.get("dir", side + up), float)       # (flat: straight out)
        u = np.array([d @ side, -d @ up])
        if np.linalg.norm(u) < 1e-6 or u[1] > 0.2 * np.linalg.norm(u):
            continue                                 # (it hangs from the side of the head)
        u = u / np.linalg.norm(u)
        own = None if flat or "rounds" not in part else _built_outline(json.dumps(
            [{q: v for q, v in part.items() if q in ("rounds", "end", "stuff")}, y], sort_keys=True))
        long, seam, tip = 0.0, _flat_half(part, y) if flat else 0.0, -z0
        if part.get("motif") and e.get("attach") == "edge":       # (a fish's fin, sewn on by its straight side)
            long = _flat_half(part, y)
            tip = -long * u[1] - z0
        if own is not None and part.get("dish"):     # (a flat round ear stands on its rim)
            r = 0.92 * (own[0][-1] - 1.0) * float(y.get("round_mm", 3.6))
            long, seam, tip = 2 * r, 0.6 * r, r * (1.0 - u[1]) - z0
        elif own is not None:
            long, seam = float(own[2][-1]), float(own[1][-1])
            tip = -long * u[1] - z0
        yield e, r0, z0, u, long, seam, float(tip)


def _hat_dome(spec, hat):
    """A hat (its part id) as it lies on the head it is worn on: {"entry", "head", "crown", "t", "r", "z": its outline along
    its rounds, radius and depth below the head's top, "brim": the round that grows from, "wall": the last round over its
    cuff or its brim, "edge": the one where it leaves the head}. None: it is not worn on a head, or cannot be built."""
    from .piece import brim_round
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    entry = next((e for e in spec.get("assembly", []) if e.get("part") == hat), None)
    head = parts.get((entry or {}).get("on"))
    if head is None or "rounds" not in head or "rounds" not in parts[hat]:
        return None
    crown = _crown_of(spec, {"part": head, "on": head["id"]})
    fold = int(parts[hat].get("fold", 0) or 0)
    dome = crown and _hat_on(crown, parts[hat]["rounds"], spec.get("yarn", {}), entry, fold)
    if not dome:
        return None
    rounds = expand_rounds(parts[hat]["rounds"])
    brim = brim_round([q.n for q in rounds], [q.loop for q in rounds])
    wall, edge = (len(rounds) - 2 * fold, len(rounds) - fold) if brim is None else (brim, brim)
    return {"entry": entry, "head": head, "crown": crown, "t": dome[0], "r": dome[1], "z": dome[2], "brim": brim, "wall": wall,
            "edge": edge}


def _along_piece(e, part, y):
    """A piece sewn on by its end, or a dished ear that stands on its rim, from its seam to its tip: (how far from the seam,
    half its width there, the rounds those places are at), mm. None: it cannot be built, or is not worked in rounds."""
    own = None if "rounds" not in part else _built_outline(json.dumps(
        [{q: v for q, v in part.items() if q in ("rounds", "end", "stuff")}, y], sort_keys=True))
    if own is None:
        return None
    if part.get("dish"):
        flat = _built_piece(json.dumps([{q: v for q, v in part.items() if q in ("rounds", "end", "stuff", "dish")}, y],
                                       sort_keys=True))
        r = flat.max_radius()
        a = np.linspace(-r, r, 25)
        return a + r - float(e.get("sink", 0.0)), np.sqrt(np.maximum(r * r - a * a, 0.0)), None
    soft = 1.0 if str(part.get("stuff", "none")) != "none" else 1.4        # (pressed flat it is wider)
    return own[2][-1] - own[2], own[1] * soft, own[0]


def _from_hats_axis(worn, P, up, laid=None):
    """Where points (mm, from the middle of the head's top) are as the hat that is worn there sees them: (how far from its axis,
    how far along that below the head's top, what the depths of _hat_dome are to be multiplied by to be along it too)."""
    from .toy import WORN_LEAN_DEG
    lean = 0.0 if laid is not None else _hat_lean(worn["entry"])[0]
    if lean < 1e-3:
        down = -(P @ up)
        return np.linalg.norm(P + down[..., None] * up, axis=-1), down, 1.0
    # (as in _hat_rest: worn at a lean its axis goes through the head's middle)
    way = np.asarray(worn["entry"]["dir"], float) * [1.0, 0.0, 1.0]
    way /= np.linalg.norm(way)
    c, s = np.cos(lean), np.sin(lean)
    u = np.clip((np.degrees(lean) - WORN_LEAN_DEG[0]) / (WORN_LEAN_DEG[1] - WORN_LEAN_DEG[0]), 0.0, 1.0)
    ahead, down = P @ way, -P[..., 1]
    across = ahead * c - down * s + u * u * (3.0 - 2.0 * u) * float(worn["crown"]["z"][-1]) * s
    return np.hypot(across, P @ np.cross(way, up)), ahead * s + down * c, 1.0 / c


def _out_of_hat(worn, e, part, seat, side, up, y, laid=None):
    """How a piece sewn on the head at `seat` (from the axis out, from the top down, mm) goes through the hat on it (`worn`:
    see _hat_dome and _lay_hat): the shares of its face that are over the hat's fabric, in the hat, and lower than its edge or
    under its brim, and how near it comes to the fabric (mm). None: it cannot be told."""
    crown, bend = worn["crown"], part.get("bend")
    if part.get("motif"):
        R = _flat_half(part, y)
        a = np.linspace(0.0, R, 25)
        along, half, t = a, np.sqrt(np.maximum(R * R - a * a, 0.0)), None
    else:
        along = _along_piece(e, part, y)
        if along is None:
            return None
        along, half, t = along
    d = e.get("dir")
    if d is None and laid is None:                              # (straight out of the head)
        q = float(e["at"]["round"])
        n = np.array([crown["depth"](q + 0.3) - crown["depth"](q - 0.3), crown["wide"](q - 0.3) - crown["wide"](q + 0.3)])
        n *= np.sign(n @ [seat[0], seat[1] - float(crown["z"][-1])]) or 1.0
        d = n[0] * side - n[1] * up
    d = np.asarray(side + up if d is None else d, float)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    order = np.argsort(along)
    along, half = along[order], half[order]
    way = np.repeat(d[None], len(along), 0)
    if isinstance(bend, dict) and t is not None and bend.get("toward") is not None:
        w = np.asarray(bend["toward"], float)
        w = w - (w @ d) * d
        if np.linalg.norm(w) > 1e-6:
            at, over = float(bend.get("at", 0.5 * t.max())) - 0.5, max(float(bend.get("over", 2.0)), 1e-6)
            turn = np.radians(float(bend.get("deg", 0.0))) * np.clip((at + 0.5 * over - t[order]) / over, 0.0, 1.0)[:, None]
            way = np.cos(turn) * d + np.sin(turn) * w / np.linalg.norm(w)
    across = np.cross(way, np.asarray(e.get("front") or e.get("face") or [0.0, 0.0, 1.0], float))
    if (np.linalg.norm(across, axis=1) < 1e-3).any():
        across = np.cross(way, side)
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-6)
    step = np.diff(along, prepend=along[0])[:, None]
    P = seat[0] * side - seat[1] * up + np.cumsum(way * step, axis=0)
    P = P[:, None] + (np.linspace(-1.0, 1.0, 9)[None, :] * half[:, None])[..., None] * across[:, None]
    # the hat: its fabric from its top to its edge (what a cuff has over that is turned up), a brim to its rim
    brim = worn["brim"] is not None
    on = worn["t"] <= (worn["t"][-1] if brim else worn["edge"]) + 1e-6
    far, down, tall = _from_hats_axis(worn, P, up, laid)
    r, z = np.maximum.accumulate(worn["r"][on]) + 1e-6 * np.arange(on.sum()), tall * worn["z"][on]
    foot, low = float(np.interp(worn["edge"], worn["t"], worn["r"])), tall * float(np.interp(worn["edge"], worn["t"], worn["z"]))
    over, beside = np.interp(far, r, z) - down, far > r[-1]
    out = np.where(beside, down < (z[-1] if brim else low), over > 1.0)
    inside = ~out & ~beside & (over < -1.0) & (far <= foot + 1.0) & (down < low)
    area = np.repeat((half * step[:, 0])[:, None], P.shape[1], 1)
    whole = max(float(area.sum()), 1e-9)
    near = float(np.hypot(far[..., None] - worn["r"][on], down[..., None] - z).min())
    return (*(float(area[q].sum()) / whole for q in (out, inside, ~out & ~inside)), near)


LYING_LEAN = (-4.0, 34.0)  # a hat on the back of a lying toy leans to the front by so many degrees, as the back slopes there
LYING_LEVEL = 6.0         # ... on a flat face, that stands on edge, by no more than this
LYING_OVER_EYES = 3.0     # its edge, its brim and its peak this far (mm) over the eyes, seen from the front ...
LYING_LOOK = 8.0          # ... and a little from above (degrees)
LYING_AHEAD = 3.0         # it goes out in front of the toy by no more than this (mm), but for its brim


def _hat_lies(spec, entry):
    """Does a hat go on a toy that lies, all in one piece, with nothing said about where on it?"""
    return "dir" not in entry and _on_top(entry) and _host_info(spec, entry)["horizontal"]


def _lay_hat(spec, hat):
    """A hat (its part id) on a toy that lies, all in one piece. Its rounds end at the nose, not on top of a head: a hat put on
    over that end hung in the air in front of the face. It lies on the back instead, right behind the brow, leaning to the
    front as the back slopes there: its edge on the body all round, clear of the eyes. Returns how it lies there: what
    _hat_dome does (from the hat's own top), with "point": the places of the body, "from_hat": these seen from the hat,
    "middle" of its edge, "up": its axis, "ahead": its front."""
    from scipy.spatial import cKDTree
    from .coats import _at, _on_face, eye_items
    from .piece import brim_round
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    entry = next((e for e in spec.get("assembly", []) if e.get("part") == hat), None)
    info = _host_info(spec, entry)
    point = _head_points(spec, info)
    p, y = parts[hat], spec.get("yarn", {})
    built = point and _built_outline(json.dumps([{"rounds": p["rounds"], "end": "open", "stuff": "none", "_worn": True}, y],
                                                sort_keys=True))
    if not built:
        return None
    # the back: the half of the body on one side of its middle, and the way out of it
    P = point(*np.meshgrid(np.arange(1.0, info["N"] + 0.1, 0.25), np.arange(0.0, 181.0, 4.0), indexing="ij"))
    out = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
    if (out[..., 1] * P[..., 1]).sum() < 0:
        out = -out
    P, out = P.reshape(-1, 3), out.reshape(-1, 3)
    near, nose, tail = cKDTree(P), P[:, 2].max(), P[:, 2].min()

    def off(X):
        """How far points are from the body (negative: in it)."""
        far, i = near.query(X)
        side = np.einsum("...i,...i", X - P[i], out[i])
        return np.where(side < 0.0, -far, far)
    # the hat: its outline, the ring of its edge, and what goes out from that in front
    t, r, z = built
    rounds = expand_rounds(p["rounds"])
    edge = brim_round([q.n for q in rounds], [q.loop for q in rounds]) or len(rounds) - int(p.get("fold", 0) or 0)
    R, deep = float(np.interp(edge, t, r)), float(np.interp(edge, t, z))
    r, low = r[t <= max(edge, len(rounds) * (edge < len(rounds) and not p.get("fold")))], z - deep
    low = low[:len(r)]
    peak = parts.get(f"{hat}_peak", {}).get("motif")
    if peak:
        reach = float(peak["rows"]) * info["rh"]
        r, low = np.append(r, R + 0.95 * reach), np.append(low, 0.3 * reach)
    a = np.linspace(0.0, np.pi, 17)
    ring = np.stack([R * np.sin(a), 0.0 * a, R * np.cos(a)], -1)
    # every place behind the brow with every lean: let down until its edge lies on the body
    lean = np.radians(np.arange(LYING_LEAN[0], LYING_LEAN[1] + 0.1, 2.0))
    back = np.arange(R * np.cos(lean[-1]) - LYING_AHEAD, max(0.55 * (nose - tail), R), 1.5)
    if info["flat"]:                                            # (a face on edge: the hat stands on it, in its middle)
        lean, back = np.radians(np.arange(LYING_LEAN[0], LYING_LEVEL + 0.1, 2.0)), np.array([0.5 * (nose - tail)])
    B, L = np.meshgrid(back, lean, indexing="ij")
    c, s_ = np.cos(L)[..., None], np.sin(L)[..., None]
    X = np.stack([np.broadcast_to(ring[:, 0], (*B.shape, len(a))), -ring[:, 2] * s_, nose - B[..., None] + ring[:, 2] * c], -1)
    high = np.full(B.shape, P[:, 1].max() + R)
    for _ in range(12):
        gap = off(X + np.stack([0 * high, high, 0 * high], -1)[..., None, :])
        high -= np.maximum(gap.min(-1) - BEANIE_CLEAR_MM, 0.0)
    # ... or until what goes out in front is right over the eyes; of all these places the one it fits best
    down, tilt = np.radians(LYING_LOOK), L[..., None]
    seen = ((high[..., None] - r * np.sin(tilt) - low * np.cos(tilt)) * np.cos(down)
            - (nose - B[..., None] + r * np.cos(tilt) - low * np.sin(tilt)) * np.sin(down)).min(-1)
    face = [(q, az, f) for f in eye_items(spec) for on, q, az in [_on_face(spec, f)] if on == info["on"]]
    if not face:                                        # (a frog's eyes are on its bumps: over its mouth and cheeks)
        face = [(*_at(f), f) for f in spec.get("face", []) if f.get("on") == info["on"] and ("at" in f or f.get("points"))
                and any(k in _face_name(f) for k in FACE_BELOW_EYES)]
    tops = [point(q, az) + [0.0, 0.5 * float(np.max(f.get("size_mm") or f.get("width_mm") or 0.0)), 0.0] for q, az, f in face]
    least = max([q[1] * np.cos(down) - q[2] * np.sin(down) for q in tops], default=0.0) + LYING_OVER_EYES
    high += np.maximum(least - seen, 0.0) / np.cos(down)
    gap = off(X + np.stack([0 * high, high, 0 * high], -1)[..., None, :]).mean(-1)
    if not info["flat"]:
        gap[R * np.cos(L) - B > LYING_AHEAD] = 1e3
    i, j = np.unravel_index(np.argmin(gap), B.shape)
    tilt, high = float(L[i, j]), float(high[i, j])
    up = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    middle = np.array([0.0, high, nose - float(back[i])])
    line = point(np.arange(1.0, info["N"] + 0.1, 0.1), 0.0) - middle
    seat = int(np.argmin(np.linalg.norm(line - (line @ up)[:, None] * up, axis=1) + 1e3 * (line[:, 1] < -R)))
    entry["at"] = {"round": round(1.0 + 0.1 * seat, 1), "az": 0}
    entry["dir"] = [0.0, round(-float(up[1]), 3), round(-float(up[2]), 3)]
    top = middle + deep * up
    entry["loft"] = round(float(off(top)), 1)

    def from_hat(at):
        """How far a place on the body is from the hat's axis and below its top, and the way out to it from that axis."""
        q = point(at["round"], abs(float(at.get("az", 0.0)))) * [np.sign(float(at.get("az", 0.0))) or 1.0, 1.0, 1.0] - top
        q, below = q - (q @ up) * up, -float(q @ up)
        return float(np.linalg.norm(q)), below, q / max(float(np.linalg.norm(q)), 1e-6)
    brim, fold = brim_round([q.n for q in rounds], [q.loop for q in rounds]), int(p.get("fold", 0) or 0)
    return {"entry": entry, "head": info["part"], "crown": {"r": np.array([info["R_max"]])}, "t": t, "r": built[1], "z": z,
            "brim": brim, "wall": len(rounds) - 2 * fold if brim is None else brim, "edge": edge, "point": point,
            "from_hat": from_hat, "middle": middle, "up": up, "ahead": np.array([0.0, -np.sin(tilt), np.cos(tilt)])}


def _bonnet_on(spec, hat):
    """How a bonnet (its part id) lies on the head it is worn on, seen as _lay_hat sees a hat on a toy that lies: from its own
    pole, at the back of the head, along its own axis. None: it is not worn on a head, or cannot be built."""
    from .piece import brim_round
    from .toy import Instance
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    entry = next((e for e in spec.get("assembly", []) if e.get("part") == hat), None)
    if entry is None or "rounds" not in parts.get(entry.get("on"), {}) or "rounds" not in parts[hat]:
        return None
    info, y = _host_info(spec, entry), spec.get("yarn", {})
    point = _head_points(spec, info)
    built = _built_outline(json.dumps([{"rounds": parts[hat]["rounds"], "end": "open", "stuff": "none"}, y], sort_keys=True))
    piece = _built_piece(json.dumps([{"rounds": parts[hat]["rounds"], "end": "open", "stuff": "none"}, y], sort_keys=True))
    if not built or point is None:
        return None
    t, r, z = built
    rounds = expand_rounds(parts[hat]["rounds"])
    brim = brim_round([q.n for q in rounds], [q.loop for q in rounds])
    edge = len(rounds) if brim is None else brim
    axis = np.asarray(entry["dir"], float) / np.linalg.norm(entry["dir"])
    frame = Instance(piece, hat)
    frame.set_frame(axis)
    # it comes on over the back of the head until its crown lies there (toy.py, _place_worn)
    seat = point(entry["at"]["round"], abs(_az(float(entry["at"].get("az", 180.0)) - info["a0"]))) * [0.0, 1.0, 1.0]
    P = point(*np.meshgrid(np.arange(0.5, info["N"] + 0.6, 0.25), np.arange(0.0, 180.1, 6.0), indexing="ij")).reshape(-1, 3)
    mid = 0.5 * (P.max(0) + P.min(0)) * [0.0, 1.0, 1.0]
    off = P - mid
    off = off + off / np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1.0) * (
        float(entry.get("pad", 1.0)) + 0.5 * float(y.get("thickness_mm", 0.45 * info["sw"]))) + mid - seat
    along = off @ axis
    far = np.linalg.norm(off - along[:, None] * axis, axis=1)
    on = t <= CAP_REST * t[-1]
    under = far < r[on].max()
    top = seat + axis * float((along[under] - np.interp(far[under], np.maximum.accumulate(r[on]), z[on])).min())

    def from_hat(at):
        """How far a place on the head is from the bonnet's axis and from its pole, and the way out to it from that axis."""
        az = _az(float(at.get("az", 0.0)) - info["a0"])
        q = point(at["round"], abs(az)) * [np.sign(az) or 1.0, 1.0, 1.0] - top
        q, below = q - (q @ axis) * axis, float(q @ axis)
        return float(np.linalg.norm(q)), below, q / max(float(np.linalg.norm(q)), 1e-6)
    return {"entry": entry, "head": info["part"], "crown": {"r": np.array([info["R_max"]])}, "t": t, "r": r, "z": z, "brim": brim,
            "wall": edge, "edge": edge, "point": point, "from_hat": from_hat, "up": -axis, "ahead": frame.R[:, 0],
            "middle": top + axis * float(np.interp(edge, t, z))}


def _seen_from_hat(at, laid=None):
    """(the way out from the axis of a hat to a place on the head, the way up along it); `laid`: see _lay_hat."""
    if laid is not None:
        return laid["from_hat"](at)[2], laid["up"]
    az = np.radians(float(at.get("az", 0.0)))
    return np.array([np.sin(az), 0.0, np.cos(az)]), np.array([0.0, 1.0, 0.0])


def _leave_off(spec, gone):
    """Take pieces (their entries) off a toy, with all that is sewn or drawn on them."""
    asm, used = spec["assembly"], set()
    while gone:
        here = {id(e) for e in gone}
        used |= {e["part"] for e in gone}
        asm[:] = [e for e in asm if id(e) not in here]
        lost = {q for e in gone for q in (e["part"], e.get("name"))} - {q for e in asm for q in (e["part"], e.get("name"))}
        spec["face"] = [q for q in spec.get("face", []) if q.get("on") not in lost]
        gone = [e for e in asm if e.get("on") in lost]
    left = {e["part"] for e in asm}
    spec["parts"] = [p for p in spec["parts"] if p.get("id") not in used or p.get("id") in left]


def _is_western(p):
    """Is a hat a cowboy's, with a crease along its crown (as toy.py tells it)?"""
    from .toy import WESTERN_WORDS
    name = " ".join(str(p.get(k, "")) for k in ("id", "name_en", "name_ru")).lower()
    return p.get("brim") == "western" or "brim" not in p and any(w in name for w in WESTERN_WORDS)


def _worn_hat(p, y):
    """A hat (its part) as it is built when it is worn (see _built_piece)."""
    return _built_piece(json.dumps([{"rounds": p["rounds"], "end": "open", "stuff": "none", "_worn": True,
                                     **({"brim": "western"} if _is_western(p) else {})}, y], sort_keys=True))


def _oval_crown(worn, p, y):
    """The crown of a hat that is worked round a chain (a cowboy hat), as it is worn: its rounds (t), the azimuths of its
    stitches, and where these are (ahead, to the side, below the head's top, mm). None: a round hat, or it cannot be built."""
    hat = _worn_hat(p, y) if str(p["rounds"][0]).startswith("ch ") else None
    if hat is None:
        return None
    t, az = worn["t"], np.linspace(0.0, 180.0, 91)
    q = hat.local_points(*np.meshgrid(t, np.radians(az), indexing="ij"))
    down = np.sign(q[-1, 0, 2] - q[0, 0, 2]) or 1.0
    return t, az, np.dstack([q[..., 0], q[..., 1], worn["z"][:, None] + down * (q[..., 2] - q[:, :1, 2])])


def _toward(worn, oval, az):
    """A worn hat with its outline in the direction `az`: an oval crown is wider to the sides (and creased in the middle)."""
    if oval is None:
        return worn
    P, a = oval[2], np.radians(min(abs(az), 180.0))
    turn, far = np.arctan2(P[..., 1], P[..., 0]), np.hypot(P[..., 0], P[..., 1])
    r, z = (np.array([np.interp(a, turn[i], q[i]) for i in range(len(P))]) for q in (far, P[..., 2]))
    r[0] = 0.0                                               # (it starts in the middle of the chain)
    return dict(worn, r=r, z=z)


def _on_an_oval(oval, r, z, az):
    """The stitch (`at`) of an oval crown that is nearest to the place `r` mm from its axis in the direction `az`, `z` deep."""
    t, turn, P = oval
    a, first = np.radians(abs(az)), int(np.argmax(t >= 1.0))
    k = np.linalg.norm(P[first:] - [r * np.cos(a), r * np.sin(a), z], axis=-1)
    i, j = np.unravel_index(int(np.argmin(k)), k.shape)
    return {"round": float(t[first + i]) + 0.5, "az": round(float((np.sign(az) or 1.0) * turn[j]), 1)}


def _on_the_board(board, y, r, az):
    """The place (`at`) `r` mm from the middle of a graduation cap's board and `az` degrees round it from the front, in the words
    a maker is told it in (toy.py, _spot_at). Its corners point to the front and to the sides."""
    k = int(round(abs(az) / 45.0))
    way = ("front", "front_left", "left", "back_left", "back")[k]
    side = int(board["motif"]["rounds"]) * (float(y.get("stitch_mm", 3.4)) + float(y.get("round_mm", 3.6)))
    far = 0.5 * side * 2.0 ** (0.5 - 0.5 * (k % 2))
    return {"edge" if k % 2 else "corner": way if az >= 0 else way.replace("left", "right"),
            "out_mm": round(float(np.clip(r, min(BOARD_BUTTON, 0.5 * far), BOARD_REACH * far)), 1)}


def _in_sight(worn, p, y, e, at, long, seam):
    """Where a horn is sewn on a hat (its part `p`, `worn` as in _hat_dome) so that it is seen from the front: `at`, or the
    place nearest to that. In the crease of a cowboy hat, or on top of a hat that is pushed back, only two tips showed over its
    front."""
    from .toy import WORN_LEAN_DEG
    hat = _worn_hat(p, y)
    turn, lean = float(at.get("az", 0.0)), _hat_lean(worn["entry"])
    if hat is None or abs(turn) >= 90.0 or abs(lean[1]) < 0.9 * np.sin(lean[0]):
        return at
    c, s_ = np.cos(lean[0]), np.sin(lean[0]) * np.sign(lean[1])
    u = np.clip((np.degrees(lean[0]) - WORN_LEAN_DEG[0]) / (WORN_LEAN_DEG[1] - WORN_LEAN_DEG[0]), 0.0, 1.0)
    back = u * u * (3.0 - 2.0 * u) * float(worn["crown"]["z"][-1]) * s_
    lift = float(worn["z"][0]) / c - abs(float(hat.local_points(np.array([0.0]), np.array([0.0]))[0, 2]))

    def place(t, az):
        """Points of the hat as it is worn: to the left, up and to the front of the middle of the head's top (mm)."""
        q = hat.local_points(np.asarray(t, float), np.radians(np.asarray(az, float)))
        ahead, along = q[..., 0] - back, np.abs(q[..., 2]) + lift
        return np.stack([q[..., 1], ahead * s_ - along * c, along * s_ + ahead * c], -1)
    fabric = place(*np.meshgrid(np.linspace(0.0, float(worn["wall"]), 60), np.arange(-90.0, 90.1, 5.0), indexing="ij")).reshape(-1, 3)
    d = np.asarray(e.get("dir", [np.sin(np.radians(turn)), 1.0, np.cos(np.radians(turn))]), float)
    d /= np.linalg.norm(d)
    low = float(worn["wall"]) - seam / float(y.get("round_mm", 3.6))
    T, A = np.meshgrid(np.linspace(min(float(at["round"]), low), low, 25),
                       np.linspace(abs(turn), max(abs(turn), 60.0), 9) if turn else [0.0], indexing="ij")
    base = place(T - 0.5, A)
    tip = base[..., 1] + long * d[1]
    ahead = (fabric[:, 2] > base[..., 2:] + 1.0) & (np.abs(fabric[:, 0] - base[..., :1]) < seam)
    over = np.maximum(np.where(ahead, fabric[:, 1], -np.inf).max(-1), base[..., 1])
    seen = (tip - over) / max(long * float(d[1]), 1e-6)
    if seen[0, 0] >= BEANIE_IN_SIGHT or not (seen >= BEANIE_IN_SIGHT).any():
        return at
    cost = np.where(seen >= BEANIE_IN_SIGHT, np.linalg.norm(base - base[0, 0], axis=-1), np.inf)
    k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return dict(at, round=round(float(T[k]), 1), az=round(float((np.sign(turn) or 1.0) * A[k]), 1))


def _cuts(worn, r0, z0, u):
    """The places in the outline of a hat (`worn`: see _hat_dome) where the line from a seam on the head (`r0`, `z0`) along `u`
    goes through it."""
    r, z = worn["r"] - r0, worn["z"] - z0
    side = r * u[1] - z * u[0]
    return [int(i) for i in np.flatnonzero((side[:-1] * side[1:] <= 0) & (r[:-1] * u[0] + z[:-1] * u[1] > 0))]


def _cut_at(worn, r0, z0, u, i):
    """One of those places: (how far it is on from point `i` of the outline to the next, its radius and its depth)."""
    r, z = worn["r"][i:i + 2], worn["z"][i:i + 2]
    side = (r - r0) * u[1] - (z - z0) * u[0]
    k = float(np.clip(side[0] / (side[0] - side[1]), 0.0, 1.0)) if side[0] != side[1] else 0.0
    return k, float(r[0] + k * (r[1] - r[0])), float(z[0] + k * (z[1] - z[0]))


def _pair_of(e):
    """What the two ears (horns, gills ...) of a pair have in common: they are one mirrored entry, or two called left and right."""
    import re
    return id(e) if e.get("mirror") else re.sub(r"_?(l|r|left|right|\d+)$", "", str(e["part"]).lower())


def _ears_on_hat(spec, hat, laid=None):
    """What stands on the head under a hat (`hat`: its part id; `laid`: on a toy that lies, see _lay_hat). Long ears come out
    through its crown; of short ones only two nubs did, so they are sewn on the hat instead, right where they would come
    out - as makers do it. A crest or a comb there is no room for on it (on a point, under a pompom, on a toy that lies) is
    left off."""
    import re
    from .coats import eye_items
    worn = laid or _hat_dome(spec, hat)
    if worn is None:
        return
    asm, parts, y = spec["assembly"], {q.get("id"): q for q in spec["parts"]}, spec.get("yarn", {})
    sees = {f.get("on") for f in eye_items(spec)}        # (a frog's eyes are on bumps: those are out in full, or on the hat)
    entry, head, crown, brim, top = (worn[k] for k in ("entry", "head", "crown", "brim", "wall"))
    oval = _oval_crown(worn, parts[hat], y) if laid is None else None
    ball = max((0.5 * float(f.get("size_mm") or 0.0) for f in spec.get("face", [])
                if f.get("on") == hat and f.get("type") == "pompom"), default=0.0)
    creased = _is_western(parts[hat])
    under, through, no_room = [], set(), []
    for e, r0, z0, u, long, seam, _ in _standing(spec, head["id"], crown, laid):
        # where a line from its seam along it comes out through the crown (or the cuff or the brim, over a bow or a flower)
        there = _toward(worn, oval, float(e["at"].get("az", 0.0)))
        th, rh, zh = there["t"], there["r"], there["z"]
        part, ear = parts.get(e["part"], {}), _called(e, parts.get(e["part"], {}), {"ear", "ears"})
        flat = seam > 0.0 and not long or e["part"] in sees
        cut = _cuts(there, r0, z0, u)
        out = [i for i in cut if flat or th[i] < top]
        if flat and not out and np.hypot(rh[-1] - r0, zh[-1] - z0) < 0.5 * seam:
            out = [len(th) - 2]                      # (the hat's edge lies across it)
        if e["part"] in sees and not out:
            near = np.hypot(rh - r0, zh - z0)        # (the hat runs beside its middle: that cuts the bump in two)
            out = [min(int(near.argmin()), len(th) - 2)] if near.min() < seam else []
        pair = _pair_of(e)
        # (all of its seam on the crown: half of an ear's rim over the cuff's edge was cut off by it)
        low = max(top + 0.5 - seam / float(y.get("round_mm", 3.6)), 0.5 * top)
        if e is entry or not out:
            if ear or flat or not any(np.hypot(rh[i] - r0, zh[i] - z0) < long for i in cut):
                through.add(pair)
            else:                                    # (a horn that came up through the brim or the cuff: right over that)
                under.append((e, pair, {"round": low}, 0.0, seam))
            continue
        i = out[-1]
        k, r, z = _cut_at(there, r0, z0, u, i)
        hidden = float(np.hypot(r - r0, z - z0))
        share = BEANIE_EAR_ROUND if part.get("dish") else BEANIE_EAR
        crest = not flat and not _called(e, part, BEANIE_ON_TOP)
        steep = abs(zh[i + 1] - zh[i]) > BEANIE_STEEP * abs(rh[i + 1] - rh[i])
        if crest and (laid is not None or r < 0.8 * ball or steep and r < max(2.0 * seam, BEANIE_POINT * crown["r"][-1])
                      or creased and long < BEANIE_CREASE * crown["r"][-1]):
            no_room.append(e)
            continue
        shows = None if flat else _out_of_hat(there, e, part, (r0, z0), *_seen_from_hat(e["at"], laid), y, laid)
        if e["part"] not in sees and (hidden <= share * long or not crest and long - hidden >= BEANIE_EAR_OUT * crown["r"][-1]
                                      and (shows is None or shows[0] >= BEANIE_EAR_SHOWS * (shows[0] + shows[1]))):
            through.add(pair)
        elif ear and long < BEANIE_EAR_LEAST * crown["r"][-1]:
            no_room.append(e)
            continue
        at = {"round": th[i] + k * (th[i + 1] - th[i]) + 0.5} if oval is None else _on_an_oval(
            oval, r, z, float(e["at"].get("az", 0.0)))
        own = _along_piece(e, part, y) if ball and not flat else None          # (the knob of an ossicone is wider than its seam)
        half = seam if flat else max(0.5 * seam, 0.0 if own is None else float(np.max(own[1])))
        beside = ball + half + BEANIE_NEAR
        if ball and not crest and r < beside:                                  # (beside the pompom, not in it)
            wide = int(np.argmax(rh >= min(beside, rh.max())))
            at["round"] = max(at["round"], float(np.interp(beside, rh[:wide + 1], th[:wide + 1])) + 0.5)
        at["round"] = float(np.clip(at["round"], 1.5, low))
        under.append((e, pair, at, 0.0 if crest or ear else long, seam))
    # (a comb goes with all its lobes)
    lobes = {q for q in BEANIE_ON_TIP for e in no_room if _called(e, parts.get(e["part"], {}), {q})}
    no_room += [e for e, *_ in _standing(spec, head["id"], crown, laid, lobes) if not any(e is q for q in no_room)]
    under = [q for q in under if not any(q[0] is e for e in no_room)]
    moved = [q for q in under if q[1] not in through]        # (both ears of a pair, or neither)
    for e, _, at, long, seam in moved:
        if laid is not None:
            _, _, side = laid["from_hat"](e["at"])
            e["at"] = dict(e["at"], az=round(float(np.degrees(np.arctan2(side[0], side @ laid["ahead"]))), 1))
        e["on"] = hat
        e["at"] = dict(e["at"], **{q: round(v, 1) for q, v in at.items()})
        if long and laid is None:
            e["at"] = _in_sight(worn, parts[hat], y, e, e["at"], long, seam)
    if moved:
        _put_on_first(spec, head["id"], [hat])
    _leave_off(spec, no_room)
    if brim is None or laid is not None:
        return
    # ears that hang from the side of the head come out from under a brim, not through it: they are sewn on lower
    stand = [e for e, *_ in _standing(spec, head["id"], crown)]
    low = float(np.interp(brim, worn["t"], worn["z"])) + BRIM_OVER_EAR
    down = np.arange(0.0, len(expand_rounds(head["rounds"]))) * (1.0 if crown["at"] == "start" else -1.0) * 0.25
    for e in asm:
        at = e.get("at") or {}
        if (e.get("on") == head["id"] and "ear" in re.split(r"[^a-z]+", str(e["part"]).lower())
                and isinstance(at.get("round"), (int, float)) and not any(e is q for q in stand)):
            n = next((at["round"] + q for q in down if crown["depth"](at["round"] + q) >= low), None)
            if n is not None and n != at["round"]:
                e["at"] = dict(at, round=round(float(n), 1))


def _put_on_first(spec, head, hat):
    """A hat (the ids of its parts) is put on the head before anything is sewn on it."""
    asm = spec["assembly"]
    first = [e for q in hat for e in asm if e.get("part") == q]
    rest = [e for e in asm if not any(e is q for q in first)]
    k = next((i for i, e in enumerate(rest) if e.get("part") == head), -1) + 1
    asm[:] = rest[:k] + first + rest[k:]


def _ears_on_board(spec, hat, laid=None):
    """What stands on the head under a graduation cap (see _ears_on_hat): the cap's board lies over the top of it. Long ears
    come out through that; ears that stand beside the cap are seen behind it, those that stand out to the side below it.
    The rest is sewn on the board, a bow and a flower toward a corner of it. A crest is left off."""
    from .coats import eye_items
    worn = laid or _hat_dome(spec, hat)
    if worn is None:
        return
    parts, y, wide = {q.get("id"): q for q in spec["parts"]}, spec.get("yarn", {}), float(worn["crown"]["r"][-1])
    board, sees = parts[f"{hat}_board"], {f.get("on") for f in eye_items(spec)}
    rh, zh = worn["r"], worn["z"]
    lid = float(zh[0]) - BOARD_THICK
    under, stays, gone = [], set(), []
    for e, r0, z0, u, long, seam, _ in _standing(spec, worn["head"]["id"], worn["crown"], laid):
        part, eye, pair = parts.get(e["part"], {}), e["part"] in sees, _pair_of(e)
        if e is worn["entry"]:
            continue
        covered = z0 < zh[-1] and r0 < np.interp(z0, zh, rh)
        below = (z0 - lid) / max(-u[1], 1e-6)                # so much of it is lower than the board (mm)
        if eye or not long and _called(e, part, BEANIE_ON_TOP):
            if not covered and np.hypot(rh - r0, zh - z0).min() > (seam if eye else 0.5 * seam):
                stays.add(pair)                              # (clear of the cap)
            under.append((e, pair, r0 + below * u[0] if eye else None))
        elif not _called(e, part, BEANIE_ON_TOP):
            gone += [e] if covered else []
        else:
            hidden = min((float(np.hypot(*(np.array(_cut_at(worn, r0, z0, u, i)[1:]) - [r0, z0])))
                          for i in _cuts(worn, r0, z0, u)), default=0.0)
            beside = not covered or hidden <= (BEANIE_EAR_ROUND if part.get("dish") else BEANIE_EAR) * long
            if (-u[1] < BOARD_UP and not _called(e, part, {"horn", "horns"})
                    or below <= BEANIE_EAR * long or long - below >= BEANIE_EAR_OUT * wide
                    or beside and not 0.0 < 1.0 - below / long < BOARD_SHOWS):
                stays.add(pair)
            under.append((e, pair, r0 + below * u[0]))
    moved = [q for q in under if q[1] not in stays]          # (both ears of a pair, or neither)
    for e, _, r in moved:
        az = float(e["at"].get("az", 0.0))
        if laid is not None:
            _, _, side = laid["from_hat"](e["at"])
            az = float(np.degrees(np.arctan2(side[0], side @ laid["ahead"])))
        e["on"] = board["id"]
        if r is None:
            e["at"] = _on_the_board(board, y, np.inf, 90.0 * (abs(az) > 22.5) * np.sign(az))
            continue
        e["at"] = _on_the_board(board, y, r, az)
        d, steep = np.asarray(e.get("dir", [0.0, 1.0, 0.0]), float), np.tan(np.radians(BOARD_LEAN))
        if np.hypot(d[0], d[2]) > max(d[1], 0.0) * steep:
            d = d * [1.0, 0.0, 1.0] * steep / np.hypot(d[0], d[2]) + [0.0, 1.0, 0.0]
            e["dir"] = [round(float(v), 2) for v in d]
        if e.get("sink"):
            e["sink"] = min(float(e["sink"]), 1.0)
    if moved:
        _put_on_first(spec, worn["head"]["id"], [hat, board["id"]])
    _leave_off(spec, gone)


def _bare_under_hat(spec, hat, laid=None):
    """Spikes, plates, ridges and leaves that a hat (`hat`: its part id; `laid`: on a toy that lies, see _lay_hat) lies on are
    left off, as makers do: their tips came out through it, behind and on top."""
    worn = laid or _hat_dome(spec, hat)
    if worn is None:
        return
    parts, y, crown = {q.get("id"): q for q in spec["parts"]}, spec.get("yarn", {}), worn["crown"]
    oval, gone = _oval_crown(worn, parts[hat], y) if laid is None else None, []
    for e in spec["assembly"]:
        at, part = e.get("at") or {}, parts.get(e.get("part"), {})
        if (e.get("on") != worn["head"]["id"] or not _called(e, part, BEANIE_COVERS)
                or _called(e, part, BEANIE_ON_TOP | BEANIE_ON_TIP) or not isinstance(at.get("round"), (int, float))):
            continue
        seat = (crown["wide"](at["round"]), crown["depth"](at["round"])) if laid is None else laid["from_hat"](at)[:2]
        shows = _out_of_hat(_toward(worn, oval, float(at.get("az", 0.0))), e, part, seat, *_seen_from_hat(at, laid), y, laid)
        if shows and (shows[1] > BEANIE_TOUCH or min(shows[0], shows[2]) > BEANIE_TOUCH or shows[3] < BEANIE_NEAR):
            gone.append(e)
    _leave_off(spec, gone)


HAIR_OUT = 0.1            # hair a hat lies on comes out from under it: knotted so many rounds below its edge ...
HAIR_SEEN = 10.0          # ... over the eyes, or down between them where it would be shorter there than this (mm) ...
HAIR_LEAST = 5.0          # ... and at least so long
HAIR_WIDE = 7.0           # a lock that ran up over the head comes out this far (mm) to either side of its line
HAIR_BEHIND = 0.3         # hair of which this share is behind the hat stays there: what the hat lies on is left off
HAIR_HANGS = 0.3          # strands that stick up more than this (`droop`) are a tuft: under a hat there is none


def _hair_under_hat(spec, hat, laid=None):
    """Strands knotted to a head where a hat (`hat`: its part id; `laid`: on a toy that lies, see _lay_hat) lies on it, a
    fringe, a forelock or a mane, come out from under its edge as hair does (they lay over it, and through it)."""
    from .coats import _on_face, eye_items
    worn = laid or _hat_dome(spec, hat)
    hair = [f for f in spec.get("face", []) if worn and f.get("type") == "fringe" and f.get("on") == worn["head"]["id"]]
    if not hair:
        return
    crown, h, n = worn["crown"], float(spec.get("yarn", {}).get("round_mm", 3.6)), len(expand_rounds(worn["head"]["rounds"]))
    rows = np.arange(1.0, n + 0.01, 0.05)
    eyes = [(r, a, 0.5 * float(np.max(f.get("size_mm") or f.get("width_mm") or EYE_MM)))
            for f in eye_items(spec) for on, r, a in [_on_face(spec, f)] if on == worn["head"]["id"]]
    if laid is None:
        deep = np.array([crown["depth"](q) for q in rows])
        low, wide = (float(np.interp(worn["edge"], worn["t"], worn[k])) for k in ("z", "r"))
        back, around = _hat_lean(worn["entry"])[1], crown["wide"]
        eyes = [(crown["depth"](r), a, half) for r, a, half in eyes]

        def edge(az, _=None):
            """The round just below the hat's edge, on this side of the head."""
            want = low - back * wide * np.cos(np.radians(az)) + HAIR_OUT * h
            return float(rows[int(np.argmin(np.abs(deep - want)))])

        def depth(r, _):
            return crown["depth"](r)

        def covered(line):
            return np.array([crown["depth"](r) < crown["depth"](edge(a)) for r, a in line])
    else:
        point, middle, up = laid["point"], laid["middle"], laid["up"]
        R = float(np.interp(worn["edge"], worn["t"], worn["r"])) + h

        def around(r):
            return float(np.hypot(*point(r, 0.0)[:2]))

        def edge(az, ahead=True):
            """The round just below the hat's edge, in front of it or behind it."""
            q = point(rows, abs(az)) - middle
            there = (q[:, 2] > 0.0) == ahead
            return float(rows[int(np.argmin(np.abs(q @ up + HAIR_OUT * h) + 1e3 * ~there))])

        def depth(r, az):
            return -float(point(r, abs(az))[1])

        def covered(line):
            q = point(line[:, 0], np.abs(line[:, 1])) - middle
            above = q @ up
            return (above > -HAIR_OUT * h) & (np.linalg.norm(q - above[:, None] * up, axis=1) < R)
        eyes = [(depth(r, a), float(np.degrees(point(r, a)[0] / around(edge(0.0)))), half) for r, a, half in eyes]
    for f in hair:
        q = np.array([p[:2] for p in f["points"]], float)
        s_ = np.linspace(0.0, len(q) - 1.0, 12 * (len(q) - 1) + 1)
        line = np.stack([np.interp(s_, np.arange(len(q)), q[:, k]) for k in (0, 1)], 1)
        under = covered(line)
        if not under.any():
            continue
        if float(f.get("droop", 0.6)) < HAIR_HANGS:
            spec["face"].remove(f)
            continue
        free = line[~under]
        if len(free) >= HAIR_BEHIND * len(line):
            f["count"] = max(3, int(round(float(f.get("count", 12)) * len(free) / len(line))))
            f["points"] = [[round(float(r), 2), round(float(a), 1)] for r, a in free[np.linspace(0, len(free) - 1, len(q)).astype(int)]]
            continue
        # (from the edge of the hat down to the eyes, or between them where that is not long enough to be seen)
        mid, long = line[len(line) // 2], float(f.get("length_mm", 20.0))
        ahead = abs(mid[1]) < 60.0 and (laid is None or bool(laid["point"](*line[0])[2] > laid["middle"][2]))
        az, start = line[[0, len(line) // 2, -1], 1], depth(edge(mid[1], ahead), mid[1])
        deg = np.degrees(1.0 / max(around(edge(mid[1], ahead)), 1.0))
        if np.ptp(az) < 2.0:
            az = mid[1] + np.array([-1.0, 0.0, 1.0]) * HAIR_WIDE * deg
        if ahead and eyes:
            room, between = min(z - half for z, _, half in eyes) - start, min(abs(a) - (half + 1.5) * deg for _, a, half in eyes)
            if room < min(long, HAIR_SEEN) and between > 5.0:
                az, room = np.clip(az, -between, between), min(z + half for z, _, half in eyes) - start
            long = min(long, room)
        points = [[round(edge(a, ahead), 2), round(float(a), 1)] for a in az]
        same = next((g for g in hair if g is not f and g["points"] == points), None)
        if same is not None:                        # rows one below the other come out as one, and as full
            same["count"] = int(same.get("count", 12)) + int(f.get("count", 12))
            spec["face"].remove(f)
            continue
        f.update(points=points, length_mm=round(max(long, HAIR_LEAST), 1), droop=max(float(f.get("droop", 0.6)), 0.8))


def beanie_worn(spec, entry, front, back=None):
    """How a beanie must be made and put on to come down `front` mm at the forehead and `back` mm at the nape
    (both straight down from the hat's top; `back` None: a level hat): {"max": the stitches its edge needs to go
    round the head THERE (a hat narrower than the head under its edge stops on the skull's shoulders and hovers
    over the crown), "depth": from its top to its edge along its own axis, "dir": that axis (start -> opening;
    None when level), "tilt": degrees}. The head is its rounds as built (a body of revolution about its own
    axis); the hat's axis goes through the head's middle. None: no head to fit."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    head = parts.get((entry or {}).get("on", "head"))
    if head is None or "rounds" not in head:
        return None
    y = spec.get("yarn", {})
    h, w = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
    try:
        from .piece import PieceDef
        pd = PieceDef("head", {k: v for k, v in head.items() if k in ("rounds", "end", "stuff")}, y)
        tt = np.linspace(0.0, float(pd.N), 4 * int(pd.N) + 1)
        z = np.abs(np.asarray(pd.z_t(tt), float) - float(pd.z_t(0.0)))
        r = np.asarray(pd.r_t(tt), float)
    except Exception:  # noqa: BLE001 - the counts' own profile
        from .rounds import counts
        z = np.asarray(body_profile(head["rounds"], h, w), float)
        r = np.asarray(counts(head["rounds"]), float) * w / (2 * np.pi)
    k = int(np.argmax(r))
    z, r = z[:k + 1], r[:k + 1]                      # (crown to the widest round: a hat ends on it or above)
    if len(z) < 3 or z[-1] <= 0:
        return None
    yc, rmax = float(z[-1]), float(r[-1])

    def rad(depth):
        return float(np.interp(min(max(depth, 0.0), yc), z, r)) if depth <= yc else rmax
    yf = max(float(front) - BEANIE_CLEAR_MM, 1.0)
    yb = yf if back is None else max(float(back) - BEANIE_CLEAR_MM, 1.0)
    rf, rb = rad(yf), rad(yb)
    th = float(np.arctan2(yb - yf, rf + rb))         # (the nape's edge lower than the forehead's: leans back)
    if abs(np.degrees(th)) < BEANIE_TILT_MIN:
        th, yb = 0.0, yf
    c_, s_ = float(np.cos(th)), float(np.sin(th))
    # (toy frame: y up, z to the front; the axis d = [0, -cos, +sin] opens down and forward for a hat worn back)
    t_plane = rf * s_ - (yc - yf) * c_               # the edge's plane along d from the head's middle
    support = float(np.max((yc - z) * c_ + r * abs(s_)))   # the skull's top along the axis
    depth = support + t_plane + BEANIE_CLEAR_MM
    r_edge = rmax if t_plane >= 0 else rad(yc + t_plane)
    need = int(np.ceil(2 * np.pi * (r_edge + BEANIE_CLEAR_MM) / w / 6.0 - 1e-6)) * 6
    return {"max": max(36, need), "depth": float(depth), "tilt": round(float(np.degrees(th)), 1),
            "dir": None if th == 0.0 else [0.0, round(-c_, 4), round(s_, 4)], "r": r, "z": z}


def beanie_fit_rounds(worn, M, depth, yarn, cuff=2, fold=False):
    """A beanie's rounds for the head it is worn on (`worn`: beanie_worn): the narrowest hat that lies on the
    skull. Its rounds go straight on wherever that does not lift it; where a round of its crown would stop on the
    head before its top has come down to the fabric's clearance over the skull's, the nearest straight round at or
    above it grows by 6 (up to `M`). It is as many rounds tall as `depth` asks (mm, its top to its edge along its
    own axis), and its ribbed edge (`cuff` rounds, twice that when folded) goes round the head where it ends."""
    from .library import counts_to_steps
    h, w = float(yarn.get("round_mm", 3.6)), float(yarn.get("stitch_mm", 4.0))
    M = _mult(M, 6, 36)
    r, zs = (np.asarray(worn[k_], float) for k_ in ("r", "z"))

    n_cuff = int(cuff or 0)

    def shape(cc):
        # the hat AS BUILT (it keeps the shape its rounds make): radius and depth below its top along its rounds,
        # down to its (folded) edge
        from .piece import PieceDef
        st_ = counts_to_steps(cc) + ([f"rib {cc[-1]} x{n_cuff}"] if n_cuff else [])
        pd = PieceDef("hat", {"rounds": st_, "end": "open", "stuff": "none", "_worn": True}, yarn)
        tt = np.linspace(0.0, float(pd.N), 4 * int(pd.N) + 1)
        return np.asarray(pd.r_t(tt), float), np.abs(np.asarray(pd.z_t(tt), float) - float(pd.z_t(0.0)))

    def tall(cc):                                  # its height, its top to its edge
        return float(shape(cc)[1][-1])

    th = float(np.radians(worn.get("tilt") or 0.0))
    c_, s_ = float(np.cos(th)), float(np.sin(th))
    yc = float(zs[-1])
    support = float(np.max((yc - zs) * c_ + r * abs(s_)))      # the skull's top along the hat's axis

    ROUND_AT = [(float(np.cos(q)), float(np.sin(q))) for q in np.radians(np.arange(0.0, 181.0, 30.0))]

    def blocked(cc):
        # the round of its crown (the upper 65 % of its rounds, which the build rests on the head) that keeps it
        # from lying flush: pulled down its axis (through the head's middle, leaning `tilt`) until its top is the
        # fabric's clearance over the skull's, the rounds with less room than that. Its rounds, all the way
        # round, against the head's outline (a body of revolution). Empty: it lies on the crown.
        rt, zt = shape(cc)
        n_ = max(2, int(round(0.65 * len(rt))))
        S = support + BEANIE_CLEAR_MM + BEANIE_HOVER_MM
        out = []
        for i in range(1, n_):
            for cf, sf in ROUND_AT:                          # (round the hat: front, sides, nape)
                u = float(np.hypot((zt[i] - S) * s_ + cf * rt[i] * c_, sf * rt[i]))   # off the head's axis
                v = yc + (zt[i] - S) * c_ - cf * rt[i] * s_                           # below the crown
                if (v >= 0 and u < float(np.interp(min(v, yc), zs, r))) or \
                        float(np.sqrt(((u - r) ** 2 + (v - zs) ** 2).min())) < BEANIE_CLEAR_MM:
                    k_ = int(np.ceil(i / 4.0 - 1e-9))
                    if k_ not in out:
                        out.append(k_)
        return out

    def fits(cc):
        # its ribbed edge goes round the head where it ends, stretched by BEANIE_STRETCH at most (a smaller one
        # rides up: a cap on the crown, shorter than its rounds)
        z_edge = min(tall(cc), yc)
        return cc[-1] * BEANIE_STRETCH >= 2 * np.pi * (float(np.interp(z_edge, zs, r)) + BEANIE_CLEAR_MM) / w

    def widen(cc, k):
        # one more round of increases at or above round k (1-based): the nearest straight round there grows by 6,
        # and every round after it with it (never over M, never more than 6 a round). None: no room left.
        for j in range(min(k, len(cc)) - 1, 0, -1):
            if cc[j] == cc[j - 1] and cc[j] < M:
                return cc[:j] + [min(M, q + 6) for q in cc[j:]]
        return None
    c = [6, 12, 18]
    for _ in range(400):
        # (the narrowest hat that lies on the crown: straight on wherever that does not lift it)
        wide = next((q for q in (widen(c, k) for k in blocked(c)) if q is not None), None)
        if wide is not None:
            c = wide
        elif tall(c) < depth - 0.5 * h and len(c) < 60:
            c = c + [c[-1]]
        elif c[-1] < M and not fits(c):
            c = widen(c, len(c)) or c + [min(M, c[-1] + 6)]
        else:
            break
    steps = counts_to_steps(c)
    if n_cuff > 0:
        steps = steps + [f"rib {c[-1]} x{n_cuff * (2 if fold else 1)}"]
    return steps


def skirt_rounds(waist=36, hem=72, ruffle=True, min_rel=1.45, even=1, bell=False):
    """A full flaring bell/pinafore skirt (`around: true`): one snug round at the waist, then +6 every other round
    (at a DK gauge the fabric then stands ~33 degrees off the body: an A-line bell that falls; +6 every round lies
    almost flat - a tutu disc - and +12 a round only ruffles), a straight round, then the hem: a round of shells (5 dc in one stitch, skip, sc)
    makes the thick ruffle. Hem at least 1.45 x the waist."""
    w = _mult(waist, 6, 24)
    if min_rel >= 1.45:
        h = max(_mult(int(round(min_rel * w)), 6, w + 24), _mult(hem, 6, 54))
    else:
        h = max(_mult(int(round(min_rel * w)), 6, w + 12), _mult(hem, 6, w + 12))
    steps = [f"ring {w}", "even 1", f"inc 6 to {h} every 2"]
    k = (h - w) // 6
    if bell and k >= 2:
        # a soft bell: the first half of the flare in consecutive rounds (the skirt stands out from the waist),
        # the rest every other round, then it falls straight - all the flare spread evenly is a stiff cone
        k1 = (k + 1) // 2
        steps = [f"ring {w}", "even 1", f"inc 6 to {w + 6 * k1}"]
        if k > k1:
            steps.append(f"inc 6 to {h} every 2")
    steps.append(f"even {max(1, int(even))}")
    if ruffle:
        steps.append("shells 5 every 4")
    return steps


def _skirt_without_a_waist(p, spec):
    """Fit a skirt to a toy that has no waist, or a low one. On an upright toy worked in one piece it hangs round it right under
    its face, as full as still ends over the table; on an animal that stands on four legs it goes round the middle, towards the
    tail. False: the usual skirt fits the toy, or the spec says how it is worked or where it goes."""
    entry = next((e for e in spec.get("assembly", []) if e.get("part") == p["id"]), {})
    parent = next((q for q in spec.get("parts", []) if q.get("id") == entry.get("on")), {})
    if "rounds" in p or "rounds" not in parent or "dir" in entry or \
            isinstance((entry.get("at") or {}).get("round"), (int, float)):
        return False
    placed = _skirt_place(p, entry, spec, parent)
    if placed is None:
        return False
    p["rounds"], keys = placed
    p.setdefault("end", "open")
    p.setdefault("stuff", "none")
    entry.update(keys, at=dict(entry.get("at") or {}, **keys["at"]))
    _behind_what_is_held(spec, entry)
    return True


def _behind_what_is_held(spec, entry):
    """Put a skirt on before what is sewn on over it (its `under`): a heart the toy holds before its tummy is, too, and so is a
    turtle's shell."""
    under = list(entry.get("under") or ())
    shells = [q["id"] for _, q in _sewn_on_piece(spec, entry["on"]) if "shell" in str(q["id"]).lower()]
    under += [i for i in _held(spec, entry["on"]) + shells if i not in under]
    if under:
        entry["under"] = under
        _put_on_before(spec["assembly"], entry)


def _skirt_place(p, entry, spec, parent):
    """(the rounds of a skirt, its entry keys) on a toy without a waist: _skirt_without_a_waist. None: it has one."""
    from .rounds import counts
    _shows(p, entry, spec, "body")
    info, cb = _host_info(spec, entry), counts(parent["rounds"])

    def fits(rnd, room):
        # (the ring lies on the body, or on the sweater that is put on before it)
        c = cb[int(np.clip(round(rnd), 1, len(cb))) - 1]
        return _short_skirt(p, max(24, 6 * int((c + (RING_OVER if p.get("over") else RING_ON)) / 6.0 + 0.4)), room / info["rh"],
                            bool(_held(spec, entry["on"])))
    if info["horizontal"]:
        down = [e for e, _ in _sewn_on_piece(spec, entry["on"]) if (e.get("dir") or [0, 0, 0])[1] < -SKIRT_LEG]
        if sum(1 + bool(e.get("mirror")) for e in down) < 4:
            raise ValueError(f"part {p['id']}: a {p['preset']} needs a waist (this toy lies on its belly)")
        R = 0.5 * (min(e["at"]["round"] for e in down) + max(e["at"]["round"] for e in down))
        axis = next(e for e in spec["assembly"] if e["part"] == entry["on"]).get("axis", [0, 0, 1])
        toward = -float(np.sign(axis[2]))                                        # (to the tail, wherever the body is worked from)
        return fits(R, SKIRT_ROUND_A_BELLY * info["rh"]), {"at": {"round": round(R, 1)}, "dir": [0, 0, toward]}
    ball, body = _ball_garment(spec, entry, cb), _standing_body(spec, info)
    if body is None or ball is None and _skirt_legs(spec, parent, entry["on"]) is not None:
        return None
    if ball is None:
        # (sitting on the table: a skirt too long for the body is worked shorter, as full as it finds room from higher up)
        usual = skirt_rounds(int(p.get("waist", 36)), int(p.get("hem", 54)))
        waist = skirt_waist_round(parent["rounds"], usual, spec.get("yarn", {}), float(p.get("waist_frac", 0.52)))
        if p["preset"] == "pinafore" or SKIRT_FALL * info["rh"] * len(counts(usual)) <= body["at"](waist):
            return None
        fitted = [(high, fits(body["round"](high), high - GARMENT_HEM)) for high in np.linspace(*SKIRT_HIGH, 5) * body["tall"]]
        fitted = [(max(counts(steps)) / counts(steps)[0], -high, steps) for high, steps in fitted if steps is not None]
        if not fitted:
            return None
        _, high, steps = max(fitted, key=lambda q: q[:2])
        return steps, {"at": {"round": round(body["round"](-high), 1)}, "dir": [0, -1, 0]}
    # (it stands out in front: it begins under the whole of a muzzle)
    top = min(body["at"](ball["front"]), _low_face(spec, entry["on"], body["at"], info["sw"], hangs=1.0) - GARMENT_EDGE * info["sw"])
    # (over a sweater it starts a little lower, where there is room: the neckline shows)
    for lower in (SKIRT_UNDER_NECK, 0.0) if p.get("over") else (0.0,):
        R = body["round"](top - lower * info["rh"])
        steps = fits(R, body["at"](R) - GARMENT_SAG * BALL_SAG * body["tall"] - GARMENT_HEM)
        if steps is not None:
            over = [q["id"] for e, q in _sewn_on_piece(spec, entry["on"]) if q["id"] in ball["under"]
                    and any(k in q["id"].lower() for k in ARMS + SNOUTS)]
            return steps, {"at": {"round": round(R, 1)}, "dir": [0, -1, 0], **({"under": over} if over else {})}
    raise ValueError(f"part {p['id']}: a {p['preset']} has no room under the face of {parent['id']}")


def _short_skirt(p, waist, room, straight=False):
    """The fullest skirt from a ring of `waist` stitches that falls no lower than `room` rounds, or a `straight` one, behind a
    heart the toy holds before its tummy. None: there is not even room for a ruffle."""
    from .rounds import counts
    # (six stitches more in every second round fall in a bell; in every round they would stand out flat)
    full = () if straight else ((4, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 0))
    for more, every, even in (*full, (1, 1, 2), (1, 1, 1), (0, 1, 1)):
        flare = [f"inc 6 to {waist + 6 * more}" + (f" every {every}" if every > 1 else "")] + ["even 1"] * even if more else []
        steps = [f"ring {waist}"] + ["even 1"] * even + flare + (["shells 5 every 4"] if p.get("ruffle", True) else [])
        if waist + 6 * more <= max(int(p.get("hem", 10 ** 6)), waist + 12) and SKIRT_FALL * len(counts(steps)) <= room:
            return steps
    return None


def bow_rounds(M=24, loop=1, knot=8):
    """A puffy crocheted bow worked as ONE closed tube in rounds: a magic ring, increases to M (the rounded outer
    end of the first loop), `loop` straight rounds, then decreases by 6 a round down to the `knot` count (the
    loop tapers into the pinched middle), and the mirror image: increases back to M, `loop` straight rounds,
    decreases and close. Stuffed lightly and pressed a little flat front to back, then yarn wrapped tightly round
    the narrowest round: two plump loops, widest at their outer ends, either side of a small knot (a bow tie seen
    from the front, a chubby bow - not a fin - from the side)."""
    M = _mult(M, 6, 18)
    knot = max(6, min(int(knot), M - 12))
    up = list(range(6, M + 1, 6))
    down = [c for c in reversed(up[:-1]) if c > knot] + [knot]
    back = [c for c in up if c > knot]
    seq = up + [M] * max(0, int(loop)) + down + back + [M] * max(0, int(loop)) + list(reversed(up[:-1]))
    return ["mr 6"] + [str(n) for n in seq[1:]]


def body_profile(rounds, round_mm=3.6, stitch_mm=4.0):
    """Heights (mm, from the magic ring) of the ends of each round of a piece worked in rounds, from its counts:
    each round climbs round_mm along the fabric, the radius changing by the count change."""
    from .rounds import counts
    c = counts(rounds)
    r = [n * stitch_mm / (2 * np.pi) for n in c]
    z = [0.0]
    for i in range(1, len(c)):
        dr = r[i] - r[i - 1]
        z.append(z[-1] + float(np.sqrt(max(round_mm ** 2 - dr * dr, 0.15 * round_mm ** 2))))
    return z


def skirt_waist_round(parent_rounds, skirt_steps, yarn, frac=0.52):
    """The body round a bell skirt's chain ring goes round when the spec does not say: about half way up the body
    (`waist_frac`, default 0.52 of its height), raised if the skirt (its rounds fall ~0.84 round_mm each at its
    33 degree flare) would otherwise reach below the body's bottom and swallow standing legs; never above 0.7."""
    from .rounds import counts
    h, w = float(yarn.get("round_mm", 3.6)), float(yarn.get("stitch_mm", 4.0))
    z = body_profile(parent_rounds, h, w)
    H = z[-1] or 1.0
    drop = 0.84 * h * (len(counts(skirt_steps)) if skirt_steps else 0)
    want = max(float(frac) * H, min(drop + 0.5 * h, 0.7 * H))
    k = int(np.argmin([abs(v - want) for v in z]))
    return max(2, k + 1)


def _hem_that_fits(p, entry, par, spec, waist, hem):
    """The widest hem (stitches, `hem` at the most) of a skirt that ends over the table when the toy sits: on a short body a full
    one reached far below it, and the toy stood on its skirt."""
    from .rounds import counts
    if _skirt_legs(spec, par, entry.get("on")) is not None:
        return hem                                                                      # (it stands: the skirt hangs over its legs)
    y = spec.get("yarn", {})
    rh = float(y.get("round_mm", 3.6))
    z = body_profile(par["rounds"], rh, float(y.get("stitch_mm", 4.0)))
    at = (entry.get("at") or {}).get("round")
    while hem > waist + 12:
        steps = skirt_rounds(waist, hem, bool(p.get("ruffle", True)))
        R = at if isinstance(at, (int, float)) else skirt_waist_round(par["rounds"], steps, y, float(p.get("waist_frac", 0.52)))
        if SKIRT_FALL * rh * len(counts(steps)) <= z[min(max(int(R), 1), len(z)) - 1]:
            break
        hem -= 6
    return hem


SKIRT_FALL = 0.84            # each round of a full skirt falls by so much of its height
SKIRT_HIGH = (0.52, 0.72)    # a sitting toy wears it so far up its body: the usual one, one too long for it as high as this
SKIRT_LEG = 0.6              # an animal in a skirt stands on legs that point down at least so much,
SKIRT_ROUND_A_BELLY = 6.0    # ... and it falls no more than so many rounds towards the tail
RING_ON, RING_OVER = 3, 5    # its ring has so many stitches more than the round of the body it lies on, bare or in a sweater
SKIRT_UNDER_NECK = 3.0       # a skirt over the sweater of a toy in one piece starts so many rounds under its neckline
BALL_NECK_GAP = 1.0          # a band round a toy in one piece lies this far (mm) under its face
BALL_NAPE = 0.76             # ... and this far up the body behind,
BALL_SLOPE = (6.0, 26.0)     # ... rising no steeper than this on the way there (degrees)
BALL_MUZZLE = 0.5            # a muzzle hangs this much of its half height down over it
BALL_CHARM = 0.8             # its charm is that of a body so much smaller
BALL_SAG = 0.1               # the built toy sinks by this much of its height into its base
BALL_BAND_H = 1.3            # a round of the band stands so much of a round high there
RIB_HIGH = 1.4               # ... a ribbed one
BALL_BEAD = ["mr 6", "even 1"]          # the bell of a toy whose chin is almost on the table
CHIN_TOUCH = 1.5         # a bell under the chin of a toy that lies may come so near (mm) its mouth and its paws
BALL_SIDE_AZ, LOAF_SIDE_AZ = 50, 75     # a flat charm with no room to hang is sewn on the band this far round
LOAF_NECK = 0.72             # a lying one has its neck this far along the body, or this many rounds behind its ears
LOAF_EARS = 1.5
LOAF_DISH = 1.5              # ... (the back of a hollow one, open to the front, bulges so many rounds more)
LOAF_SIDE = 0.7              # ... and its sides this much of its width above the table
SNOUTS = ("muzzle", "snout", "beak", "nose", "mouth")


def _seam_half(q, w):
    """Half the height (mm) of a piece worked in rounds where it is sewn on; of an oval one, across its chain."""
    from .rounds import counts
    first = str(q["rounds"][0]).split()
    chain = int(first[1]) if first[0] == "ch" and len(first) > 1 and first[1].isdigit() else 0
    return (max(counts(q["rounds"])) - 2 * chain) * w / (2 * np.pi)


def _sewn_on_piece(spec, on):
    """The entries of what is sewn on piece `on` at a round of it, with their parts worked in rounds."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    for e in spec.get("assembly", []):
        q = parts.get(e.get("part"), {})
        if (e.get("on") == on and "rounds" in q and not e.get("around") and not e.get("wear")
                and isinstance((e.get("at") or {}).get("round"), (int, float))):
            yield e, q


def _low_face(spec, on, height, w, hangs=BALL_MUZZLE):
    """How high up (mm) the face on piece `on` ends: the lowest of its eyes, mouth, cheeks, and the lower half of a muzzle
    sewn on there, which hangs down over what is under it (`hangs`: counted as so much of its half height). None: it has no
    face. `height(round)`: of a round of the piece."""
    low = []
    for f in spec.get("face", []):
        name = _face_name(f)
        if f.get("on") != on or not any(k in name for k in ("eye",) + FACE_BELOW_EYES):
            continue
        rnd, size = (f.get("at") or {}).get("round"), f.get("height_mm") or f.get("white_mm") or f.get("size_mm") or 0.0
        low += [height(float(q[0])) - BALL_NECK_GAP for q in f.get("points") or []]
        if isinstance(rnd, (int, float)):
            low.append(height(float(rnd)) - 0.5 * float(size[-1] if isinstance(size, (list, tuple)) else size)
                       - BALL_NECK_GAP)
    for e, q in _sewn_on_piece(spec, on):
        if any(k in str(e["part"]).lower() for k in SNOUTS) and abs(float(e["at"].get("az", 0.0))) <= 55:
            low.append(height(float(e["at"]["round"])) - hangs * _seam_half(q, w))
    return min(low, default=None)


def _low_smile(spec, on, height, w):
    """How high up (mm) the smile embroidered on a muzzle that is sewn on piece `on` is. None: there is none. `height(round)`:
    of a round of the piece."""
    from .rounds import counts
    low = []
    for e, q in _sewn_on_piece(spec, on):
        ns, first = counts(q["rounds"]), str(q["rounds"][0]).split()
        chain = 2 * int(first[1]) if first[0] == "ch" and len(first) > 1 and first[1].isdigit() else 0
        for f in spec.get("face", []):
            if f.get("on") == e["part"] and any(k in _face_name(f) for k in ("mouth", "smile")):
                low += [height(float(e["at"]["round"])) + float(np.cos(np.radians(a))) * w / (2 * np.pi)
                        * (ns[int(np.clip(round(float(r)), 1, len(ns))) - 1] - chain) for r, a in
                        (x[:2] for x in f.get("points") or [])]
    return min(low, default=None)


def _ball_neck(spec, entry, rows):
    """Where a neckband of `rows` rounds lies on a toy worked in one piece, head and body in one ball, which has no neck. An
    upright one wears it right under its face and up to the nape behind; a lying one (a loaf) just behind its ears.
    {"at", "dir", "rows", "ring": the stitches round the body there, "top": how high (mm) an upright one's upper edge is in
    front, "over": how far it comes up over the face, "smile": how high the smile on a muzzle is, or None, "room": how high
    its lower edge is above the table there, "below": (the round just under that edge, its height) so many degrees round
    from the front, "chin": the round of a lying one under its mouth, "under": what is sewn on after it, over it}. None: the
    piece it is on has a neck, or no face."""
    info = _host_info(spec, entry, default_on="body")
    on, h, w, asm = info["on"], info["rh"], info["sw"], spec.get("assembly", [])
    root = next((e for e in asm if "on" not in e), {})
    if root.get("part") != on or _wears_head(spec, on):
        return None
    if info["horizontal"]:
        hollow = {q.get("id") for q in spec.get("parts", []) if q.get("dish")}
        ears = [float(e["at"]["round"]) - LOAF_DISH * (e["part"] in hollow) for e in asm if e.get("on") == on
                and "ear" in str(e["part"]).lower() and isinstance((e.get("at") or {}).get("round"), (int, float))]
        if float((root.get("axis") or [0, 1, 0])[2]) <= 0 or not ears:
            return None
        rnd = round(min(min(ears) - LOAF_EARS, LOAF_NECK * info["N"] + 1), 1)
        face = _low_face(spec, on, lambda q: q * h, w)
        return {"at": {"round": rnd}, "dir": [0, 0, -1], "ring": info["cp"][int(rnd) - 1] + 2, "room": 0.0,
                "rows": rows, "over": 0.0, "smile": None,
                "below": lambda az: (rnd - rows + 1.0, LOAF_SIDE * info["R_max"]),
                "chin": None if face is None else round(max(rnd + 1.0, min(rnd + 4.5, face / h - 0.7)), 1),
                "under": [q["id"] for e, q in _sewn_on_piece(spec, on)
                          if abs(e["at"]["round"] - rnd + 0.5 * rows) < 0.5 * rows + 0.8 * _seam_half(q, w) / h
                          and "ear" not in str(e["part"]).lower()]}
    body = _standing_body(spec, info)
    face = None if body is None else _low_face(spec, on, body["at"], w)
    if face is None:
        return None
    wide, top = body["wide"], max(face, rows * h)
    nape = max(BALL_NAPE * body["tall"], top)
    deep = info["deep"]                                            # (a slice of toast is no ball: thin front to back)
    deg = float(np.clip(np.degrees(np.arctan((nape - top) / (deep * (wide(top) + wide(nape))))), *BALL_SLOPE))
    rise = deep * float(np.tan(np.radians(deg)))
    mid = top + rise * wide(top)

    def edge(az):
        # how high the band's upper edge is there: where its plane cuts the body
        y = mid
        for _ in range(30):
            y = 0.5 * y + 0.5 * (mid - rise * wide(y) * float(np.cos(np.radians(az))))
        return y
    az = np.arange(0.0, 361.0, 5.0)
    y = np.array([edge(a) for a in az])
    r = np.array([wide(q) for q in y]) + BEANIE_CLEAR_MM
    X = np.stack([r * np.sin(np.radians(az)), y, r * np.cos(np.radians(az))], axis=1)
    under = []
    for e, q in _sewn_on_piece(spec, on):
        up = body["at"](e["at"]["round"]) - edge(float(e["at"].get("az", 0.0))) + 0.5 * rows * h
        if not _is_patch(e) and abs(up) < 0.5 * rows * h + 0.8 * _seam_half(q, w):
            under.append(q["id"])
    sag, smile = BALL_SAG * body["tall"], _low_smile(spec, on, body["at"], w)
    return {"at": {"round": round(body["round"](mid), 1)}, "chin": None, "under": under, "top": top,
            "rows": rows, "over": top - face, "smile": None if smile is None else smile - sag,
            "room": max(0.0, top - rows * h - sag),
            "below": lambda a: (round(body["round"](edge(a) - (rows - 1) * h), 1), max(0.0, edge(a) - rows * h - sag)),
            "dir": [0.0, -round(float(np.cos(np.radians(deg))), 3), -round(float(np.sin(np.radians(deg))), 3)],
            "ring": int(round(float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()) / w))}


def _ball_charm(q, ball, band, on, rows, spec):
    """The entry of a charm on such a band, which lies close to the table: a bell in front, as high as it needs to be to
    clear it, a bead or a little way round to the side if it would hide the smile; a flat charm hangs in front where there is
    room, else it is sewn flat on the band, a tag in front, a heart, or any charm where a muzzle hangs down over the band, a
    little way round to the side. A lying toy has its bell under its chin and a flat charm at its side."""
    y = spec.get("yarn", {})
    h, w, room = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0)), ball["room"]
    lies, hidden = ball["chin"] is not None, any(k in u.lower() for u in ball["under"] for k in SNOUTS)
    if q.get("motif"):
        if not lies and room > CHARM_REACH * w / 4.0:
            return charm_entry(q, band, rows)
        small = not lies and q["motif"]["kind"] == "circle"
        if small:
            q["motif"]["rounds"] = 1
            q.pop("colours", None)
        return {"part": q["id"], "on": band, "applique": True, "lift": 1.0,
                "at": {"round": 0.5 * rows + 0.3, "az": LOAF_SIDE_AZ if lies else 0 if small and not hidden else BALL_SIDE_AZ}}
    if lies:
        info, d = _host_info(spec, {"on": on}), np.array([0.0, -0.3, 1.0])

        def under(half):
            return _under_chin(spec, info, ball["chin"], half, hangs=(half - 1.0) * 0.3 / float(np.linalg.norm(d)))
        rnd = under(_seam_half(q, w))
        if rnd is None:                             # (its chin is almost on the table: a bead)
            q["rounds"] = list(BALL_BEAD)
            q.pop("colours", None)
            rnd = under(_seam_half(q, w))
        return {"part": q["id"], "on": on, "at": {"round": rnd or ball["chin"], "az": 180}, "dir": d.tolist(), "sink": 1.0}
    step, smile = BALL_BAND_H * h, np.inf if ball["smile"] is None else ball["smile"]

    def hung():
        # (by a short loop it hangs `CHARM_DROP` of its radius below where it is sewn on; no lower than the table)
        r = _seam_half(q, w)
        high = r + 0.5 - room                        # (its middle has to be so high over the band's lower edge)
        up = float(np.clip((high + CHARM_DROP * r) / step - 0.5, 0.0, 0.6 * rows))
        tilt = round(float(np.clip((high - (0.5 + up) * step) / r, -CHARM_DROP, 0.7)), 2)
        return up, tilt, room + (0.5 + up) * step + (tilt + 1.0) * r
    if 2 * _seam_half(q, w) > room + rows * h + 1.5 or hung()[2] > smile + BALL_NECK_GAP:
        q["rounds"] = list(BALL_BEAD)
        q.pop("colours", None)
    up, tilt, top = hung()
    aside = hidden and (room <= 0.0 or top > smile + BALL_NECK_GAP)
    return {"part": q["id"], "on": band, "at": {"round": round(rows - up, 2), "az": BALL_SIDE_AZ if aside else 0.0},
            "dir": [0.0, tilt, round(float(np.sqrt(1 - tilt ** 2)), 2)], "sink": 1.0}


def _under_chin(spec, info, first, half, wide=0.0, hangs=0.0):
    """The first round from `first` on, on the lower side of a toy in one piece that lies, where a thing `half` mm in half its
    height, `wide` mm to either side of its middle, finds room: over the table, under the mouth and clear of the paws.
    A bow lies on it (so it has to look forward there, and between the paws there is room to see it), a bell hangs from it: its
    middle is `hangs` mm lower. None: there is no such place."""
    from .rounds import counts
    point, root = _head_points(spec, info), next(e for e in spec["assembly"] if "on" not in e)
    if point is None:
        return None
    below, face, beside = info["a0"] + 180.0, np.inf, []
    table = min(-_belly_high(spec, root), float(point(np.arange(1.0, info["N"]), below)[:, 1].min()))
    for f in spec.get("face", []):
        if f.get("on") == info["on"] and _face_name(f):
            at, size = f.get("at") or {}, float(np.max(f.get("height_mm") or f.get("size_mm") or 0.0))
            spots = [(*q[:2], 0.0) for q in f.get("points") or []]
            spots += [(at["round"], at.get("az", 0.0), 0.5 * size)] if isinstance(at.get("round"), (int, float)) else []
            for r, az, tall in spots:
                x, y, _ = point(float(r), float(az))
                face = min(face, y - tall) if x <= max(wide, half) else face
    for e, q in _sewn_on_piece(spec, info["on"]):
        spot, r = point(float(e["at"]["round"]), float(e["at"].get("az", 0.0))), _seam_half(q, info["sw"])
        if any(k in str(e["part"]).lower() for k in SNOUTS):
            face = min(face, spot[1] - r)
            continue
        beside.append((spot, r))
        if wide and e.get("dir"):                        # (a paw reaches forward from there, beside the bow)
            way = np.array(e["dir"], float) * len(counts(q["rounds"])) * info["rh"] / np.linalg.norm(e["dir"])
            beside += [(spot + s * way, r) for s in (0.4, 0.8)]
    rounds = np.arange(first, info["N"], 0.1)
    P = point(rounds, below)
    way = np.gradient(P, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    for rnd, foot, t in zip(rounds, P, way):
        mid = foot + (0.0, -hangs, 0.0 if wide else half)
        if mid[1] - half < table or wide and t[1] < BOW_SEEN[0]:
            continue
        if mid[1] + half > face + CHIN_TOUCH:
            return None
        if all(np.linalg.norm(mid + (x, 0.0, 0.0) - spot) > r + half - (0.0 if wide else CHIN_TOUCH)
               for spot, r in beside for x in (0.0, wide)):
            return round(float(rnd), 1)
    return None


def _put_on_before(asm, entry, *more):
    """Move `entry`, and `more` entries that go with it, before what is sewn on over it (its `under`) in the assembly."""
    k = min((i for i, e in enumerate(asm) if e.get("part") in entry["under"]), default=len(asm))
    if k < next(i for i, e in enumerate(asm) if e is entry):
        asm.remove(entry)
        asm.insert(k, entry)
    k = next(i for i, e in enumerate(asm) if e is entry) + 1
    asm[k:k] = more


def _wear_low(entry, ball, spec):
    """Put a neckband's entry where such a toy wears it, and before what is sewn on over it."""
    entry.update(at=ball["at"], dir=ball["dir"], around=True)
    if ball["under"]:
        entry["under"] = ball["under"]
        _put_on_before(spec["assembly"], entry)


def _worn_low(p, entry, spec, rows, least=None):
    """`_ball_neck` of a neckband of `rows` rounds, its entry put there; of fewer, down to `least`, where the face is so
    close to the table that it would come up over the mouth. None: its entry says where it goes, or its toy has a neck."""
    if "rounds" in p or (entry.get("at") or {}).get("round", "end") != "end":
        return None
    ball = _ball_neck(spec, entry, rows)
    while ball is not None and rows > (least or rows) and ball["over"] > 0.0:
        rows -= 1
        ball = _ball_neck(spec, entry, rows)
    if ball is not None:
        _wear_low(entry, ball, spec)
    return ball


CHEST_SHOWN = 0.68        # what hangs from the neck of an upright toy ends so much of its height down: over the feet,
CHEST_FREE = 8.0          # ... and the ends of a knot at its nape so far (mm) over the table
BIB_WIDE = 2.4            # a triangle cut short for a little body is so many stitches wide to a row
ARMS = ("arm", "hand", "wing", "front_leg", "flipper")
FORELEGS = ("front_leg", "foreleg", "fore_leg")
LEGS = ("leg", "foot", "feet", "thigh", "haunch", "hind")
KNOT_AZ = (80, 60, 45, 30, 110)  # a knot at the side of the neck, so far round from the front: the first of these clear of the arms
KNOT_HALF = 1.5           # ... half of the knot (stitches)


def _neck_high(spec, on):
    """How high (mm) over the table the neck of an upright toy is. None: it lies, or is no body."""
    info = _host_info(spec, {"on": on})
    body = None if info["horizontal"] else _standing_body(spec, info)
    legs = body and _skirt_legs(spec, info["part"], on)
    return body and body["neck"] + (legs[0] if legs else 0.0)


def _belly_high(spec, root):
    """How high (mm) over the table the middle of a lying body is: on its legs, or on its belly."""
    info, down = _host_info(spec, {"on": root["part"]}), 0.0
    for e, q in _sewn_on_piece(spec, root["part"]):
        d = np.asarray(e.get("dir") or [0.0, 0.0, 0.0], float)
        if len(d) == 3 and d[1] < -0.5 * float(np.linalg.norm(d)):
            wide = info["cp"][min(max(int(e["at"]["round"]), 1), info["N"]) - 1] * info["sw"] / (2 * np.pi)
            under = -wide * float(np.cos(np.radians(float(e["at"].get("az", 0.0)))))
            down = max(down, under - d[1] / float(np.linalg.norm(d)) * (
                body_profile(q["rounds"], info["rh"], info["sw"])[-1] - float(e.get("sink", 0.0))))
    return max(info["R_max"] * info["deep"], down)


def _clear_of_arms(spec, on, ways, high, low, half):
    """The first of `ways` (degrees round from the front) where something `half` mm wide either way, from `high` down to
    `low` mm up an upright toy, passes its arms; where none does, the one with the most room."""
    info = _host_info(spec, {"on": on})
    body, arms = _standing_body(spec, info), []
    if body is None:
        return ways[0]
    for e, q in _sewn_on_piece(spec, on):
        own = _built_outline(json.dumps([{k: v for k, v in q.items() if k in ("rounds", "end", "stuff")}, spec.get("yarn", {})],
                                        sort_keys=True))
        if own is None or not any(k in str(e.get("name", e["part"])).lower() for k in ARMS):
            continue
        up, turn = body["at"](e["at"]["round"]), np.radians(float(e["at"].get("az", 0.0)) - info["a0"])
        d = np.asarray(e.get("dir") or [np.sin(turn), 0.0, np.cos(turn)], float)
        along = own[2][-1] - own[2] - float(e.get("sink", 0.0))
        P = np.array([body["wide"](up) * np.sin(turn), up, body["wide"](up) * np.cos(turn)]) + along[:, None] * d / np.linalg.norm(d)
        arms += [(P, own[1])] + ([(P * [-1.0, 1.0, 1.0], own[1])] if e.get("mirror") else [])
    y = np.linspace(low, high, 7)

    def room(az):
        turn, r = np.radians(az), np.array([body["wide"](q) for q in y])
        Q = np.stack([r * np.sin(turn), y, r * np.cos(turn)], axis=1)
        return min((float((np.linalg.norm(P[:, None] - Q[None], axis=-1) - thick[:, None]).min()) for P, thick in arms),
                   default=np.inf) - half
    return next((az for az in ways if room(az) > 0.0), max(ways, key=room))


def _neck_band(p, entry, spec):
    """Where a band round the neck goes (a bandana's, a sweater's neckband, a collar): on an upright toy the
    body's last round (or the head's neck, the rounds above where the head is sunk into the body); on a quadruped
    loaf (a horizontal body) the head's lower rounds - never the chest end of the lying body (a ring there hangs
    round the chest like a hoop). Updates the entry's `on` / `at` and returns a dict with asm, root, horizontal,
    on, parts, parent, cp (the parent's counts), rr (the round) and ring (the neck's stitches, without ease)."""
    from .rounds import counts
    pid = p["id"]
    asm = spec.get("assembly", [])
    root = next((e for e in asm if "on" not in e), {})
    horizontal = abs(float((root.get("axis") or [0, 1, 0])[1])) < 0.6
    if horizontal and entry.get("on") == root.get("part"):
        # a quadruped's neck is the head's lower rounds, not the end of its lying body (a ring there hangs round
        # the chest like a hoop): the band goes round the head sewn on that body
        head = next((e.get("part") for e in asm if e.get("on") == root.get("part") and is_head(e.get("part"))), None)
        if head is not None:
            entry["on"], entry["at"] = head, {"round": "end"}
    on = entry.get("on")
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    parent = parts.get(on)
    if parent is None or "rounds" not in parent:
        raise ValueError(f"part {pid}: preset {p.get('preset', 'bandana')} needs its assembly entry on a crocheted piece (the neck)")
    at = entry.get("at") or {"round": "end"}
    cp = counts(parent["rounds"])
    rr = at.get("round", "end")
    ring = cp[-1] if rr == "end" else cp[min(max(int(round(float(rr))), 1), len(cp)) - 1]
    if rr == "end" and parent.get("end", "closed") == "closed":
        # round a closed head's last rounds: the band goes round the neck where the head sits on the body, not
        # round the few stitches that close the head - on the last round still `neck` of the widest one, so the
        # ring fits that round snugly (a ring that size round the closing rounds hung off them like a hoop)
        need = float(p.get("neck", 0.5)) * max(cp)
        k = max(i for i, c in enumerate(cp) if c >= need)
        ring = cp[k]
        pe0 = next((e for e in asm if e.get("part") == on), None)
        if "neck" not in p and pe0 is not None and pe0.get("on") and pe0.get("attach", "end") == "end":
            # ... and where that is: a head sewn on by its closed end sits `sink` mm into the body, so its neck is
            # the round that far above its last one (the toy then fits the ring to the joint it builds: _neck_fit)
            y = spec.get("yarn", {})
            zh = body_profile(parent["rounds"], float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0)))
            up = [i for i in range(len(cp)) if zh[-1] - zh[i] >= float(pe0.get("sink", 3.0))]
            if up:
                k = max(max(up), int(np.argmax(cp)))
        rr = k + 1
        entry["at"] = dict(at, round=rr)
    return {"asm": asm, "root": root, "horizontal": horizontal, "on": on, "parts": parts, "parent": parent,
            "cp": cp, "rr": rr, "ring": ring, "end": at.get("round", "end") == "end"}


def bandana(p, entry, spec):
    """A bandana, all as crocheted, in three pieces that are one garment: the neckband (a chain ring round the neck,
    a couple of rounds: this part itself), the triangle bib (a triangle motif worked down from a foundation chain
    to its point) sewn edge to edge under the band's front, and the knot tail (a small leaf) laid at the back. The
    bib carries `below`: the toy moves it so its top edge tucks under the band's lower front edge - 0 mm gap on an
    upright toy (band on the body's neck) and on a quadruped (band round the head's neck, bib on the chest) alike.
    Returns (band rounds, [(part, entry)])."""
    from .rounds import counts
    pid = p["id"]
    col = p.get("colour", "red")
    low = _worn_low(p, entry, spec, 1 + int(p.get("rows", 1)))
    if low is not None:
        return _bandana_low(p, low, entry["on"], spec)
    _shows(p, entry, spec, "neck")
    high, rh = _neck_high(spec, entry.get("on")), float(spec.get("yarn", {}).get("round_mm", 3.6))
    nb_ = _neck_band(p, entry, spec)
    if high is None and nb_["horizontal"]:
        high = _belly_high(spec, nb_["root"])
    asm, root, horizontal, on, parts, parent, cp, rr, ring = (nb_[k] for k in ("asm", "root", "horizontal", "on",
                                                                     "parts", "parent", "cp", "rr", "ring"))
    at = entry.get("at") or {"round": "end"}
    ring = _mult(ring + int(p.get("ease", 2)), 2, 18)
    band = [f"ring {ring}", f"even {max(1, int(p.get('rows', 2)))}"]
    # the bib goes on the piece under the band's front: the band's own parent on an upright toy; on a quadruped
    # (band round the head's neck, the head sewn on a horizontal body) the body's chest
    bib_on = p.get("bib_on")
    pe = next((e for e in asm if e.get("part") == on), None)
    if bib_on is None:
        # (round "end", or any round in the head's lower third: a bib on a quadruped's head is over its face)
        try:
            low = nb_["end"] or float(rr) >= BIB_LOW_ROUND_FRAC * len(cp)
        except (TypeError, ValueError):
            low = False
        bib_on = pe.get("on") if (pe is not None and pe.get("on") and horizontal and low) else on
    bq = parts.get(bib_on, parent)
    nb = len(counts(bq["rounds"])) if "rounds" in bq else len(cp)
    if bib_on != on:
        b_at = {"round": round(max(1.0, nb - 1.5), 1), "az": 180}       # the chest, just under the front pole
    else:
        r0 = len(cp) if rr == "end" else float(rr)
        b_at = {"round": round(max(1.0, r0 - 3.0), 1), "az": 0}
    width = int(p.get("bib_width", max(12, int(round(ring * 0.60)))))
    bib = {"id": f"{pid}_bib", "name_en": "Bandana triangle", "name_ru": "Треугольник банданы",
           "motif": {"kind": "triangle", "width": width, "every": 1, "stitch": "sc"}, "colour": col}
    # (on a little body it ends over the feet: a bib down to the floor)
    most = width if high is None else max(LOW_BIB[0], int(CHEST_SHOWN * high / rh) - 1)
    if p.get("bib_depth") is not None:
        # (`bib_depth`: the triangle's rows - a bib shallower or deeper than half its width, decreases spread evenly)
        bib["motif"]["rows"] = int(np.clip(int(p["bib_depth"]), 2, 4 * width))
    elif most < width // 2:
        bib["motif"].update(rows=most, width=int(p.get("bib_width", min(width, _mult(BIB_WIDE * most, 2, 8)))))
    # (hung from the band: its foundation edge is sewn stitch to stitch along the band's lower front edge and the
    # rest lies on the chest - toy.py _hang_grid; laid as a loose applique its top corners were pulled across the
    # neck into threads)
    bib_e = {"part": f"{pid}_bib", "on": bib_on, "at": b_at, "applique": True, "drape": True, "hang": pid,
             "thick": 1.15}
    out = [(bib, bib_e)]
    held = _held(spec, on) if bib_on == on else []
    if held:
        # (a toy that hugs a heart: its triangle hangs behind the heart and behind the arms round it)
        entry["under"] = held + sorted({q["id"] for _, q in _sewn_on_piece(spec, on) if any(k in str(q["id"]).lower() for k in ARMS)})
        _put_on_before(asm, entry, bib_e)
        out = [(bib, None)]
    if p.get("tie", True):
        # the knot: a compact stuffed ball where the band is tied, two leaf ends spread from under it (one leaf alone
        # read as a loose tab stuck to the neck). At the side of the neck, where the front and the side both show it
        # `tie_pos`: "back" (default: a compact horizontal knot on the nape's centre line, two equal ends spread below
        # it in a V) or "side" (the knot at the side of the neck, seen from the front too: the default over a backpack)
        packed = any("backpack" in (q.get("preset"), q.get("group"), q.get("id")) for q in spec.get("parts", []))
        side = str(p.get("tie_pos") or ("side" if packed else "back")) == "side"
        # (`tie_len`: the foundation chain of an end. A side knot's two ends are short tips that stand out from the
        # knot, as a kerchief's corners do; the ends of a knot at the nape are longer and lie down the back)
        long_ = 7 if high is None else min(7, int((high - CHEST_FREE) / float(spec.get("yarn", {}).get("stitch_mm", 4.0))))
        leaf = {"kind": "leaf", "chain": int(np.clip(int(p.get("tie_len", BANDANA_TIE_SIDE_CH if side else long_)), 4, 12)),
                "tall": "sc", "tip": "none"}
        tie = {"id": f"{pid}_tie", "name_en": "Bandana tie end", "name_ru": "Кончик завязки банданы",
               "motif": dict(leaf), "colour": col}
        knot = {"id": f"{pid}_knot", "name_en": "Bandana knot", "name_ru": "Узел банданы",
                "rounds": ["mr 6", "9", "6"], "end": "closed", "stuff": "light", "colour": col}
        t_round = (len(cp) - 0.5) if rr == "end" else float(rr)
        va = np.radians(BANDANA_TIE_V_DEG)
        if bib_on != on:
            # a quadruped's neck: the head's lowest rounds are inside the body; the knot lies on the body just
            # behind the band - on the nape (back) or at the side of the neck
            hr = (pe.get("at") or {}).get("round") if pe is not None else None
            k_az = BANDANA_TIE_AZ if side else 0.0
            if isinstance(hr, (int, float)):
                y = spec.get("yarn", {})
                back = ring * float(y.get("stitch_mm", 4.0)) / (2 * np.pi) / float(y.get("round_mm", 3.6))
                t_at = {"round": round(max(1.0, min(float(hr), float(nb)) - back - 0.5), 1),
                        "az": float((pe.get("at") or {}).get("az", 0)) + k_az}
            else:
                t_at = {"round": round(max(1.0, nb - 3.0), 1), "az": 60 if side else 0}
            bs = {"band": pid, "az": k_az, "drop": BANDANA_KNOT_DROP}
            t_on = bib_on
            # (the ends run back along the spine from the nape, or down the flank from the side of the neck)
            dirs = BANDANA_TIE_SIDE_DIRS if side else \
                ([float(np.sin(va)), -0.15, -float(np.cos(va))], [-float(np.sin(va)), -0.15, -float(np.cos(va))])
        else:
            # (`beside`: when the toy fits the band to the neck joint, the knot goes to the band's own lower edge)
            half = KNOT_HALF * float(spec.get("yarn", {}).get("stitch_mm", 4.0))
            under = (high or 0.0) - len(expand_rounds(band)) * rh
            k_az = _clear_of_arms(spec, on, KNOT_AZ, under, under - 2.0 * half, half) if side else 180.0
            t_at, bs = {"round": round(t_round, 1), "az": k_az}, {"band": pid, "az": 180 - k_az,
                                                                  "drop": BANDANA_KNOT_DROP}
            t_on = on
            dirs = BANDANA_TIE_SIDE_DIRS if side else \
                ([float(np.sin(va)), -float(np.cos(va)), -0.18], [-float(np.sin(va)), -float(np.cos(va)), -0.18])
        for i, d_ in enumerate(dirs):
            q_e = {"part": tie["id"], "name": tie["id"] if i == 0 else f"{pid}_tie2", "on": t_on, "at": dict(t_at),
                   "attach": "edge", "dir": [round(float(v), 3) for v in d_]}
            q_e["lay"] = not side               # (a side knot's short tips stand free: too short and stiff to lie)
            if bs:
                q_e["beside"] = dict(bs)
            out.append((tie if i == 0 else None, q_e))
        k_e = {"part": knot["id"], "on": t_on, "at": dict(t_at), "sink": 2.0}
        if bs:
            k_e["beside"] = dict(bs)
        out.append((knot, k_e))
    return band, out


BANDANA_TIE_SIDE_CH = 5   # a side knot's two ends: short tips on a chain this long (too short to hang) ...
BANDANA_TIE_SIDE_DIRS = ([1, 0.45, -0.35], [1, 0.05, -0.7])   # ... standing out from the knot, sideways and back
BANDANA_TIE_AZ = 80       # a quadruped's bandana knot: on the body behind the band, this far round from the nape
BANDANA_KNOT_DROP = 0.6   # the knot sits snugly right on the band's lower edge: covers tie junction, clear of spikes
LOW_BIB = (3, 8)          # on a toy in one piece its triangle has at least, and at most, so many rows
LOW_KNOT_AZ = 58          # ... and its knot is at the side of the face: this far round the band from the front (the top)
LOW_KNOT_EAR = 38         # ... or this far, before a hanging ear
HANGING_EARS = ("floppy", "lop")
HANG_BENT = 45            # ... and an ear bent down by its seam so many degrees, or more
LOW_TIE_DIRS = ((0.9, 0.7), (0.5, -0.8))      # ... its ends out from there: so far on round the band, so far up from it
BANDANA_TIE_V_DEG = 30    # a bandana's two tie ends spread this far either side of straight down from the knot
FOOT_REL = 0.28           # a paddle foot's widest round: this share of the body's widest
WING_FINGERS = 3          # a dragon wing's fingers (points of its edge, a rib to each)
WING_POINT_CH = 3         # ... each a chain this long worked back
WING_REL = 1.05           # a dragon wing's arm (its fan's rows, body to joint) reaches this share of the body's radius
WING_AZ = 136             # ... sewn on the upper back behind the shoulder (when the entry gives no az)
WING_AZ_MIN = 100         # ... an entry az nearer the front/shoulder than this is moved back
WING_SWEEP_DEG = 45       # ... swept back this far from straight out to the side (seen from above)
WING_RISE_DEG = 30        # ... its seam's normal rising gently to shoulder height so outer tip arches outward & down
WING_ROUND_FRAC = 0.74    # ... at this share of the body's rounds when the entry gives no round
FOLDED_EAR_CHAIN_REL = 0.125  # a folded ear's foundation chain: this share of the head's widest round
FOLDED_EAR_AT = (0.36, 80)    # ... sewn at this share of the head's rounds, this far round from the front
HORN_MAX_REL = 0.2        # a horn's base: this share of the head's widest round
HORN_SPLAY_DEG = 28       # ... leaning this far out from straight up (a V), a little back
HORN_AT = (0.2, 42)       # ... sewn at this share of the head's rounds, this far round from the front
TOE_KINDS = ("bead", "bobble", "stitch")
TIP_KINDS = ("spade", "heart", "tuft", "arrow")
SPIKE_SIZES = (10, 8, 6)  # a crest's spikes: base stitches of the big, middle and small cone
SCARF_TAIL_REL = 0.55     # a scarf's hanging end has this share of the rounds of the piece it hangs down
SCARF_TAIL_AZ = (24, 16, 9, 2)     # ... sewn under the band this far round from the front (the toy's left), clear of the arm
SCARF_LIES_AZ = 48        # ... of a lying toy, on its shoulder
SCARF_BACK_AZ = (140, 152, 128)    # ... of a toy that hugs something: thrown over its shoulder, down its back
SCARF_TAIL_DIR = [0.15, -1.0, 0.25]
SCARF_SMALL = 50.0        # a toy whose neck is lower than this (mm) has a shorter fringe
SCARF_CUP = 32.0          # ... and one that sits in a cup or a pot a short end, over its rim
SCARF_FREE = 4.0          # ... and a scarf's fringe ends so far (mm) over the table


def hangs_down(q):
    """Does an ear (part `q`) hang down the side of the head: a ready-made kind that does, one that is draped over it, or
    one bent down near its seam? (Not one whose tip is folded over, a pug's.)"""
    from .rounds import counts
    b = q.get("bend") or {}
    if q.get("kind") in HANGING_EARS or b.get("drape"):
        return True
    to = np.asarray(b.get("toward") or [0.0, 0.0, 0.0], float)
    return ("rounds" in q and float(b.get("deg") or 0.0) >= HANG_BENT and to[1] < -0.7 * float(np.linalg.norm(to))
            and float(b.get("at") or 0.0) > 0.55 * len(counts(q["rounds"])))


def folds_over(q):
    """Is an ear (part `q`) that hangs down a little flap folded over right at its seam (a pug's, a jack russell's)?"""
    return float((q.get("bend") or {}).get("relax_mm", 14.0)) <= FLOP_BEND["relax_mm"]


def _hanging_ears(spec, on):
    """How far round from the front (degrees) the ears that hang down from piece `on` are sewn on."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    for e in spec.get("assembly", []):
        if e.get("on") == on and "ear" in str(e["part"]).lower() and hangs_down(parts.get(e.get("part"), {})):
            yield float((e.get("at") or {}).get("az", 0.0))


def _low_side(spec, on):
    """How far round from the front a low band is tied: at the side of the face, in front of an ear that hangs there."""
    return LOW_KNOT_EAR if any(abs(az) > LOW_KNOT_EAR for az in _hanging_ears(spec, on)) else LOW_KNOT_AZ


def _bandana_low(p, ball, on, spec):
    """A bandana on a toy worked in one piece (see `bandana`), which would have it over its face: the band lies under the
    chin and is tied at the side, where the knot shows. The triangle hangs in front if there is room for it there, and lies
    on the back of a toy that lies down."""
    pid, col, lies = p["id"], p.get("colour", "red"), ball["chin"] is not None
    rows = 1 + max(1, int(p.get("rows", 1)))
    ring = _mult(ball["ring"] + int(p.get("ease", 0)), 2, 18)
    deep = LOW_BIB[1] if lies else int(ball["room"] // float(spec.get("yarn", {}).get("round_mm", 3.6)))
    deep, out = min(deep, int(p.get("bib_depth", LOW_BIB[1]))), []
    if deep >= LOW_BIB[0]:
        rnd = ball["below"](0)[0]
        bib = {"id": f"{pid}_bib", "name_en": "Bandana triangle", "name_ru": "Треугольник банданы", "colour": col,
               "motif": {"kind": "triangle", "width": 2 * deep, "every": 1, "stitch": "sc"}}
        lay = {"at": {"round": round(rnd - 0.45 * deep, 1), "az": 0}, "roll": 180, "lift": 1.2} if lies else \
            {"at": {"round": round(max(1.0, rnd - 1.0), 1), "az": 0}, "hang": pid, "thick": 1.15}
        out.append((bib, {"part": bib["id"], "on": on, "applique": True, "drape": True, **lay}))
    if p.get("tie", True):
        side = -1 if p.get("side") == "right" else 1
        tie = {"id": f"{pid}_tie", "name_en": "Bandana tie end", "name_ru": "Кончик завязки банданы", "colour": col,
               "motif": {"kind": "leaf", "chain": int(np.clip(int(p.get("tie_len", BANDANA_TIE_SIDE_CH)), 3, 12)),
                         "tall": "sc", "tip": "none"}}
        knot = {"id": f"{pid}_knot", "name_en": "Bandana knot", "name_ru": "Узел банданы", "colour": col,
                "rounds": ["mr 6", "9", "6"], "end": "closed", "stuff": "light"}
        az = LOW_KNOT_AZ if lies else _low_side(spec, on)
        at, a = {"round": round(0.5 * rows + 0.5, 1), "az": az * side}, np.radians(az)
        out_, back = (np.array(q) for q in (((np.sin(a), np.cos(a), 0.0), (0.0, 0.0, -1.0)) if lies else
                                            ((np.sin(a), 0.0, np.cos(a)), (np.cos(a), 0.0, -np.sin(a)))))
        along = np.array([np.cos(a), -np.sin(a), 0.0]) if lies else back
        rise = np.array([0.0, 0.0, 1.0]) if lies else np.array([0.0, 1.0, 0.0])
        # how far down an end may point: its length against the knot's height above the table
        tall = ball["below"](az)[1] + 0.5 * rows * float(spec.get("yarn", {}).get("round_mm", 3.6))
        hang = float(np.clip((tall - 2.0) / (1.2 * tie["motif"]["chain"] * float(spec.get("yarn", {}).get("stitch_mm", 4.0))),
                             0.0, 1.0))
        for i, (k, up) in enumerate(LOW_TIE_DIRS):
            d = (out_ + k * along + up * rise) * (side, 1, 1)
            d = d / np.linalg.norm(d)
            if not lies and d[1] < -hang:                       # (no end stands on the table and lifts the toy)
                d = d * np.array([1.0, 0.0, 1.0])
                d = d / np.linalg.norm(d) * np.sqrt(1.0 - hang ** 2) - (0.0, hang, 0.0)
            out.append((None if i else tie, {
                "part": tie["id"], "name": f"{pid}_tie2" if i else tie["id"], "on": pid, "at": dict(at), "attach": "edge",
                "dir": [round(float(v), 3) for v in d], "lay": False}))
        out.append((knot, {"part": knot["id"], "on": pid, "at": dict(at), "sink": 2.0}))
    return [f"ring {ring}", f"even {rows - 1}"], out


def scarf(p, entry, spec):
    """A striped scarf, all as crocheted, in two pieces that are one garment: the band (a chain ring round the neck,
    a few rounds, stripes: this part itself) and the hanging end (a tube worked from a chain ring, flattened, not
    stuffed, its top sewn under the band at the front side so it hangs down the chest) with a yarn fringe knotted
    into its free edge. Returns (band rounds, band colours, [(part, entry)], [face items])."""
    from .rounds import counts
    pid = p["id"]
    col = p.get("colour", "red")
    stripe = p.get("stripe")
    on = entry.get("on")
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    parent = parts.get(on)
    if parent is None or "rounds" not in parent:
        raise ValueError(f"part {pid}: preset scarf needs its assembly entry on a crocheted piece (the neck)")
    _shows(p, entry, spec, "neck")
    h = float(spec.get("yarn", {}).get("round_mm", 3.6))
    low, high = _worn_low(p, entry, spec, max(2, int(p.get("rows", 3))), None if "rows" in p else 2), _neck_high(spec, on)
    neck = None if low else _neck_band(p, entry, spec)
    on, cp = entry["on"], counts(parent["rounds"]) if low else neck["cp"]
    rr = entry["at"]["round"] if low else neck["rr"]
    ring = _mult(int(p.get("ring") or (low or neck)["ring"]), 2, 18)
    rows = low["rows"] if low else max(2, int(p.get("rows", 4)))
    band = [f"ring {ring}", f"even {rows - 1}"]
    band_cols = [{"rounds": [k, k], "colour": stripe} for k in range(2, rows + 1, 2)] if stripe else []
    out, face = [], []
    L = int(p.get("tail") or max(10, round(SCARF_TAIL_REL * len(cp))))
    # (a toy in one piece has it low, close to the table: a short end at its side, from the band's upper edge; so does one
    # that lies down)
    lies = not low and neck["horizontal"]
    az, room = SCARF_LIES_AZ if lies else SCARF_TAIL_AZ[0], high
    if low:
        az = _low_side(spec, on) if low["chin"] is None else 90
        room = low["below"](az)[1] + ((rows - 1) * h if low["chin"] is None else 0.0)
    elif lies:
        room = _belly_high(spec, neck["root"]) + (rows - 1) * h
    elif high is None:                                             # (it sits in something: the end hangs down outside)
        room = SCARF_CUP
    fringe = float(p.get("fringe_mm", 7 if low or room < SCARF_SMALL else 14))
    if low or "tail" not in p:
        L = min(L, max(3, int((room - fringe - (0 if low else SCARF_FREE)) / h)))
    if L > 0:
        W = _mult(int(p.get("width") or 0.18 * ring), 2, 8)
        if high is not None and not low:
            az = _clear_of_arms(spec, on, SCARF_BACK_AZ if _held(spec, on) else SCARF_TAIL_AZ, high,
                                max(0.0, high - L * h - fringe), 0.25 * W * float(spec.get("yarn", {}).get("stitch_mm", 4.0)))
        tcols = [{"rounds": [k, k + 1], "colour": stripe} for k in range(3, L, 4)] if stripe else []
        tail = {"id": f"{pid}_tail", "name_en": "Scarf end", "name_ru": "Конец шарфа",
                "rounds": [f"ring {W}", f"even {L - 1}"], "colour": col, "end": "open", "stuff": "none",
                "flatten": 0.9, "layer": p.get("layer", "clothing"), "group": pid,
                "bend": {"drape": True, "deg": 90, "over": 3, "relax_mm": LOP_RELAX_MM, "toward": [0.0, -1.0, 0.1],
                         "at": L, "snug": True}}
        if tcols:
            tail["colours"] = tcols
        r0 = len(cp) if rr == "end" else float(rr)
        az *= -1 if p.get("side") == "right" else 1
        tail_e = {"part": tail["id"], "on": pid if low or lies else on, "attach": "end",
                  "at": {"round": 1.0 if low or lies else round(max(1.0, r0 - 1.0), 1), "az": az},
                  "dir": [SCARF_TAIL_DIR[0] * (1 if az > 0 else -1)] + SCARF_TAIL_DIR[1:]}
        out.append((tail, tail_e))
        n_fr = int(p.get("fringe", 5))
        if n_fr > 0:
            face.append({"id": f"{pid}_fringe", "type": "fringe", "on": tail["id"], "points": [[1, -90], [1, 90]],
                         "count": n_fr, "length_mm": fringe, "droop": 1.0, "spread": 0.08,
                         "doubled": True, "edge": True, "colour": col})
    return band, band_cols, out, face


PINAFORE_BIB_AZ = 32         # a pinafore's straps and buttons stand this far (degrees) either side of the front: the bib
                             # between them is as wide as the chest between the arms
PINAFORE_STRAP_ROUNDS = 5    # body rounds left above a pinafore's bib for its straps to show
PINAFORE_LEGS_SHOWN = 0.55   # a pinafore's hem stays at least this share of the standing legs' length above the floor
PINAFORE_HEM_FLOOR = 0.25    # ... and at least this share of the whole toy's height (legs show below the ruffle)
PINAFORE_HEM_REL = 1.2       # ... and flares to at most this x its waist (an A-line, not a lampshade)
SKIRT_DROP = (1.05, 0.52)    # a straight skirt round falls ~this x round_mm, an increase round (flaring) this x (fit
                             # on built pinafores)


def _skirt_legs(spec, parent, on):
    """(exposed leg length mm below the body's bottom, estimated toy height mm) for a body standing on legs sewn
    into its lower rounds (entries on it at round <= 0.35 of its rounds pointing down); None when it has none."""
    from .rounds import counts
    y = spec.get("yarn", {})
    h, w = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    z = body_profile(parent["rounds"], h, w)
    N = len(z)
    legs, tops = [], []
    for e in spec.get("assembly", []):
        q = parts.get(e.get("part"))
        if e.get("on") != on or q is None or "rounds" not in q:
            continue
        d = e.get("dir") or [0, 0, 0]
        rr = (e.get("at") or {}).get("round")
        if (isinstance(rr, (int, float)) and float(rr) <= 0.35 * N and len(d) == 3
                and float(d[1]) < -0.5 * float(np.linalg.norm(d))):
            # (the leg's top is sewn into the body's lower rounds: only what hangs below the body shows)
            zb = z[min(max(int(rr), 1), N) - 1]
            legs.append(0.8 * len(counts(q["rounds"])) * h * abs(float(d[1])) / float(np.linalg.norm(d)) - zb)
        elif rr == "end" or (isinstance(rr, (int, float)) and float(rr) >= N - 1):
            # a head (or anything) sat on the body's top adds its own height
            tops.append(body_profile(q["rounds"], h, w)[-1] - float(e.get("sink", 0)))
    if not legs or max(legs) <= 0:
        return None
    Lg = max(legs)
    return Lg, Lg + z[-1] + (max(tops) if tops else 0.0)


def _skirt_fit_rounds(spec, parent, on, R):
    """How far (mm) a skirt worked down from body round R may fall so that its hem stays above the floor by
    PINAFORE_LEGS_SHOWN of the standing legs and PINAFORE_HEM_FLOOR of the toy's height (each skirt round falls
    ~SKIRT_DROP round_mm); None when the body stands on no legs (a skirt to the floor is then fine)."""
    lg = _skirt_legs(spec, parent, on)
    if lg is None:
        return None
    Lg, H = lg
    y = spec.get("yarn", {})
    z = body_profile(parent["rounds"], float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0)))
    zW = z[min(max(int(R), 1), len(z)) - 1]
    return zW + Lg - max(PINAFORE_LEGS_SHOWN * Lg, PINAFORE_HEM_FLOOR * H)


def _skirt_min_drop(spec):
    """The shortest pinafore skirt (mm): ring, a straight round, +6 every other round twice, a straight round,
    the shells."""
    hs = float(spec.get("yarn", {}).get("round_mm", 3.6))
    return 4 * SKIRT_DROP[0] * hs + 4 * SKIRT_DROP[1] * hs


def _button_colour(spec, col):
    """A button colour the spec has: white when it is in the palette, else the palette's lightest colour that is not
    the dress's own (a key the palette lacks is drawn magenta: two neon dots on the bib)."""
    pal = spec.get("colours") or {}
    if "white" in pal and col != "white":
        return "white"

    def lum(h):
        try:
            h = str(h).lstrip("#")
            return 0.299 * int(h[0:2], 16) + 0.587 * int(h[2:4], 16) + 0.114 * int(h[4:6], 16)
        except (ValueError, IndexError):
            return -1.0
    keys = [k for k, v in pal.items() if k != col and lum(v) >= 0]
    return max(keys, key=lambda k: lum(pal[k])) if keys else col


def pinafore(p, entry, spec):
    """A pinafore dress, all as crocheted: a chain ring round the body at the waist; the bodice worked UP from it
    (rows that follow the body's own counts + a little ease, so it lies on the chest instead of standing off), the
    skirt worked DOWN from the other side of the chain (skirt_rounds: a bell with a shell ruffle), two flat shoulder
    straps (ch + sc rows) sewn from the top of the bodice in front over the shoulders to the back, and two buttons
    where the straps meet the bodice in front. Returns (bodice part, bodice entry, face items)."""
    from .rounds import counts
    parent = next((q for q in spec.get("parts", []) if q.get("id") == entry.get("on")), None)
    at = entry.get("at", {}) or {}
    R = at.get("round")
    if parent is None or "rounds" not in parent:
        raise ValueError(f"part {p.get('id')}: preset pinafore needs its assembly entry on a crocheted body")
    cb = counts(parent["rounds"])
    N = len(cb)
    ease = int(p.get("ease", 4 + OVER_EASE * bool(p.get("over"))))
    if not isinstance(R, (int, float)):
        # no waist round given: half way up the body, raised so the skirt's hem clears the standing legs
        yarn = spec.get("yarn", {})
        R0 = skirt_waist_round(parent["rounds"], [], yarn, frac=PINAFORE_WAIST_FRAC)
        w0 = _mult(cb[min(max(R0, 2), N - 3) - 1] + ease, 6, 24)
        steps = skirt_rounds(w0, int(p.get("hem", int(1.5 * w0))), bool(p.get("ruffle", True)))
        if _skirt_legs(spec, parent, entry["on"]) is not None:
            # on standing legs the skirt's length is fitted to them below: the waist stays half way up the body,
            # raised only as far as the shortest skirt needs to end above the knees
            R = min(max(R0, 2), N - 3)
            top = min(N - 3, int(round(0.7 * N)))
            while R < top and _skirt_fit_rounds(spec, parent, entry["on"], R) < _skirt_min_drop(spec):
                R += 1
        else:
            R = skirt_waist_round(parent["rounds"], steps, yarn,
                                  frac=float(p.get("waist_frac", PINAFORE_WAIST_FRAC)))
        entry["at"] = dict(at, round=R)
    R = int(round(float(R)))
    R = min(max(R, 2), N - 3)
    w = _mult(cb[R - 1] + ease, 6, 24)
    # the body above the waist: bodice rounds follow it (worked up = toward the body's last round when it was worked
    # bottom-up with the neck at the end)
    # the bodice covers the chest up to the armpits (~0.78 of the body's rounds): the straps then run short over
    # the shoulders instead of long bra-like bands from a low waist band
    # (a smaller `bodice` than that is raised to it: 4 rounds from a waist on a round body stopped at its equator)
    B = max(int(p.get("bodice", 0)), max(3, int(round(PINAFORE_CHEST_FRAC * N)) - R))
    B = max(1, min(B, N - R - 2))
    if p.get("straps", True) and "bodice" not in p:
        # (PINAFORE_STRAP_ROUNDS of the body left above the bib: under a big head the straps of a bib that reaches
        # the neck are never seen)
        B = max(3, min(B, N - R - PINAFORE_STRAP_ROUNDS))
    bod = [f"ring {w}"]
    for k in range(1, B + 1):
        c = cb[min(R - 1 + k, N - 1)] + ease
        bod.append(str(max(12, int(round(c / 2.0)) * 2)))
    pid = p["id"]
    col = p.get("colour", "pink")
    bodice = {"id": f"{pid}_bodice", "name_en": "Pinafore bodice", "name_ru": "Лиф сарафана", "rounds": bod,
              "colour": col, "end": "open", "stuff": "none"}
    b_entry = {"part": f"{pid}_bodice", "on": entry["on"], "at": {"round": R}, "around": True, "dir": [0, 1, 0]}
    if "shift" in entry:
        b_entry["shift"] = entry["shift"]
    face = []
    top = R + B - 0.5
    if p.get("straps", True):
        sh = min(N - 1.5, top + max(3.0, (N - top) * 0.75))
        face.append({"id": f"{pid}_strap", "type": "strap", "on": entry["on"], "mirror": True,
                     "points": [[top, PINAFORE_BIB_AZ], [0.5 * (top + sh), PINAFORE_BIB_AZ + 14], [sh, 68],
                                [sh, 112], [0.5 * (top + sh), 166 - PINAFORE_BIB_AZ], [top, 180 - PINAFORE_BIB_AZ]],
                     "colour": p.get("strap_colour", col), "thickness_mm": 2.4, "width_mm": 8.0})
    if p.get("buttons", True):
        face.append({"id": f"{pid}_button", "type": "button", "on": entry["on"], "at": {"round": top - 0.6, "az": PINAFORE_BIB_AZ},
                     "mirror": True, "size_mm": 7.0, "colour": p.get("button_colour") or _button_colour(spec, col)})
    # the skirt ends above the knees: as many rounds as fit before it hides 2/3 of the standing legs (the hem asked
    # for is the most it flares to)
    # (and the hem asked for is the most it flares to, at most PINAFORE_HEM_REL x the waist: a 90 hem on a 66 waist
    # stood out round the legs like a lampshade)
    hem = min(int(p.get("hem", 10 ** 6)), _mult(int(PINAFORE_HEM_REL * w), 6, w + 12))
    k = max(2, (hem - w) // 6)
    hem = w + 6 * k
    drop = _skirt_fit_rounds(spec, parent, entry["on"], R)
    even = 1
    if drop is not None:
        hs = float(spec.get("yarn", {}).get("round_mm", 3.6))
        st, inc = SKIRT_DROP[0] * hs, SKIRT_DROP[1] * hs
        # ring + 1 straight + the shells round, then the flare's 2k increase rounds, then straight rounds
        # (a bell: the first half of the flare in consecutive rounds, the rest every other round)
        fl = lambda n: (2 * n - (n + 1) // 2) * inc              # noqa: E731
        while k > 2 and 3 * st + fl(k) + st > drop:
            k -= 1
        hem = w + 6 * k
        even = max(1, int((drop - 3 * st - fl(k)) / st))           # straight rounds down to above the knees
    return w, hem, 1.0, even, bodice, b_entry, face


# ---- garments: sweater, hoodie, vest, and charms (collar / vest) ---------------------------------------------------
GARMENT_KINDS = ("sweater", "hoodie", "vest")
GARMENT_TOP_REL = 0.62      # a garment tube follows the body up to its last round at least this share of the widest:
                            # it never closes over a pole (a sweater's top is an opening round the neck, not a cap)
GARMENT_FROM = {"sweater": (0.30, 0.24), "hoodie": (0.28, 0.22), "vest": (0.46, 0.32)}  # its hem: share of the body's
                            # rounds from the start (upright body, horizontal body)
GARMENT_EASE = 4            # stitches over the body's own count: the fabric lies on the body, it does not squeeze it
GARMENT_HEAD_CLEAR = 0.30   # on a horizontal body a garment stops this share of the head's radius short of where the
                            # head is sewn on (the neckband round the head's base covers the neck)
GARMENT_LEAST = 4           # fewer rounds than these, from its neckline to its hem, are no garment
GARMENT_LIES, GARMENT_EDGE = 0.65, 0.45     # it lies so many stitch widths off the body, its edge is so many thick: under a
                            # face its neckline is so much lower
GARMENT_SAG = 0.6           # a ball sits down on its hem by so much of what it sinks into its base
COLLAR_RIBS = {"rib": 2, "turtle": 3}   # rounds of ribbing in a sweater's collar
RIB_TALL = 2                # ... each as tall as so many rounds of single crochet
GARMENT_HEM = 2.0           # its hem is so high (mm) over the table or more: the toy does not sit on it
GARMENT_FOOT = 4.0          # a foot that sticks out this much (mm) more than it is high comes out through it; it ends over others
GARMENT_EARS = 1            # on a lying toy in one piece it ends so many rounds farther behind the ears than a band
GARMENT_OVER = ("haunch", "thigh", "hind", "shell")     # what is sewn on over a garment (a sitting pet's hind legs, a turtle's
                            # shell): its cloth goes under them, and its hem no lower than the middle of a hind foot
FLAT_WINGS = ("wing", "flipper")            # ... and wings sewn on flat
WORN_OVER = ("skirt", "dress", "pinafore", "vest", "backpack", "collar", "scarf", "bandana")     # what goes on over a sweater
OVER_EASE = 6               # ... has so many stitches more round it
SLEEVE_BARE = (0.3, 0.5)    # a sleeve comes down to the wrist, so much of the limb (least, most) is bare below it
SLEEVE_PAW = 0.4            # ... and so much of one without a wrist, as wide at its end as anywhere
SLEEVE_EASE = 3             # ... as wide as the limb is there and so many stitches more: it lies round it
SLEEVE_LIMB = 7             # ... on one of so many rounds or more; a stubbier one is itself worked in the garment's yarn from there
SLEEVE_ALONG = 0.25         # ... and so is one that leaves the body at less than this (sine of the angle)
OPEN_FRONT_GAP = 0.14       # an open-front (cardigan) row is this share of the round short: the fronts stand apart
HOOD_REL = 0.65             # a lowered hood: its widest round this share of the body's, this many straight rounds,
HOOD_EVEN = 3               # ... pressed this flat: a pouch that hangs down the back by its rim
HOOD_FLAT, HOOD_LIES = 0.55, 0.72       # (on a lying toy it lies on the back)
HOODIE_CORD = (1.2, 4.2, 10.0)  # its cords: from so many rounds under the neckline, so many long, so far to each side (degrees)
HOODIE_POCKET = (16, 0.44, 0.18, 5)  # its pocket: on one of so many rounds or more, at this share of them, so much of the
                            # body's widest round wide, rows
CHARM_KINDS = ("bell", "heart", "tag")
CHARM_BODY = 54             # a charm of the common size suits a body with so many stitches in its widest round
CHARM_BEAD = 0.6             # ... on one smaller than this its bell is a bead and its tag a round smaller
CHARM_DROP = 0.48            # a bell hangs by its loop this much of its radius down from the band
CHARM_OUT, CHARM_REACH = 1.8, 14.0      # a flat one hangs so far (mm) out from its band, over the ribs, and so far down


def _garment_frame(spec, entry):
    """(parent part, counts, root entry, horizontal, world axis start->end, head entry on the parent or None)."""
    from .rounds import counts
    asm = spec.get("assembly", [])
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    parent = parts.get(entry.get("on"))
    if parent is None or "rounds" not in parent:
        raise ValueError(f"garment {entry.get('part')}: its assembly entry must be on a crocheted body")
    root = next((e for e in asm if "on" not in e), {})
    is_root = root.get("part") == parent["id"] or root.get("name") == parent["id"]
    ax = np.asarray(root.get("axis") or [0, 1, 0], float) if is_root else np.array([0.0, 1.0, 0.0])
    ax = ax / (float(np.linalg.norm(ax)) or 1.0)
    horizontal = abs(float(ax[1])) < 0.6
    head_e = next((e for e in asm if e.get("on") == parent["id"] and is_head(e.get("part"))), None)
    return parent, counts(parent["rounds"]), root, horizontal, ax, head_e


def _front_az(spec, entry):
    """Degrees to add to an az meant from the toy's front on the piece `entry` is sewn on: 180 when that piece is
    the root and its entry turns az 0 to the back (`front` [0, 0, -1]: how a pose sets up a sitting pet's body),
    else 0."""
    asm = spec.get("assembly", [])
    root = next((e for e in asm if "on" not in e), {})
    fr = root.get("front")
    if entry.get("on") == root.get("part") and isinstance(fr, (list, tuple)) and len(fr) == 3:
        n = float(np.linalg.norm(fr)) or 1.0
        if float(fr[2]) / n < -0.5:
            return 180.0
    return 0.0


def _az(a):
    return float((float(a) + 180.0) % 360.0 - 180.0) if abs(float(a)) > 180.0 else float(a)


def _limb_entries(spec, parent_id, cb, horizontal):
    """Entries of the limbs a garment's sleeves go on: an upright toy's arms (sewn on the upper half of the body; a
    sitting pet's front legs, never the legs it sits on), a horizontal body's front legs (pointing down, sewn on its
    front half)."""
    from .rounds import counts
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    N = len(cb)
    out = []
    skip = ("head", "ear", "tail", "muzzle", "snout", "wing", "horn", "cheek", "nose", "spike", "toe", "bow", "hat", "eye", "bump",
            "trunk", "gill", "leaf", "tentacle")
    for e in spec.get("assembly", []):
        q = parts.get(e.get("part"))
        if e.get("on") != parent_id or q is None or "rounds" not in q or q.get("motif") or q.get("preset"):
            continue
        if e.get("around") or e.get("applique") or e.get("wear"):
            continue
        name = str(e.get("name", e["part"])).lower()
        if any(w in name for w in skip):
            continue
        if not horizontal and any(w in name for w in LEGS) and not any(w in name for w in FORELEGS):
            continue
        r = (e.get("at") or {}).get("round")
        d = np.asarray(e.get("dir") or [0, -1, 0], float)
        d = d / (float(np.linalg.norm(d)) or 1.0)
        if not isinstance(r, (int, float)) or float(r) < 0.45 * N or len(counts(q["rounds"])) < 4:
            continue
        if horizontal and float(d[1]) > -0.5:
            continue
        out.append((e, q))
    return out


def _sleeve_rounds(limb):
    """The sleeve of a limb worked from its paw up: (how many of its rounds stay bare, the rounds of a sleeve put round it).
    Those are a chain ring at the shoulder, then down the limb, as wide as the limb is there, to a ribbed cuff at the wrist,
    where it is narrower than its paw. None: the limb is too short to put one round it."""
    from .rounds import counts
    cl = counts(limb["rounds"])
    N, widest = len(cl), max(cl)
    paw = next((i for i in range(cl.index(widest), N) if cl[i] < widest), round(SLEEVE_PAW * N))
    bare = int(np.clip(paw, round(SLEEVE_BARE[0] * N), int(SLEEVE_BARE[1] * N)))
    if N < SLEEVE_LIMB:
        return bare, None
    wide = [2 * ((c + SLEEVE_EASE + 1) // 2) for c in cl[:bare:-1]]        # (ribbing takes an even number of stitches)
    return bare, [f"ring {wide[0]}"] + [str(c) for c in wide[1:]] + [f"rib {wide[-1]}"]


def _hugs(entry, a0):
    """Whether a limb of an upright toy is sewn on along its body, round it to the front (an arm that holds something): a
    sleeve put round it would lie inside the garment."""
    turn, d = np.radians(float((entry.get("at") or {}).get("az", 0.0)) - a0), np.asarray(entry.get("dir") or [0, -1, 0], float)
    d = d / (float(np.linalg.norm(d)) or 1.0)
    return abs(float(d[0] * np.sin(turn) + d[2] * np.cos(turn))) < SLEEVE_ALONG and abs(float(d[1])) < 0.7


def _hem_round(spec, entry, rnd):
    """The round of an upright body for the hem of a garment that should start at round `rnd`: where the body has left the
    table (some have a flat base), and over the hind feet of a pet that sits on them or feet too short to come out through
    the cloth."""
    info = _host_info(spec, entry)
    body = _standing_body(spec, info)
    if body is None:
        return rnd
    sits = any(any(k in str(q["id"]).lower() for k in FORELEGS) for _, q in _sewn_on_piece(spec, info["on"]))
    low = []
    for e, q in _sewn_on_piece(spec, info["on"]):
        if sits and "hind_foot" in str(q["id"]).lower():
            low.append(float(e["at"]["round"]))
        elif any(k in str(q["id"]).lower() for k in LEGS) and not any(k in str(q["id"]).lower() for k in FORELEGS):
            half = _seam_half(q, info["sw"])
            if body_profile(q["rounds"], info["rh"], info["sw"])[-1] - float(e.get("sink", 0.0)) < half + GARMENT_FOOT:
                low.append(float(e["at"]["round"]) + half / info["rh"])
    rnd = max([rnd] + [int(np.ceil(r)) for r in low])
    while rnd < info["N"] and body["at"](rnd) < GARMENT_HEM:
        rnd += 1
    return rnd


def _held(spec, on):
    """The ids of what a toy holds in front of its tummy (a heart): sewn on there, no limb, no patch and no part of a face. On
    a toy in one piece that is under the face: what is higher up is on its head (a dragon's spikes)."""
    skip = ARMS + LEGS + SNOUTS + ("head", "ear", "eye", "tail", "paw", "belly", "tummy", "nose", "bow", "pocket")
    found = [(e, q["id"]) for e, q in _sewn_on_piece(spec, on)
             if not e.get("mirror") and not e.get("applique") and abs(float(e["at"].get("az", 180.0))) <= 30.0
             and not is_head(q["id"]) and not any(k in str(q["id"]).lower().replace("heart", "") for k in skip)]
    info = _host_info(spec, {"on": on}) if found else None
    body = _standing_body(spec, info) if found else None
    face = _low_face(spec, on, body["at"], info["sw"]) if body is not None else None
    return [i for e, i in found if face is None or body["at"](e["at"]["round"]) < face]


def _is_patch(entry):
    """A piece sewn on flat that is part of the coat under it (a tummy, a cheek). A penguin's wings lie flat too, but what the
    toy wears goes under them."""
    return bool(entry.get("applique")) and not any(k in str(entry["part"]).lower() for k in FLAT_WINGS)


def _ball_garment(spec, entry, cb, ease=0):
    """A garment on an upright toy worked in one piece, which has neither neck nor chest: from its neckline, which goes from
    under the face up to the nape, down to the table. {"counts": its stitches round by round, "at" and "dir" of the neckline,
    "nape": the round of the body it is at behind, "under": what is sewn on over it, "hidden": a muzzle hangs down over
    it}. None: the toy has a neck."""
    ball, info = _ball_neck(spec, entry, 1), _host_info(spec, entry)
    body = None if ball is None else _standing_body(spec, info)
    if body is None:
        return None
    # (above the widest round the cloth lies higher than the round of the body it is at)
    lean = 0.5 * (body["wide"](ball["top"] - 1.0) - body["wide"](ball["top"] + 1.0))
    drop = info["sw"] * (GARMENT_LIES * max(0.0, lean) / float(np.hypot(1.0, lean)) + GARMENT_EDGE)

    def lower(rnd):
        return body["round"](body["at"](rnd) - drop)
    turn = np.arange(0.0, 181.0, 10.0)
    edge = np.array([lower(ball["below"](a)[0]) for a in turn])
    way = -1.0 if body["at"](len(cb)) > body["at"](1) else 1.0           # (a ghost is worked from the top of its head down)
    # (long enough to come down to the table at the sides: in front, where it starts lowest, the toy sits on its hem)
    beside, n = edge[len(turn) // 2], 1
    while n < len(cb) and body["at"](beside + way * n) > GARMENT_SAG * BALL_SAG * body["tall"]:
        n += 1
    wide = [float(np.interp(edge + way * k, np.arange(1, len(cb) + 1), cb).mean()) + ease for k in range(n)]
    under = [q["id"] for e, q in _sewn_on_piece(spec, entry["on"]) if not _is_patch(e) and "ear" not in str(q["id"]).lower()
             and body["at"](e["at"]["round"]) < body["at"](np.interp(abs(_az(float(e["at"].get("az", 0.0)))), turn, edge))
             + 0.8 * _seam_half(q, info["sw"])]
    return {"counts": [2 * int(round(c / 2.0)) for c in wide], "at": {"round": round(lower(ball["at"]["round"]), 1)},
            "dir": ball["dir"], "nape": round(float(edge[-1]), 1), "front": round(float(edge[0]), 1), "under": under,
            "hidden": any(k in u.lower() for u in under for k in SNOUTS)}


def _stripe_zones(stripes, first, last):
    """A garment's `stripes` ([{"colour", "every", "width", "phase"}]) as `stripes` colour zones over its rounds."""
    zs = []
    for st in stripes or []:
        if not isinstance(st, dict) or not st.get("colour"):
            continue
        z = {"every": max(2, int(st.get("every", 4))), "width": max(1, int(st.get("width", 1))),
             "rounds": [int(first), int(last)]}
        if st.get("phase"):
            z["phase"] = int(st["phase"])
        if st.get("az"):
            z["az"] = list(st["az"])
        zs.append({"stripes": z, "colour": st["colour"]})
    return zs


def charm(pid, ch, spec, stitches=None):
    """A small charm hung on a collar or a vest front: `{"kind": "bell" | "heart" | "tag", "colour", "accent"}`, or just its
    kind (gold unless a colour is given) -
    a bell is a little stuffed ball with a band (`accent`) round its waist; a heart a heart motif (an `accent`
    border round); a tag a round tag (a 2-round circle motif, `accent` outer round). `stitches` in the widest round of the
    body it hangs on: a small toy gets a smaller bell, a big one a bigger charm. Returns the part."""
    ch = {"kind": ch} if isinstance(ch, str) else {} if ch is True else ch
    kind = str(ch.get("kind", "bell"))
    if kind not in CHARM_KINDS:
        raise ValueError(f"charm kind {kind!r} (one of {', '.join(CHARM_KINDS)})")
    col = _ensure_colour(spec, ch.get("colour") or "gold")
    acc = _ensure_colour(spec, ch["accent"]) if ch.get("accent") else None
    big = 1.0 if not stitches else stitches / CHARM_BODY
    more = 1 if big > 1.35 else 0
    names = {"bell": ("Bell", "Бубенчик"), "heart": ("Heart charm", "Подвеска-сердечко"),
             "tag": ("Name tag", "Жетон")}
    q = {"id": f"{pid}_charm", "name_en": names[kind][0], "name_ru": names[kind][1], "colour": col,
         "layer": "accessory"}
    if kind == "bell":
        steps = (["mr 6", "12", "18", "even 2", "12", "6"] if more else list(BALL_BEAD) if big < CHARM_BEAD else
                 ["mr 6", "9", "even 1", "6"] if big < 0.85 else ["mr 6", "12", "even 1", "9", "6"])
        q.update({"rounds": steps, "end": "closed", "stuff": "firm"})
        if acc:
            q["colours"] = [{"rounds": [min(len(steps), 3 + more)] * 2, "colour": acc}]
    elif kind == "heart":
        n = (1 if acc else 0) + more
        q["motif"] = {"kind": "heart", "rounds": n}
        if acc:
            q["colours"] = [{"rounds": [n + 1, n + 1], "colour": acc}]
    else:
        n = (3 if acc else 2) + more - (1 if big < CHARM_BEAD else 0)
        q["motif"] = {"kind": "circle", "rounds": n}
        if acc:
            q["colours"] = [{"rounds": [n, n], "colour": acc}]
    return q


def charm_entry(q, on, at_round, az=0.0, lean=0.0):
    """A charm at the front (`az` 0) of the band it is sewn on, hung from the band's lower edge: a bell by a short loop, its
    body clear below the band; a flat heart by its notch, a tag by its rim, lying on the chest, which leans out by `lean`
    degrees there (sewn on flat it was half under the chin)."""
    e = {"part": q["id"], "on": on, "at": {"round": round(float(at_round), 2), "az": az}}
    if not q.get("motif"):
        return {**e, "dir": [0.0, -0.55, 1.0], "sink": 1.0}
    if q["motif"]["kind"] == "heart":
        q["motif"]["sew"] = "notch"
    y, z = round(float(np.cos(np.radians(lean))), 3), round(float(np.sin(np.radians(lean))), 3)
    return {**e, "attach": "edge", "dir": [0.0, -y, z], "face": [0.0, z, y], "sink": -CHARM_OUT}


def _chest_lean(spec, entry, low):
    """How far (degrees) the chest leans out below a band at the neck of an upright body that reaches `low` mm down from it;
    0 where it goes in."""
    info = _host_info(spec, entry, default_on="body")
    body = None if info["horizontal"] else _standing_body(spec, info)
    if body is None:
        return 0.0
    y0, down = body["neck"] - low, np.linspace(0.3, 1.0, 8) * CHARM_REACH
    out = [body["wide"](y0 - s) - body["wide"](y0) - 1.0 for s in down]
    return round(float(np.degrees(np.arctan(max(0.0, max(o / s for o, s in zip(out, down)))))), 1)


def garment(p, entry, spec, kind):
    """A sweater, a hoodie or a vest, all as crocheted (`around: true` pieces that lie on the body and over every
    limb placed after them: toy.py _wrap_around_solids). The garment itself is a tube worked from a chain ring at
    its hem along the body (toward the neck end: up an upright body, forward along a horizontal one), its rounds
    the body's own counts + `ease`, so it lies on the body; it stops while the body is still at least
    GARMENT_TOP_REL of its widest (an opening round the neck, never a cap closed over the chest) and, on a
    horizontal body, short of where the head is sewn on. Optional pieces:
    - `collar` ("rib" | "turtle" | "none"; sweater): a ribbed neckband round the neck - the body's last round on an
      upright toy, the head's base on a quadruped (_neck_band) - 1 or 3 ribbed rounds;
    - `sleeves`: a short tube round the top of each arm / front leg, from a chain ring, with a ribbed cuff; a stubby arm, or
      one that hugs something, is worked in the garment's yarn from the wrist up instead;
    - `hem_rib`: the hem round in ribbing; `stripes` [{"colour", "every", "width"}]: striped rounds;
    - hoodie `hood`: a lowered hood (a cup, pressed flat, sewn by its rim along the back of the neckline, hanging down
      the back) with its edge all round the neck; `strings`: two cords with a knot at the front (`string_colour`);
      `pocket`: a pocket on the belly (where there is room for it); `open_front`: worked in turned rows a little
      shorter than the round, the fronts stand apart; with `buttons` N buttons down one front (`button_colour`);
      `trim_colour` on the hem, the neckline, the cuffs and the hood's rim;
    - vest `trim_colour` (hem and top rounds), `straps` (two straps over the shoulders / round the chest), `charm`.
    Returns (rounds, colours, extra [(part, entry)], face items, part keys)."""
    from .rounds import counts
    pid = p["id"]
    col = p.get("colour", "red")
    y = spec.get("yarn", {})
    sw, rh = float(y.get("stitch_mm", 4.0)), float(y.get("round_mm", 3.6))
    parent, cb, _, horizontal, ax, head_e = _garment_frame(spec, entry)
    _shows(p, entry, spec, "body")
    N, mx = len(cb), max(cb)
    head_at = None if head_e is None else (head_e.get("at") or {}).get("round")
    # (a lying body worked from the chest to the tail, a duck's: its rounds are counted from the tail, as on the others)
    turned = horizontal and (head_at == "start" or isinstance(head_at, (int, float)) and head_at < 0.5 * N)
    if turned:
        cb, ax = cb[::-1], -ax
        head_at = N + 1.0 - head_at if head_at != "start" else "end"

    def body_round(r):
        return N + 1 - r if turned else r
    a0 = _front_az(spec, entry)          # (az on the body, measured from the toy's front)
    more = OVER_EASE * bool(p.get("over"))
    ease = int(p.get("ease", GARMENT_EASE + more))
    top = max(i + 1 for i, c in enumerate(cb) if c >= GARMENT_TOP_REL * mx)
    if horizontal and isinstance(head_at, (int, float)):
        hq = next((q for q in spec.get("parts", []) if q.get("id") == head_e["part"]), None)
        if hq is not None and "rounds" in hq:
            Rh = max(counts(hq["rounds"])) * sw / (2 * np.pi)
            top = min(top, int(np.floor(float(head_at) - GARMENT_HEAD_CLEAR * Rh / rh)))
    cover = p.get("cover")
    f0 = float(cover[0]) if cover else GARMENT_FROM[kind][1 if horizontal else 0]
    if cover:
        top = min(top, max(3, int(round(float(cover[1]) * N))))
    opens = kind == "hoodie" and bool(p.get("open_front"))
    coll = p.get("collar", "rib" if kind == "sweater" else "none")
    if coll not in ("rib", "turtle", "none", False, None):
        raise ValueError(f"part {pid}: collar {coll!r} (rib, turtle or none)")
    ribs = COLLAR_RIBS.get(coll, 0)
    hem_rib = bool(p.get("hem_rib", kind == "sweater"))
    # head and body in one piece: the garment ends under the face, on a lying toy behind the ears
    ball = _ball_garment(spec, entry, cb, int(p.get("ease", more)))
    lies = _ball_neck(spec, entry, 2) if horizontal else None
    if lies is not None:
        top = min(top, int(lies["at"]["round"]) - GARMENT_EARS)
    bottom = int(np.clip(int(round(f0 * N)), 2, max(2, top - (3 if lies is None else GARMENT_LEAST))))
    if not horizontal and ball is None and not cover:
        bottom = min(_hem_round(spec, entry, bottom), max(2, top - 3))
    if (len(ball["counts"]) if ball is not None else top - bottom + 1 if lies is not None else GARMENT_LEAST) < GARMENT_LEAST:
        raise ValueError(f"part {pid}: a {kind} has no room under the face of {parent['id']}")
    if kind == "vest" and not cover and ball is None and lies is None:
        top = max(bottom + 3, top - (1 if horizontal else 2))       # (a vest ends at the armpits)

    def gc(r):
        c = cb[min(max(r, 1), N) - 1] + ease
        return max(12, int(round(c / 2.0)) * 2)
    # (a ribbed round is as tall as two others: a short garment has fewer of them)
    tall, own = len(ball["counts"]) if ball is not None else top - bottom + 1, ball is not None or lies is not None
    while (own * ribs or hem_rib) and 2 + RIB_TALL * (own * ribs + hem_rib) > tall:
        if own and ribs > 1:
            ribs -= 1
        elif hem_rib:
            hem_rib = False
        else:
            ribs = 0
    if ball is not None:
        # ... on an upright one it is worked from its neckline down, and hangs from it
        opens, wide = False, ball["counts"]
        steps = [f"ring {wide[0]}"] + ([f"rib {wide[0]}" + (f" x{ribs}" if ribs > 1 else "")] if ribs else [])
        steps += [str(c) for c in wide[1 + RIB_TALL * ribs:len(wide) - RIB_TALL * hem_rib]]
        steps += [f"rib {counts(steps)[-1]}"] if hem_rib else []
    else:
        # (an open one hangs straight down from the widest round of a body that stands up)
        def around(r):
            return max(gc(q) for q in range(r, top + 1)) if opens and not horizontal else gc(r)
        w0 = around(bottom)
        steps, prev = [f"ring {w0}"] + ([f"rib {w0}"] if hem_rib else []), w0
        for r in range(bottom + 1 + (RIB_TALL - 1) * hem_rib, top + 1):
            # (the decreases of every other round fall at the centre front, which an open front leaves out: rounds._spread)
            c = prev if opens and len(steps) % 2 == 0 else int(np.clip(around(r), int(np.ceil(prev / 2)), 2 * prev))
            steps.append(str(c))
            prev = c
        if lies is not None and ribs:                             # (no neck to put a band round: its last rounds are ribbed)
            steps = steps[:-RIB_TALL * ribs]
            steps.append(f"rib {counts(steps)[-1]}" + (f" x{ribs}" if ribs > 1 else ""))
    n_g = len(expand_rounds(steps))                               # (a `rib` step is one round of the pattern)
    # its first and last plain round; a round so many below its neckline
    first, last = (2 + ribs, n_g - hem_rib) if ball is not None else (2 + hem_rib, n_g - (ribs if lies is not None else 0))

    def below(k):
        return round(1.0 + k if ball is not None else n_g - k, 1)
    gap = 0
    if opens:
        # a cardigan / open jacket: after the hem the body is worked in turned rows that leave `gap` stitches at
        # the centre front unworked (part key `opening`): the two fronts stand apart down the chest
        gap = max(4, int(round(OPEN_FRONT_GAP * min(counts(steps)[first - 1:]) / 2.0)) * 2)
    zones = _stripe_zones(p.get("stripes"), first, min(last, n_g - 1))
    trim = p.get("trim_colour")
    if trim:
        zones += [{"rounds": [1, max(1, first - 1)], "colour": trim}, {"rounds": [min(n_g, last + 1), n_g], "colour": trim}]
    keys = {"_hem": body_round(bottom) if ball is None else ball["at"]["round"], "_fall": ball is not None}
    if gap:
        keys["opening"] = {"from": first - 1, "stitches": gap}
    keys["_dir"] = [round(float(v), 3) for v in ax] if horizontal else [0, 1, 0] if ball is None else ball["dir"]
    extra, face = [], []
    have = {q.get("id") for q in spec.get("parts", [])}
    keys["_under"] = _held(spec, parent["id"]) + (ball["under"] if ball is not None else [
        q["id"] for e, q in _sewn_on_piece(spec, parent["id"])
        if any(w in str(q["id"]).lower() for w in GARMENT_OVER + (FLAT_WINGS if e.get("applique") else ()))])
    if ball is not None:                                # (an arm or a foot over the cloth, sunk in the toy, came out of it in rags)
        for e, q in _sewn_on_piece(spec, parent["id"]):
            if q["id"] in ball["under"] and q.get("end") == "open" and any(k in q["id"].lower() for k in ARMS + LEGS):
                e.pop("sink", None)
    # ---- the neckband (sweater collar, hoodie / vest neckline in the trim colour) ----
    hooded = kind == "hoodie" and bool(p.get("hood", True)) and lies is None
    rolled = kind == "hoodie" and bool(p.get("hood", True)) and not p.get("open_front")      # (a hood's edge, all round the neck)
    if (ribs or rolled) and ball is None and lies is None:
        nk = {"id": f"{pid}_neck", "name_en": "Hood edge" if rolled else "Turtleneck" if coll == "turtle" else "Neckband",
              "name_ru": "Край капюшона" if rolled else "Воротник-гольф" if coll == "turtle" else "Горловина",
              "colour": p.get("collar_colour", col),
              "end": "open", "stuff": "none", "group": pid, "layer": "clothing"}
        ne = {"part": nk["id"], "on": entry["on"], "at": {"round": "end"}}
        info = _neck_band({"id": nk["id"], "preset": "collar"}, ne, spec)
        ring = _mult(info["ring"] + 2, 2, 18)
        nk["rounds"] = [f"ring {ring}", "even 2" if rolled else f"rib {ring} x{ribs}"]
        ne.update({"around": True, "dir": [0, -1, 0]})
        if hooded:
            ne["under"] = [f"{pid}_hood"]
        if nk["id"] not in have:
            extra.append((nk, ne))
    # ---- sleeves ----
    if p.get("sleeves", kind != "vest") and kind != "vest":
        for le, lq in _limb_entries(spec, parent["id"], cb, horizontal):
            bare, worked = _sleeve_rounds(lq)
            if ball is not None and lq["id"] not in ball["under"]:
                continue                                          # (above its neckline: it comes out of the toy, not of the garment)
            if worked is None or not horizontal and _hugs(le, a0):
                n_l = len(counts(lq["rounds"]))
                lq["colours"] = list(lq.get("colours") or []) + [{"rounds": [bare + 1, n_l], "colour": col}] + (
                    [{"rounds": [bare + 1] * 2, "colour": trim}] if trim else [])
                continue
            nm = le.get("name", le["part"])
            sid = f"{pid}_sleeve"
            sq = {"id": sid, "name_en": "Sleeve", "name_ru": "Рукав", "colour": col, "end": "open", "stuff": "none",
                  "rounds": worked, "group": pid, "layer": "clothing"}
            sz = _stripe_zones(p.get("stripes"), 2, len(worked) - 1)
            if trim:
                sz.append({"rounds": [len(worked)] * 2, "colour": trim})
            if sz:
                sq["colours"] = sz
            se = {"part": sid, "name": f"{nm}_sleeve", "on": nm, "at": {"round": "end"}, "around": True, "fall": True}
            if le.get("mirror"):
                se["mirror"] = True
            extra.append((sq if sid not in have and not any(x[0] and x[0]["id"] == sid for x in extra) else None, se))
    # ---- hoodie: hood, cords, pocket, buttons ----
    if hooded:
        # a pouch that hangs down the back by its rim (on a lying toy in one piece the garment's edge frames the face instead)
        Hm = _mult(int(round(HOOD_REL * mx)), 6, 18)
        hd = {"id": f"{pid}_hood", "name_en": "Hood", "name_ru": "Капюшон", "colour": col, "end": "open",
              "stuff": "none", "rounds": ["mr 6", f"inc 6 to {Hm}", f"even {HOOD_EVEN}"],
              "flatten": HOOD_LIES if horizontal else HOOD_FLAT, "group": pid, "layer": "clothing"}
        nH = len(expand_rounds(hd["rounds"]))
        hd["bend"] = {"drape": True, "deg": 30, "over": 3, "at": nH, "relax_mm": 10.0, "toward": [0.0, -1.0, 0.0]}
        if trim:
            hd["colours"] = [{"rounds": [nH, nH], "colour": trim}]
        if horizontal:
            nape, back = top - 0.5, -float(np.sign(ax[2]) or 1.0)
            if isinstance(head_at, (int, float)):
                # (behind the head, where its neck comes to the back: sewn on under the head it stood up against it)
                neck = _neck_band({"id": hd["id"], "preset": "collar"}, {"part": hd["id"], "on": entry["on"]}, spec)
                r_neck = neck["cp"][int(neck["rr"]) - 1] * sw / (2 * np.pi)
                nape = float(np.clip(float(head_at) - r_neck / rh, bottom + 1.0, nape))
            h_at, h_dir, h_front = {"round": round(body_round(nape), 1), "az": _az(0 + a0)}, [0.0, 0.15, back], [0, 1, 0]
        else:
            nape = top - 0.5 if ball is None else ball["nape"]
            h_at, h_dir, h_front = {"round": round(nape, 1), "az": _az(180 + a0)}, [0.0, -1.0, -0.4], [0, 0, -1]
        he = {"part": hd["id"], "on": entry["on"], "at": h_at, "dir": h_dir, "front": h_front, "sink": 0.0}
        keys["_under"].append(hd["id"])
        if hd["id"] not in have:
            extra.append((hd, he))
    if hooded and not opens and not horizontal and p.get("strings", ball is None or not ball["hidden"]):
        cord, (r0, long, side) = p.get("string_colour") or trim or _button_colour(spec, col), HOODIE_CORD
        long = min(long, n_g - r0 - 1.5)
        face += [{"id": f"{pid}_string", "type": "strap", "on": pid, "mirror": True, "colour": cord, "thickness_mm": 2.6,
                  "points": [[below(r0 + k * long), a] for k, a in ((0.0, side - 1.0), (0.5, side + 1.0), (1.0, side))],
                  "layer": "clothing"},
                 {"id": f"{pid}_knot", "type": "satin", "on": pid, "mirror": True, "colour": cord, "shape": "oval",
                  "at": {"round": below(r0 + long + 0.2), "az": side}, "width_mm": 3.6, "height_mm": 4.2,
                  "thickness_mm": 1.4, "layer": "clothing"}]
    roomy = n_g >= HOODIE_POCKET[0] and not any(k in str(e["part"]).lower() for e, _ in _sewn_on_piece(spec, parent["id"])
                                                for k in FORELEGS)
    if kind == "hoodie" and not opens and not horizontal and ball is None and p.get("pocket", roomy):
        pk = {"id": f"{pid}_pocket", "name_en": "Pocket", "name_ru": "Карман", "colour": col, "group": pid, "layer": "clothing",
              "flat": {"width_st": max(5, int(round(HOODIE_POCKET[2] * mx))), "rows": HOODIE_POCKET[3]}}
        pe = {"part": pk["id"], "on": pid, "at": {"round": round(HOODIE_POCKET[1] * n_g, 1), "az": 0.0}, "lift": 1.0, "conform": True}
        if pk["id"] not in have:
            extra.append((pk, pe))
    if kind == "hoodie" and int(p.get("buttons", 0) or 0) > 0:
        nb = int(np.clip(int(p["buttons"]), 1, 6))
        c_mid = int(counts(steps)[len(steps) // 2])
        half = 180.0 * gap / c_mid
        az_b = round(half + 360.0 * 1.6 / c_mid, 1)
        rs = np.linspace(first + 0.5, n_g - 1.5, nb) if nb > 1 else [0.5 * (first + n_g)]
        for i, r in enumerate(rs):
            face.append({"id": f"{pid}_button{i + 1}", "type": "button", "on": pid,
                         "at": {"round": round(float(r), 1), "az": az_b if gap else 0.0}, "size_mm": 6.0,
                         "layer": "clothing", "colour": p.get("button_colour") or _button_colour(spec, col)})
    # ---- vest: straps, charm ----
    if kind == "vest" and p.get("straps"):
        tt = float(top)
        if horizontal:
            # a harness: a strap from each side of the vest's front edge forward round the chest under the head
            pts = [[top - 0.5, 60], [min(N - 1.0, top + 1.5), 105], [min(N - 0.8, top + 2.5), 150],
                   [min(N - 0.8, top + 2.5), 178]]
        else:
            sh = min(N - 1.5, tt + max(3.0, (N - tt) * 0.75))
            pts = [[tt - 0.5, PINAFORE_BIB_AZ], [0.5 * (tt + sh), PINAFORE_BIB_AZ + 14], [sh, 68], [sh, 112],
                   [0.5 * (tt + sh), 166 - PINAFORE_BIB_AZ], [tt - 0.5, 180 - PINAFORE_BIB_AZ]]
        face.append({"id": f"{pid}_strap", "type": "strap", "on": entry["on"], "mirror": True,
                     "points": [[round(float(body_round(a)), 2), _az(float(b) + a0)] for a, b in pts], "layer": "clothing",
                     "colour": trim or col, "thickness_mm": 2.4, "width_mm": 7.0})
    if p.get("charm") and kind in ("vest", "hoodie", "sweater"):
        # (a flat heart / tag is sewn on the garment's front as a badge - an applique that follows the garment's
        # fabric; a bell hangs from the body just above the garment's front edge, clear of the fabric that is
        # laid over everything else)
        cq = charm(pid, p["charm"], spec)
        az_c = 180.0 if horizontal else 0.0
        if cq.get("motif"):
            ce = {"part": cq["id"], "on": pid, "at": {"round": below(max(2.0, 0.3 * n_g)), "az": az_c},
                  "applique": True, "lift": 0.8}
        else:
            ce = charm_entry(cq, entry["on"], body_round(min(N - 0.5, bottom + n_g - 0.5)), _az(az_c + a0))
        if cq["id"] not in have:
            extra.append((cq, ce))
    return steps, zones, extra, face, keys


def _dress_in_order(spec):
    """A sweater or a hoodie goes on first, whatever else the toy wears round the same piece: other clothes (a preset of them is
    made a little wider: its part gets `over`), the bib of its dungarees, a backpack. Returns {a sweater's id: the ids of what
    goes on over it}."""
    from .rounds import counts
    from .toy import BAND_ROUNDS
    asm, parts = spec.get("assembly", []), {q.get("id"): q for q in spec.get("parts", [])}
    kinds = {e.get("part"): parts.get(e.get("part"), {}).get("preset") for e in asm}
    for e in asm:
        if kinds[e.get("part")] in ("skirt", "dress", "pinafore") + GARMENT_KINDS:
            e.setdefault("around", True)                                 # (no limb of the toy, whatever is fitted next)
    out = {}
    for e in [e for e in asm if kinds[e.get("part")] in ("sweater", "hoodie")]:
        over = []
        for q in asm:
            part = parts.get(q.get("part"), {})
            # (a collar worked by hand is the shirt's under it)
            if q.get("on") == e.get("on") and kinds[q.get("part")] not in ("sweater", "hoodie") and (
                    part.get("preset") in WORN_OVER or "flat" in part
                    or q.get("around") and "rounds" in part and len(counts(part["rounds"])) > BAND_ROUNDS):
                over.append(q)
                if part.get("preset"):
                    part["over"] = True
        first = min((_index(asm, q) for q in over), default=len(asm))
        if first < _index(asm, e):
            asm.insert(first, asm.pop(_index(asm, e)))
        out[e["part"]] = [q["part"] for q in over]
    return out


def _index(asm, entry):
    return next(i for i, q in enumerate(asm) if q is entry)


def _neckband_first(spec, pid, over):
    """The neckband of the sweater `pid` is worked as soon as the head is on, then what is sewn on the sweater itself (its pocket),
    and what goes on `over` it (part ids) after that, with what is sewn on that."""
    asm = spec["assembly"]
    neck = next((e for e in asm if e.get("part") == f"{pid}_neck"), None)
    if neck is None:
        return
    head = [e for e in asm if e.get("on") == neck["on"] and is_head(e.get("part"))]
    asm.remove(neck)
    own = [e for e in asm if e.get("on") == pid]
    for e in own:
        asm.pop(_index(asm, e))
    at = 1 + max(_index(asm, e) for e in asm if e.get("part") == pid or any(e is q for q in head))
    asm[at:at] = [neck] + own
    later, names = [], set()
    for e in asm[:at]:
        if e["part"] in over or e.get("on") in names:
            later.append(e)
            names.add(e.get("name", e["part"]))
    for e in later:
        asm.pop(_index(asm, e))
    at = _index(asm, neck) + 1 + len(own)
    asm[at:at] = later


def expand_rounds(steps):
    from .rounds import expand as _exp
    return _exp(steps)


# ---------------------------------------------------------------------------------------------------------------
# Variability Presets Pack: hats, wings, glasses, headphones, backpack, head_top, keychain, held_prop

HAT_KINDS = ("mushroom", "frog", "witch", "bucket", "santa", "grad", "bonnet", "cap", "deerstalker", "helmet", "straw",
             "cowboy")
CAP_KINDS = ("cap", "deerstalker", "helmet")
WING_KINDS = ("bat", "angel", "bee", "fairy")
GLASSES_KINDS = ("round", "sunglasses")
HEAD_TOP_KINDS = ("sprout", "flower", "halo", "crown", "orange")
KEYCHAIN_KINDS = ("loop", "car_hanger")
SWIM_RING_KINDS = ("lifebuoy", "donut", "watermelon", "plain")
VARIABILITY_PRESETS = ("hat", "wings", "glasses", "headphones", "backpack", "head_top", "keychain", "held_prop",
                       "swim_ring", "swing")

# Default hex shades for colours added automatically by variability presets (all names are in pattern_text.RU_COLOUR)
_PRESET_PALETTE = {
    "red": "#c8423b",
    "white": "#f4f1ea",
    "black": "#222222",
    "green": "#4f9a5b",
    "purple": "#5e3f87",
    "orange": "#e57d2c",
    "cream": "#f2e5cb",
    "gold": "#e2b63b",
    "silver": "#c5cbd1",
    "pink": "#f09aa8",
    "mint": "#9fd8c4",
    "yellow": "#f2cb46",
    "tan": "#d2a878",
    "straw": "#e2c07c",
    "brown": "#6c4529",
    "sky": "#8fc7e8",
    "blue": "#4b83c3",
    "lilac": "#b9a4dd",
    "rust": "#b9602a",
    "charcoal": "#45403d",
}


def _ensure_colour(spec, name, hex_val=None, ru_name=None):
    """Ensure colour `name` exists in spec['colours'] (respecting any shade already defined by the toy)."""
    if not name:
        return "white"
    cols = spec.setdefault("colours", {})
    if name not in cols and not str(name).startswith("#"):
        cols[name] = hex_val or _PRESET_PALETTE.get(name, "#cccccc")
    if ru_name:
        spec.setdefault("colour_names_ru", {}).setdefault(name, ru_name)
    return name


SLICE_DEEP = 0.7             # an upright piece at most so deep, next to a round one of its girth, is a slice (of toast)


def _host_info(spec, entry, default_on="head"):
    """Geometry summary of the piece an accessory preset is placed on."""
    from .rounds import counts
    on = (entry or {}).get("on") or default_on
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    parent = parts.get(on)
    if parent is None or "rounds" not in parent:
        raise ValueError(f"part {(entry or {}).get('part')}: host {on!r} must be a crocheted piece worked in rounds")
    cp = counts(parent["rounds"])
    N = len(cp)
    M = max(cp)
    y = spec.get("yarn", {})
    sw = float(y.get("stitch_mm", 4.0))
    rh = float(y.get("round_mm", 3.6))
    R_max = M * sw / (2.0 * np.pi)
    asm = spec.get("assembly", [])
    root = next((e for e in asm if "on" not in e), {})
    par_e = next((e for e in asm if e.get("part") == on or e.get("name") == on), root)
    ax = np.asarray(par_e.get("axis") or par_e.get("dir") or [0, 1, 0], float)
    ax_n = float(np.linalg.norm(ax)) or 1.0
    horizontal = abs(float(ax[1]) / ax_n) < 0.65
    a0 = _front_az(spec, entry) if entry is not None else 0.0
    # from front to back, next to a round piece of its girth: pressed flat, or worked up from a chain laid side to side
    first = str(parent["rounds"][0]).split()
    chain = int(first[1]) - 2 if first[0] == "ch" and len(first) > 1 and first[1].isdigit() and parent.get("oval_axis") != "front" else 0
    deep = (1.0 - float(parent.get("flatten") or 0.0)) * max(0.1, 1.0 - 2.0 * chain / M)
    return {"on": on, "part": parent, "cp": cp, "N": N, "M": M, "sw": sw, "rh": rh,
            "R_max": R_max, "horizontal": horizontal, "flat": float(ax[2]) / ax_n < -0.7, "a0": a0, "yarn": y,
            "deep": deep, "slice": not horizontal and deep <= SLICE_DEEP}


def _eye_info(spec, on="head", N=22):
    """(round, az, size_mm) of the eyes on `on`: beads, embroidered ones, the middle of closed ones (which count as an open
    eye of a usual size), or eyes on an eyeball or a patch sewn on there; with sensible chibi defaults when there are none."""
    from .coats import _at, eye_items
    sw = float(spec.get("yarn", {}).get("stitch_mm", 4.0))
    sewn = {e["part"]: (e["at"], _seam_half(q, sw)) for e, q in _sewn_on_piece(spec, on)}
    for f in eye_items(spec):
        (r, az), mm = _at(f), f.get("size_mm") or f.get("width_mm") or (10.0 if "at" in f else EYE_MM)
        if f.get("on") != on:
            if f.get("on") not in sewn or not str(f["on"]).endswith(EYE_GROUNDS):
                continue
            at, half = sewn[f["on"]]
            r, az, mm = float(at["round"]), float(at.get("az", 0.0)), 2.0 * half
        return r, max(abs(az), 14.0), float(np.max(mm))
    return round(0.56 * N, 1), 26.0, EYE_MM


def _arm_round(spec, body_id, N_body):
    """Representative round for the chest between front arms on `body_id`."""
    arms = []
    for e in spec.get("assembly", []):
        if e.get("on") != body_id:
            continue
        nm = str(e.get("name", e.get("part", ""))).lower()
        r = (e.get("at") or {}).get("round")
        if any(w in nm for w in ("arm", "hand", "front_leg")) and isinstance(r, (int, float)):
            arms.append(float(r))
    if arms:
        return round(float(np.clip(min(arms) - 2.0, 3.0, N_body - 2.0)), 1)
    return round(float(np.clip(0.55 * N_body, 3.0, N_body - 2.0)), 1)


BONNET_AIR = 2.0             # a bonnet stands so far (mm) off the head it goes round
BONNET_PAST = 0.28           # it comes round to the front of the middle of the head by this share of its radius: the face is free
BONNET_FORE = (44.0, 78.0)   # its front edge is so many degrees up from the middle of the face, over high eyes higher
BONNET_EYES = 2.6            # ... so many rounds above the eyes
FRILL = (1.2, 1.4)           # the rounds of its frill against the edge they grow from, under a round of scallops ...
FRILL_SMALL = (30, 44)       # ... on a head of no more stitches than this one round, on a smaller one with low scallops
NECK_WEAR = {"bow", "bowtie", "tie", "ribbon", "scarf", "snood", "bandana", "kerchief", "collar", "ruff", "bib", "necklace",
             "neckband", "cape", "hood"}


def _own_head(spec, on):
    """Is this piece a head of its own, sewn on something? (else the toy is all in one piece)"""
    return any(e.get("part") == on and "on" in e for e in spec.get("assembly", []))


def _frill(M, widest, low=False):
    """The rounds of a frill that grows from an edge of `M` stitches, on a head of `widest`: it stands out level. `low`: on a
    tiny head its scallops only edge it, they make it no wider."""
    if widest <= FRILL_SMALL[0]:
        return [f"flo {_mult(int(round(M * FRILL[0])), 12, 12)}", "shells 3 every 4" if low else "shells 5 every 4"]
    rows = [_mult(int(round(M * q)), 12, 12) for q in FRILL[:1 if widest <= FRILL_SMALL[1] else 2]]
    return [f"flo {rows[0]}", *map(str, rows[1:]), "shells 5 every 4"]


def _hull_over(P, axis, end):
    """The outline of a round cap over the points `P`, along its `axis` from behind them to `end` (mm from the origin):
    (radius, distance from its pole), without a hollow in it."""
    axis = np.asarray(axis, float)
    along = P @ axis
    far = np.linalg.norm(P - along[:, None] * axis, axis=1)
    pole = float(along[far <= max(0.12 * far.max(), far.min())].min())
    up = [(pole, 0.0)]
    for q in np.linspace(pole, end, 40)[1:]:
        near = np.abs(along - q) <= 0.02 * (end - pole) + 1.0
        if near.any():
            q = (float(q), float(far[near].max()))
            while len(up) > 1 and ((up[-1][0] - up[-2][0]) * (q[1] - up[-2][1]) >= (q[0] - up[-2][0]) * (up[-1][1] - up[-2][1])):
                up.pop()
            up.append(q)
    z, r = np.array(up).T
    return r, z - z[0]


def _cap_rounds_for(r0, z0, ribs, y):
    """The rounds of a round cap with the outline `r0`, `z0` (mm, from its pole), its last `ribs` rounds ribbing: in sixes,
    never more than six more or fewer from one round to the next. Of a few such caps the one that comes out nearest to it
    when it is built."""
    from .library import counts_to_steps
    h, w = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r0), np.diff(z0)))])
    best, seen = None, set()
    for full in (0.94, 0.97, 1.0, 1.03):
        for n in range(max(3, int(s[-1] / h) - ribs - 2), max(3, int(s[-1] / h) - ribs + 1) + 1):
            want = 2 * np.pi * full * np.interp(np.arange(1, n + 1) * h, s, r0) / w
            c = [6]
            for q in want[1:]:
                c.append(int(np.clip(6 * round(q / 6.0), max(6, c[-1] - 6), c[-1] + 6)))
            if tuple(c) in seen:
                continue
            seen.add(tuple(c))
            steps = counts_to_steps(c) + [f"rib {c[-1]} x{ribs}"]
            built = _built_outline(json.dumps([{"rounds": steps, "end": "open", "stuff": "none"}, y], sort_keys=True))
            if built is None:
                continue
            _, r, z = built
            off = r - np.interp(z, z0, r0)
            miss = float(np.sqrt(np.mean(np.where(off < 0.0, 2.0 * off, off) ** 2))) + 0.6 * abs(float(z[-1] - z0[-1]))
            if best is None or miss < best[0]:
                best = (miss, steps, c[-1])
    return best and best[1:]


def _neck_taken(spec, on, low):
    """Is there something round the neck, or under the chin, already (or the rim of the cup it sits in)? `low`: the round of
    the head its chin starts at."""
    body = next((e.get("on") for e in spec.get("assembly", []) if e.get("part") == on), None)
    if any(_in_a_cup(spec, q) for q in (on, body)):
        return True
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    for e in spec.get("assembly", []):
        rnd = (e.get("at") or {}).get("round")
        if (e.get("on") in parts and e.get("part") in parts and _called(e, parts[e["part"]], NECK_WEAR)
                and (e["on"] != on or (isinstance(rnd, (int, float)) and rnd >= low))):
            return True
    return False


def bonnet(p, entry, spec, info, col, sz):
    """A baby / mother-goose bonnet: a round cap worked from the back of the head forward and turned down over it, its
    ribbed edge round the face, a frill standing round that, and a ribbon bow under the chin of a toy that has none."""
    from .coats import eye_items
    pid = p["id"]
    N_h, h = info["N"], info["rh"]
    trim = _ensure_colour(spec, p.get("trim_colour") or p.get("accent") or "white")
    tie = _ensure_colour(spec, p.get("band_colour") or trim)
    p.setdefault("name_en", "Bonnet")
    p.setdefault("name_ru", "Чепчик")
    p.setdefault("end", "open")
    p.setdefault("stuff", "none")
    crown, point = _crown_of(spec, info), _head_points(spec, info)
    if crown is None or point is None:
        raise ValueError(f"part {pid}: no bonnet can be fitted to {info['on']!r}")
    # the head from its middle, where it is widest
    wide, deep = float(crown["r"][-1]), float(crown["z"][-1])
    P = point(*np.meshgrid(np.arange(0.5, N_h + 0.6, 0.25), np.arange(0.0, 180.1, 7.5), indexing="ij"))
    P = P - [0.0, P[..., 1].max() - deep, 0.5 * (P[..., 2].max() + P[..., 2].min())]
    # its front edge: over the eyes, or behind the bumps they stand on; it leans down over the head as far as that asks for
    line = _beanie_line(spec, info["on"], crown["depth"], h, BONNET_EYES)
    sees = {f.get("on") for f in eye_items(spec)}
    high = any(e.get("part") in sees or e.get("name") in sees for e, _ in _sewn_on_piece(spec, info["on"]))
    fore = 90.0 if high else 0.0 if line is None else float(np.degrees(np.arctan2(deep - line, np.interp(line, crown["z"], crown["r"]))))
    fore = np.radians(np.clip(fore, *BONNET_FORE))
    lean = float(max(np.arccos(BONNET_PAST) - fore, 0.0))
    axis = np.array([0.0, -np.sin(lean), np.cos(lean)])
    rim = P[:, 0][int(np.argmin(np.abs(np.arctan2(P[:, 0, 1], P[:, 0, 2]) - fore)))]
    end = float(rim @ axis)
    rows = p.pop("depth_rounds", 0)
    if rows:
        end = -wide * float(np.cos(np.clip(float(rows) * h / wide, 1.0, 2.3)))
    P = P.reshape(-1, 3)
    P = P * (1.0 + BONNET_AIR / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1.0)) * sz
    fit = _cap_rounds_for(*_hull_over(P, axis, end), 2 if info["M"] > FRILL_SMALL[0] else 1, spec.get("yarn", {}))
    if fit is None:
        raise ValueError(f"part {pid}: no bonnet can be fitted to {info['on']!r}")
    steps, M = fit
    frill = _frill(M, info["M"], low=True)
    steps = steps + frill
    n = len(expand_rounds(steps))
    zones = [{"rounds": [n - len(frill) + 1, n], "colour": trim}]
    up = np.arctan2(deep - crown["z"], np.maximum(crown["r"], 1e-6))
    if _on_top(entry):                          # (it goes on from the back of the head)
        entry["at"] = {"round": round(float(np.interp(lean, up[::-1], crown["t"][::-1])) + 0.5, 1),
                       "az": round(_az(180.0 + info["a0"]), 1)}
    entry.setdefault("dir", [0.0, round(-float(np.sin(lean)), 2), round(float(np.cos(lean)), 2)])
    entry.setdefault("pad", 0.8)
    extra = []
    bow = p.get("bow", bool(p.get("ties")) or not _neck_taken(spec, info["on"], 0.7 * N_h))
    if bow:
        # the knot under the chin and two loops
        knot = {"id": f"{pid}_knot", "name_en": "Bonnet bow knot", "name_ru": "Узелок банта чепчика",
                "rounds": ["mr 6", "9", "6"], "colour": tie, "end": "closed", "stuff": "light",
                "layer": "clothing", "group": pid}
        smile = max((float(q[0]) for f in spec.get("face", []) if f.get("on") == info["on"] and "mouth" in _face_name(f)
                     for q in f.get("points") or []), default=0.0)
        chin = {"round": round(min(max(0.88 * N_h, smile + BOW_UNDER_MOUTH), N_h - 1.5), 1), "az": 0.0}
        extra.append((knot, {"part": knot["id"], "on": info["on"], "at": chin, "sink": 1.5, "attach": "end",
                             "dir": [0.0, -0.25, 1.0]}))
        loop = {"id": f"{pid}_loop", "name_en": "Bonnet bow loop", "name_ru": "Петля банта чепчика",
                "motif": {"kind": "petal", "chain": 5, "tall": "dc", "sew": "base"}, "colour": tie,
                "layer": "clothing", "group": pid}
        extra.append((loop, {"part": loop["id"], "on": knot["id"], "at": {"round": 1.5, "az": 90}, "attach": "edge",
                             "dir": [1.0, 0.18, 0.1], "face": [0.0, 0.1, 1.0], "mirror": True, "sink": 0.8}))
    if bow and p.get("ties"):
        # (a long neck only: under a chin that sits on the body the ends have nowhere to hang)
        end = {"id": f"{pid}_tie", "name_en": "Bonnet ribbon end", "name_ru": "Кончик ленты чепчика",
               "motif": {"kind": "leaf", "chain": 7, "tall": "hdc"}, "colour": tie, "layer": "clothing", "group": pid}
        extra.append((end, {"part": end["id"], "on": knot["id"], "at": {"round": 1.5, "az": 180}, "attach": "edge",
                            "dir": [0.42, -0.85, 0.62], "face": [0.0, 0.1, 1.0], "mirror": True, "sink": 0.8}))
    return steps, zones, extra, [], "wear"


CAP_PUFF = 6            # a cap's crown is this many stitches wider than its edge: a soft, full hat, not a painted scalp
CAP_LOFT = 0.30         # ... and stands this share of the head's radius over the top of it
CAP_BACK = 0.3          # ... pushed back on the head by up to this (`dir`) where the eyes are high up
BACK_MOST = (0.42, 0.55)                 # ... a brim that would hide the eyes for all that is pushed back by up to this: the hat sits
                        # on the back of the head; a tiny head (of so many stitches as `FRILL_SMALL` has) by up to the second
BRIM_LIFTS = 1.2        # (a brim hides the eyes when it comes down over them by this, mm)
CAP_REST = 0.65         # the share of a worn hat's rounds that comes to rest on the head (toy.py, _place_worn)
CAP_TRIES = 12          # of the crowns whose edge looks right by their counts so many are solved, the best is taken
HAT_LINE_MIN = 2.0      # a hat's edge comes down over the top of the head by at least this many rounds
HAT_LINE_TOP = 1.0      # ... that of one on the back of the head by this many in front
# how far above the eyes the edge of a hat goes (rounds: a brim hangs lower than the edge it grows from), and how far
# below the seams of ears that hang from the side of the head (above them when negative; None: they hang from under its brim)
HAT_LINE = {"witch": (3.4, None), "bucket": (4.9, None), "straw": (3.4, None), "cowboy": (3.4, None), "bonnet": (3.4, None),
            "santa": (1.5, 0.6), "mushroom": (2.3, 0.4), "grad": (4.4, -0.6), "helmet": (2.4, None), "cap": (3.2, 0.9),
            "deerstalker": (3.2, 0.9)}
BRIM_FALL = 0.75        # a round of a sloping brim hangs this share of its height lower than the one before it
BRIM_OVER_EAR = 4.0     # the seams of such ears are this far (mm) below the brim
HAT_LEAN = {"grad": -0.2}                # its axis leans to the front by this (`dir`): the board is tipped to the viewer; others
                                         # are pushed back a little ...
HAT_BACK = 0.06                          # ... by this, or by as much as their brim leaves the eyes free
BRIM_LEAST = {"witch": 2, "bucket": 2, "straw": 1, "cowboy": 2, "bonnet": 2}     # hats with a brim all round; a narrower one
                                         # on a small head
BRIM_ON_EYES = 3.0      # a millimetre of brim over the eyes counts as so many that its edge is away from where it goes
BRIM_HIDES = (0.12, 0.04, 0.8)           # a brim hides more than what is below its rim: seen a little from above (mm for each mm it
                                         # goes out past the eyes), on a tilted head (for each mm of its own radius), and it is soft
GRAD_WIDE = 0.62        # the cap under it goes round the head where that is at least so wide (of the head's radius) ...
GRAD_BAND = 0.42        # ... and shows at least so many radii of its side below the board
MUSHROOM_TALL = 0.36    # a toadstool's cap stands this many of the head's radii over the top of it
CONE_TIP = {"witch": 1.0, "santa": 1.1}      # a pointed hat stands this many of the head's radii over the top of it ...
CONE_FLARE = {"witch": 1.25, "santa": 1.1}   # ... and widens faster and faster down to it (1: a straight cone)


def _crown_of(spec, info):
    """The top of the piece a hat goes on, as it is built: {"at": the end of its rounds that is up there, "t", "r", "z": its
    outline from there down to where it is widest (round, mm), "tall": its height, "depth", "wide": how far below the top a
    round of it lies and how wide it is there}. A head is worked from the top down, a toy in one piece from its base up. None: it
    cannot be built."""
    piece = {k: v for k, v in info["part"].items() if k in ("rounds", "end", "stuff")}
    built = _built_outline(json.dumps([piece, spec.get("yarn", {})], sort_keys=True))
    if built is None:
        return None
    t, r, z = built
    e = next((q for q in spec.get("assembly", []) if q.get("part") == info["on"]), {})
    up = e.get("attach") == "start" if "on" in e else float((e.get("axis") or [0, 1, 0])[1]) >= 0
    if up:
        t, r, z = t[::-1], r[::-1], z[-1] - z[::-1]
    order, k = np.argsort(t), int(np.argmax(r))

    def along(q):
        return lambda rnd: float(np.interp(float(rnd) - 0.5, t[order], q[order]))
    return {"at": "end" if up else "start", "t": t[:k + 1], "r": r[:k + 1], "z": z[:k + 1], "tall": float(z[-1]),
            "depth": along(z), "wide": along(r)}


def _hat_line(spec, info, crown, gap, ear=0.9, back=0.0):
    """How far below the head's top (mm) the edge of a hat goes at the forehead: `gap` rounds above the eyes, over the
    brows, and `ear` rounds below the seams of ears that hang from the side of the head (None: wherever those are).
    `back`: how far it is pushed back on the head (its `dir`)."""
    h, on, depth = info["rh"], info["on"], crown["depth"]
    line = _beanie_line(spec, on, depth, h, gap)
    line = BEANIE_FACELESS * crown["z"][-1] if line is None else line
    stand = [e for e, *_ in _standing(spec, on, crown)]
    for e in spec.get("assembly", []) if ear is not None else []:
        at = e.get("at") or {}
        if (e.get("on") == on and "ear" in str(e["part"]).lower() and isinstance(at.get("round"), (int, float))
                and not any(e is q for q in stand) and 0.6 * line < depth(at["round"]) + ear * h < line):
            line = depth(at["round"]) + ear * h
    return float(np.clip(line, _line_least(crown, h, back), crown["z"][-1]))


def _line_least(crown, h, back=0.0):
    """The highest the edge of a hat goes at the forehead (mm below the head's top): `HAT_LINE_MIN` rounds; that of one pushed
    `back` (its `dir`) farther than others is higher in front by as much as it is lower behind."""
    least, more = HAT_LINE_MIN * h, np.sin(np.arctan(back)) - np.sin(np.arctan(CAP_BACK))
    return max(least - float(np.interp(least, crown["z"], crown["r"])) * more, HAT_LINE_TOP * h) if more > 0.0 else least


def _short_of_room(spec, info, crown, kind):
    """How many rounds of its brim or peak a hat has no room for: eyes high up on the head leave it none between them and
    the lowest line a hat goes to."""
    line = _beanie_line(spec, info["on"], crown["depth"], info["rh"], HAT_LINE[kind][0])
    return 0 if line is None else max(0, int(np.ceil((HAT_LINE_MIN - line / info["rh"]) / BRIM_FALL)))


def _cap_back(spec, info, crown, kind):
    """How far back on the head a cap is pushed (its `dir`): enough for its peak to go out over eyes that are high up."""
    fall = _short_of_room(spec, info, crown, kind) * BRIM_FALL * info["rh"]
    return round(min(fall / float(np.interp(HAT_LINE_MIN * info["rh"], crown["z"], crown["r"])), CAP_BACK), 2)


def _hat_lean(entry):
    """(the angle a worn hat's axis leans by, radians; the share of that to the front: its edge is higher there than
    behind). `dir` of its entry goes from its start to its opening."""
    d = np.asarray((entry or {}).get("dir") or [0.0, -1.0, 0.0], float)
    d = d / np.linalg.norm(d)
    return float(np.arccos(np.clip(-d[1], -1.0, 1.0))), float(d[2])


def _hat_rest(crown, r, z, on=None, lean=0.0):
    """How far along its axis the start of a worn hat comes to rest below the head's top (r, z: its outline; negative:
    above it). It is pulled down until its crown (`on`: the points of it, else the upper CAP_REST) lies on the head."""
    from .toy import WORN_LEAN_DEG
    on = slice(0, max(2, int(round(CAP_REST * len(r))))) if on is None else on
    dr, dz = np.gradient(crown["r"]), np.gradient(crown["z"])
    ln = np.maximum(np.hypot(dr, dz), 1e-9)
    # (its fabric and the air under it stand off the head all round: over the top as well as at the sides)
    out, up = crown["r"] + BEANIE_CLEAR_MM * dz / ln, crown["z"] - BEANIE_CLEAR_MM * dr / ln
    c, s = np.cos(lean), np.sin(lean)
    # (the axis of a hat worn at a lean goes through the head's middle)
    u = np.clip((np.degrees(lean) - WORN_LEAN_DEG[0]) / (WORN_LEAN_DEG[1] - WORN_LEAN_DEG[0]), 0.0, 1.0)
    mid = u * u * (3.0 - 2.0 * u) * crown["z"][-1] * s
    side, along = np.concatenate([r[on], -r[on]]), np.concatenate([z[on], z[on]])

    def clear(q):
        across, down = np.abs((q + along) * s + side * c - mid * c), (q + along) * c - side * s + mid * s
        return bool(np.all((across > out[-1]) | (np.interp(across, out, up) >= down)))
    lo, hi = -float(z[-1]) - 2.0 * crown["r"][-1], 2.0 * float(crown["z"][-1])
    for _ in range(24):
        q = 0.5 * (lo + hi)
        lo, hi = (q, hi) if clear(q) else (lo, q)
    return lo


def _hat_on(crown, steps, yarn, entry=None, fold=0):
    """A hat of these rounds as it lies on the head (toy.py, _place_worn): (t, radius, depth below the head's top) along
    its rounds, where it leans the depth of their middles. `fold`: as in the part. None: it cannot be built."""
    from .piece import padded_crown
    padded, flat = (_built_outline(json.dumps([dict({"rounds": steps, "end": "open", "stuff": "none"}, **q), yarn],
                                              sort_keys=True)) for q in ({"_worn": True}, {}))
    if padded is None or flat is None:
        return None
    t, r, z = padded
    lean, loft = _hat_lean(entry)[0], (entry or {}).get("loft")
    on = t <= max(CAP_REST * (t[-1] - fold), 2.0)
    top = _hat_rest(crown, r, z, on, lean)
    rounds = expand_rounds(steps)
    k = padded_crown([q.n for q in rounds], [q.loop for q in rounds], float(yarn.get("stitch_mm", 4.0)),
                     float(yarn.get("round_mm", 3.6)), rounds[0].start)
    if loft is not None:
        top = min(top, -float(loft) / np.cos(lean))
    elif k:
        # (the stuffing under its crown lifts that, not its edge)
        top = min(top, _hat_rest(crown, *flat[1:], on, lean) + float(np.interp(k, t, flat[2]) - np.interp(k, t, z)))
    return t, r, (z + top) * np.cos(lean)


def _edge_middle(crown, entry, line):
    """How far below the head's top the middle of a hat's edge is when that is at `line` in front."""
    return line + float(np.interp(line, crown["z"], crown["r"])) * _hat_lean(entry)[1]


def _edge_stitches(crown, line, w, least=30):
    """The stitches that go round the head `line` mm below its top."""
    return _mult(int(np.ceil(2 * np.pi * (np.interp(line, crown["z"], crown["r"]) + BEANIE_CLEAR_MM) / w - 1e-6)), 6, least)


def _brim(M, more):
    """The rounds of a brim that grows from an edge of `M` stitches, so many stitches more than that each."""
    return [("" if k else "flo ") + str(M + q) for k, q in enumerate(more)]


def _brim_over(spec, info, crown, steps, entry):
    """(how far down over the eyes the brim of a hat of these rounds comes in front, mm, negative: it ends above them; how
    far it stands out from the edge it grows from). None: no eyes under it, or no such hat."""
    from .piece import brim_round
    top = None if info["horizontal"] else _beanie_line(spec, info["on"], crown["depth"], info["rh"], 0.0)
    worn = None if top is None else _hat_on(crown, steps, spec.get("yarn", {}), entry)
    if worn is None:
        return None
    (t, r, z), rounds = worn, expand_rounds(steps)
    edge, rim = np.interp(brim_round([q.n for q in rounds], [q.loop for q in rounds]), t, r), int(np.argmax(r))
    low = float(np.max((z - _hat_lean(entry)[1] * r)[rim:]))
    above, tilt, soft = BRIM_HIDES
    low += above * (r[rim] - float(np.interp(top, crown["z"], crown["r"]))) + tilt * r[rim] + soft
    return low - top, float(r[rim] - edge)


def _brim_back(p, entry, spec, info, crown):
    """The `dir` of a ready-made hat with a brim all round: it is pushed back on the head, its edge in front staying where it
    is, by as much as its brim, as it is worked for this head, would come down over the eyes. On a small head, whose eyes are
    near the top of it, it goes on over the back of that until they are free."""
    def worn(back):
        trial = dict(entry, dir=[0.0, -1.0, back])
        return _brim_over(spec, info, crown, hat_preset(copy.deepcopy(p), trial, copy.deepcopy(spec))[0], trial)
    over = worn(HAT_BACK)
    if over is None:
        return [0.0, -1.0, HAT_BACK]
    back = float(np.clip(HAT_BACK + over[0] / over[1], HAT_BACK, CAP_BACK))
    if back == CAP_BACK:
        # (brows may be under it)
        brow, eye = (_beanie_line(spec, info["on"], crown["depth"], info["rh"], 0.0, q) for q in (True, False))
        low = worn(CAP_BACK)[0] - (eye - brow)
        if low > BRIM_LIFTS:
            most = BACK_MOST[info["M"] <= FRILL_SMALL[0]]
            back += (most - CAP_BACK) * min(low / max(low - worn(most)[0] + eye - brow, 1e-6), 1.0)
    return [0.0, -1.0, round(float(back), 2)]


def _hat_edge(crown, steps, yarn, entry, after=()):
    """(how far below the head's top the edge of a hat of these rounds comes to lie, how far its start), `after` them the
    rounds of its brim (the edge is where that begins) or of its cuff (its edge is the end of that)."""
    t, _, z = _hat_on(crown, steps + list(after), yarn, entry)
    brim = any(str(q).startswith("flo") for q in after)
    return float(np.interp(len(expand_rounds(steps)), t, z) if brim else z[-1]), float(z[0])


def _cap_crown(spec, entry, crown, line, puff=CAP_PUFF, loft=CAP_LOFT, brim=(), rim=False):
    """A cap's crown for the head it is worn on: its edge goes round the head `line` mm below the top, above it the
    crown is `puff` stitches wider, and it is a full round dome (`loft`). `brim`: how many stitches more than its edge
    the rounds after it have; `rim`: it turns in under a sharp rim (back loops, all its decreases at once) and one more
    round goes on from there, whose end is the edge - a toadstool. -> (rounds without those, stitches of its edge)."""
    from .rounds import counts
    yarn = spec.get("yarn", {})
    h, w = float(yarn.get("round_mm", 3.6)), float(yarn.get("stitch_mm", 4.0))
    M = _edge_stitches(crown, line, w)
    W = M + int(puff)
    lean, after = _hat_lean(entry)[0], ["even 1"] if rim else _brim(M, brim)

    def miss(edge, top, much=0.5):
        # how far its edge comes to lie from `line`, and its top from `loft`
        return abs(edge - line) + much * abs(-top - loft * crown["r"][-1])

    def quick(steps):
        # (by its counts alone it is not yet as high as the stuffing under it makes it)
        r, z = np.asarray(counts(steps), float) * w / (2 * np.pi), np.asarray(body_profile(steps, h, w), float)
        top = _hat_rest(crown, r, z, lean=lean)
        return miss(top + z[-1], top, 0.1)
    tried = [["mr 6", f"inc 6 to {top}"] + ([f"inc 6 to {W} every 2"] if W > top else [])
             + ([f"even {even}"] if even else [])
             + ([] if W == M else [f"blo {M}" if rim else f"dec 6 to {M}"])
             for top in range(_mult(int(round(0.5 * W)), 6, 18), W + 1, 6) for even in range(6)]
    steps = min(sorted(tried, key=quick)[:CAP_TRIES], key=lambda q: miss(*_hat_edge(crown, q, yarn, entry, after)))
    return steps, counts(steps)[-1]


def _cone_crown(spec, entry, crown, line, tip, flare, brim=()):
    """A pointed hat for the head it is worn on: one easy curve from its tip, `tip` mm over the head's top (its `loft`),
    down to the head, and on down the head to its edge `line` mm below the top. `brim`: how many stitches more than its
    edge the rounds after it have (empty: its edge is a round of ribbing). -> (rounds, stitches of its edge)."""
    from .library import counts_to_steps
    yarn = spec.get("yarn", {})
    h, w = float(yarn.get("round_mm", 3.6)), float(yarn.get("stitch_mm", 4.0))
    dr, dz = np.gradient(crown["r"]), np.gradient(crown["z"])
    ln = np.maximum(np.hypot(dr, dz), 1e-9)
    r, z = crown["r"] + BEANIE_CLEAR_MM * dz / ln, crown["z"] - BEANIE_CLEAR_MM * dr / ln
    on = z < line
    r, z = np.append(r[on], np.interp(line, z, r)), np.append(z[on], line)
    # the narrowest curve from the tip that the head has room under, and where it meets the head
    r0 = 0.8 * 6 * w / (2 * np.pi)
    k = int(np.argmax((r - r0) / (z + tip) ** flare))
    zc = np.linspace(-tip, z[k], 60)
    r = np.concatenate([[0.0], r0 + (r[k] - r0) * ((zc + tip) / (z[k] + tip)) ** flare, r[k + 1:]])
    z = np.concatenate([[-tip], zc, z[k + 1:]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
    M = _edge_stitches(crown, line, w, 24)
    cuff = 0 if brim else 1
    after = _brim(M, brim) or [f"rib {M} x1"]
    worn = dict(entry, loft=tip)

    def rounds_(n):
        c = [6]
        for q in np.interp((np.arange(1, n - 1) + 1) * (s[-1] - 2 * h * cuff) / n, s, r) * 2 * np.pi / w:
            c.append(min(max(3 * int(round(q / 3)), c[-1]), M))
        return counts_to_steps(c + [M])

    def low(n):
        """How far the edge of one of `n` rounds comes to lie below `line`."""
        return _hat_edge(crown, rounds_(n), yarn, worn, after)[0] - line
    n = max(5, int(round(s[-1] / h)) - 2 * cuff)
    best = (low(n), n)
    way = -1 if best[0] > 0 else 1               # (a round less, or one more, as long as that brings its edge nearer)
    while n + way >= 5:
        n += way
        q = (low(n), n)
        if abs(q[0]) >= abs(best[0]):
            break
        best = q
    return rounds_(best[1]), M


def cap_hat(p, entry, spec, info, col, sz, kind):
    """A hat with a peak, all of one piece to look at: a soft crown worn on the head and the peak sewn stitch to stitch
    along its edge, in the same yarn. `cap`: a peak in front (`band_colour`: the round above the edge, `button`).
    `deerstalker`: the detective's, a peak in front and one behind and the bow its ear flaps are tied with on top.
    `helmet`: a firefighter's or builder's, a firm crown with a ridge, a brim all round and a guard over the neck."""
    pid = p["id"]
    accent = _ensure_colour(spec, p.get("accent") or p.get("trim_colour") or p.get("band_colour") or col)
    names = {"cap": ("Cap", "Кепка"), "deerstalker": ("Detective cap", "Кепка сыщика"), "helmet": ("Helmet", "Каска")}
    p.setdefault("name_en", names[kind][0])
    p.setdefault("name_ru", names[kind][1])
    p.setdefault("end", "open")
    p.setdefault("stuff", "none")
    crown = _crown_of(spec, info)
    line = float(p.pop("depth_mm", 0) or _hat_line(spec, info, crown, *HAT_LINE[kind])) * sz
    line = _edge_middle(crown, entry, line)
    back = _cap_back(spec, info, crown, kind)
    entry.setdefault("dir", [0.0, -1.0, back])
    # (a helmet's brim passes over the ears, not through them)
    steps, M = _cap_crown(spec, entry, crown, line, *((0, 0.24, (0, 12, 24)) if kind == "helmet" else ()))
    n = len(expand_rounds(steps))
    zones, extra, face = [], [], []
    rows = int(np.clip(round(0.105 * M * info["sw"] / info["rh"] * 0.62), 3, 7))

    def peak(name, az, width, rows_, dir_, droop, curl, en, ru, at=None):
        q = {"id": f"{pid}_{name}", "name_en": en, "name_ru": ru, "colour": col, "layer": "clothing", "group": pid,
             "motif": {"kind": "peak", "width": width, "rows": rows_}}
        out = 1.0 if az == 0.0 else -1.0
        extra.append((q, {"part": q["id"], "on": pid, "at": {"round": at or n, "az": az}, "attach": "edge", "along": "round",
                          "dir": [0.0, dir_, out], "face": [0.0, 1.0, -dir_ * out], "droop": droop, "curl": curl}))
    if kind == "helmet":
        # (12 stitches more in each of two rounds: a brim that stands out; fewer hang down like a bell)
        wide = M + 24
        steps = steps + _brim(M, (0, 12, 24))
        peak("guard", 180.0, 2 * int(round(0.17 * wide)), rows, -0.5, 6, 8, "Helmet neck guard", "Назатыльник каски",
             n + 3)
        # a round badge in front
        tall = 2 * int(np.clip(round(0.036 * M), 2, 4))
        if p.get("badge", True):
            q = {"id": f"{pid}_badge", "name_en": "Helmet badge", "name_ru": "Кокарда каски", "colour": accent,
                 "motif": {"kind": "circle", "rounds": tall // 2}, "layer": "clothing", "group": pid}
            extra.append((q, {"part": q["id"], "on": pid, "at": {"round": round(n - 1.0 - tall / 2, 1), "az": 0.0},
                              "applique": True, "drape": True, "thick": True, "lift": 1.0}))
        # the ridges: surface chains from the top of the crown down to the brim
        for k, az in enumerate((0.0, 90.0, 180.0, -90.0)):
            low = n - 1.0 - tall if not k and p.get("badge", True) else n - 0.4
            face.append({"id": f"{pid}_ridge{k + 1}", "type": "strap", "on": pid, "colour": accent, "thickness_mm": 2.6,
                         "points": [[1.5, az], [round(0.5 * (1.5 + low), 2), az], [round(low, 2), az]],
                         "layer": "clothing"})
        return steps, zones, extra, face, "wear"
    wide = 2 * int(round(0.16 * M))
    peak("peak", 0.0, wide, rows, round(-0.18 + 1.2 * back, 2), 18, 12, "Cap peak", "Козырёк кепки")
    if p.get("band_colour"):
        zones.append({"rounds": [n - 1, n], "colour": _ensure_colour(spec, p["band_colour"])})
    if kind == "deerstalker":
        peak("peak_back", 180.0, wide, rows, -0.3, 22, 12, "Back peak of the cap", "Задний козырёк кепки")
        bow = {"id": f"{pid}_bow", "name_en": "Bow on the cap", "name_ru": "Бантик кепки", "colour": accent,
               "rounds": ["mr 6", "12", "even 3", "6", "12", "even 3", "6"], "end": "closed", "stuff": "light",
               "flatten": BOW_FLATTEN, "layer": "clothing", "group": pid}
        extra.append((bow, {"part": bow["id"], "on": pid, "at": {"round": "start"}, "across": True,
                            "dir": [1.0, 0.0, 0.0], "face": [0.0, 0.94, 0.34], "sink": 0.5}))
    elif p.get("button", True):
        button = {"id": f"{pid}_button", "name_en": "Cap button", "name_ru": "Пуговка кепки", "rounds": ["mr 6", "even 1"],
                  "colour": accent, "stuff": "light", "layer": "clothing", "group": pid}
        extra.append((button, {"part": button["id"], "on": pid, "at": {"round": "start"}, "dir": [0.0, 1.0, 0.0],
                               "sink": 1.0}))
    return steps, zones, extra, face, "wear"


def swim_ring_preset(p, entry, spec):
    """Variability preset `swim_ring`: a stuffed tube closed into a hoop round the belly - lifebuoy, donut,
    watermelon, plain. `size` scales the tube's thickness, `segments` the lifebuoy's colour blocks."""
    pid = p["id"]
    kind = str(p.get("kind") or "lifebuoy").lower()
    if kind not in SWIM_RING_KINDS:
        raise ValueError(f"part {pid}: swim_ring kind {kind!r} (one of {', '.join(SWIM_RING_KINDS)})")
    info = _host_info(spec, entry, default_on="body")
    N_b, cp, sw, rh = info["N"], info["cp"], info["sw"], info["rh"]
    col = _ensure_colour(spec, p.get("colour") or {"lifebuoy": "red", "donut": "tan", "watermelon": "red",
                                                   "plain": "yellow"}[kind])
    accent = _ensure_colour(spec, p.get("accent") or {"donut": "pink", "watermelon": "green"}.get(kind, "white"))
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    p.setdefault("name_en", {"lifebuoy": "Lifebuoy ring", "donut": "Donut swim ring",
                             "watermelon": "Watermelon swim ring", "plain": "Swim ring"}[kind])
    p.setdefault("name_ru", {"lifebuoy": "Спасательный круг", "donut": "Надувной круг-пончик",
                             "watermelon": "Надувной круг-арбуз", "plain": "Надувной круг"}[kind])
    at = entry.setdefault("at", {"round": round(0.5 * N_b, 1)})
    r = float(at["round"]) if isinstance(at.get("round"), (int, float)) else 0.5 * N_b
    # the hoop goes over the widest round between its seat and the nearer end, but sits where it is told
    here = cp[int(np.clip(round(r), 1, N_b)) - 1]
    M = max(10, 2 * int(round(0.20 * info["M"] * _size_key(p))))
    r_tube = M * sw / (2 * np.pi)
    around = 2 * np.pi * (here * sw / (2 * np.pi) + 0.5 * sw * 0.45 + r_tube * 0.88)
    seg = max(2, int(p.pop("segments", 4))) * 2
    n = max(16, int(round(around / rh / seg)) * seg)
    steps = [f"ring {M}", f"even {n - 1}"]
    p.setdefault("end", "open")
    p.setdefault("stuff", "medium")
    p.setdefault("bend", {"deg": 360, "at": n / 2 + 0.5, "over": n})
    entry["hoop"] = True
    entry["around"] = True
    zones, face = [], []
    if kind == "lifebuoy":
        w = n // seg
        # (the seam at the back lies in the middle of a block of the main colour)
        off = w // 2
        for k in range(seg // 2):
            a = off + (2 * k) * w + 1
            zones.append({"rounds": [a, a + w - 1], "colour": accent})
    elif kind == "donut":
        # icing on the upper half with short sprinkles; az 180 = the ring's outer side, 90 / -90 its top or bottom
        zones.append({"rounds": [1, n], "az": [38, 176], "colour": accent})
        palette = [_ensure_colour(spec, c) for c in (p.pop("sprinkles", None) or ("white", "yellow", "sky", "mint"))]
        k = max(10, n // 3)
        for i in range(k):
            a = 1.5 + (n - 3) * (i + 0.5) / k
            az = (72.0, 112.0, 146.0)[i % 3]
            tilt = (-9.0, 11.0, 4.0, -14.0)[i % 4]
            face.append({"id": f"{pid}_sprinkle{i + 1}", "type": "stitch", "on": pid, "layer": "accessory",
                         "points": [[round(a - 0.45, 2), az - tilt], [round(a + 0.45, 2), az + tilt]],
                         "colour": palette[i % len(palette)], "thickness_mm": 1.7})
    elif kind == "watermelon":
        # red flesh on top, a thin white line, the green rind outside and below
        rind = accent
        pale = _ensure_colour(spec, p.get("trim_colour") or "cream")
        zones.append({"rounds": [1, n], "az": [150, 210], "colour": pale})
        zones.append({"rounds": [1, n], "az": [178, 360], "colour": rind})
        seed = _ensure_colour(spec, "black")
        k = max(8, n // 4)
        for i in range(k):
            a = 1.5 + (n - 3) * (i + 0.5) / k
            az = (84.0, 118.0)[i % 2]
            face.append({"id": f"{pid}_seed{i + 1}", "type": "stitch", "on": pid, "layer": "accessory",
                         "points": [[round(a, 2), az - 8.0], [round(a, 2), az + 8.0]], "colour": seed,
                         "thickness_mm": 1.9})
    return steps, zones, [], face


def swing_preset(p, entry, spec):
    """Variability preset `swing`: a stuffed plank under a sitting toy and one long rope from end to end of it, tied
    into a hanging loop above the head (a car-mirror charm). `width` = the plank's length in stitches (default: a
    little wider than the toy), `rise_mm` = how far the rope runs straight up before its sides lean together."""
    pid = p["id"]
    info = _host_info(spec, entry, default_on="body")
    sw, rh = info["sw"], info["rh"]
    from .rounds import counts
    widest = max([max(counts(q["rounds"])) for q in spec.get("parts", []) if "rounds" in q and q.get("id") != pid
                  and q.get("id") in ("head", info["on"])] or [info["M"]])
    col = _ensure_colour(spec, p.get("colour") or "tan")
    rope_col = _ensure_colour(spec, p.get("rope_colour") or p.get("accent") or "brown")
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    p.setdefault("name_en", "Swing seat")
    p.setdefault("name_ru", "Сиденье качелей")
    W = int(p.get("width") or round(widest / np.pi * 1.12 * _size_key(p)))
    W = max(8, W)
    # a chain oval, two rounds out, one round of wall through the back loops, closed the same way: a flat plank
    a, b, c = 2 * W + 2, 2 * W + 8, 2 * W + 14
    steps = [f"ch {W}", str(b), str(c), f"blo {c}", "even 1", f"blo {b}", str(a)]
    p.setdefault("end", "closed")
    p.setdefault("stuff", "light")
    entry.setdefault("at", {"round": "start"})
    entry.setdefault("attach", "start")
    entry.setdefault("dir", [0.0, -1.0, 0.0])
    entry.setdefault("sink", 0.5)
    half = W * sw / 2 + 2.5 * rh
    height = float(p.pop("height_mm", 0) or 2.45 * widest * sw / np.pi)
    rise = float(p.pop("rise_mm", 0) or 0.62 * height)
    loop = 42.0
    length = round(2 * (rise + float(np.hypot(half, height - rise))) + loop)
    rope = {"id": f"{pid}_rope", "name_en": "Swing rope", "name_ru": "Верёвка качелей",
            "cord": {"length_mm": length, "thickness_mm": round(0.95 * sw, 1), "slip_back": True, "rise_mm": round(rise),
                     "loop_mm": loop},
            "colour": rope_col, "layer": "accessory", "group": pid}
    rope_e = {"part": rope["id"], "on": pid, "at": {"round": 4, "az": 90}, "to": {"round": 4, "az": -90},
              "dir": [0.0, 1.0, 0.0]}
    return steps, [], [(rope, rope_e)], []


def _hat_band(spec, face, pid, rounds, colour, gold):
    """A hat's ribbon worked in (`rounds`, a zone) and the buckle embroidered on it in front."""
    lo, hi = rounds
    face.append({"id": f"{pid}_buckle", "type": "stitch", "on": pid, "colour": _ensure_colour(spec, gold), "thickness_mm": 1.8,
                 "points": [[lo - 0.35, -9], [lo - 0.35, 9], [hi - 0.15, 9], [hi - 0.15, -9], [lo - 0.35, -9]],
                 "layer": "clothing"})
    return {"rounds": [lo, hi], "colour": colour}


def _cowboy_crown(crown, line, info):
    """An oval lid and straight walls (part key `brim: western` creases it): -> (rounds, stitches of its edge, loft mm)."""
    M = _edge_stitches(crown, line, info["sw"], 36)
    c = max((q for q in range(4, 13) if (M - 8 - 2 * q) % 8 == 0 and M - 8 - 2 * q > 0), key=lambda q: -abs(q - M / 8.0))
    loft = 0.34 * crown["r"][-1]
    walls = max(3, int(round((line + loft) / info["rh"])) - 1)
    steps = [f"ch {c}"] + [str(n) for n in range(2 * c + 8, M + 1, 8)] + [f"blo {M}", f"even {walls}"]
    return steps, M, round(loft, 1)


def hat_preset(p, entry, spec):
    """Variability preset `hat`: mushroom, frog, witch, bucket, santa, grad, bonnet, cap, deerstalker, helmet, straw,
    cowboy. Returns (rounds, colours, extra_parts_entries, face_items, mode) where mode is 'wear' or 'seat'."""
    from .coats import eye_items
    pid = p["id"]
    kind = str(p.get("kind") or "bucket").lower()
    if kind not in HAT_KINDS:
        raise ValueError(f"part {pid}: hat kind {kind!r} (one of {', '.join(HAT_KINDS)})")
    info = _host_info(spec, entry, default_on="head")
    hm, N_h, sw, rh = info["M"], info["N"], info["sw"], info["rh"]
    sz = _size_key(p)
    defaults_col = {"mushroom": "red", "frog": "green", "witch": "purple", "bucket": "cream",
                    "santa": "red", "grad": "black", "bonnet": "blue", "cap": "blue", "deerstalker": "tan",
                    "helmet": "red", "straw": "straw", "cowboy": "brown"}
    col = _ensure_colour(spec, p.get("colour") or defaults_col[kind])
    p["colour"] = col
    p.setdefault("layer", "clothing")
    p.setdefault("group", pid)
    if kind == "bonnet":
        if info["horizontal"]:
            raise ValueError(f"part {pid}: a bonnet goes round a head, this toy lies and has none of its own: another hat")
        if _own_head(spec, info["on"]):
            return bonnet(p, entry, spec, info, col, sz)
    crown = _crown_of(spec, info)
    if crown is None:
        raise ValueError(f"part {pid}: no hat can be fitted to {info['on']!r}")
    if _on_top(entry):
        entry["at"] = {"round": crown["at"]}    # (not "round 1": worn at a lean its axis goes through the head's middle)
    if kind in CAP_KINDS:
        return cap_hat(p, entry, spec, info, col, sz, kind)
    extra, face, zones = [], [], []
    names = {"mushroom": ("Mushroom hat", "Шляпка-мухомор"), "frog": ("Frog hat", "Шапочка-лягушка"),
             "witch": ("Witch hat", "Шляпа ведьмы"), "bucket": ("Bucket hat", "Панамка"), "santa": ("Santa hat", "Колпак Санты"),
             "grad": ("Graduation cap", "Академическая шапочка"), "straw": ("Straw hat", "Соломенная шляпа"),
             "cowboy": ("Cowboy hat", "Ковбойская шляпа"), "bonnet": ("Bonnet", "Чепчик")}
    p.setdefault("name_en", names[kind][0])
    p.setdefault("name_ru", names[kind][1])
    p.setdefault("end", "open")
    p.setdefault("stuff", "none")
    if "dir" not in entry:
        entry["dir"] = _brim_back(p, entry, spec, info, crown) if kind in BRIM_LEAST else [0.0, -1.0, HAT_LEAN.get(kind, HAT_BACK)]
    # (`size`: a smaller hat sits higher; a bigger one has more of it over the head and round it, never over the eyes)
    line = float(p.pop("depth_mm", 0) or (_hat_line(spec, info, crown, *HAT_LINE[kind], back=np.tan(np.arcsin(_hat_lean(entry)[1])))
                                          if kind in HAT_LINE else 0))
    line = _edge_middle(crown, entry, line * min(sz, 1.0))
    wide = max(BRIM_LEAST.get(kind, 3), int(round(0.36 * info["R_max"] * sz / rh)))           # rounds of a wide brim

    if kind == "mushroom":
        # a toadstool's cap: a wide dome, a sharp rim, its underside (the gills) worked on inward, white satin spots
        spot_col = _ensure_colour(spec, p.get("spot_colour") or p.get("accent") or "white")
        gill_col = _ensure_colour(spec, p.get("trim_colour") or "cream")
        entry.setdefault("loft", round(MUSHROOM_TALL * sz * float(crown["r"][-1]), 1))
        steps, M = _cap_crown(spec, entry, crown, line, _mult(int(round(0.2 * hm * sz)), 6, 12), MUSHROOM_TALL * sz, rim=True)
        rounds = expand_rounds(steps)
        n = next(i for i, q in enumerate(rounds) if q.loop == "blo")
        zones.append({"rounds": [n + 1, len(rounds) + 1], "colour": gill_col})
        n_spots = int(np.clip(int(p.get("spots", 9)), 3, 12))
        spot_d = float(np.clip(0.30 * info["R_max"] * sz, 6.0, 13.0))
        upper = int(round(0.4 * n_spots))
        for k in range(n_spots):
            low = k >= upper
            j, of = (k - upper, n_spots - upper) if low else (k, upper)
            size = spot_d * (1.0 if (k % 2 == 0) == low else 0.74)
            face.append({"id": f"{pid}_spot{k + 1}", "type": "satin", "on": pid,
                         "at": {"round": round(max(2.5, ((0.82 if j % 2 else 0.74) if low else (0.4 if j % 2 else 0.48)) * n), 1),
                                "az": round((j * 360.0 / of + (-9.0 if low else 24.0) + 180.0) % 360.0 - 180.0, 1)},
                         "width_mm": round(size, 1), "height_mm": round(0.9 * size, 1), "shape": "oval",
                         "colour": spot_col, "layer": "clothing"})
        return steps + ["even 1"], zones, extra, face, "wear"

    if kind == "frog":
        # a round green cap with a ribbed edge and the frog's two eyes on top of it: domes with safety eyes
        eye_col = _ensure_colour(spec, p.get("eye_colour") or "black")
        _ensure_colour(spec, "white")
        M_cap = _mult(hm + 6, 6, 36)
        dome_ = _beanie_dome(spec, entry, M_cap, 1, fold=False, size=sz)
        if dome_ is None:
            steps = beanie_rounds(_mult(int(round(M_cap * sz)), 6, 36), cuff=1, even=1, fold=False)
        else:
            steps, entry["loft"] = dome_[0], dome_[2]
        n_cap = len(expand_rounds(steps))
        if {e["part"] for e, *_ in _standing(spec, info["on"], crown)} & {f.get("on") for f in eye_items(spec)}:
            return steps, zones, extra, face, "wear"        # (a frog's own eyes come out through it: they are the hat's)
        # its two eyes (a mirrored pair on top of the hat)
        M_dome = _mult(int(round(0.28 * hm * sz)), 6, 12)
        dome = {"id": f"{pid}_eye_dome", "name_en": "Frog hat eye bump", "name_ru": "Глазик шапочки-лягушки",
                "rounds": ["mr 6", f"inc 6 to {M_dome}", "even 1", "dec 6 to 6"],
                "colour": col, "end": "closed", "stuff": "firm", "layer": "clothing", "group": pid}
        n_dome = len(expand_rounds(dome["rounds"]))
        r_dome = round(max(2.0, min(n_cap - 2.0, 0.42 * n_cap)), 1)
        dome_e = {"part": dome["id"], "on": pid, "at": {"round": r_dome, "az": 38.0},
                  "dir": [0.35, 0.92, 0.14], "mirror": True, "sink": 3.5}
        extra.append((dome, dome_e))
        # Cute safety eyes with white felt discs on each frog eye bump
        e_mm = round(float(np.clip(0.18 * M_dome * sw / np.pi * 2.0, 5.0, 8.0)), 1)
        face.append({"id": f"{pid}_frog_eye", "type": "safety_eye", "on": dome["id"],
                     "at": {"round": round(max(1.5, 0.42 * n_dome), 1), "az": 0.0},
                     "size_mm": e_mm, "white_mm": round(e_mm + 3.0, 1),
                     "mirror": True, "colour": eye_col, "layer": "clothing"})
        return steps, zones, extra, face, "wear"

    if kind == "witch":
        # one piece from the tip down: a cone made for this head, a ribbon worked in, a wide level brim; the tip bent over
        band_col = _ensure_colour(spec, p.get("band_colour") or p.get("accent") or ("gold" if col == "black" else "orange"))
        tip = round(CONE_TIP[kind] * info["R_max"] * sz, 1)
        # (12 stitches more in each of the first two rounds: a brim that stands out level, not a bell)
        brim = [12, 24] + [24 + 6 * k for k in range(1, wide - 1)]
        steps, M = _cone_crown(spec, entry, crown, line, tip, CONE_FLARE[kind], brim)
        entry.setdefault("loft", tip)
        n = len(expand_rounds(steps))
        zones.append({"rounds": [n - 1, n], "colour": band_col})
        if p.get("buckle", True):
            zones[-1] = _hat_band(spec, face, pid, (n - 1, n), band_col, "silver" if band_col == "gold" else "gold")
        p.setdefault("bend", {"deg": 36.0, "at": round(0.5 * n, 1), "over": max(2.0, round(0.3 * n, 1)),
                              "toward": [-0.8, 0.0, -0.5],
                              "then": [{"deg": 62.0, "at": round(0.22 * n, 1), "over": max(2.0, round(0.22 * n, 1)), "twist": 170.0}]})
        return steps + _brim(M, brim), zones, extra, face, "wear"

    if kind == "bucket":
        # a flat top with an edge, short walls and a brim that slopes down
        trim_col = _ensure_colour(spec, p.get("trim_colour") or p.get("band_colour") or col)
        M = _edge_stitches(crown, line, sw)
        lid = max(M - 12, 24)
        grow, wide = (M - lid) // 6, max(2, wide - _short_of_room(spec, info, crown, kind))
        brim = [f"flo {M + 6}"] + [str(M + 6 + 6 * k) for k in range(1, wide - 1)] + ["even 1"]

        def crown_of(walls):
            return ["mr 6", f"inc 6 to {lid}", f"blo {lid}"] + [
                str(lid + 6 * min(grow, int(np.ceil(k * grow / (walls - 1) - 1e-9)))) for k in range(1, walls)]

        def miss(steps):
            # how far its edge comes to lie from where it goes, and its brim over the eyes
            over = _brim_over(spec, info, crown, steps + brim, entry)
            return (abs(_hat_edge(crown, steps, spec.get("yarn", {}), entry, brim)[0] - line)
                    + BRIM_ON_EYES * max(0.0, over[0] if over else 0.0))
        about = max(3, int(round((line + BEANIE_CLEAR_MM + 0.06 * info["R_max"]) / rh)))
        steps = min((crown_of(q) for q in (about, about - 1, about + 1) if q >= 3), key=miss)
        if trim_col != col:
            n = len(expand_rounds(steps))
            zones.append({"rounds": [n, n], "colour": trim_col})
        return steps + brim, zones, extra, face, "wear"

    if kind == "santa":
        # one piece from the tip down, its white ribbed edge folded up, the tip hanging over with its pompom
        trim_col = _ensure_colour(spec, p.get("trim_colour") or p.get("pompom_colour") or "white")
        tip = round(CONE_TIP[kind] * info["R_max"] * sz, 1)
        steps, M = _cone_crown(spec, entry, crown, line, tip, CONE_FLARE[kind])
        entry.setdefault("loft", tip)
        n = len(expand_rounds(steps))
        zones.append({"rounds": [n + 1, n + 2], "colour": trim_col})
        p.setdefault("fold", 1)
        p.setdefault("notes", "Turn the last round of the ribbing up to the outside: a folded cuff.")
        p.setdefault("bend", {"deg": 98.0, "at": round(0.38 * n, 1), "over": max(3.0, round(0.44 * n, 1)),
                              "toward": [0.9, 0.0, -0.35]})
        face.append({"id": f"{pid}_pompom", "type": "pompom", "on": pid, "at": {"round": 1, "az": 0.0},
                     "size_mm": round(float(np.clip(0.42 * info["R_max"] * sz, 11.0, 24.0)), 1),
                     "colour": trim_col, "layer": "clothing"})
        return steps + [f"rib {M} x2"], zones, extra, face, "wear"

    if kind == "bonnet":
        # on a toy all in one piece, that has no chin to tie it under: a mob cap, a full crown over a band and a frill all round
        trim_col = _ensure_colour(spec, p.get("trim_colour") or p.get("accent") or "white")
        band_col = _ensure_colour(spec, p.get("band_colour") or trim_col)
        steps, M = _cap_crown(spec, entry, crown, line, 12 if hm > FRILL_SMALL[0] else 6, 0.34 * sz, (6, 12))
        n, frill = len(expand_rounds(steps)), _frill(M, hm)
        zones += [{"rounds": [n, n], "colour": band_col}, {"rounds": [n + 1, n + len(frill)], "colour": trim_col}]
        return steps + frill, zones, extra, face, "wear"

    if kind == "straw":
        # a round crown, a ribbon and a wide brim
        band_col = _ensure_colour(spec, p.get("band_colour") or p.get("accent") or "red")
        brim = [12, 24] + [24 + 6 * k for k in range(1, wide)]
        steps, M = _cap_crown(spec, entry, crown, line, 0, 0.30 * sz, brim)
        n = len(expand_rounds(steps))
        zones.append({"rounds": [n - 1, n], "colour": band_col})
        return steps + _brim(M, brim) + ["even 1"], zones, extra, face, "wear"

    if kind == "cowboy":
        # an oval lid, straight walls and a wide brim, shaped by hand: creased on top, turned up at the sides
        band_col = _ensure_colour(spec, p.get("band_colour") or p.get("accent") or "cream")
        steps, M, loft = _cowboy_crown(crown, line, info)
        n = len(expand_rounds(steps))
        zones.append({"rounds": [n - 1, n], "colour": band_col})
        if p.get("buckle", True):
            zones[-1] = _hat_band(spec, face, pid, (n - 1, n), band_col, "gold")
        p.setdefault("brim", "western")
        entry.setdefault("loft", loft)
        steps = steps + [f"flo {M}"] + [str(M + 12 * k) for k in range(1, wide)]
        return steps, zones, extra, face, "wear"

    # kind == "grad": a snug cap with a flat top + a stiff square board sewn on it by its middle, a button and a tassel
    tassel_col = _ensure_colour(spec, p.get("tassel_colour") or p.get("accent") or "gold")
    # (with the eyes high up on a wide, flat head its edge went round the very top, and the board hid the whole cap)
    wide = float(np.interp(GRAD_WIDE * info["R_max"], crown["r"], crown["z"]))
    line = max(line, min(wide, line + rh))
    M = _edge_stitches(crown, line, sw)
    lid = max(M - 6, 24)
    loft = GRAD_BAND * info["R_max"] - line
    entry.setdefault("loft", round(float(loft), 1))
    walls = max(3, int(round((line + loft) / rh)))
    steps = ["mr 6", f"inc 6 to {lid}", f"blo {lid}"] + ([f"even {walls - 2}"] if walls > 2 else []) + [str(M)]
    half = 0.86 * info["R_max"] * min(sz, 1.15)                 # half its side (motif.py: a round is (stitch + round) / 2)
    board = {"id": f"{pid}_board", "name_en": "Mortarboard top", "name_ru": "Верх академической шапочки",
             "motif": {"kind": "square", "rounds": max(4, int(round(2 * half / (sw + rh)))), "layers": 2}, "colour": col,
             "layer": "clothing", "group": pid}
    extra.append((board, {"part": board["id"], "on": pid, "at": {"round": "start"}, "applique": True, "stiff": True,
                          "roll": 45.0}))
    # (it hangs over the edge of the board beside the face, down to the cheek)
    tassel = {"id": f"{pid}_tassel", "name_en": "Graduation tassel", "name_ru": "Кисточка шапочки",
              "cord": {"length_mm": round(1.0 * half + 0.45 * info["R_max"], 1), "thickness_mm": 2.2, "slip_back": False,
                       "tassel": round(float(np.clip(0.42 * info["R_max"], 9.0, 16.0)), 1)},
              "colour": tassel_col, "layer": "clothing", "group": pid}
    extra.append((tassel, {"part": tassel["id"], "on": board["id"], "at": {"round": "start"}, "dir": [0.94, 0.0, 0.34]}))
    face.append({"id": f"{pid}_button", "type": "button", "on": board["id"], "at": {"round": 1.0, "az": 0.0}, "size_mm": 6.0,
                 "colour": tassel_col, "layer": "clothing"})
    return steps, zones, extra, face, "wear"


WING_REACH = {"angel": 1.7, "fairy": 1.55, "bee": 1.55, "bat": 1.6}    # the tips: so many half-widths of the toy from its middle
WING_ROOT = (155.0, 0.8)          # ready-made wings are sewn on the back at this az, this share of the way up to the neck
WING_RISE = {"angel": 22.0, "fairy": 36.0, "bee": 12.0, "bat": 28.0}     # they rise so steeply (degrees) under a head ...
WING_RISE_FREE = {"angel": 30.0, "fairy": 40.0, "bee": 34.0, "bat": 28.0}     # ... on a toy without one on its body
WING_BACK = 20.0                  # ... and lean back so far, clear of a head wider than the body
WING_LYING = (28.0, 0.42, 48.0)   # on a lying body: so far from the middle of the back (az), at this share of its rounds, rising


def _half_width(spec, info):
    """Half the width of a toy seen from the front, by the rounds of its body, its head and the arms beside it (mm)."""
    from .rounds import counts
    parts, unit = {q.get("id"): q for q in spec.get("parts", [])}, info["sw"] / (2.0 * np.pi)
    half = info["R_max"]
    for e in spec.get("assembly", []):
        q, name = parts.get(e.get("part"), {}), str(e.get("part")).lower()
        if e.get("on") == info["on"] and "rounds" in q and q.get("layer") != "accessory":
            r = max(counts(q["rounds"])) * unit
            if is_head(name):
                half = max(half, r)
            elif "arm" in name:
                half = max(half, info["R_max"] + 0.8 * r)
    return half


def _fitted_wing(options, want, yarn, high=None, up=0.0):
    """The motif of `options` that stands out nearest to `want` mm from the edge it is sewn by, among those that stay over
    the table when that edge is `high` mm over it and the wing rises at `up` degrees; also how far that one stands out."""
    from .motif import MotifDef
    up, sizes = np.radians(up), []
    for m in options:
        o = MotifDef("wing", {"motif": m}, {"stitch_mm": 4.0, "round_mm": 3.6, **yarn}).outline_local()
        low = 0.0 if high is None else high + float((o[:, 0] * np.sin(up) - o[:, 1] * np.cos(up)).min())
        sizes.append((max(1.0 - low, 0.0) if high is not None else 0.0, abs(float(o[:, 0].max()) - want), float(o[:, 0].max()), m))
    fits = [q for q in sizes if q[0] == 0.0] or [min(sizes, key=lambda q: q[0])]
    best = min(fits, key=lambda q: q[1])
    return best[3], best[2]


def wings_preset(p, entry, spec):
    """Variability preset `wings`: a pair of flat wings (bat, angel, bee, fairy) sewn on the upper back by their narrow end and
    spread to the sides, long enough to be seen from the front beside the head and the arms.
    Returns (extra_parts_entries, wing_mode) and populates `p` and `entry`."""
    pid = p["id"]
    kind = str(p.get("kind") or "angel").lower()
    if kind not in WING_KINDS:
        raise ValueError(f"part {pid}: wings kind {kind!r} (one of {', '.join(WING_KINDS)})")
    info = _host_info(spec, entry, default_on="body")
    N_b, yarn, sz = info["N"], info["yarn"], _size_key(p)
    col = _ensure_colour(spec, p.get("colour") or {"bat": "black", "fairy": "mint"}.get(kind, "white"))
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    entry.setdefault("mirror", True)
    entry.setdefault("attach", "edge")
    entry.setdefault("sink", 1.5)

    # where they are sewn on: the upper back of a standing body, either side of the middle of a lying one's
    body = None if info["horizontal"] else _standing_body(spec, info)
    at = dict(entry.get("at") or {})
    if info["horizontal"]:
        at.setdefault("az", _az(WING_LYING[0] + info["a0"]))
        at.setdefault("round", round(WING_LYING[1] * N_b, 1))
        aside, wide, rise = WING_LYING[0], info["R_max"], WING_LYING[2]
        high = info["R_max"] * (1.0 + np.cos(np.radians(aside)))
    else:
        at.setdefault("az", _az(WING_ROOT[0] + info["a0"]))
        if "round" not in at:
            at["round"] = round(body["round"](WING_ROOT[1] * body["back"]) if body else 0.72 * N_b, 1)
        aside, high = abs(float(at["az"])), None
        if body and isinstance(at["round"], (int, float)):
            high = body["at"](at["round"])
        wide = body["wide"](high) if high is not None else info["R_max"]
        rise = (WING_RISE_FREE if body and body["neck"] >= body["tall"] else WING_RISE)[kind]
    entry["at"] = at

    rise = float(entry.pop("rise", rise))
    back = np.radians(float(entry.pop("sweep", WING_BACK)))

    def out(up):
        up = np.radians(up)
        return [round(float(v), 3) for v in (np.cos(up) * np.cos(back), np.sin(up), -np.cos(up) * np.sin(back))]
    facing = [round(float(np.sin(back)), 3), 0.0, round(float(np.cos(back)), 3)]
    entry.setdefault("dir", out(rise))
    entry.setdefault("face", facing)
    # how long a wing has to be to reach that far
    d = np.asarray(entry["dir"], float) / np.linalg.norm(entry["dir"])
    up = float(np.degrees(np.arcsin(np.clip(d[1], -1.0, 1.0))))
    root = wide * abs(np.sin(np.radians(aside)))
    want = sz * max((WING_REACH[kind] * _half_width(spec, info) - root) / max(abs(float(d[0])), 0.4), 0.6 * wide)
    extra = []

    if kind == "bat":
        fingers = int(np.clip(int(p.get("fingers", WING_FINGERS)), 2, 5))
        rib_col = _ensure_colour(spec, p.get("rib_colour") or p.get("accent") or col)

        def fan(rows):
            return {"kind": "bat_wing", "rows": rows, "fingers": fingers, "stitch": "dc", "tall": "tr", "point": WING_POINT_CH}
        p.setdefault("name_en", "Bat wing")
        p.setdefault("name_ru", "Крыло летучей мыши")
        p.setdefault("motif", fan(int(np.clip(int(p["rows"]), 2, 8))) if p.get("rows") else
                     _fitted_wing([fan(k) for k in range(2, 9)], want, yarn, high, up)[0])
        if rib_col != col:
            nr = int(p["motif"].get("rows", 3)) + 1
            p.setdefault("colours", [{"rounds": [nr, nr], "colour": rib_col}])
        p.setdefault("ribs", {"colour": rib_col, "edge": True, "arm": True})
        return extra, "bat"

    if kind == "angel":
        # a half circle held by one end of its straight edge, which is the wing's upper edge: the feathers hang from it
        tips = _ensure_colour(spec, p.get("accent") or "cream")

        def half(rows):
            return {"kind": "half_circle", "rows": rows, "sew": "corner",
                    "edging": {"kind": "feather", "every": 4, "st": "tr", "colour": tips}}
        p.setdefault("name_en", "Angel wing")
        p.setdefault("name_ru", "Крыло ангела")
        p.setdefault("motif", half(int(np.clip(int(p["rows"]), 3, 9))) if p.get("rows") else
                     _fitted_wing([half(k) for k in range(3, 10)], want, yarn, high, up)[0])
        return extra, "motif"

    def petal(chain, tall, border):
        return {"kind": "petal", "chain": chain, "tall": tall, "sew": "base", "border": border}

    if kind == "bee":
        p.setdefault("name_en", "Bee wing")
        p.setdefault("name_ru", "Пчелиное крылышко")
        p.setdefault("motif", petal(int(np.clip(int(p["length"]), 4, 14)), "tr", 1) if p.get("length") else
                     _fitted_wing([petal(k, "tr", 1) for k in range(4, 15)], want, yarn, high, up)[0])
        if p.get("accent"):
            p.setdefault("colours", [{"rounds": [2, 2], "colour": _ensure_colour(spec, p["accent"])}])
        return extra, "motif"

    # kind == "fairy": a butterfly's: a long upper wing and a round lower one, both with an edge of another colour
    edge = _ensure_colour(spec, p.get("accent") or "lilac")
    p.setdefault("name_en", "Upper fairy wing")
    p.setdefault("name_ru", "Верхнее крыло феи")
    upper, long = _fitted_wing([p["motif"]] if p.get("motif") else [petal(int(np.clip(int(p["length"]), 5, 14)), "tr", 2)]
                               if p.get("length") else [petal(k, "tr", 2) for k in range(5, 15)], want, yarn, high, up)
    p["motif"] = upper
    p.setdefault("colours", [{"rounds": [3, 3], "colour": edge}])
    low_at, low_y, down = dict(at), None, 4.0 if info["horizontal"] else -16.0
    if high is not None and body:
        low_y = 0.6 * high
        low_at["round"] = round(body["round"](low_y), 1)
    lows = [petal(k, "dc", 2) for k in range(4, 13)]
    while True:                                 # (it droops as far as the table lets one of the right length)
        low, low_long = _fitted_wing(lows, 0.75 * long, yarn, low_y, down)
        if low_y is None or down >= 8.0 or low_long > 0.62 * long:
            break
        down += 4.0
    lower = {"id": f"{pid}_lower", "name_en": "Lower fairy wing", "name_ru": "Нижнее крыло феи", "motif": low, "colour": col,
             "colours": [{"rounds": [3, 3], "colour": edge}], "layer": "accessory", "group": pid}
    extra.append((lower, {"part": lower["id"], "on": info["on"], "at": low_at, "attach": "edge", "dir": out(down),
                          "face": facing, "mirror": True, "sink": 1.5}))
    return extra, "motif"


LENS = (0.68, 2.4)           # glasses: a lens is this share of the eye, and so many mm, in radius ...
LENS_WIDEST = 0.36           # ... no more than this share of half the face's width
RIM_THICK = 0.21             # its rim's thickness: this share of that radius ...
RIM_MM = (1.5, 2.4)          # ... at least and at most (mm)
RIM_OUT = 0.4                # the middle of the rim lies this share of its thickness outside the fabric
RIM_EYE, RIM_MOUTH = 0.6, 1.0        # the rim stays so far (mm) outside the eye and off the mouth and the nose; for that a lens
LENS_UP = 0.3                # is smaller, or goes up over the eye's middle by no more than this share of the eye ...
LIFT_COST = 0.5              # ... a millimetre up counts as so many of its radius
LENS_LEAN = 6.0              # the lenses look so much (degrees) more to the front than the face under them
LENS_TILT = 0.8              # ... and up or down with it by this share
BRIDGE_UP, BRIDGE_ARCH = 0.5, 0.12   # the bridge sits so far over a lens's middle and rises so much more (of its radius)
BRIDGE_OVER = 0.8            # ... or so far (mm) over the top of a muzzle, not on it
ARM_UP, ARM_LONG = 0.35, 3.1         # the side arms start so far over a lens's middle and are so long (of its radius)
FRAMES = ("black", "gold", "cream")  # the first of these colours that shows on the coat, unless another is asked for
FRAME_L = 24.0               # a rim shows on a coat that is so much (CIE L*) lighter or darker


def frame_colour(spec, on="head", first=FRAMES):
    """The first of these colours that shows as the rim of glasses on the coat round the eyes of piece `on`, and on the
    patches there."""
    from .coats import _zone_colour_at, lightness
    info = _host_info(spec, {"on": on}, default_on=on)
    r, az, _ = _eye_info(spec, info["on"], info["N"])
    coat = [_zone_colour_at(spec, info["on"], r, a) for a in (az, -az)]
    sewn = {e.get("part") for e in spec.get("assembly", []) if e.get("on") == info["on"]}
    coat += [q.get("colour") for q in [q for q in spec.get("parts", []) if q.get("id") in sewn] + spec.get("face", [])
             if str(q.get("id")).endswith(EYE_GROUNDS)]
    coat = [lightness(spec, c) for c in coat if c]
    shade = {c: lightness({"colours": {**_PRESET_PALETTE, **spec.get("colours", {})}}, c) for c in first}
    return next((c for c in first if all(abs(shade[c] - q) >= FRAME_L for q in coat)),
                max(first, key=lambda c: min((abs(shade[c] - q) for q in coat), default=0.0)))


def _level(point, info, y):
    """The way round a head at height `y` (mm, as `_head_points` measures), level with the table, from the middle of its face
    along its left side to the middle of its back: (points, their places (round, az))."""
    rounds, az = (q.ravel() for q in np.meshgrid(np.linspace(0.6, info["N"] - 0.1, 2 * info["N"]), np.linspace(0.0, 180.0, 61)))
    P = point(rounds, az)
    there = P[np.abs(P[:, 1] - y) < 2.0 * info["rh"]]
    if not len(there):
        return np.zeros((0, 3)), np.zeros((0, 2))
    mid = 0.5 * (there[:, 2].min() + there[:, 2].max())
    turn = np.radians(np.linspace(0.0, 180.0, 73))

    def off(Q, want):
        side = (np.arctan2(Q[..., 0], Q[..., 2] - mid) - want) * np.hypot(Q[..., 0], Q[..., 2] - mid)
        return np.stack([side, np.broadcast_to(Q[..., 1] - y, side.shape)], -1)
    at = np.argmin((off(P[None], turn[:, None]) ** 2).sum(-1), 1)
    r, a = rounds[at], az[at]
    for _ in range(8):
        miss = off(point(r, a), turn)
        J = np.stack([(off(point(r + 0.05, a), turn) - miss) / 0.05, (off(point(r, a + 0.5), turn) - miss) / 0.5], -1)
        J = J + 1e-6 * np.eye(2)
        step = np.linalg.solve(J, miss[..., None])[..., 0]
        r = np.clip(r - np.clip(step[:, 0], -0.5, 0.5), 0.55, info["N"] - 0.05)
        a = np.clip(a - np.clip(step[:, 1], -8.0, 8.0), 0.0, 180.0)
    Q = point(r, a)
    good = np.hypot(*off(Q, turn).T) < 1.0
    return Q[good], np.stack([r, a], -1)[good]


def _lens(spec, info, point, rim_of, sz):
    """How a round lens stands before the left eye on piece `info`: (its radius to the middle of the rim, where its middle is,
    the ways outward and up in its plane)."""
    r, az, mm = _eye_info(spec, info["on"], info["N"])
    eye = point(r, az)
    a, b = point(r + 0.3, az) - point(r - 0.3, az), point(r, az + 3.0) - point(r, az - 3.0)
    n = np.cross(a, b) / max(float(np.linalg.norm(np.cross(a, b))), 1e-9)
    grid = point(*np.meshgrid(np.linspace(0.6, info["N"] - 0.1, 20), np.linspace(0.0, 180.0, 13)))
    n = n if n @ (eye - [0.0, *(0.5 * (grid.min((0, 1)) + grid.max((0, 1))))[1:]]) > 0 else -n
    turn = np.radians(np.clip(np.degrees(np.arctan2(n[0], n[2])) - LENS_LEAN, 2.0, 50.0))
    tilt = np.radians(np.clip(LENS_TILT * np.degrees(np.arcsin(np.clip(n[1], -1.0, 1.0))), -30.0, 40.0))
    out, ahead = np.array([np.cos(turn), 0.0, -np.sin(turn)]), np.array([np.sin(turn), 0.0, np.cos(turn)])
    up = np.array([0.0, np.cos(tilt), 0.0]) - np.sin(tilt) * ahead
    marks = []
    for f in spec.get("face", []):
        if f.get("on") != info["on"] or not any(k in _face_name(f) for k in ("mouth", "smile", "nose")):
            continue
        marks += [point(q[0], q[1]) for q in f.get("points") or []]
        at = f.get("at") or {}
        if isinstance(at.get("round"), (int, float)):
            half = 0.5 * float(np.max(f.get("width_mm") or f.get("size_mm") or 0.0))
            marks.append(point(at["round"], at.get("az", 0.0)) + [half, 0.0, 0.0])
    Q = np.array(marks).reshape(-1, 3) - eye
    u, v = Q @ out, Q @ up
    wide = float(_level(point, info, float(eye[1]))[0][:, 0].max())
    want = min((LENS[0] * mm + LENS[1]) * sz, LENS_WIDEST * wide)
    want = max(min(want, float(eye[0]) / out[0] - rim_of(want) - 1.0), 0.0)
    best = None
    for lift in np.arange(0.0, LENS_UP * mm + 0.01, 0.25):
        half = 0.5 * rim_of(want)
        free = float(np.hypot(u, v - lift).min()) - RIM_MOUTH - half if len(Q) else np.inf
        r_ = max(min(want, free), 0.5 * mm + lift + RIM_EYE + half)       # (never over the eye)
        loss = abs(want - r_) + LIFT_COST * lift + max(r_ - free, 0.0)
        if best is None or loss < best[0]:
            best = loss, r_, eye + lift * up
    return float(best[1]), best[2], out, up


def glasses_preset(p, entry, spec):
    """Variability preset `glasses`: a round rim of chain before each eye, clear of the mouth, a bridge over the nose and two
    side arms. `kind`: 'round' | 'sunglasses' (adds dark satin/felt oval lenses)."""
    pid = p["id"]
    kind = str(p.get("kind") or "round").lower()
    if kind not in GLASSES_KINDS:
        raise ValueError(f"part {pid}: glasses kind {kind!r} (one of {', '.join(GLASSES_KINDS)})")
    info = _host_info(spec, entry, default_on="head")
    point = _head_points(spec, info)
    if point is None:
        raise ValueError(f"part {pid}: preset glasses needs a face worked in rounds")
    col = _ensure_colour(spec, p.get("colour") or frame_colour(spec, info["on"]))
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    p.setdefault("name_en", "Sunglasses frame" if kind == "sunglasses" else "Glasses frame")
    p.setdefault("name_ru", "Оправа солнечных очков" if kind == "sunglasses" else "Оправа очков")

    def rim_of(r):
        return float(np.clip(RIM_THICK * r, *RIM_MM))
    r, mid, out, up = _lens(spec, info, point, rim_of, _size_key(p))
    thick = round(rim_of(r), 1)

    def place(x, y):
        """The place on the face so far from its middle at that height."""
        way, at = _level(point, info, y)
        k = int(np.argmax(way[:, 0])) + 1
        return [round(float(np.interp(x, way[:k, 0], at[:k, q])), 2) for q in (0, 1)]
    seam = place(max(float(mid[0]) - out[0] * (r + 0.5 * thick), 0.5 * thick + 0.5), float(mid[1]))
    p.setdefault("cord", {"length_mm": round(2.0 * np.pi * r, 1), "thickness_mm": thick, "ring": True,
                          "slip_back": False, "toward": [0.0, 1.0, 0.0]})
    entry.setdefault("mirror", True)
    entry.setdefault("at", {"round": seam[0], "az": seam[1]})
    entry.setdefault("dir", [round(float(q), 4) for q in out])
    entry.setdefault("toward", [round(float(q), 4) for q in up])
    entry.setdefault("lift", round(0.5 + RIM_OUT * thick, 1))
    # (a bridge on a level with the eyes ran into the muzzle and came out of it in dashes)
    tops = []
    for e, q in _sewn_on_piece(spec, info["on"]):
        x, y, _ = point(float(e["at"]["round"]), abs(float(e["at"].get("az", 0.0))))
        if x < 0.5 * mid[0] and y < mid[1]:
            tops.append((y + _seam_half(q, info["sw"]) + BRIDGE_OVER + 0.5 * thick - mid[1]) / up[1])
    high = float(np.clip(max(tops + [BRIDGE_UP * r]), 0.0, 0.92 * r))
    end = mid - out * np.sqrt(r * r - high * high) + up * high
    arch = BRIDGE_ARCH * r
    half = [place(float(k * end[0]), float(end[1] + (1.0 - k * k) * arch)) for k in (1.0, 0.5, 0.0)]
    bridge = [[q[0], -q[1]] for q in half] + half[-2::-1]
    # the arms run back from the outer side of the rims, level, on the head
    hinge = mid + out * r * np.sqrt(1.0 - ARM_UP ** 2) + up * ARM_UP * r
    way, at = _level(point, info, float(hinge[1]))
    first = int(np.argmin(np.linalg.norm(way - hinge, axis=1)))
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way[first:], axis=0), axis=1))])
    last = min(ARM_LONG * r, float(run[-1]))
    arm = [[round(float(np.interp(k * last, run, at[first:, q])), 2) for q in (0, 1)] for k in (0.0, 0.33, 0.67, 1.0)]
    face = [{"id": f"{pid}_bridge", "type": "strap", "on": info["on"], "points": bridge, "name_en": "bridge of the glasses",
             "name_ru": "Перемычка очков", "colour": col, "thickness_mm": thick, "layer": "accessory"},
            {"id": f"{pid}_temple", "type": "strap", "on": info["on"], "mirror": True, "points": arm,
             "name_en": "side arm of the glasses", "name_ru": "Дужка очков", "colour": col, "thickness_mm": thick,
             "layer": "accessory"}]
    if kind == "sunglasses":
        lens_col = _ensure_colour(spec, p.get("lens_colour") or p.get("accent") or "black")
        where = place(float(mid[0]), float(mid[1]))
        lens = {"id": f"{pid}_lens", "on": info["on"], "mirror": True, "at": {"round": where[0], "az": where[1]},
                "colour": lens_col, "layer": "accessory"}
        size = [round(1.8 * r, 1), round(1.68 * r, 1)]
        if str(p.get("lens") or "satin").lower() == "felt":
            face.append({**lens, "type": "felt", "size_mm": size})
        else:
            face.append({**lens, "type": "satin", "width_mm": size[0], "height_mm": size[1], "shape": "oval", "lift_mm": 1.4})
    return face


CUP_WIDE, CUP_WIDE_ALONE = 0.40, 0.32     # an ear cup's widest round: this share of the head's; of a toy in one piece
CUP_LEAST = 12           # ... at least so many stitches
CUP_DEEP = 0.3           # ... its wall this share of the head's radius deep, so many rounds at most
CUP_WALLS = 3
CUP_BY_FOLD = 0.8        # on an ear that hangs down its middle is so many of its radii, and a round, under the fold by the seam
CUP_OVER_EDGE = 1.4      # ... over the edge of a flap that looks to the front it is up to so many times as wide as the ear ...
CUP_EDGE_WALLS = 2       # ... and so many rounds deeper, to stand out from it (one more on a narrow ear)
CUP_ON_EAR = (1, 0.27)   # on the broad side of one it is so many rounds deeper and looks so much up: the ear hangs down and out


def _hanging_pair(spec, on):
    """The entry and the part of a pair of ears that hang down the sides of piece `on`, over where an ear cup goes; None:
    it has none (little ones folded over at the seam, a pug's, stay free above the cups). The entry says which way they
    are sewn on, also where that is still left to `expand`."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}

    def hangs(q):
        return "rounds" in q and q.get("bend") and hangs_down(q) and not folds_over(q)
    e = next((e for e in spec.get("assembly", []) if e.get("on") == on and e.get("mirror")
              and "ear" in str(e["part"]).lower() and hangs(parts.get(e["part"], {}))
              and isinstance((e.get("at") or {}).get("round"), (int, float))
              and 45 <= abs(_az(e["at"].get("az", 0.0))) <= 125), None)
    if e is None:
        return None
    d = np.asarray(e.get("dir") or HANG_DIR, float)
    if d[1] > HANG_LEAST * np.linalg.norm(d):
        d = np.asarray(HANG_DIR, float)
    return dict(e, dir=[float(q) for q in d], front=e.get("front") or HANG_FRONT), parts[e["part"]]


def _outer_face(e, draped):
    """The az of the side of an ear that looks out from the head as it hangs down: turned with it from the way it is sewn
    on. The front or the back of one that is `draped`, which lies along the head; the edge of a flap that looks to the
    front."""
    from .toy import Instance
    d, down = np.asarray(e["dir"], float), np.array([0.0, -1.0, 0.0])
    d = d / np.linalg.norm(d)
    ear = Instance(None, e["part"])
    ear.set_frame(-d, e["front"])
    axis, cos = np.cross(d, down), float(d @ down)
    sin = float(np.linalg.norm(axis))
    turn = np.radians(float(e["at"].get("az", 0.0)))
    out = np.array([np.sin(turn), 0.0, np.cos(turn)])

    def looks_out(az):
        th = ear.theta(az)
        f = ear.R @ [np.cos(th), np.sin(th), 0.0]
        if sin > 1e-6:
            a = axis / sin
            f = f * cos + np.cross(a, f) * sin + a * (a @ f) * (1.0 - cos)
        return float(f @ out)
    return max((0, 180) if draped else (0, 180, 90, -90), key=looks_out)


def headphones_preset(p, entry, spec):
    """Variability preset `headphones`: arched crocheted headband over crown + 2 cupped stuffed earcups on L/R sides. On ears
    that hang down the cups lie over the ears, as headphones do."""
    from .rounds import counts
    pid = p["id"]
    info = _host_info(spec, entry, default_on="head")
    hm, N, rh = info["M"], info["N"], info["rh"]
    sz = _size_key(p)
    col = _ensure_colour(spec, p.get("colour") or "red")
    pad_col = _ensure_colour(spec, p.get("pad_colour") or p.get("accent") or "black")
    band_col = _ensure_colour(spec, p.get("band_colour") or col)
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    p.setdefault("name_en", "Headphone earcup")
    p.setdefault("name_ru", "Чашка наушников")

    r_eye, _, _ = _eye_info(spec, info["on"], N)
    r_ear = round(float(np.clip(r_eye, 4.0, N - 4.0)), 1)
    crown = _crown_of(spec, info)
    whole = crown is not None and (crown["at"] == "end" or info["horizontal"])      # the toy in one piece is its own head
    if info["horizontal"]:
        r_ear = _top_place(spec, info)[0]["round"]
    M_cup = _mult(int(round((CUP_WIDE_ALONE if whole else CUP_WIDE) * hm * sz)), 6, CUP_LEAST)
    ear = None if "at" in entry else _hanging_pair(spec, info["on"])
    edge, up = 0, 0.0
    if ear is not None:
        lies = bool(ear[1]["bend"].get("drape"))
        out, broad = _outer_face(ear[0], lies), max(counts(ear[1]["rounds"]))
        r_ear, most = float(ear[0]["at"]["round"]), 6 * int((CUP_OVER_EDGE if abs(out) == 90 else 1.0) * broad / 6.0)
        M_cup = max(CUP_LEAST, min(M_cup, most))
        if abs(out) == 90:
            edge = CUP_EDGE_WALLS + int(M_cup >= broad + 3) - int(M_cup == CUP_LEAST)
        elif not lies:
            edge, up = CUP_ON_EAR
    elif not info["horizontal"] and "at" not in entry:
        # (beside an arm sewn on there, up toward the crown, where a toy in one piece has its arms at its sides, and under
        # its horns: the cups are smaller where there is little room between the two)
        beside = [(e["at"]["round"], np.radians(abs(_az(float(e["at"].get("az", 0.0)) - info["a0"])) - 90.0) * info["R_max"],
                   _seam_half(q, info["sw"])) for e, q in _sewn_on_piece(spec, info["on"]) if "ear" not in str(e["part"]).lower()]

        def room(r, M):
            return min((np.hypot((r - r0) * rh, off) - half for r0, off, half in beside), default=np.inf) - M * info["sw"] / (2.0 * np.pi)
        rows = np.arange(r_ear, N - 3.9, 0.1) if whole else np.arange(r_ear, 3.9, -0.1)
        M_cup, r_ear = next(((M, round(float(r), 1)) for M in range(M_cup, CUP_LEAST - 1, -6) for r in rows if room(r, M) >= 0.0),
                            (M_cup, r_ear))
    wall = int(np.clip(round(CUP_DEEP * info["R_max"] / rh), 1, CUP_WALLS)) + edge
    steps = ["mr 6", f"inc 6 to {M_cup}", f"blo {M_cup}"] + ([f"even {wall - 1}"] if wall > 1 else [])
    n_cup = len(expand_rounds(steps))
    zones = [{"rounds": [n_cup - 1, n_cup], "colour": pad_col}] if pad_col != col else []
    p.setdefault("end", "open")
    p.setdefault("stuff", "medium")
    entry.setdefault("mirror", True)
    if ear is not None:
        long_ = len(counts(ear[1]["rounds"]))
        low = long_ - float(ear[1]["bend"].get("over", 3)) - 1.0 - CUP_BY_FOLD * M_cup * info["sw"] / (2.0 * np.pi * rh)
        entry.update(on=ear[1]["id"], at={"round": round(max(2.0, low), 1), "az": out})
    entry.setdefault("at", {"round": r_ear, "az": 90.0})
    entry.setdefault("dir", [1.0, up, 0.0])
    entry.setdefault("seat", "curve")
    entry.setdefault("sink", 1.5)

    # the band: a flat strip from either cup up over the crown (on a lying toy: across the top of its back)
    if info["horizontal"]:
        over = [[r_ear, _az(a + info["a0"])] for a in (90.0, 60.0, 30.0, 0.0)]
    else:
        pole = float(N) if whole else 1.0
        over = [[round(r_ear + f * (pole - r_ear), 1), 90.0] for f in (0.0, 0.35, 0.7, 1.0)] + [[pole, 0.0]]
    face = [{"id": f"{pid}_band", "type": "strap", "on": info["on"], "mirror": True, "points": over, "colour": band_col,
             "width_mm": round(max(6.5, 2.0 * rh), 1), "thickness_mm": 2.6, "layer": "accessory"}]
    if ear is not None:                             # (... and on over the ear to its cup)
        face.append({**face[0], "id": f"{pid}_side", "on": ear[1]["id"],
                     "points": [[long_ - 0.3, out], [round(0.5 * (long_ + low), 1), out], [entry["at"]["round"], out]]})
        del face[1]["mirror"]
    return steps, zones, face


PACK_WIDE = 1.38        # a backpack is this many of the body's radii wide (where it lies on the back) ...
PACK_DEEP = 0.42        # ... and this share of its width deep
PACK_TALL = 0.74        # its height: this share of the back between the head and the floor ...
PACK_SQUARE = 0.95      # ... but no more than this many of its widths
PACK_WALLS = (3, 11)    # its walls, in rounds: at least, at most
PACK_FLAP = (0.44, 0.62)   # its flap (half a circle) reaches so much of its width down, but at most this share of its height
PACK_ONE_PIECE = 0.74    # on a toy in one piece, all belly, it is this much smaller
PACK_NECKBAND = 1.3      # over a sweater its straps run so many rounds lower at the neck
PACK_FLOOR_MM = 2.0     # what is on the back (its lower edge, a tail moved out of its way) stays so far off the floor ...
PACK_HEM = 0.9          # ... and the middle of that tail so many of its radii over the hem of a sweater
PACK_RUMP = 0.45        # on a lying animal: down its rump to where that is so high, as a share of its back's height ...
PACK_YIELD = 0.5        # ... and ears that lean back give way to it from this share of its depth on
PACK_LEAST_MM = 24.0    # ... it is no shorter than this, however near the tail the head is


def _wears_head(spec, on):
    """Is a head sewn on this piece? (else the toy is all in one piece)"""
    return any(e.get("on") == on and is_head(e.get("part")) for e in spec.get("assembly", []))


BACK_ONE_PIECE = 1.75    # the back of a toy in one piece ends this many of its radii up: over that a tall one is all head


def _standing_body(spec, info):
    """An upright body as it is built, from its base up: {"tall": its height, "neck": how high up its back comes out from
    under the head sewn on it (its height without one), "back": how high up something can be worn on its back, "round": the
    round at a height, "wide": its radius there, "at": the height of a round} (mm). None: it does not stand, or cannot be
    built."""
    def outline(part):
        return _built_outline(json.dumps([{k: v for k, v in part.items() if k in ("rounds", "end", "stuff")},
                                          spec.get("yarn", {})], sort_keys=True))
    asm = spec.get("assembly", [])
    root = next((e for e in asm if e.get("part") == info["on"]), {})
    built = outline(info["part"])
    way = int(np.sign(float((root.get("axis") or [0, 1, 0])[1])))
    if built is None or "on" in root or way == 0:
        return None
    t, r, z = built
    if way < 0:                                 # (a ghost, worked from the top of its head down)
        t, r, z = t[::-1], r[::-1], z[-1] - z[::-1]
    neck = tall = float(z[-1])
    back = min(tall, BACK_ONE_PIECE * info["R_max"])
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    for e in asm:
        head = parts.get(e.get("part"), {})
        if (e.get("on") != info["on"] or "head" not in str(e["part"]).lower() or "rounds" not in head
                or e.get("attach", "end") != "end" or (e.get("at") or {}).get("round") != "end"):
            continue
        back = tall
        h = outline(head)
        if h is None:
            continue
        rh, up = h[1][::-1], h[2][-1] - h[2][::-1]              # (the head from the end it is sewn on by, up)
        up = up + tall - float(e.get("sink", 0.12 * float(rh.max())))
        k = int(np.argmax(rh)) + 1
        inside = np.interp(z, up[:k], rh[:k], left=0.0) > r     # (these rounds of the body are in the head)
        if inside.any():
            neck = min(neck, float(z[int(np.argmax(inside))]))
    rise = np.maximum.accumulate(z)
    return {"tall": tall, "neck": neck, "back": min(back, neck), "round": lambda y: float(np.interp(y, rise, t)) + 0.5,
            "wide": lambda y: float(np.interp(y, rise, r)),
            "at": lambda q: float(np.interp(float(q) - 0.5, t[::way], z[::way]))}       # (np.interp wants rounds that go up)


def _pack_rounds(wide, tall, w, h, yarn):
    """The rounds of a backpack worked up from an oval base, `wide` x `tall` mm; also its built height."""
    deep = PACK_DEEP * wide
    ch = max(4, int(round((wide - deep) / w)) + 1)
    base = 2 * ch + 6 * max(1, int(round(((2 * (wide - deep) + np.pi * deep) / w - 2 * ch) / 6.0)))
    best = None
    for walls in range(PACK_WALLS[0], PACK_WALLS[1] + 1):
        steps = [f"ch {ch}", f"inc 6 to {base}", f"blo {base}", f"even {walls - 1}", f"dec 6 to {2 * ch}"]
        built = _built_outline(json.dumps([{"rounds": steps, "end": "closed", "stuff": "medium"}, yarn], sort_keys=True))
        high = float(built[2][-1]) if built is not None else (walls + 1.0) * h
        if best is None or abs(high - tall) < abs(best[1] - tall):
            best = steps, high
    return best


def _make_room(spec, on, body, low):
    """What hangs on the back in the way of a backpack whose lower edge is `low` mm up - a tail - is sewn on under it.
    Returns the height of that edge: higher where the floor leaves no room for the tail."""
    from .rounds import counts
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    w = float((spec.get("yarn") or {}).get("stitch_mm", 4.0))
    hems = [body["at"](e["at"]["round"]) for e in spec.get("assembly", []) if e.get("around") and e.get("on") == on
            and (e.get("dir") or [0, 0, 0])[1] > 0 and isinstance((e.get("at") or {}).get("round"), (int, float))]
    for e in spec.get("assembly", []):
        at, tail = e.get("at") or {}, parts.get(e.get("part"), {})
        if (e.get("on") != on or "tail" not in str(e["part"]).lower() or "rounds" not in tail
                or not isinstance(at.get("round"), (int, float)) or abs(float(at.get("az", 0.0))) < 130):
            continue
        thick = max(counts(tail["rounds"])) * w / (2 * np.pi)
        if body["at"](at["round"]) + thick <= low:
            continue
        y = max(low - thick, thick + PACK_FLOOR_MM)
        # (a sweater's hem goes under it, not across it)
        y = max([y] + [q + PACK_HEM * thick for q in hems if abs(q - y) < PACK_HEM * thick])
        low = max(low, y + thick)
        e["at"] = dict(at, round=round(body["round"](y), 1))
        d = np.asarray(e.get("dir") or [0.0, 0.0, -1.0], float)
        if d[1] < 0:
            e["dir"] = [float(d[0]), 0.0, float(d[2])]          # (so near the floor it goes out level)
    return low


def _behind_the_head(spec, info, point, deep):
    """How far to the front (mm, as `point` has it) a bag `deep` mm high can reach on the back of a lying animal, as the
    head and the ears standing on it leave room."""
    middle, out = float(point(0.5 * info["N"], 0.0)[2]), np.inf
    for e, q in _sewn_on_piece(spec, info["on"]):
        az, d = _az(float(e["at"].get("az", 0.0)) - info["a0"]), np.asarray(e.get("dir") or [0.0, 1.0, 0.0], float)
        there = float(point(e["at"]["round"], az)[2])
        if abs(az) > 75.0 or d[1] < 0.3 * np.linalg.norm(d) or there < middle:
            continue
        thin = 0.4 if q.get("spoon") or q.get("cup") else 1.0 - float(q.get("flatten") or 0.0)
        lean = 0.0 if e["part"] == "head" else PACK_YIELD * deep * max(-d[2] / d[1], 0.0)
        out = min(out, there - thin * _seam_half(q, info["sw"]) - lean)
    return out


def _pack_on_a_back(spec, info, wide, tall):
    """Where a backpack goes on a lying animal, its opening to the head: on the middle of the back or, where the head is in
    its way, behind that on the rump - a smaller one if there is little room. -> (scale, round, direction, normal)."""
    most = [i + 1 for i, q in enumerate(info["cp"]) if q == info["M"]]
    r0 = 0.5 * (most[0] + most[-1])
    level = 1.0, round(r0, 1), [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]
    point = _head_points(spec, info)
    if point is None:
        return level
    r = np.linspace(1.0, info["N"], 8 * info["N"])
    line = point(r, np.zeros(len(r)))[:, 1:]
    front = _behind_the_head(spec, info, point, PACK_DEEP * wide) - 1.0
    if float(np.interp(r0, r, line[:, 1])) + 0.5 * tall <= front:
        return level
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    tail = s[np.argmax(line[:, 0] >= PACK_RUMP * line[:, 0].max())]
    head = float(np.interp(front, np.maximum.accumulate(line[:, 1]), s))
    size = min(1.0, max(head - tail, PACK_LEAST_MM) / tall)

    def at(q):
        return np.array([np.interp(q, s, line[:, 0]), np.interp(q, s, line[:, 1])])
    up, on = at(head) - at(head - size * tall)
    way = np.array([up, on]) / np.hypot(up, on)
    return (size, round(float(np.interp(head - 0.5 * size * tall, s, r)), 1), [0.0, *(round(float(q), 3) for q in way)],
            [0.0, round(float(way[1]), 3), round(float(-way[0]), 3)])


def backpack_preset(p, entry, spec):
    """Variability preset `backpack`: a little stuffed bag worked up from an oval base, laid with its side on the back, its
    flap with a button hanging over the outside, two shoulder straps that go round the arms."""
    pid = p["id"]
    info = _host_info(spec, entry, default_on="body")
    if info["flat"] or _in_a_cup(spec, info["on"]):
        raise ValueError(f"part {pid}: a backpack needs a back (a flat cushion and an animal in a cup have none)")
    N_b, a0, rb, w, h = info["N"], info["a0"], info["R_max"], info["sw"], info["rh"]
    sz = _size_key(p)
    col = _ensure_colour(spec, p.get("colour") or "blue")
    flap_col = _ensure_colour(spec, p.get("flap_colour") or p.get("pocket_colour") or p.get("accent") or "cream")
    strap_col = _ensure_colour(spec, p.get("strap_colour") or flap_col)
    btn_col = _ensure_colour(spec, p.get("button_colour") or "gold")
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    p.setdefault("name_en", "Backpack")
    p.setdefault("name_ru", "Рюкзачок")
    p.setdefault("end", "closed")
    p.setdefault("stuff", "medium")
    entry.setdefault("across", "body")

    body = None if info["horizontal"] else _standing_body(spec, info)
    wide = PACK_WIDE * rb * sz
    if body is None:
        # on the back of a lying animal, its opening to the head
        tall = min(PACK_SQUARE * wide, 0.42 * N_b * h)
        size, r0, way, out = _pack_on_a_back(spec, info, wide, tall) if "at" not in entry else (1.0, 0, [0, 0, 1], [0, 1, 0])
        wide *= size
        steps, high = _pack_rounds(wide, size * tall, w, h, info["yarn"])
        entry.setdefault("at", {"round": r0, "az": _az(a0)})
        entry.setdefault("dir", way)
        entry.setdefault("face", out)
        entry.setdefault("sink", 1.5 if way[1] == 0.0 else 3.0)     # (the rump is rounder: pressed on, it does not stand off)
        r0 = float((entry.get("at") or {}).get("round", 0.50 * N_b))
        path = [[r0, 12.0], [r0, 50.0], [r0, 95.0], [r0, 150.0]]
    else:
        headless = info["part"].get("end", "closed") == "closed" or not _wears_head(spec, info["on"])
        if headless:
            wide *= PACK_ONE_PIECE
        top = (0.86 if headless else 1.0) * body["back"]        # (a toy in one piece narrows to its top)
        steps, high = _pack_rounds(wide, min(PACK_SQUARE * wide, PACK_TALL * top * sz), w, h, info["yarn"])
        low = _make_room(spec, info["on"], body, max(top - high, PACK_FLOOR_MM))
        if top - low < 0.9 * high:
            steps, high = _pack_rounds(wide, top - low, w, h, info["yarn"])
        # (from a back that leans in, a pear's, it stands off slanting upwards: it is sewn on a little lower than its middle is)
        y = low + 0.5 * high
        lean = (body["wide"](y - h) - body["wide"](y + h)) / (2.0 * h)
        y -= 0.5 * PACK_DEEP * wide * lean / np.hypot(1.0, lean)
        entry.setdefault("at", {"round": round(body["round"](y), 1), "az": _az(180.0 + a0)})
        entry.setdefault("dir", [0.0, 1.0, 0.0])
        entry.setdefault("face", [0.0, 0.0, -1.0])
        path = _pack_straps(spec, info, body, low, high, wide, headless, bool(p.get("over")))

    entry.setdefault("sink", 1.5)

    # the flap: half a circle, its straight edge along the top of the bag
    rounds = expand_rounds(steps)
    n, most = len(rounds), max(q.n for q in rounds)
    walls = next(i for i, q in enumerate(rounds) if q.loop == "blo")
    rows = max(3, int(round(min(PACK_FLAP[0] * wide, PACK_FLAP[1] * high) / h)))
    top_wall = max(i for i, q in enumerate(rounds) if q.n == most) + 1
    flap = {"id": f"{pid}_flap", "name_en": "Backpack flap", "name_ru": "Клапан рюкзачка",
            "motif": {"kind": "half_circle", "rows": rows}, "colour": flap_col, "layer": "accessory", "group": pid}
    at_f = round(max(walls + 1.5, min(top_wall + 0.6, n) - 0.5 * rows), 1)
    extra = [(flap, {"part": flap["id"], "on": pid, "at": {"round": at_f, "az": 0.0}, "applique": True, "lift": 1.0,
                     "pad": 1.0})]
    face = [{"id": f"{pid}_button", "type": "button", "on": flap["id"], "at": {"round": max(1.0, rows - 1.0), "az": 180.0},
             "size_mm": round(float(np.clip(0.17 * wide, 5.0, 9.0)), 1), "holes": 2, "colour": btn_col,
             "layer": "accessory"},
            {"id": f"{pid}_strap", "type": "strap", "on": info["on"], "mirror": True,
             "points": [[round(float(a), 1), _az(round(float(b) + a0, 1))] for a, b in path],
             "colour": strap_col, "width_mm": 5.5, "thickness_mm": 2.2, "layer": "accessory"}]
    return steps, extra, face


def _pack_straps(spec, info, body, low, high, wide, headless, over=False):
    """Where the left shoulder strap of a backpack runs on the body, [[round, az], ...]: from the upper corner of the bag
    along the neck to the front, down beside the arm, under it and back to the lower corner. On a toy in one piece it
    stays at the side: its face is in front."""
    from .rounds import counts
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    top = min(low + high, body["back"])

    def corner(y):
        return 180.0 - float(np.degrees(np.arcsin(np.clip(0.3 * wide / max(body["wide"](y), 1.0), 0.0, 0.9))))
    arms = [e for e in spec.get("assembly", []) if e.get("on") == info["on"] and "rounds" in parts.get(e.get("part"), {})
            and any(q in str(e["part"]).lower() for q in ("arm", "paw_front", "front_leg", "flipper", "wing"))
            and isinstance((e.get("at") or {}).get("round"), (int, float))]
    front, under = (84.0 if headless else 34.0), low + 0.35 * high
    if arms:
        e = max(arms, key=lambda q: float(q["at"]["round"]))
        seam = counts(parts[e["part"]]["rounds"])[-1] * info["sw"] / (2 * np.pi)
        y = body["at"](e["at"]["round"])
        half = float(np.degrees(seam / max(body["wide"](y), 1.0)))
        if not headless:
            front = float(np.clip(abs(float(e["at"].get("az", 80.0))) - half - 10.0, 22.0, 44.0))
        under = y - 1.35 * seam - 3.0
    under = float(np.clip(under, max(0.16 * body["tall"], PACK_FLOOR_MM + 4.0), max(0.6 * top, PACK_FLOOR_MM + 5.0)))
    back = float(np.clip(under - 2.0, low + 3.0, low + 0.5 * high))
    if headless:
        way = [(top - 3.0, corner(top - 3.0)), (top - 1.0, 118.0), (0.5 * (top + under), front), (under, 112.0)]
    else:
        # (over a sweater they run round its neckband, not up under the head behind it)
        up = top - (PACK_NECKBAND * info["rh"] if over else 0.0)
        way = [(top - 3.0, corner(top - 3.0)), (up - 0.5, 122.0), (up - 0.5, front + 20.0), (up - 3.5, front + 2.0),
               (0.5 * (up + under), front), (under + 2.0, front + 10.0), (under, 88.0)]
    way.append((back, corner(back)))
    return [[body["round"](y), az] for y, az in way]


FLOWER_WIDE = 0.32            # a flower at the ear: its petals reach this share of the head's radius from its middle
FLOWER_EYE = 0.45             # ... and its round centre covers no more than this share of them
FLOWER_AT = (0.33, 38.0)      # ... on a head without ears: at this share of its rounds, this far round (az)
FLOWER_ASIDE = 0.4            # ... and no nearer to the middle than this share of the radius
CROWN_WIDE = 0.5              # a crown: this share of the stitches of the head's widest round
CROWN_TILT = 0.3              # ... its points lean out this much
HALO_WIDE, HALO_TIP = 0.56, 16.0     # a halo: this share of the head's radius, tipped forward so far (degrees)
HALO_HIGH = 1.15              # ... raised over ears and eyes in its way, but no higher than this many of the head's radii
CROWN_GAP = 2.0               # a crown keeps so far (mm) from round ears and a frog's eyes ...
CROWN_YIELD = 0.1             # ... (up to this share of the head's radius too wide, it stays in the middle of the top, only narrower
CROWN_TOUCH = 1.0             # and this close to the ears: a band that goes through an ear is pushed out in front of it)
CROWN_TALLEST = 6             # ... behind something its band is up to so many rounds tall, so that its points are seen over it
CROWN_LEAST = 15              # a crown has at least so many stitches (three to each of its five points)
TOP_CLEAR = 0.55              # ears sewn on nearer to the top than this share of the head's radius leave no room between them


def _ears(spec, on):
    """The ears (left ones: az >= 0) sewn on a piece: [(round, az)]."""
    out = []
    for e in spec.get("assembly", []):
        at = e.get("at") or {}
        if (e.get("on") == on and "ear" in re.split(r"[^a-z]+", str(e.get("part")).lower()) and not e.get("applique")
                and isinstance(at.get("round"), (int, float)) and float(at.get("az", 0.0)) >= 0.0):
            out.append((float(at["round"]), float(at.get("az", 0.0))))
    return out


def _head_points(spec, info):
    """Where the places (round, az) of a head's left half are: a function of them -> points (mm; x to the left, y up, z to
    the front), the head's own shape (pressed, sculpted) kept. None: it cannot be built."""
    shape = {k: v for k, v in info["part"].items() if k not in ("id", "colour", "colours", "name_en", "name_ru", "layer", "group")}
    piece, crown = _built_piece(json.dumps([shape, spec.get("yarn", {})], sort_keys=True)), _crown_of(spec, info)
    if piece is None or crown is None:
        return None
    along = -1.0 if info["flat"] or not info["horizontal"] and crown["at"] == "start" else 1.0

    def point(rounds, az):
        t, th = np.broadcast_arrays(np.asarray(rounds, float) - 0.5, np.radians(np.asarray(az, float)))
        front, side, up = np.moveaxis(piece.local_points(t, th), -1, 0) * np.array([1.0, 1.0, along]).reshape(3, *[1] * t.ndim)
        if info["horizontal"]:                      # (a lying toy's rounds run to the front, az 0 is the top of its back)
            front, up = up, front
        return np.stack([np.abs(side), up, front], -1)
    return point


def _by_the_ear(spec, info, half, wide=0.0):
    """Where a flower `half` mm in radius goes on a head: in front of the left ear's foot (on a head without ears, up at its
    side), clear of the eye: (round, az, whether it is clear of it). A bow lies across, `wide` mm to either side: over the
    foot of an ear that hangs down, which would cover it."""
    N, point = info["N"], _head_points(spec, info)
    if point is None:
        return round(FLOWER_AT[0] * N, 1), FLOWER_AT[1], True

    def aside(az):
        return abs(_az(az - info["a0"]))
    ears = _ears(spec, info["on"])
    if ears:
        r, a = ears[0][0], aside(ears[0][1])
        foot, near = point(r, a), point(np.array([r - 0.5, r + 0.5, r, r]), np.array([a, a, a - 4.0, a + 4.0]))
        n = np.cross(near[1] - near[0], near[3] - near[2])
        n /= np.linalg.norm(n)
        lop = wide > 0.0 and any(True for _ in _hanging_ears(spec, info["on"]))
        ahead = np.array(BOW_BY_LOP if lop else [0.0, 0.0, 1.0])
        ahead = ahead - (ahead @ n) * n                                 # (along the head from the ear's foot to the face)
        want = foot + ahead / max(float(np.linalg.norm(ahead)), 1e-6) * ((wide if lop else half) + 0.12 * info["R_max"])
        want[0] = max(float(want[0]), FLOWER_ASIDE * info["R_max"])     # (not between ears close together)
    else:
        r = FLOWER_AT[0] * N
        want = point(r if _crown_of(spec, info)["at"] == "start" else N - r, FLOWER_AT[1])
    R, A = np.meshgrid(np.arange(1.0, N, 0.25), np.arange(0.0, 90.0, 2.0), indexing="ij")
    P = point(R, A)
    e_round, e_az, e_mm = _eye_info(spec, info["on"], N)
    eye = point(e_round, aside(e_az))
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    apart = np.linalg.norm(P - eye, axis=-1) - (half + 0.6 * e_mm + 1.5)
    if wide:
        # (seen from the front as well: where the head slopes back its loops, that stand off it, come down before the eye)
        level = np.cross([0.0, 1.0, 0.0], n)
        level /= np.maximum(np.linalg.norm(level, axis=-1, keepdims=True), 1e-6)
        way, up = (eye - P)[..., :2], np.cross(n, level)
        far = np.maximum(np.linalg.norm(way, axis=-1), 1e-6)
        reach = np.hypot(wide * (level[..., :2] * way).sum(-1), half * (up[..., :2] * way).sum(-1)) / far
        apart = np.minimum(apart, far - reach - 0.5 * e_mm - BOW_STANDS)
    cost = np.linalg.norm(P - want, axis=-1) + 3.0 * np.clip(-apart, 0.0, None)
    if wide:                                                            # (its loops are seen where the head looks forward)
        cost = cost + BOW_SEEN[1] * info["R_max"] * np.clip(BOW_SEEN[0] - np.abs(n[..., 2]), 0.0, None)
        cost = cost + 3.0 * np.clip(eye[1] + half - P[..., 1], 0.0, None)                        # (over the eye, not beside it)
    k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return round(float(R[k]), 1), round(float(A[k]), 1), bool(apart[k] > -1.0)


def _standing_points(spec, info, crown, firm=False):
    """Points of what stands on a head, both sides of it, in mm from the middle of its top (x to the left, y up, z to the
    front): round ears on their rims, pointed ones pressed flat, horns, a frog's eyes. `firm`: only of what does not give
    way (not of ears that are soft and lie down round a crown). One array to a piece."""
    parts, y, out = {q.get("id"): q for q in spec.get("parts", [])}, spec.get("yarn", {}), []
    oval = _head_points(spec, info) if info["slice"] else None         # (the top of a slice is as long as its chain)
    for e, r0, z0, *_ in _standing(spec, info["on"], crown):
        part, az = parts.get(e.get("part"), {}), np.radians(float(e["at"].get("az", 0.0)) - info["a0"])
        own = _along_piece(e, part, y)
        stuffed = str(part.get("stuff", "none")) != "none"
        if own is None or firm and not (part.get("dish") or stuffed):
            continue
        along, half, rows = own
        d = np.asarray(e.get("dir", [np.sin(az), 1.0, np.cos(az)]), float)
        d /= np.linalg.norm(d)
        w = np.cross(d, np.asarray(e.get("face", [0.0, 0.0, 1.0]), float))         # (across the piece, seen from the front)
        w /= max(float(np.linalg.norm(w)), 1e-6)
        foot = np.array([r0 * np.sin(az), -z0, r0 * np.cos(az)])
        if oval is not None:
            foot = oval(e["at"]["round"], np.degrees(az)) * [np.sign(np.sin(az)), 0.0, 1.0] + [0.0, -z0, 0.0]
        P = foot + along[:, None, None] * d + (np.linspace(-1.0, 1.0, 11)[None, :] * half[:, None])[..., None] * w
        front = np.cross(w, d)
        if stuffed:
            P = np.concatenate([P, P + half[:, None, None] * front], 1)
        P = P.reshape(-1, 3)
        for f in () if part.get("dish") else spec.get("face", []):
            at = f.get("at") or {}
            if f.get("on") == e["part"] and f.get("type") == "safety_eye" and isinstance(at.get("round"), (int, float)):
                t, turn, size = at["round"] - 0.5, np.radians(float(at.get("az", 0.0))), f.get("size_mm", 10.0)
                mid = foot + np.interp(t, rows, along) * d + np.interp(t, rows, half) * (np.sin(turn) * w + np.cos(turn) * front)
                up, a = (q.reshape(-1, 1) for q in np.meshgrid(np.linspace(-1.0, 1.0, 7), np.linspace(0.0, 2.0 * np.pi, 13)))
                ball = up * d + np.sqrt(1.0 - up * up) * (np.cos(a) * w + np.sin(a) * front)
                P = np.concatenate([P, mid + 0.5 * float(np.max(size)) * ball])
        out.append(P)
        if e.get("mirror"):
            out.append(P * [-1.0, 1.0, 1.0])
    return out


def _crown_room(spec, info, crown, want, high):
    """Where a crown `want` mm in radius and `high` mm tall stands on a head between round ears or behind a frog's eyes:
    (its radius there, how far behind the middle of the top it stands, how high what is in front of it reaches)."""
    firm = _standing_points(spec, info, crown, firm=True)
    P = np.concatenate(firm) if firm else np.zeros((0, 3))
    low = -float(np.interp(want, crown["r"], crown["z"]))
    beside = P[(P[:, 1] > low) & (P[:, 1] < low + high)]
    if not len(beside):
        return want, 0.0, 0.0

    def free(back, gap=CROWN_GAP):
        return min(want, float(np.hypot(beside[:, 0], beside[:, 2] + back).min()) - gap)
    if free(0.0) > want - CROWN_YIELD * info["R_max"]:
        return free(0.0, CROWN_TOUCH), 0.0, 0.0
    back = max(np.arange(0.0, 0.31, 0.05) * info["R_max"], key=lambda b: free(b) - 0.4 * b)
    r = free(back)
    ahead = P[(P[:, 2] > -back) & (np.abs(P[:, 0]) < r)]
    return r, float(back), float(ahead[:, 1].max()) if len(ahead) else 0.0


def _top_place(spec, info):
    """Where a thing stands on a head: (`at`, room to the ears either side of it is there). In the middle of its top; in
    front of ears that are sewn on close together there; on a lying toy at the top of its back, between the ears."""
    ears = _ears(spec, info["on"])
    if info["horizontal"]:
        return {"round": round(ears[0][0] if ears else 0.72 * info["N"], 1), "az": _az(info["a0"])}, True
    crown = _crown_of(spec, info)
    at = crown["at"] if crown else "start"
    oval = _head_points(spec, info) if info["slice"] else None         # (the top of a slice is as long as its chain)

    def aside(r, a):
        return crown["wide"](r) * abs(np.sin(np.radians(a))) if oval is None else float(oval(r, a)[0])
    if crown and any(aside(r, a) < TOP_CLEAR * info["R_max"] and crown["wide"](r) < 0.75 * info["R_max"] for r, a in ears):
        r = ears[0][0] + (2.5 if at == "start" else -2.5)
        return {"round": round(r, 1), "az": 0.0}, False
    return {"round": at}, True


def _to_the_eyes(spec, info, rnd):
    """How far (mm, along the piece) the eyes on it, open or closed, are from its round `rnd`."""
    far = []
    for f in spec.get("face", []):
        at = (f.get("at") or {}).get("round")
        if f.get("on") == info["on"] and "eye" in _face_name(f):
            far += [abs(float(q[0]) - rnd) * info["rh"] for q in f.get("points") or []]
            if isinstance(at, (int, float)):
                far.append(abs(at - rnd) * info["rh"] - 0.5 * float(np.max(f.get("height_mm") or f.get("size_mm") or 0.0)))
    far += [abs(e["at"]["round"] - rnd) * info["rh"] - _seam_half(q, info["sw"])            # (big eyes, crocheted)
            for e, q in _sewn_on_piece(spec, info["on"]) if "eye" in str(e["part"]).lower()]
    return min(far, default=0.5 * info["N"] * info["rh"])


def _brow_place(spec, info, half):
    """Where a bow `half` mm in half its height lies on the front of a head, over the eyes and in front of ears that are
    sewn on close together there: {"round", "az"}, or None where it finds no room."""
    at, point = _top_place(spec, info)[0], _head_points(spec, info)
    first = at["round"] if "az" in at else 2.0 if at["round"] == "start" else info["N"] - 1.0
    if point is None:
        return {"round": first, "az": info["a0"]}
    down = 1.0 if point(first + 0.5, 0.0)[1] < point(first - 0.5, 0.0)[1] else -1.0       # (the way its rounds go down the front)
    if info["horizontal"]:
        first -= BOW_BEHIND * down
    best = None
    for r in np.arange(first, info["N"] if down > 0 else 1.0, 0.5 * down):
        if _to_the_eyes(spec, info, r) < half + BOW_EYE_GAP:
            break
        t = (point(r + 0.5, 0.0) - point(r - 0.5, 0.0)) * down
        if t[2] < 0.0:                                                  # (past where it is widest)
            break
        off = abs(float(np.degrees(np.arctan2(t[2], abs(t[1])))) - BOW_LOOKS_UP)
        if best is None or off < best[0]:
            best = off, r
    return best and {"round": round(float(best[1]), 1), "az": _az(info["a0"])}


def _all_face(spec, entry):
    """Whether something would go on a flat face, a cushion or a magnet, which has neither a neck nor a body. (A fish worked
    from its nose has one: it is no thin disc.)"""
    info = _host_info(spec, entry, default_on="body")
    wall = sum(c >= 0.9 * info["M"] for c in info["cp"]) * info["rh"]
    return info["flat"] and not _wears_head(spec, info["on"]) and wall < info["R_max"]


def _in_a_cup(spec, on):
    """Whether piece `on` sits in an open one, a cup: sewn on inside it, at its bottom."""
    parts = {q.get("id"): q for q in spec.get("parts", [])}
    e = next((e for e in spec.get("assembly", []) if e.get("part") == on), {})
    return (parts.get(e.get("on"), {}).get("end") == "open" and e.get("attach", "end") == "end"
            and (e.get("at") or {}).get("round") == "start")


def _shows(p, entry, spec, what):
    """Refuse something worn round the neck or on the body (`what`) of a toy whose neck and body do not show."""
    if _all_face(spec, entry) or _in_a_cup(spec, entry["on"]):
        raise ValueError(f"part {p['id']}: a {p['preset']} needs a {what} that shows (a flat face and an animal in a cup have none)")


def _held_over(spec, info, body, high):
    """Whether something an upright toy holds before its chest (a heart it hugs) reaches `high` mm up its body."""
    def tall(e, q):
        """How far up a piece reaches from where it is sewn on, with what is sewn on it."""
        d = np.asarray(e.get("dir", [0.0, 0.0, 1.0]), float)
        up = float(d[1]) / max(float(np.linalg.norm(d)), 1e-6)
        own = len(counts(q["rounds"])) * info["rh"]
        return max([own * up] + [e2["at"]["round"] * info["rh"] * up + tall(e2, q2) for e2, q2 in _sewn_on_piece(spec, q["id"])])
    from .rounds import counts
    for e, q in _sewn_on_piece(spec, info["on"]):
        if e.get("mirror") or e.get("applique") or abs(_az(float(e["at"].get("az", 0.0)) - info["a0"])) > 35:
            continue
        foot = body["at"](e["at"]["round"])
        if foot < high < foot + tall(e, q):
            return True
    return False


def _in_front_below(spec, info, body, high):
    """The pieces sewn on the front of a standing toy less than `high` mm up, its feet: how high up each of them ends, and how
    far to the side of the middle it begins (mm)."""
    for e, q in _sewn_on_piece(spec, info["on"]):
        turn = np.radians(_az(float(e["at"].get("az", 0.0)) - info["a0"]))
        foot, half = body["at"](e["at"]["round"]), _seam_half(q, info["sw"])
        if np.cos(turn) > 0.0 and foot < high:
            yield foot + half, body["wide"](foot) * abs(float(np.sin(turn))) - half


CUSHION_RIM = 2.0            # a bow on the front of a flat cushion may bend this many rounds over its rim


def _cushion_chin(spec, info):
    """At which round, straight down from the middle of a flat cushion's front, its face ends."""
    low = [1.0]
    for f in spec.get("face", []):
        if f.get("on") == info["on"] and _face_name(f):
            size = float(np.max(f.get("height_mm") or f.get("size_mm") or 0.0)) / info["rh"]
            at = f.get("at") or {}
            spots = [q[:2] for q in f.get("points") or []] + ([(at["round"], at.get("az", 0.0))] if "round" in at else [])
            low += [-float(r) * np.cos(np.radians(float(a) - info["a0"])) + 0.5 * size for r, a in spots]
    low += [-e["at"]["round"] * np.cos(np.radians(e["at"].get("az", 0.0) - info["a0"])) + _seam_half(q, info["sw"]) / info["rh"]
            for e, q in _sewn_on_piece(spec, info["on"]) if any(k in str(e["part"]).lower() for k in SNOUTS)]
    return float(max(low))


def _bow_place(p, entry, spec):
    """Sew a ready-made bow without a place of its own on where its part key `where` says: on the `head`, over the brow; in
    front of an ear (`ear_L`, `ear_R`); or at the `neck` under the chin, on a toy in one piece right under its face. It is a
    strip worked in rows and wrapped in the middle, as small as the room there asks for: over the table, above the eyes.
    Where there is none (a face that ends by the table, an animal in a cup or with a toy in its arms) a bow for the neck or
    the brow goes by an ear. Without the key: on a head over its brow, on a body at the neck."""
    where = p.get("where") or ("head" if is_head(entry.get("on") or "head") else "neck")
    if where not in BOW_PLACES:
        raise ValueError(f"part {p['id']}: a bow's where is one of {', '.join(BOW_PLACES)} (got {where!r})")
    on, sewn = str(entry.get("on") or ""), spec.get("assembly", [])
    if where == "neck" and is_head(on):                             # (the neck of a head is on what it is sewn to ...)
        entry["on"] = next((e["on"] for e in sewn if e.get("part") == on and "on" in e), on)
    elif where != "neck" and on:                                    # (... and a body's ears are on its head)
        entry["on"] = next((e["part"] for e in sewn if e.get("on") == on and is_head(e.get("part"))), on)
    info = _host_info(spec, entry, default_on="body" if where == "neck" else "head")
    entry["on"], a0, h, w = info["on"], info["a0"], info["rh"], info["sw"]
    tube = "flat" not in p and any(k in p for k in ("rounds", "max", "loop", "knot"))       # (a plump one, when asked for)
    wide = max(BOW_WIDE_LEAST, int(round(BOW_WIDE[where] * _size_key(p) * info["M"] / np.pi)))
    if tube:
        wide = int(round(BOW_SPAN_REL * info["M"] / np.pi))

    def rows(n):
        return p["flat"]["rows"] if "flat" in p else max(3, int(round(BOW_HIGH * n * w / h)))

    def half(n):
        """Half the height (mm) of a bow so many stitches wide."""
        return 0.3 * n * w if tube else 0.5 * rows(n) * h + 0.5

    def sew(n, at):
        if not tube and "flat" not in p:
            p["flat"], p["pinch"] = {"width_st": n, "rows": rows(n)}, BOW_PINCH
        entry["at"] = at

    def by_the_ear():
        p["where"] = "ear_L"
        _bow_place(p, entry, spec)

    def largest(fits):
        """The widest bow, up to the one wanted, that has room."""
        return next((n for n in range(wide, BOW_WIDE_LEAST - 1, -1) if fits(n)), None)

    if where in ("ear_L", "ear_R"):
        n = largest(lambda n: _by_the_ear(spec, info, half(n), 0.5 * n * w)[2]) or min(wide, BOW_WIDE_LEAST)
        r, a, _ = _by_the_ear(spec, info, half(n), 0.5 * n * w)
        return sew(n, {"round": r, "az": _az((a if where == "ear_L" else -a) + a0)})
    if where == "head":
        n = largest(lambda n: _brow_place(spec, info, half(n)))
        return sew(n, _brow_place(spec, info, half(n))) if n else by_the_ear()
    if _in_a_cup(spec, info["on"]):
        return by_the_ear()
    if info["flat"]:                                                # (a cushion: between its face and its rim)
        chin, rim = _cushion_chin(spec, info), info["cp"].index(info["M"]) + CUSHION_RIM
        n = largest(lambda n: chin + 2 * half(n) / h <= rim)
        return sew(n, {"round": round(chin + half(n) / h, 1), "az": _az(a0 + 180)}) if n else by_the_ear()
    if info["horizontal"]:
        ball = _ball_neck(spec, entry, 1)
        if ball is not None:
            rnd = _under_chin(spec, info, ball["chin"] or ball["at"]["round"], half(BOW_WIDE_LEAST), 0.5 * BOW_WIDE_LEAST * w)
            return by_the_ear() if rnd is None else sew(BOW_WIDE_LEAST, {"round": rnd, "az": 180})
        nb = _neck_band(dict(p, neck=0.5), entry, spec)             # (a head on a lying body: under its chin)
        return sew(min(wide, BOW_LYING), {"round": round((len(nb["cp"]) if nb["rr"] == "end" else nb["rr"]) - 0.5, 1), "az": 0})
    body = _standing_body(spec, info)
    if body is None:
        return sew(wide, {"round": round(0.8 * info["N"], 1), "az": a0})
    chin, n = body["neck"], wide
    if not _wears_head(spec, info["on"]):
        face = _low_face(spec, info["on"], body["at"], w, hangs=1.0)
        chin = 0.8 * body["tall"] if face is None else face
        feet = list(_in_front_below(spec, info, body, chin))
        n = largest(lambda n: chin >= 2 * half(n) + max([BOW_OVER_TABLE] + [top for top, aside in feet if aside < 0.5 * n * w]))
        if n is None:                                               # (a face that ends right by the table, or by the feet)
            return by_the_ear()
    low = max(chin - half(n) - min(2.0, max(0.0, 0.5 * chin - half(n))), half(n))
    if _held_over(spec, info, body, low + half(n)):
        return by_the_ear()
    sew(n, {"round": round(body["round"](low), 1), "az": a0})


def head_top_preset(p, entry, spec):
    """Variability preset `head_top`: sprout, flower, halo, crown, orange.
    Returns (rounds, extra_parts_entries, face_items, around_flag); rounds None: the part is a flat motif."""
    pid = p["id"]
    kind = str(p.get("kind") or "sprout").lower()
    if kind not in HEAD_TOP_KINDS:
        raise ValueError(f"part {pid}: head_top kind {kind!r} (one of {', '.join(HEAD_TOP_KINDS)})")
    info = _host_info(spec, entry, default_on="head")
    hm, sw, R_h = info["M"], info["sw"], info["R_max"]
    sz = _size_key(p)
    defaults_col = {"sprout": "green", "flower": "pink", "halo": "gold", "crown": "gold", "orange": "orange"}
    col = _ensure_colour(spec, p.get("colour") or defaults_col[kind])
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    extra, face = [], []

    if kind == "sprout":
        # Tiny crocheted stem + 2 mirrored green leaf motifs on crown
        p["colour"] = col
        p.setdefault("name_en", "Sprout stem")
        p.setdefault("name_ru", "Стебелёк ростка")
        steps = ["mr 4", "even 3"]
        p.setdefault("end", "open")
        p.setdefault("stuff", "none")
        entry.setdefault("at", _top_place(spec, info)[0])
        entry.setdefault("dir", [0.0, 1.0, 0.0])
        entry.setdefault("sink", 1.2)
        leaf_col = _ensure_colour(spec, p.get("leaf_colour") or col)
        ch_l = int(np.clip(round(6 * sz), 4, 8))
        leaf = {"id": f"{pid}_leaf", "name_en": "Sprout leaf", "name_ru": "Листик ростка",
                "motif": {"kind": "leaf", "chain": ch_l, "tall": "hdc", "tip": "picot"},
                "colour": leaf_col, "layer": "accessory", "group": pid}
        leaf_e = {"part": leaf["id"], "on": pid, "at": {"round": "start"}, "attach": "edge",
                  "dir": [0.82, 0.57, 0.04], "face": [0.0, 0.25, 0.97], "mirror": True, "sink": 0.8}
        extra.append((leaf, leaf_e))
        return steps, extra, face, False

    if kind == "flower":
        # five round petals in one piece and a round centre, sewn on flat in front of the ear
        from .motif import MotifDef
        # (tall petals rather than more rounds round them: those fill the gaps between the petals up)
        options = [{"kind": "lobed", "lobes": 5, "tall": t, "stitches": 5, "rounds": r}
                   for t, r in (("hdc", 0), ("dc", 0), ("tr", 0), ("dc", 1), ("tr", 1), ("tr", 2))]
        radius = [MotifDef(pid, {"motif": m}, {"stitch_mm": sw, "round_mm": info["rh"], **info["yarn"]}).R_out for m in options]
        k = min(range(len(options)), key=lambda i: abs(radius[i] - FLOWER_WIDE * R_h * sz))
        half = radius[k]
        p["colour"] = col
        p.setdefault("motif", options[k])
        p.setdefault("name_en", "Flower")
        p.setdefault("name_ru", "Цветок")
        if "at" not in entry:
            r, a, _ = _by_the_ear(spec, info, half)
            entry["at"] = {"round": r, "az": _az(a + info["a0"])}
        entry.setdefault("applique", True)
        entry.setdefault("lift", 1.0)
        eye = next((steps for n, steps in ((12, ["mr 6", "12"]), (6, ["mr 6"])) if n * sw < 2.0 * np.pi * FLOWER_EYE * half),
                   ["mr 4"])
        centre = {"id": f"{pid}_centre", "name_en": "Flower centre", "name_ru": "Серединка цветка",
                  "rounds": eye, "end": "open", "stuff": "none",
                  "colour": _ensure_colour(spec, p.get("center_colour") or p.get("accent") or "yellow"),
                  "layer": "accessory", "group": pid}
        extra.append((centre, {"part": centre["id"], "on": pid, "at": {"round": "start"}, "applique": True, "lift": 0.7,
                               "pad": 1.2}))
        return None, extra, face, False

    if kind == "halo":
        # a short post at the back of the crown holds a thick gold ring over it, tipped to the front so that it is seen
        p["colour"] = _ensure_colour(spec, p.get("stem_colour") or col)
        p.setdefault("name_en", "Halo post")
        p.setdefault("name_ru", "Стойка нимба")
        p.setdefault("end", "open")
        p.setdefault("stuff", "none")
        r_halo, thick = float(np.clip(HALO_WIDE * R_h * sz, 13.0, 40.0)), float(np.clip(0.1 * R_h, 3.4, 6.0))
        tip, post = np.radians(HALO_TIP), 4
        crown = _crown_of(spec, info)
        if "at" not in entry:
            if info["horizontal"] or crown is None:
                entry["at"] = _top_place(spec, info)[0]
            else:
                r = 2.0 if crown["at"] == "start" else info["N"] - 1.0
                entry["at"] = {"round": r, "az": 180.0}
                turn, stand = np.linspace(0.0, 2.0 * np.pi, 48), _standing_points(spec, info, crown)
                ring = r_halo * np.stack([np.cos(turn), -np.sin(tip) * (1.0 + np.sin(turn)), np.cos(tip) * (1.0 + np.sin(turn))], -1)
                ring += [0.0, -crown["depth"](r) - 1.5, -crown["wide"](r)]

                def clear(k):                       # (how far the ring over a post of k rounds is from what stands there)
                    at = ring + [0.0, (k + 1) * info["rh"], 0.0]
                    return min((float(np.linalg.norm(at[:, None] - P[None], axis=-1).min()) for P in stand), default=np.inf)
                post = next((k for k in range(4, max(5, int(HALO_HIGH * R_h / info["rh"]))) if clear(k) > 0.5 * thick + 2.0), post)
        steps = ["mr 4", f"even {post}"]
        entry.setdefault("dir", [0.0, 1.0, -0.12])
        entry.setdefault("sink", 1.5)
        ring = {"id": f"{pid}_ring", "name_en": "Halo ring", "name_ru": "Кольцо нимба",
                "cord": {"length_mm": round(2.0 * np.pi * r_halo, 1), "thickness_mm": round(thick, 1),
                         "ring": True, "slip_back": True, "toward": [1.0, 0.0, 0.0]},
                "colour": col, "layer": "accessory", "group": pid}
        extra.append((ring, {"part": ring["id"], "on": pid, "at": {"round": "start"}, "toward": [1.0, 0.0, 0.0],
                             "dir": [0.0, round(float(-np.sin(tip)), 3), round(float(np.cos(tip)), 3)]}))
        return steps, extra, face, False

    if kind == "crown":
        # a band worked from a chain ring that sits round the top of the head, five or more points on it, a gem in front
        p["colour"] = col
        p.setdefault("name_en", "Crown")
        p.setdefault("name_ru", "Корона")
        p.setdefault("end", "open")
        p.setdefault("stuff", "none")
        M_cr = max(18, int(round((0.8 if info["horizontal"] else 1.0) * CROWN_WIDE * hm * sz)))
        crown, tall, back = _crown_of(spec, info), max(2, int(round(M_cr / 14.0))), 0.0
        if crown and not info["horizontal"] and "at" not in entry:
            r, back, front = _crown_room(spec, info, crown, M_cr * sw / (2.0 * np.pi), (tall + 2) * info["rh"])
            M_cr = max(CROWN_LEAST, min(M_cr, int(2.0 * np.pi * r / sw)))
            tall = max(2, int(round(M_cr / 14.0)))
            if back and front < CROWN_TALLEST * info["rh"]:            # (its points show over a frog's eyes)
                tall = max(tall, int(np.ceil(front / info["rh"])))
        around = not info["horizontal"] and not info["slice"] and not back
        if around:
            steps, first = [f"ring {M_cr}", f"even {tall - 1}"], 0
            if "at" not in entry:
                lie = M_cr * sw / (2.0 * np.pi)
                rounds = np.arange(1.0, info["N"] + 0.1, 0.5)
                top = [q for q in rounds if crown["depth"](q) <= crown["z"][-1]] if crown else []
                entry["at"] = {"round": float(min(top, key=lambda q: abs(crown["wide"](q) - lie))) if top else 4.0}
            entry.setdefault("around", True)
            entry.setdefault("neck", False)
        else:
            # (round a lying body it would go as a belt, and off the middle of a head nothing goes round: there it has a
            # floor and stands on that, between the ears or behind the eyes, leaning as the head slopes)
            M_cr = max(18, 6 * (M_cr // 6))
            steps, first = ["mr 6", f"inc 6 to {M_cr}", f"blo {M_cr}", f"even {tall - 1}"], M_cr // 6
            if back:
                rounds = np.arange(1.0, info["N"] + 0.1, 0.5)
                top = [q for q in rounds if crown["depth"](q) <= crown["z"][-1]]
                entry["at"] = {"round": float(min(top, key=lambda q: abs(crown["wide"](q) - back))), "az": 180.0}
            entry.setdefault("at", _top_place(spec, info)[0])
            entry.setdefault("attach", "start")
            entry.setdefault("sink", 0.0 if back else 2.0)
        if not back:
            entry.setdefault("dir", [0.0, 1.0, 0.0])
        n_pt = int(np.clip(int(p.get("points") or round(M_cr / 5.0)), 5, 9))
        wide = M_cr / n_pt                                    # stitches of the band to a point
        m_pt = max(6, 2 * int(round(1.7 * wide / 2.0)))
        point = {"id": f"{pid}_point", "name_en": "Crown point", "name_ru": "Зубец короны",
                 "rounds": ["mr 4", "6", *([f"{m_pt}"] if m_pt > 6 else []), "even 1"], "end": "open", "stuff": "light",
                 "colour": col, "layer": "accessory", "group": pid}
        for k in range(n_pt // 2 + 1):
            a = 360.0 * k / n_pt
            e = {"part": point["id"], "name": f"{pid}_point{k + 1}", "on": pid, "at": {"round": float(first + tall), "az": round(a, 1)},
                 "dir": [round(float(CROWN_TILT * np.sin(np.radians(a))), 3), 1.0, round(float(CROWN_TILT * np.cos(np.radians(a))), 3)],
                 "sink": 1.5}
            if 0.0 < a < 180.0:
                e["mirror"] = True
            extra.append((point if k == 0 else None, e))
        gem = _ensure_colour(spec, p.get("gem_colour") or p.get("accent") or "red")
        g = round(float(np.clip(0.42 * tall * info["rh"] + 1.0, 3.5, 9.0)), 1)
        face.append({"id": f"{pid}_gem", "type": "satin", "on": pid, "at": {"round": round(first + 0.5 * tall + 0.5, 1), "az": 0.0},
                     "width_mm": g, "height_mm": g, "shape": "oval", "colour": gem, "thickness_mm": 1.4, "layer": "accessory"})
        return steps, extra, face, around

    # kind == "orange": mini stuffed tangerine + tiny green leaf resting on head (capybara prop!)
    p["colour"] = col
    p.setdefault("name_en", "Mini orange")
    p.setdefault("name_ru", "Мандаринка")
    leaf_col = _ensure_colour(spec, p.get("leaf_colour") or "green")
    M_or = _mult(int(round(0.42 * hm * sz)), 6, 18)
    steps = ["mr 6", f"inc 6 to {M_or}", "even 2", f"dec 6 to 6"]
    p.setdefault("end", "closed")
    p.setdefault("stuff", "firm")
    entry.setdefault("at", _top_place(spec, info)[0])
    entry.setdefault("dir", [0.0, 1.0, 0.0])
    entry.setdefault("sink", 3.0)
    leaf = {"id": f"{pid}_leaf", "name_en": "Orange leaf", "name_ru": "Листик мандаринки",
            "motif": {"kind": "leaf", "chain": 5, "tall": "hdc", "tip": "picot"},
            "colour": leaf_col, "layer": "accessory", "group": pid}
    leaf_e = {"part": leaf["id"], "on": pid, "at": {"round": "start"}, "attach": "edge",
              "dir": [0.85, 0.45, 0.25], "face": [0.10, 0.90, -0.42], "sink": 0.8}
    extra.append((leaf, leaf_e))
    return steps, extra, face, False


def keychain_preset(p, entry, spec):
    """Variability preset `keychain`: 'loop' (yarn loop + glossy metal keyring) or 'car_hanger' (long braided loop)."""
    pid = p["id"]
    kind = str(p.get("kind") or "loop").lower()
    if kind not in KEYCHAIN_KINDS:
        raise ValueError(f"part {pid}: keychain kind {kind!r} (one of {', '.join(KEYCHAIN_KINDS)})")
    info = _host_info(spec, entry, default_on="head")
    host_col = info["part"].get("colour") or "cream"
    col = _ensure_colour(spec, p.get("colour") or host_col)
    p["colour"] = col
    p.setdefault("layer", "accessory")
    p.setdefault("group", pid)
    entry.setdefault("at", {"round": "start"})
    entry.setdefault("dir", [0.0, 1.0, 0.0])
    extra = []

    if kind == "loop":
        metal_col = _ensure_colour(spec, p.get("metal_colour") or p.get("accent") or "silver")
        p.setdefault("name_en", "Keychain loop")
        p.setdefault("name_ru", "Петелька брелока")
        L_loop = float(p.get("length_mm") or 38.0)
        p.setdefault("cord", {"length_mm": L_loop, "thickness_mm": 2.4, "ring": True,
                              "slip_back": False, "toward": [0.0, 0.0, 1.0]})
        ring = {"id": f"{pid}_ring", "name_en": "Key ring", "name_ru": "Кольцо брелока",
                "cord": {"length_mm": 78.0, "thickness_mm": 2.2, "ring": True,
                         "metal": True, "toward": [1.0, 0.0, 0.0]},
                "colour": metal_col, "layer": "accessory", "group": pid}
        ring_e = {"part": ring["id"], "on": info["on"], "at": dict(entry["at"]),
                  "dir": list(entry["dir"]), "toward": [1.0, 0.0, 0.0]}
        extra.append((ring, ring_e))
        return extra

    # kind == "car_hanger": long hanging loop cord + tidy crocheted base knot bead
    p.setdefault("name_en", "Car hanger loop")
    p.setdefault("name_ru", "Подвесной шнурок")
    L_hang = float(p.get("length_mm") or 180.0)
    p.setdefault("cord", {"length_mm": L_hang, "thickness_mm": 3.2, "ring": True,
                          "slip_back": True, "toward": [1.0, 0.0, 0.0]})
    if p.get("bead", True):
        bead_col = _ensure_colour(spec, p.get("accent") or col)
        bead = {"id": f"{pid}_knot", "name_en": "Hanger knot", "name_ru": "Узелок подвески",
                "rounds": ["mr 6", "12", "6"], "colour": bead_col,
                "end": "closed", "stuff": "light", "layer": "accessory", "group": pid}
        bead_e = {"part": bead["id"], "on": info["on"], "at": dict(entry["at"]),
                  "dir": list(entry["dir"]), "sink": 1.5}
        extra.append((bead, bead_e))
    return extra


EAR_KINDS = ("round", "pointed", "upright", "long", "floppy", "lop", "flop_triangle", "folded",
             "pendant") + tuple(BREED_EARS)
# what this engine builds beyond v6, for the service's engine_caps(): a key here is read by expand() / Toy
CAPS = {"garments": GARMENT_KINDS, "collar_charm": CHARM_KINDS, "ear_kinds": EAR_KINDS, "ear_inner_rounds": True,
        "muzzle_kinds": MUZZLE_KINDS, "colour_stripes": True, "colour_spots": True, "open_front": True,
        "hats": HAT_KINDS, "wings": WING_KINDS, "glasses": GLASSES_KINDS, "headphones": True,
        "backpack": True, "head_top": HEAD_TOP_KINDS, "keychain": KEYCHAIN_KINDS, "held_prop": HELD_PROP_KINDS,
        "swim_ring": SWIM_RING_KINDS, "swing": True}


COMPOSITE_PRESETS = ("bandana", "pinafore", "scarf", "sweater", "hoodie", "vest") + VARIABILITY_PRESETS   # presets that add pieces bound to each other (band + bib + tie ...)
# presets sized from the toy they are put on (a beanie from the head's girth, a bow, a collar and a wing from the piece under
# them): expanded when a spec is edited, they stayed the size of the first head while the fit resized it
TOY_SIZED_PRESETS = ("beanie", "bow", "collar", "dragon_wing") + VARIABILITY_PRESETS
KEEP_PRESETS = tuple(dict.fromkeys(COMPOSITE_PRESETS + TOY_SIZED_PRESETS))
# what a toy wears or holds (a dragon's wing is its own)
WORN_PRESETS = tuple(q for q in KEEP_PRESETS if q != "dragon_wing") + ("skirt", "dress")


def expand(spec, keep=COMPOSITE_PRESETS, strict=False):
    """A copy of the spec with every part preset (and standalone `hang: true` draping) turned into plain keys
    (rounds, end, stuff, spoon/dish, flat) and placement defaults on matching assembly entries. Returns the spec
    unchanged (same content) when it uses no presets or standalone hang.

    keep: preset kinds left as presets. By default the composite ones (bandana, pinafore) stay ONE preset in a
    spec that edits and fits pass along (expanded into loose pieces, later edits moved a bandana's band and bib
    apart); an edit (edit.apply) also keeps the toy-sized ones (keep=KEEP_PRESETS: the build sizes them for the
    toy as it is then); the build (Toy) expands everything with keep=()."""
    if not any(isinstance(p, dict) and ("preset" in p or p.get("hang") or p.get("toes") or p.get("tip")
                                        or isinstance(p.get("inner"), str))
               for p in spec.get("parts", [])):
        return spec
    out = copy.deepcopy(spec)
    parts = out["parts"]
    for p in list(parts):
        # a crest's runs (one entry = several spikes) become plain entries first: everything below sees them
        if p.get("preset") == "spine_spikes" and "spine_spikes" not in keep:
            extra_sp = []
            _spine_spikes(p, out, extra_sp)
            parts.extend(extra_sp)
            for k in ("preset", "max"):
                p.pop(k, None)
    sewn = {e.get("part") for e in out.get("assembly", [])}
    for p in parts:
        # strict (the build): a preset piece with no assembly entry is an error (a spec being written or tested
        # piece by piece may still lack it)
        if strict and p.get("preset") and p["preset"] != "cute_head" and p.get("id") not in sewn:
            # (a bow with no assembly entry used to vanish from the toy without a word)
            raise ValueError(f"part {p.get('id')}: preset {p['preset']} has no assembly entry - it is never sewn "
                             f"on and would be missing from the toy; add {{\"part\": \"{p.get('id')}\", \"on\": ...}}")
    knitted = _dress_in_order(out)
    # heads first, then anatomy, then accessories/garments (so accessory sizing sees expanded host rounds)
    order = sorted(range(len(parts)),
                   key=lambda i: 0 if parts[i].get("preset") == "cute_head"
                   else (2 if parts[i].get("preset") in VARIABILITY_PRESETS else 1))
    dish_parts = {}
    hang_parts = set()
    lop_parts = set()
    wing_parts = set()
    worn_parts = set()
    hats = []                    # hats fitted to their heads ...
    domes = []                   # ... and those that ears stand on or come out through
    lying = []                   # hats on toys that lie: they go on the back
    bonnets = []                 # those worn from the back of the head
    around_parts = set()
    bow_parts = set()
    flat_bows = set()
    new_parts, new_entries = [], []
    folded_parts, horn_parts = set(), {}
    muzzle_parts, upright_parts = set(), set()
    flop_parts = set()
    breed_ear_parts = {}
    for i in order:
        p = parts[i]
        kind = p.get("preset")
        if kind and kind in keep:
            continue
        if not kind:
            if isinstance(p.get("inner"), str) and "rounds" in p:
                # `inner` on an ear written round by round (an upright `soft: "ear"`, a traced ear): the same
                # crocheted inside as the preset's - the front of each round worked in the inner colour, shaped
                # like the ear (toy.py _inner_rows: the spoon's hollow, a dish's face, a flat ear's middle)
                zs = p.setdefault("colours", [])
                if not any(isinstance(z, dict) and z.get("inner") for z in zs):
                    zs.insert(0, {"inner": True, "colour": p["inner"]})
                p.pop("inner")
            if p.get("hang") and "rounds" in p:
                # standalone `hang: true` on custom-rounds ears: attach drape bend + hanging defaults automatically
                p.setdefault("end", "open")
                p.setdefault("stuff", "light")
                if "spoon" not in p and "dish" not in p:
                    p["spoon"] = 0.38
                hang_parts.add(p["id"])
                if "bend" not in p:
                    from .rounds import expand as _exp
                    b = dict(HANG_BEND); b["at"] = len(_exp(p["rounds"]))
                    b["toward"] = list(HANG_BEND["toward"])
                    p["bend"] = b
                p.pop("hang", None)
            continue
        if kind in ("bandana", "scarf", "pinafore") + GARMENT_KINDS:
            # (its band, ties and sleeves are one garment: with no colour given, the band alone was in the toy's)
            p["colour"] = p.get("colour") or ("pink" if kind == "pinafore" else "red")
            for name in (p["colour"], p.get("stripe")):
                if name in _PRESET_PALETTE:              # (a name with no shade anywhere is reported by the toy)
                    _ensure_colour(out, name)
        if kind == "cute_head":
            if p.get("crown") == "round":
                y = out.get("yarn", {})
                p.setdefault("rounds", round_crown_rounds(int(p.get("max", 54)), float(y.get("stitch_mm", 4.0)),
                                                          float(y.get("round_mm", 3.6))))
            elif p.get("cheeks") or p.get("oblate") or p.get("chain"):
                # baby cheeks (v6): the widest round sits low, the forehead is a round dome; `chain` = an oval
                # start (wider than deep), `oblate` = fewer straight rounds, `rows` = the rounds in all
                ck = p.get("cheeks", 0.6)
                ck = 0.6 if ck is True else float(ck or 0.0)
                M_ = int(p.get("max", 54))
                ch_ = int(p.get("chain") or (max(4, int(round(M_ / 9))) if p.get("oval") else 0))
                p.setdefault("rounds", plush_head_rounds(M_, chain=ch_, rounds=p.get("rows"), cheeks=ck,
                                                         oblate=float(p.get("oblate") or 0.0)))
                if ck > 0:
                    p.setdefault("soft", "head")
            else:
                p.setdefault("rounds", head_rounds(int(p.get("max", 54)), bool(p.get("oval"))))
            for k_ in ("cheeks", "oblate", "chain", "rows"):
                p.pop(k_, None)
            p.setdefault("stuff", "firm")
        elif kind == "ear" and p.get("kind") == "folded":
            # a folded leaf ear (dragon, elf, deer, kitten): a flat pointed leaf worked round a chain with a firm
            # sc border, two layers joined by that border (a plump double rim); its lower side edges are folded in
            # toward each other and the base pinched - a deep hollow open to the front, a pointed tip
            N = int(p.get("chain") or p.get("length") or max(6, round(FOLDED_EAR_CHAIN_REL * _head_max(out))))
            rw = p.get("rows", p.get("width", 3))
            tall = rw if isinstance(rw, str) else ["sc", "hdc", "dc", "tr"][int(np.clip(int(rw), 1, 4)) - 1]
            mo = {"kind": "folded_leaf", "chain": max(5, N), "tall": tall, "border": 1,
                  "fold": float(np.clip(float(p.get("fold", 0.78)), 0.4, 0.95)),
                  "cup": float(np.clip(float(p.get("cup", 0.5)), 0.0, 1.0)), "layers": 2}
            p.setdefault("motif", mo)
            if p.get("inner"):
                p.setdefault("colours", []).insert(0, {"rounds": [1, 1], "colour": p["inner"]})
            for k in ("chain", "fold", "cup"):
                p.pop(k, None)
            folded_parts.add(p["id"])
        elif kind == "muzzle":
            # a soft pillow muzzle: a cushion tip, a skirt of two widening rounds sewn following the head's curve;
            # `kind` short_jowl / cat_cheeks: a wide short oval with sculpted cheek lobes (muzzle_shape)
            hm = _head_max(out)
            mk = str(p.get("kind") or "snout")
            if mk not in MUZZLE_KINDS:
                raise ValueError(f"part {p.get('id')}: muzzle kind {mk!r} (one of {', '.join(MUZZLE_KINDS)})")
            M, L, ch_, sc_ = muzzle_shape(mk, hm, out.get("yarn", {}), p)
            if "rounds" not in p:
                p["rounds"] = snout_rounds(M, L, ch_, bool(p.get("flare", True)))
                if sc_ and "sculpt" not in p:
                    p["sculpt"] = sc_
            p.setdefault("end", "open")
            p.setdefault("stuff", "light")
            if p.get("flare", True):
                p.setdefault("soft", {"form": "muzzle", "w": M})
            muzzle_parts.add(p["id"])
            for k_ in ("flare", "chain", "split_cheeks"):
                p.pop(k_, None)
        elif kind == "horn":
            # a conical horn: mr 4 widening slowly to its base, optionally ribbed (back-loop rounds), a soft bend
            hm = _head_max(out)
            M = int(p.get("max") or max(8, round(HORN_MAX_REL * hm / 2.0) * 2))
            if "rounds" not in p:
                p["rounds"] = horn_rounds(M, p.get("length"), bool(p.get("ribbed")))
                p.setdefault("soft", "horn")
            p.setdefault("end", "open")
            p.setdefault("stuff", "firm")
            from .rounds import expand as _exp
            nr = len(_exp(p["rounds"]))
            bd = p.get("bend", 18)
            if isinstance(bd, (int, float)) and not isinstance(bd, bool):
                if float(bd) > 0:
                    p["bend"] = {"deg": float(bd), "at": round(nr * 0.55, 1), "over": max(2, nr // 2),
                                 "toward": [0.35, 0.0, -1.0]}
                else:
                    p.pop("bend", None)
            horn_parts[p["id"]] = float(p.get("splay", HORN_SPLAY_DEG))
        elif kind == "spine_spikes":
            pass                                   # (its runs were expanded above)
        elif kind == "ear":
            ek = p.get("kind", "round")
            M = p.get("max") or EAR_MAX_REL.get(ek, 0.33) * _head_max(out)
            p.setdefault("rounds", ear_rounds(ek, float(M), p.get("length"),
                                              int(np.ceil(LOP_REACH * _head_rounds(out))) if ek == "lop" else
                                              max(8, int(round(PENDANT_REACH * _head_rounds(out))))
                                              if ek == "pendant" else 0))
            p.setdefault("end", "open")
            # hanging lop/floppy ears get soft light stuffing (piece.py SPOON_PUFF["light"]) so they have cozy
            # rounded plush thickness instead of razor-thin flat ribbons, while staying soft in toy.py is_soft()
            is_hang = ek in ("lop", "flop_triangle", "pendant") or (ek in ("long", "floppy") and bool(p.get("hang")))
            p.setdefault("stuff", "light" if ((is_hang and ek not in ("flop_triangle", "pendant")) or ek == "upright")
                         else "none")
            key, amount = EAR_PRESS[ek]
            if "spoon" not in p and "dish" not in p:
                p[key] = amount
            if ek == "upright":
                p.setdefault("cup", 0.78)              # (base corners folded forward: a deep ear with a rolled rim)
                p.setdefault("soft", "ear")
                upright_parts.add(p["id"])
            if ek in BREED_EARS:
                _, _, b_at, b_bend, _, _, _ = BREED_EARS[ek]
                from .rounds import expand as _exp
                n_r = len(_exp(p["rounds"]))
                b = {k: (list(v) if isinstance(v, list) else v) for k, v in b_bend.items()}
                if b["over"] < 1:
                    b["over"] = max(2, round(b["over"] * n_r))
                b["at"] = round(float(p.get("fold", b_at)) * n_r, 1)
                if "fold_deg" in p:
                    b["deg"] = float(p["fold_deg"])
                p.setdefault("bend", b)
                p.pop("fold", None); p.pop("fold_deg", None)
                if ek == "fold":
                    p.pop("inner", None)        # (the folded flap covers the inside: a coloured inside shows as
                                                #  stray speckles at the fold's sides)
                breed_ear_parts[p["id"]] = ek
            if p.get("inner"):
                # the inside of the ear in its own colour, shaped like the ear (toy.py _inner_rows); a coloured
                # inside reads as a hollow only when the spoon is pressed deeper (blind look 2026-10-07: 0.55)
                zones = p.setdefault("colours", [])
                if not any(isinstance(z, dict) and z.get("inner") for z in zones):      # (a new lining takes its place)
                    zones.insert(0, {"inner": True, "colour": p["inner"]})
                if key == "spoon" and p.get("spoon") == amount:
                    p["spoon"] = INNER_SPOON.get(ek, amount)
            if is_hang:
                hang_parts.add(p["id"])
                if "bend" not in p:
                    from .rounds import expand as _exp
                    b = dict(HANG_BEND); b["at"] = len(_exp(p["rounds"]))
                    b["toward"] = list(HANG_BEND["toward"])
                    if ek == "floppy":
                        b["relax_mm"] = 6.0
                    if ek == "flop_triangle":
                        # (folds over at the seam: a crease, the flap flat against the cheek - its inside hidden)
                        b = dict(FLOP_BEND, toward=list(FLOP_BEND["toward"]))
                        b["at"] = len(_exp(p["rounds"]))
                        flop_parts.add(p["id"])
                    if ek in ("lop", "pendant"):
                        # falls along the skull from the seam (no coat-hanger arch); with a coloured inside the ear
                        # turns half way below the seam: the inside still shows in front, but its width no longer
                        # stands across the head (which held a fully untwisted ear a half-width off the cheek)
                        b["relax_mm"] = LOP_RELAX_MM
                        b["snug"] = True
                        lop_parts.add(p["id"])
                        if p.get("inner"):
                            b["twist"] = LOP_INNER_TWIST
                    p["bend"] = b
            if p.get("dish"):
                from .rounds import counts
                c = counts(p["rounds"])
                R = (c.index(max(c)) + 1) * float(out.get("yarn", {}).get("round_mm", 3.6))
                dish_parts[p["id"]] = round(0.55 * R, 1)     # half the lower rim sunk into the head, as sewn
        elif kind == "beanie":
            M = int(p.get("max") or (_head_max(out) + 6))
            cuff = int(p.get("cuff", 2))
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            on_ = next((q for q in parts if entry is not None and q.get("id") == entry.get("on") and "rounds" in q), None)
            if on_ is not None and _host_info(out, entry)["slice"]:
                p.setdefault("fold", False)             # (over the thin sides of a slice a folded cuff stands off in flaps)
            if on_ is not None and _hat_lies(out, entry):
                lying.append(p["id"])
            # (written out as a flat lid on a cylinder - every increase in consecutive rounds, a wall, a cuff: a hat of
            # that girth, not that shape: a lid's crown is a disc, its cuff a tall band)
            lid = _beanie_lid(p.get("rounds")) if p.get("fold", True) else None
            dome = None
            if ("rounds" not in p or lid is not None) and not p.get("depth"):
                dome = _beanie_dome(out, entry, lid[0] if lid else M, lid[2] if lid else cuff,
                                    fold=bool(p.get("fold", True)), size=_size_key(p))
            if dome is not None:
                domes.append(p["id"])
                hats.append(p["id"])
                p["rounds"], cuff, entry["loft"] = dome
                if p.pop("fold", True) and cuff:
                    p["fold"] = cuff
                    p.setdefault("notes", f"Turn the last {cuff} rounds of the ribbing up to the outside: "
                                          "a folded cuff.")
            fit = None if dome is not None else _beanie_fit(out, entry, M, cuff)
            ev, fitted = None, dome is not None
            if fit is not None:
                M, ev, cuff = fit
            M = _mult(int(round(M * _size_key(p))), 6, 36)
            if p.get("depth") and "rounds" not in p:
                # `depth` (mm): how far the hat comes down, from the top of its crown to its lower edge with the
                # cuff folded, measured straight down - as many wall rounds as that takes (the fit above only keeps
                # it off the brows)
                y = out.get("yarn", {})
                hs, ws = float(y.get("round_mm", 3.6)), float(y.get("stitch_mm", 4.0))
                want = float(np.clip(float(p["depth"]), *BEANIE_DEPTH_MM))
                # ... on the forehead; `depth_back` (mm): on the nape - a hat worn back comes down further there,
                # its axis leaning. The hat is as wide as the head under its edge (`max` when that is more): a
                # narrower one stops on the skull's shoulders and hovers over the crown
                worn = beanie_worn(out, entry, want, p.get("depth_back"))
                if worn is not None:
                    # (`max` is honoured up to one size looser: wider still, the hat is a lid standing off the head)
                    M = max(worn["max"], min(int(p.get("max") or 0), worn["max"] + BEANIE_LOOSE))
                    if worn["dir"] is not None:
                        M += BEANIE_LOOSE          # (a leaning hat's rim passes the head's widest side)
                    M = _mult(int(round(M * _size_key(p))), 6, 36)
                    want = float(np.clip(worn["depth"], *BEANIE_DEPTH_MM))
                    if entry is not None:
                        # (a level hat goes straight down: the default slight lean of a worn piece would tip it)
                        entry["dir"] = worn["dir"] if worn["dir"] is not None else [0.0, -1.0, 0.0]
                        if (entry.get("at") or {}).get("round") in (1, 1.0, "start"):
                            # (centred on the crown's pole: at round 1 the hat stood half a round off the head's
                            # axis - tight on one side, off the head on the other - and a leaning hat turns about
                            # the head's middle only from there)
                            entry["at"] = {"round": "start"}
                    p["rounds"] = beanie_fit_rounds(worn, M, want, y, cuff=cuff,
                                                    fold=bool(p.get("fold", True)) and cuff > 0)
                    if entry is not None:
                        entry["loft"] = BEANIE_CLEAR_MM                        # (it lies on the crown)
                    fitted = True
                    if bool(p.get("fold", True)) and cuff > 0:
                        p["fold"] = cuff
                        p.setdefault("notes", f"Turn the last {cuff} rounds of the ribbing up to the outside: "
                                              "a folded cuff.")
                else:
                    ev = next((k for k in range(0, 15)
                               if body_profile(beanie_rounds(M, cuff=cuff, even=k), hs, ws)[-1] >= want - 0.5 * hs), 14)
            lid = None if fitted else _beanie_lid(p.get("rounds"))
            if lid is not None and p.get("fold", True):
                # written out as a flat lid on a cylinder (every increase in consecutive rounds, a wall, a cuff): the
                # same girth and depth as a dome with a folded cuff - a lid's crown is a disc, its cuff a tall band
                M, wall, cuff = lid
                top = max(24, _mult(int(round(BEANIE_DOME_FROM * M)), 6, 24))
                ev = max(0, wall - (M - top) // 6)
                del p["rounds"]
            # (the cuff is folded up - worked twice as long, the lower half turned to the outside - unless
            # `fold: false`; rounds written by hand keep what they say)
            fold = bool(p.get("fold", True)) and cuff > 0 and "rounds" not in p
            p.setdefault("rounds", beanie_rounds(M, cuff=cuff, even=ev, fold=fold))
            if fold:
                p["fold"] = cuff
                p.setdefault("notes", f"Turn the last {cuff} rounds of the ribbing up to the outside: a folded cuff.")
            elif not fitted:
                p.pop("fold", None)
            pom = p.get("pompom")
            if pom:
                # a yarn pompom tied on the crown (face item: wound, tied, cut and trimmed - a fluffy ball, not a
                # crocheted bobble disc), BEANIE_POMPOM_REL of the hat's width unless a size in mm is given
                from .rounds import counts as _cnt
                y = out.get("yarn", {})
                wide = max(_cnt(p["rounds"])) * float(y.get("stitch_mm", 4.0)) / np.pi
                D = round(BEANIE_POMPOM_REL * wide) if isinstance(pom, bool) else max(float(pom), round(BEANIE_POMPOM_MIN * wide))
                existing = {f.get("id") for f in out.get("face", [])}
                if f"{p['id']}_pompom" not in existing:
                    out.setdefault("face", []).append({"id": f"{p['id']}_pompom", "type": "pompom", "on": p["id"],
                                                       "at": {"round": 1, "az": 0}, "size_mm": D,
                                                       "sink": max(1, round(BEANIE_POMPOM_SINK * D)),
                                                       "colour": p.get("pompom_colour", p.get("colour", "black"))})
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            worn_parts.add(p["id"])
        elif kind in ("skirt", "dress", "pinafore") and _skirt_without_a_waist(p, out):
            around_parts.add(p["id"])                       # (a pinafore's bib would cover the face: it is its skirt)
        elif kind in ("skirt", "dress"):
            w = int(p.get("waist", 36))
            h = int(p.get("hem", max(w + 24, 72)))
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            par = next((q for q in parts if entry is not None and q.get("id") == entry.get("on")), None)
            if entry is not None and par is not None and "rounds" in par:
                h = _hem_that_fits(p, entry, par, out, w, h)
            p.setdefault("rounds", skirt_rounds(w, h, bool(p.get("ruffle", True))))
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
            if entry is not None and par is not None and "rounds" in par and \
                    not isinstance((entry.get("at") or {}).get("round"), (int, float)):
                # no waist round given: the skirt goes round the waist (about half way up the body), never so low
                # that the bell sits on the floor like a lampshade over the legs
                entry["at"] = dict(entry.get("at") or {}, round=skirt_waist_round(
                    par["rounds"], p["rounds"], out.get("yarn", {}), float(p.get("waist_frac", 0.52))))
                _behind_what_is_held(out, entry)
        elif kind == "pinafore":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset pinafore has no assembly entry")
            w, h, min_rel, even, bodice, b_entry, face = pinafore(p, entry, out)
            _behind_what_is_held(out, entry)
            if entry.get("under"):
                b_entry["under"] = entry["under"]
            p.setdefault("rounds", skirt_rounds(w, h, bool(p.get("ruffle", True)), min_rel, even, bell=True))
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
            if not any(q.get("id") == bodice["id"] for q in parts):
                new_parts.append(bodice)
                new_entries.append((entry, b_entry))
                existing = {f.get("id") for f in out.get("face", [])}
                out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "bow":
            if not p.get("colour") and "main" not in out.get("colours", {}):
                p["colour"] = "pink"                        # (the toy has no shade for a piece without a colour)
            if p.get("colour") in _PRESET_PALETTE:
                _ensure_colour(out, p["colour"])
            if p.get("flat") is True:
                p["flat"] = {"width_st": max(6, int(p.get("width", 9))), "rows": max(3, int(p.get("rows", 5)))}
            if "bow" not in str(p["id"]).lower():           # (a piece without a name is called what its id says)
                p.setdefault("name_en", "Bow")
                p.setdefault("name_ru", "Бантик")
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is not None and "at" not in entry:
                _bow_place(p, entry, out)
            if isinstance(p.get("flat"), dict):
                # a flat bow (turned rows pinched in the middle): a little one, or when asked for
                p.setdefault("pinch", 0.72)
                flat_bows.add(p["id"])
            else:
                # a puffy 3D bow: one closed tube with a pinched middle (two stuffed loops + a knot), pressed
                # flat front to back, sewn on by its knot with its loops lying across the head (entry `across`)
                # (at least BOW_MIN_MAX stitches round: a thinner tube reads as a sausage, not as two loops)
                hm = _head_max(out)
                M = max(BOW_MIN_MAX, _mult(float(p.get("max") or BOW_MAX_REL * hm) * _size_key(p), 6, BOW_MIN_MAX))
                # the whole bow spans at most BOW_SPAN_REL of the head's width: longer straight loops are cut back
                y = out.get("yarn", {})
                span = BOW_SPAN_REL * _size_key(p) * hm * float(y.get("stitch_mm", 4.0)) / np.pi
                loop = max(0, int(p.get("loop", 1)))
                knot = int(p.get("knot", max(6, M // 3)))
                while loop > 0 and len(bow_rounds(M, loop, knot)) * float(y.get("round_mm", 3.6)) > span:
                    loop -= 1
                p.setdefault("rounds", bow_rounds(M, loop, knot))
                p.setdefault("end", "closed")
                p.setdefault("stuff", "light")
                p.setdefault("flatten", BOW_FLATTEN)
                bow_parts.add(p["id"])
        elif kind == "bandana":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset bandana has no assembly entry")
            band, extra = bandana(p, entry, out)
            p.setdefault("rounds", band)
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            p.setdefault("name_en", "Bandana neckband")
            p.setdefault("name_ru", "Обхват банданы")
            around_parts.add(p["id"])
            have = {q.get("id") for q in parts}
            for q, qe in extra:
                if q is None:                       # (the second tie end: the same piece sewn on again)
                    new_entries.append((None, qe))
                elif q["id"] not in have:
                    new_parts.append(q)
                    if qe is not None:
                        new_entries.append((None, qe))
        elif kind == "scarf":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset scarf has no assembly entry")
            band, band_cols, extra, face = scarf(p, entry, out)
            p.setdefault("rounds", band)
            if band_cols and "colours" not in p:
                p["colours"] = band_cols
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            p.setdefault("name_en", "Scarf")
            p.setdefault("name_ru", "Шарф")
            entry.setdefault("around", True)
            around_parts.add(p["id"])
            have = {q.get("id") for q in parts}
            for q, qe in extra:
                if q["id"] not in have:
                    new_parts.append(q)
                    new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "collar":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            root_ = next((e for e in out.get("assembly", []) if "on" not in e), {})
            ball = None if entry is None else _worn_low(p, entry, out, 1 + int(p.get("rows", 1)))
            if ball is None and entry is not None:
                _shows(p, entry, out, "neck")
            if ball is None and entry is not None and entry.get("on") == root_.get("part") and \
                    abs(float((root_.get("axis") or [0, 1, 0])[1])) < 0.6:
                # (a collar on a lying body goes round the head's base, as a bandana's band: round the chest end it
                # hung like a hoop across the body)
                _neck_band(p, entry, out)
            p["colour"] = _ensure_colour(out, p.get("colour") or "red")
            ring_n = _mult(int(p.get("ring", ball["ring"] if ball else 36)), 2, 18)
            # (a pet's collar with its bell is narrow, one round a little toy in one piece narrower still)
            big_n = _size_key(p)
            rows_n = max(1, int(p.get("rows", round(big_n * (1 if ball else 2 if p.get("charm") else 3)))))
            # (ribbing stands taller than plain rounds: under a face that ends by the table it would hang below the toy's base)
            if p.get("rib", not ball or ball.get("top", np.inf) >= RIB_HIGH * (rows_n + 1) * float(
                    out.get("yarn", {}).get("round_mm", 3.6))):
                p.setdefault("rounds", [f"ring {ring_n}", f"rib {ring_n} x{rows_n}"])
            else:
                p.setdefault("rounds", [f"ring {ring_n}", f"even {rows_n}"])
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            around_parts.add(p["id"])
            if p.get("charm") and entry is not None:
                # a bell / heart / tag hung at the front (az 0) from the collar's lower edge, outside the neck
                host = next((q for q in parts if q.get("id") == entry.get("on")), {})
                big = max(q.n for q in expand_rounds(host["rounds"])) if "rounds" in host else None
                cq = charm(p["id"], p["charm"], out, big and big * big_n * (BALL_CHARM if ball else 1.0))
                if not any(q.get("id") == cq["id"] for q in parts):
                    new_parts.append(cq)
                    band, n_c = entry.get("name", p["id"]), len(expand_rounds(p["rounds"]))
                    lean = 0.0 if ball or not cq.get("motif") else _chest_lean(
                        out, entry, n_c * float(out.get("yarn", {}).get("round_mm", 3.6)))
                    new_entries.append((None, _ball_charm(cq, ball, band, entry["on"], n_c, out) if ball else
                                        charm_entry(cq, band, n_c, lean=lean)))
        elif kind in GARMENT_KINDS:
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset {kind} has no assembly entry")
            g_rounds, g_zones, extra, face, gkeys = garment(p, entry, out, kind)
            p.setdefault("rounds", g_rounds)
            if g_zones:
                p["colours"] = g_zones + list(p.get("colours") or [])
            if gkeys.get("opening"):
                p.setdefault("opening", gkeys["opening"])
                if abs(float(gkeys["_dir"][1])) < 0.6:
                    entry.setdefault("roll", 180)       # (a lying body's coat opens under the belly)
            p.setdefault("end", "open")
            p.setdefault("stuff", "none")
            p.setdefault("name_en", kind.capitalize())
            p.setdefault("name_ru", {"sweater": "Свитер", "hoodie": "Худи", "vest": "Жилет"}[kind])
            p.setdefault("layer", "clothing")
            entry.setdefault("around", True)
            entry.setdefault("dir", gkeys["_dir"])
            if gkeys["_fall"]:
                entry.setdefault("fall", True)
            entry["at"] = dict(entry.get("at") or {}, round=gkeys["_hem"])
            if gkeys["_under"]:
                entry.setdefault("under", gkeys["_under"])
                _put_on_before(out["assembly"], entry)
            around_parts.add(p["id"])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "foot":
            # a plump paddle foot (penguin, duck, chick): an oval cup worked from a magic ring to FOOT_REL of the
            # body's widest round, a few straight rounds, a round of decreases, lightly stuffed and pressed half
            # flat - a soft cushion the toy stands on, not two layers of fabric pressed into a sliver
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            par = next((q for q in parts if entry is not None and q.get("id") == entry.get("on")), None)
            from .rounds import counts as _cnt
            bm = max(_cnt(par["rounds"])) if par is not None and "rounds" in par else 48
            M = _mult(int(p.get("max") or FOOT_REL * bm), 6, 12)
            p.setdefault("rounds", ["mr 6", f"inc 6 to {M}", f"even {int(p.get('length', 3))}", f"dec 6 to {M - 6}"])
            p.setdefault("end", "open")
            p.setdefault("stuff", "light")
            p.setdefault("flatten", 0.45)
        elif kind == "dragon_wing":
            # a bat / dragon wing (motif bat_wing): a fan of dc rows from the wing's joint, `fingers` hollow arches
            # between pointed finger tips along its lower edge, one wedge left straight and sewn to the body; the
            # arm (body to joint) reaches WING_REL of the body's radius (`rows` is the most it has)
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            par = next((q for q in parts if entry is not None and q.get("id") == entry.get("on")), None)
            y = out.get("yarn", {})
            Hd = 2.0 * float(y.get("round_mm", 3.6))                     # a dc row
            rows_n = max(3, int(p.get("rows", 6)))
            if par is not None and "rounds" in par:
                from .rounds import counts as _cnt
                rb = max(_cnt(par["rounds"])) * float(y.get("stitch_mm", 4.0)) / (2 * np.pi)
                rows_n = max(3, min(rows_n, int(round(WING_REL * _size_key(p) * rb / Hd))))
            # (the membrane in the wing's colour; its arch row and the ribs - raised surface slip stitches from the
            # joint to each finger tip, along the arm and along the leading edge - in the body's colour)
            rib_col = p.get("rib_colour") or (par or {}).get("colour", "main")
            fingers = int(np.clip(int(p.get("fingers", WING_FINGERS)), 2, 5))
            p.setdefault("motif", {"kind": "bat_wing", "rows": rows_n, "fingers": fingers, "stitch": "dc",
                                   "tall": "tr", "point": WING_POINT_CH})
            if p["motif"].get("kind") == "bat_wing" and rib_col != p.get("colour"):
                nr = int(p["motif"].get("rows", rows_n)) + 1
                p.setdefault("colours", [{"rounds": [nr, nr], "colour": rib_col}])
            p.setdefault("ribs", {"colour": rib_col, "edge": True, "arm": True})
            wing_parts.add(p["id"])
        elif kind == "hat":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset hat has no assembly entry")
            if _hat_lies(out, entry):
                lying.append(p["id"])
            h_steps, h_zones, extra, face, mode = hat_preset(p, entry, out)
            p.setdefault("rounds", h_steps)
            if h_zones:
                p["colours"] = h_zones + list(p.get("colours") or [])
            if mode == "wear":
                worn_parts.add(p["id"])
            if str(p.get("kind") or "bucket").lower() == "bonnet" and _own_head(out, entry.get("on", "head")):
                bonnets.append(p["id"])
            domes.append(p["id"])
            hats.append(p["id"])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "wings":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset wings has no assembly entry")
            extra, w_mode = wings_preset(p, entry, out)
            if w_mode == "bat":
                wing_parts.add(p["id"])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
        elif kind == "glasses":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset glasses has no assembly entry")
            face = glasses_preset(p, entry, out)
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "headphones":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset headphones has no assembly entry")
            hp_steps, hp_zones, face = headphones_preset(p, entry, out)
            p.setdefault("rounds", hp_steps)
            if hp_zones:
                p["colours"] = hp_zones + list(p.get("colours") or [])
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "backpack":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset backpack has no assembly entry")
            bp_steps, extra, face = backpack_preset(p, entry, out)
            p.setdefault("rounds", bp_steps)
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "head_top":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset head_top has no assembly entry")
            ht_steps, extra, face, is_around = head_top_preset(p, entry, out)
            if ht_steps is not None:
                p.setdefault("rounds", ht_steps)
            if is_around:
                around_parts.add(p["id"])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "keychain":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset keychain has no assembly entry")
            extra = keychain_preset(p, entry, out)
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
        elif kind == "held_prop":
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset held_prop has no assembly entry")
            pr_steps, pr_zones, extra, face = held_prop_preset(p, entry, out)
            if pr_steps is not None:
                p.setdefault("rounds", pr_steps)
            if pr_zones:
                p["colours"] = pr_zones + list(p.get("colours") or [])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q is not None and q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind in ("swim_ring", "swing"):
            entry = next((e for e in out.get("assembly", []) if e.get("part") == p["id"]), None)
            if entry is None:
                raise ValueError(f"part {p['id']}: preset {kind} has no assembly entry")
            steps, zones, extra, face = (swim_ring_preset if kind == "swim_ring" else swing_preset)(p, entry, out)
            p.setdefault("rounds", steps)
            if zones:
                p["colours"] = zones + list(p.get("colours") or [])
            have = {q.get("id") for q in parts} | {q.get("id") for q in new_parts}
            for q, qe in extra:
                if q["id"] not in have:
                    new_parts.append(q)
                    have.add(q["id"])
                new_entries.append((None, qe))
            existing = {f.get("id") for f in out.get("face", [])}
            out.setdefault("face", []).extend(f for f in face if f["id"] not in existing)
        elif kind == "bat_wing":
            raise ValueError(f"part {p.get('id')}: the preset is called dragon_wing (its motif is bat_wing)")
        else:
            raise ValueError(f"part {p.get('id')}: unknown preset {kind!r} (cute_head, ear, beanie, skirt, dress, pinafore, bandana, scarf, collar, sweater, hoodie, vest, dragon_wing, bow, foot, horn, muzzle, spine_spikes, hat, wings, glasses, headphones, backpack, head_top, keychain, held_prop, swim_ring, swing)")
        for k in PRESET_KEYS:
            if k == "pinch" and "flat" in p:
                continue
            p.pop(k, None)
    for p in list(parts):
        if p.get("preset") in keep and p.get("preset"):
            continue
        if p.get("toes"):
            _toes(p, out, new_parts, new_entries, out.setdefault("face", []))
        if p.get("tip"):
            _tail_tip(p, out, new_parts, new_entries, out.setdefault("face", []))
    if not out.get("face") and "face" not in spec:
        out.pop("face", None)
    parts.extend(new_parts)
    for after, b_entry in new_entries:
        asm = out["assembly"]
        if after is None:
            asm.append(b_entry)                        # (bandana bib and tie: after everything they lie on)
            continue
        asm.insert(asm.index(after), b_entry)          # the bodice is listed (and placed) before its skirt
        around_parts.add(b_entry["part"])
    for e in out.get("assembly", []):
        if e.get("part") in around_parts:
            e.setdefault("around", True)
    for pid, over in knitted.items():
        _neckband_first(out, pid, over)
    for e in out.get("assembly", []):
        if e.get("part") in flop_parts and not e.get("applique"):
            # (sewn standing out and up from the temple: it folds down from there; the hanging-ear rule below
            # would turn that dir straight down)
            if not isinstance(e.get("at"), dict) or "round" not in e["at"]:
                e["at"] = {"round": round(FLOP_AT[0] * _head_rounds(out), 1), "az": FLOP_AT[1], **(e.get("at") or {})}
            e.setdefault("dir", list(FLOP_DIR))
            e.setdefault("front", [0.2, 0.1, 1.0])
            e.setdefault("sink", 1.2)
        if e.get("part") in hang_parts and e.get("part") not in flop_parts and not e.get("applique"):
            dv = e.get("dir")
            if isinstance(dv, (list, tuple)) and len(dv) == 3:
                n = float(np.linalg.norm(dv)) or 1.0
                lop = e.get("part") in lop_parts
                if dv[1] / n > (LOP_DIR_MIN_DOWN if lop else HANG_LEAST):
                    # a stale dir from an upright/sideways ear (or a guess): a hanging ear is sewn pointing out and
                    # down from the head; pointing up or straight out it stands off like a wing before it can fall
                    # (a lop ear: anything more than ~32 deg off straight down, e.g. [0.85, -0.35, 0])
                    hd = LOP_DIR if lop else HANG_DIR
                    sx = 1.0 if float(dv[0]) >= 0 else -1.0
                    e["dir"] = [sx * hd[0], hd[1], hd[2]]
            e.setdefault("dir", list(LOP_DIR if e.get("part") in lop_parts else HANG_DIR))
            if e.get("part") in lop_parts and (not isinstance(e.get("at"), dict) or "round" not in e["at"]):
                e["at"] = {"round": round(max(2.5, LOP_AT[0] * _head_rounds(out)), 1), "az": LOP_AT[1],
                           **(e.get("at") or {})}
            e.setdefault("front", list(HANG_FRONT))
            e.setdefault("sink", 1.5)
        if e.get("part") in dish_parts and not e.get("applique"):
            e.setdefault("attach", "edge")
            e.setdefault("face", [0.1, 0.25, 1.0])
            e.setdefault("sink", dish_parts[e["part"]])
        if e.get("part") in worn_parts:
            e.setdefault("wear", True)
            e.setdefault("pad", 1.2)
            e.setdefault("dir", list(BEANIE_DIR))
        if e.get("part") in around_parts:
            e.setdefault("around", True)
            e.setdefault("dir", [0, -1, 0])
        if e.get("part") in wing_parts:
            # on the upper back behind the shoulder, swept BACK and out: seen from the side the wing runs cleanly
            # back along the back/haunch (clear of any bandana/shoulder), and from front & back the leading edge
            # rises gently to the wrist joint and arches outward & downward like a cute baby bat cape
            at = e.get("at") if isinstance(e.get("at"), dict) else {}
            az = at.get("az", e.pop("az", None))
            root_e = next((x for x in out.get("assembly", []) if "on" not in x), {})
            par_e = next((x for x in out.get("assembly", []) if x.get("part") == e.get("on")), root_e)
            par_axis = par_e.get("axis") or [0, 1, 0]
            tilted_body = abs(float(par_axis[1])) < 0.72
            if tilted_body:
                # on a horizontal/crouching body az=0 is the TOP spine and az=180 is the BELLY:
                # upper-back shoulder blades sit near az~52, never az=136 (that's the underbelly!)
                moved_az = az is None
                if moved_az:
                    at = dict(at, az=52.0)
                    e["at"] = at
            else:
                moved_az = az is None or (abs(float(az)) < WING_AZ_MIN and "dir" not in e and "face" not in e)
                if moved_az:
                    at = dict(at, az=float(WING_AZ) * (-1 if az is not None and float(az) < 0 else 1))
                    e["at"] = at
            if "round" not in at:
                par = next((q for q in parts if q.get("id") == e.get("on")), None)
                if par is not None and "rounds" in par:
                    from .rounds import expand as _exp
                    e["at"] = dict(at, round=round(WING_ROUND_FRAC * len(_exp(par["rounds"])), 1))
            sw = np.radians(float(e.pop("sweep", WING_SWEEP_DEG)))
            ri = np.radians(float(e.pop("rise", WING_RISE_DEG)))
            sx = -1.0 if float((e.get("at") or {}).get("az", WING_AZ)) < 0 else 1.0
            u = np.array([sx * np.cos(sw), 0.0, -np.sin(sw)])
            def_dir = [round(float(v), 3) for v in np.cos(ri) * u + np.sin(ri) * np.array([0, 1.0, 0])]
            def_face = [round(float(sx * np.sin(sw)), 3), 0.0, round(float(np.cos(sw)), 3)]
            if moved_az and "dir" in e:
                # stale shoulder-wing dir pointing sideways/forward: sweep it cleanly backward
                dv = np.asarray(e["dir"], float)
                dn = float(np.linalg.norm(dv)) or 1.0
                if dv[2] / dn > -0.25:
                    e["dir"] = def_dir
            e.setdefault("attach", "edge")
            e.setdefault("dir", def_dir)
            # front faces forward-outward (+Z side): with bat_wing's clockwise fan, local +Y (the fingers) hangs down
            e.setdefault("face", def_face)
            # guard: never let a custom face flip a bat_wing upside-down (fingers pointing up toward ears!)
            dv = np.asarray(e["dir"], float); fv = np.asarray(e["face"], float)
            if float(np.cross(-fv, dv)[1]) > 0.05:
                e["face"] = [round(float(-v), 3) for v in fv]
            e.setdefault("sink", 1.5)
        if e.get("part") in breed_ear_parts and not e.get("applique"):
            _, _, _, _, (b_fr, b_az), b_dir, b_front = BREED_EARS[breed_ear_parts[e["part"]]]
            if not isinstance(e.get("at"), dict) or "round" not in e["at"]:
                e["at"] = {"round": round(b_fr * _head_rounds(out), 1), "az": b_az, **(e.get("at") or {})}
            e.setdefault("dir", list(b_dir))
            if b_front is not None:
                e.setdefault("front", list(b_front))
            if breed_ear_parts[e["part"]] == "curl":
                e.setdefault("seat", "curve")
            e.setdefault("sink", BREED_EAR_SINK)
        if e.get("part") in folded_parts and not e.get("applique"):
            # sewn by its pinched base on the side of the head, standing out and up, the hollow open to the front
            if not isinstance(e.get("at"), dict) or "round" not in e["at"]:
                e["at"] = {"round": round(FOLDED_EAR_AT[0] * _head_rounds(out), 1), "az": FOLDED_EAR_AT[1],
                           **(e.get("at") or {})}
            e.setdefault("attach", "edge")
            e.setdefault("dir", [0.86, 0.5, -0.05])
            e.setdefault("face", [0.3, -0.12, 1.0])
            e.setdefault("sink", 2.2)
        if e.get("part") in horn_parts:
            sp = np.radians(horn_parts[e["part"]])
            if not isinstance(e.get("at"), dict) or "round" not in e["at"]:
                e["at"] = {"round": round(HORN_AT[0] * _head_rounds(out), 1), "az": HORN_AT[1], **(e.get("at") or {})}
            e.setdefault("dir", [round(float(np.sin(sp)), 3), round(float(np.cos(sp)), 3), -0.15])
            e.setdefault("seat", "curve")
        if e.get("part") in upright_parts:
            e.setdefault("seat", "curve")
            e.setdefault("sink", 2.5)
        if e.get("part") in muzzle_parts:
            e.setdefault("seat", "curve")
            e.setdefault("dir", [0, 0.05, 1])
        if e.get("part") in flat_bows:
            e.setdefault("conform", True)
            e.setdefault("lift", 1.0)
        if e.get("part") in bow_parts:
            e.setdefault("across", True)
            if "dir" not in e and "face" not in e:
                e["lie"] = True                    # (toy.py _place_across: off the crown it lies along the slope)
            e.setdefault("dir", [1, 0, 0])
            e.setdefault("face", [0, 0, 1])
            e.setdefault("sink", 1.2)
    laid = {hat: (_bonnet_on if hat in bonnets else _lay_hat)(out, hat) for hat in lying + bonnets}
    for hat in domes:
        (_ears_on_board if any(q.get("id") == f"{hat}_board" for q in parts) else _ears_on_hat)(out, hat, laid.get(hat))
    for hat in hats:
        _bare_under_hat(out, hat, laid.get(hat))
        _hair_under_hat(out, hat, laid.get(hat))
    return out
