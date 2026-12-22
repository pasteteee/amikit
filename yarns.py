"""The yarns a toy is crocheted from, and what tells them apart in a picture.

A spec names one for the whole toy (yarn.fibre) and may name another for a piece (part key `fibre`): a teddy bear with
a smooth cotton muzzle, a cotton bunny in a mohair jumper. The counts and the size are the same in every yarn; only
the look and the written materials change.

    cotton   crisp stitches, a few loose fibres, a faint sheen (the default)
    wool     softer stitches that run into each other, more and curlier fibres, matt, slightly heathered
    mohair   a brushed halo of long fine hairs; the stitches only show through it
    teddy    boucle / teddy yarn: the fabric is all plump little curls, no stitch is seen
    plush    chenille / velvet yarn: fat velvety loops with a short dense pile
    fur      fur (eyelash) yarn: a long silky pile, combed down

`yarn.weight` with the word "chenille" in it is plush too: older specs say it that way.
"""
from __future__ import annotations

KINDS = ("cotton", "wool", "mohair", "teddy", "plush", "fur")

# how the renderer draws the fabric itself (render.py), per kind:
# VEIL: how much of the stitches the loose fibres hide, looking straight at them; RELIEF: how deep the stitches stand;
# PLY: how clearly the plies of a strand show; SHEEN: the gloss of its crowns; HEATHER: how unevenly the fibres took the
# dye; DEEP: the light left between the hairs of a long pile, where one looks down to the fabric
LOOK = {
    "cotton": {"VEIL": 0.19, "RELIEF": 1.00, "PLY": 1.00, "SHEEN": 1.00, "HEATHER": 0.00, "DEEP": 1.00},
    "wool":   {"VEIL": 0.40, "RELIEF": 0.86, "PLY": 0.45, "SHEEN": 0.45, "HEATHER": 0.16, "DEEP": 1.00},
    "mohair": {"VEIL": 0.72, "RELIEF": 0.62, "PLY": 0.15, "SHEEN": 0.60, "HEATHER": 0.08, "DEEP": 0.90},
    "teddy":  {"VEIL": 0.90, "RELIEF": 0.30, "PLY": 0.00, "SHEEN": 0.30, "HEATHER": 0.00, "DEEP": 0.62},
    "plush":  {"VEIL": 0.00, "RELIEF": 1.00, "PLY": 0.00, "SHEEN": 1.00, "HEATHER": 0.00, "DEEP": 1.00},
    "fur":    {"VEIL": 0.92, "RELIEF": 0.30, "PLY": 0.00, "SHEEN": 0.60, "HEATHER": 0.06, "DEEP": 0.66},
}


# how a pattern names them, and what to look out for while crocheting
NAMES_EN = {"cotton": "cotton or acrylic", "wool": "wool or a wool blend", "mohair": "mohair or brushed alpaca",
            "teddy": "teddy (bouclé) yarn", "plush": "chenille", "fur": "faux-fur (eyelash) yarn"}
NAMES_RU = {"cotton": "хлопок или акрил", "wool": "шерсть или полушерсть", "mohair": "мохер или альпака с начёсом",
            "teddy": "букле («тедди»)", "plush": "плюшевая синель", "fur": "пряжа-травка (искусственный мех)"}
BLIND = ("mohair", "teddy", "fur")                # the stitches can hardly be seen in these


def toy_yarn(yarn):
    """The kind of yarn a spec's `yarn` names for the whole toy."""
    kind = str(yarn.get("fibre") or "").casefold()
    if kind in KINDS:
        return kind
    return "plush" if "chenille" in str(yarn.get("weight", "")).casefold() else "cotton"
