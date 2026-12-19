"""Research catalog (breeds/by-animal/dog.json) -> amikit skill/breeds_dog.json.

Base = the catalog's engine.ops (custom.py vocabulary). On top, the site's V1 ops the catalog lacks, chosen from the
catalog's toy traits and gaps: muzzle construction (short / round / long / jowls), fur tufts (beard, brows, ruff,
tail), merle / brindle coat patterns, plush yarn for curly coats. Hand-tuned breeds in overrides.json win.

python from_catalog.py CATALOG OUT.json [--overrides overrides.json]
"""
import json
import sys
from pathlib import Path

# the engine's muzzle lengths (custom.op_muzzle, 2026-12-19): medium = the style's own muzzle, left alone
MUZZLE = {"flat": {"length": "flat"}, "short": {"length": "short"}, "long": {"length": "long"},
          "very_long": {"length": "very_long"}}
FUR = {
    "beard_moustache": {"op": "fur", "region": "beard", "length": "medium", "density": "dense"},
    "eyebrow_tufts": {"op": "fur", "region": "brows", "length": "short"},
    "ruff": {"op": "fur", "region": "chest_ruff", "length": "long", "density": "dense"},
    "mane": {"op": "fur", "region": "chest_ruff", "length": "long", "density": "dense"},
    "coat_fluffy": {"op": "fur", "region": "chest_ruff", "length": "medium", "density": "dense"},
    "tail_plume": {"op": "fur", "region": "tail", "length": "long"},
    "tail_bushy": {"op": "fur", "region": "tail", "length": "long", "density": "dense"},
}
PATTERN_GAPS = ("merle", "brindle")
# the site's breed ids from before the catalog: keep them (service code and saved recipes use them)
LEGACY = {"pembroke_welsh_corgi": "corgi", "siberian_husky": "husky", "shiba_inu": "shiba",
          "dachshund_standard_smooth": "dachshund", "labrador_retriever": "labrador", "yorkshire_terrier": "yorkie",
          "bichon_frise": "bichon", "jack_russell_terrier": "jack_russell", "american_cocker_spaniel": "cocker_spaniel",
          "bernese_mountain_dog": "bernese"}


CLAMP = {("shape", "legs", "length"): (0.6, 1.3), ("shape", "legs", "width"): (0.85, 1.15),
         ("shape", "body", "length"): (0.85, 1.3), ("shape", "body", "width"): (0.85, 1.15),
         ("shape", "head", "size"): (0.9, 1.15), ("shape", "tail", "length"): (0.7, 1.3),
         ("shape", "muzzle", "length"): (0.7, 1.2), ("shape", "muzzle", "width"): (0.85, 1.2),
         ("eyes", None, "size"): (0.9, 1.15), ("nose", None, "size"): (0.8, 1.2)}


# breeders' coat words -> yarn: a "red" dachshund is rust, not a red ball of yarn; a "blue" coat is slate grey
COAT_WORDS = {"red": "rust", "orange": "ginger", "navy": "#5d6b7b", "blue": "#6d7680"}


def _clamp(v, lo, hi):
    return round(min(hi, max(lo, float(v))), 2)


def sanitize(ops, gaps):
    """Renders of the first catalog presets (2026-12-19): factors read in words ('very long legs: 1.5') overdraw a
    toy - an anteater whippet, a pug that is all mask. Keep the breed cue, at toy strength."""
    out = []
    has_mask = any(o["op"] == "marking" and o.get("kind") == "mask" for o in ops)
    for o in ops:
        o = dict(o)
        if o.get("colour") in COAT_WORDS:
            o["colour"] = COAT_WORDS[o["colour"]]
        if o.get("colours"):
            o["colours"] = [COAT_WORDS.get(c, c) for c in o["colours"]]
        if o["op"] == "ears":
            size = float(o.pop("size", 1.0)) * (1 + (float(o.pop("length", 1.0)) - 1) * 0.5)
            k = o.get("kind")
            if "ears_rose" in gaps or k == "rose":
                o["kind"], lo, hi = "rose", 0.8, 1.2
            elif k in ("long", "floppy", "side"):
                o["kind"], lo, hi = "floppy", 0.9, 1.4      # hound ears hang flat at the side of the head
            elif k == "folded":
                lo, hi = 0.8, 1.2
            else:
                lo, hi = 0.8, 1.4
            if abs(size - 1) > 0.02:
                o["size"] = _clamp(size, lo, hi)
        elif o["op"] in ("shape", "eyes", "nose"):
            for key in ("size", "length", "width"):
                if key in o:
                    lim = CLAMP.get((o["op"], o.get("target"), key))
                    if lim:
                        o[key] = _clamp(o[key], *lim)
            if o["op"] == "eyes" and str(o.get("colour", "")).lower() in ("brown", "dark brown", "black", "#3b2314"):
                o.pop("colour")          # the stock glossy dark eye: a brown iris ring only makes it stare
                if len(o) == 1:
                    continue
        elif o["op"] == "marking" and o.get("kind") == "mask":
            # the mask marking is a stair-stepped band through the eyes on toy heads (eyes vanish in it):
            # a dark-masked breed (pug, boxer, shepherd) reads from a dark muzzle
            if not any(x["op"] == "colour" and x.get("target") == "muzzle" for x in out):
                out.append({"op": "colour", "target": "muzzle", "colour": o["colour"]})
            continue
        out.append(o)
    return out


def augment(b):
    toy, eng = b["toy"], b["engine"]
    ops = [dict(o) for o in eng["ops"]]
    gaps = set(eng.get("gaps", []))
    ops = sanitize(ops, gaps)
    has_muzzle_shape = any(o["op"] == "shape" and o.get("target") == "muzzle" for o in ops)
    m = dict(MUZZLE.get(toy.get("muzzle"), {}))
    if m:
        # the muzzle construction replaces the generic length factor (two ways of saying the same)
        ops = [o for o in ops if not (o["op"] == "shape" and o.get("target") == "muzzle")] if has_muzzle_shape else ops
        ops.append({"op": "muzzle", **m})
    seen = set()
    for g in eng.get("gaps", []):
        f = FUR.get(g)
        if f and f["region"] not in seen:
            seen.add(f["region"])
            ops.append(dict(f))
    main = next((o["colour"] for o in ops if o["op"] == "colour" and o.get("target") == "all"), None)
    first = " ".join(((toy.get("colourways") or [{}])[0].get("markings") or []) +
                     [(toy.get("colourways") or [{}])[0].get("name", "")]).lower()
    for g in PATTERN_GAPS:
        if g in gaps and main and g in first:     # only when the breed's default colourway IS merle / brindle
            second = "charcoal" if main not in ("black", "charcoal") else "grey"
            ops.append({"op": "coat_pattern", "kind": g, "colours": [main, second], "seed": 7})
            break
    if main in ("black", "charcoal", "liver", "chocolate") and not any(o["op"] == "eyes" and o.get("colour")
                                                                      for o in ops):
        ops.append({"op": "eyes", "colour": "#7a4a22"})   # a brown iris: black safety eyes vanish in dark yarn
    mz = next((o.get("colour") for o in ops if o["op"] == "colour" and o.get("target") == "muzzle"), None)
    for o in ops:
        if o["op"] == "marking" and o.get("kind") == "blaze" and mz and mz != o.get("colour"):
            o["muzzle"] = False        # a white blaze stops at a dark muzzle (boxer, saint bernard)
    texture = (toy.get("coat") or {}).get("texture", "")
    if "curly" in texture or "corded" in texture or "coat_curly" in gaps:
        ops.append({"op": "yarn", "kind": "chenille"})
    return ops


def main():
    cat = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    over = {}
    if "--overrides" in sys.argv:
        over = json.loads(Path(sys.argv[sys.argv.index("--overrides") + 1]).read_text(encoding="utf8"))
    out = {}
    for b in sorted([b for b in cat if b["kind"] not in ("species", "subspecies")], key=lambda x: (x["popularity"].get("tier", 9), x["popularity"].get("rank") or 9999)):
        e = {"species": "dog", "name": b["name"], "name_ru": b["name_ru"], "slug": b["slug"],
             "tier": b["popularity"].get("tier"), "aliases": sorted(set(b.get("aliases", [])) | {b["name"].lower(), b["name_ru"].lower()}),
             "ops": augment(b)}
        if b["engine"].get("gaps"):
            e["gaps"] = b["engine"]["gaps"]
        cw = (b["toy"].get("colourways") or [])[1:]
        if cw:
            e["colourways"] = [c["name"] for c in cw]
        o = over.get(LEGACY.get(b["id"], b["id"]), {})
        if "ops" in o:
            e["ops"] = o["ops"]
        e["ops"] += o.get("extra", [])
        if o.get("drop"):
            e["ops"] = [op for op in e["ops"] if op["op"] not in o["drop"]]
        custom = ("colour", "marking", "spot", "ears", "tail", "shape", "eyes", "nose", "muzzle")
        is_site = lambda op: op["op"] not in custom or (op["op"] == "muzzle" and "kind" in op)
        site = [op for op in e["ops"] if is_site(op)]
        e["ops"] = [op for op in e["ops"] if not is_site(op)]
        if site:
            e["site_ops"] = site
        key = LEGACY.get(b["id"], b["id"])
        if key != b["id"]:
            e["aliases"] = sorted(set(e["aliases"]) | {b["id"].replace("_", " ")})
        out[key] = e
    doc = {"about": "Dog breed presets (2026-12-19): every breed of the research catalog (FCI groups 1-10, non-FCI, "
                    "RKF, designer crosses) as customisation ops on any style's dog, applied by the site's starter "
                    "path (engine/service/pet.make), which also takes the V1 ops (muzzle, fur, coat_pattern, yarn). "
                    "Base ops come from the catalog, V1 constructions are added from its toy traits, then breeds are "
                    "hand-tuned against photos (overrides). `gaps` = constructions the engine does not have yet.",
           "breeds": out}
    Path(sys.argv[2]).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf8")
    print(len(out), "breeds")


if __name__ == "__main__":
    main()
