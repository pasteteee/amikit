"""Birds and wild animals (skill/breeds_wild.json): every preset makes a chibi toy that builds, with its ops applied.

    python -m amikit.test_breeds_wild        (from the folder that contains amikit/)
"""
import json
from pathlib import Path

from . import starter

WILD = Path(__file__).resolve().parent / "skill" / "breeds_wild.json"
# ops a class cannot take by construction (a fox / cat chibi head has no separate muzzle piece)
ALLOWED_SKIPS = ("no piece for 'muzzle'",)


def presets():
    return json.loads(WILD.read_text(encoding="utf-8"))["breeds"]


def test_presets_shape():
    base = json.loads((WILD.parent / "breeds.json").read_text(encoding="utf-8"))["breeds"]
    for bid, b in presets().items():
        assert b["name"] and b["name_ru"] and b["aliases"], bid
        assert b["group"] in ("birds", "wild"), bid
        assert bid not in base, f"{bid} also in breeds.json"


def test_every_preset_builds_on_chibi():
    bad = []
    for bid, b in presets().items():
        model = b["species"]
        res = starter.make(model, "chibi", ops=b["ops"])
        skipped = [s["error"] for s in res["skipped"] if not any(a in s["error"] for a in ALLOWED_SKIPS)]
        if skipped:
            bad.append((bid, skipped))
    assert not bad, bad


def test_unknown_words_resolve():
    # animals the site could not make before (no species word): the preset's own species gives the anatomy
    for bid in ("swan", "rooster", "bluebird", "cheetah", "black_panther"):
        b = presets()[bid]
        sp, sub = starter.resolve_species(b["species"], "chibi")
        assert sp is not None, bid


if __name__ == "__main__":
    test_presets_shape(); test_unknown_words_resolve(); test_every_preset_builds_on_chibi()
    print("ok", len(presets()))
