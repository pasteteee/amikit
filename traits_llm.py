"""A toy of the visitor's own pet (or any animal character): model + style + their words and / or a photo -> toy.

The visitor picks a model (cat, dog, ...) and a style (chibi, loaf, ...) and describes what makes their pet theirs
("рыжий корги, белое пятно на груди, одно ухо висит"), uploads a photo, or both. The engine starts from the
starter (starter.make: the style class's toy, already checked to build) and the model translates the words and the
photo into the engine's own controls:

  1. `breed`: one of the breed / coat presets (skill/breeds.json) when the pet is that breed - the engine applies
     its tested ops first (coat, markings, ears, tail, the one proportion that IS the breed);
  2. `ops`: customisation ops (custom.py) for everything that is this pet's own on top of the breed: its coat
     shade, asymmetric spots, ear and tail kinds, eye colour.

Ops the style has no piece for are skipped and reported (a mochi has no legs for socks); an answer with skipped ops
goes back to the model once with the reasons. Owner's words win over the photo. Everything is crochet, so the
written pattern makes exactly this toy.

The prompt, schema and resolution are here; the transport is the caller's (the site's service uses any provider,
see engine/service/edits.py `traits_to_ops`). Direct use with the Claude API:

    python -m amikit.traits_llm dog chibi <out dir> --notes "корги, белые лапки" [--photo pet.jpg] [--cm 12]
    python -m amikit.traits_llm dog chibi <out dir> --offline --notes "корги"   # no model: breed + colours by words

Needs `anthropic` + ANTHROPIC_API_KEY unless --offline.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import sys
from pathlib import Path

from . import custom, edit, starter

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string", "description": "Short notes: the animal, coat colours, every marking with its "
                 "side (the pet's own left/right), ear and tail kind, eye colour, anything unusual. From the photo "
                 "and the owner's words."},
        "subject_fits": {"type": "boolean", "description": "false only when the photo shows no animal or "
                         "character that can be this model (an object, a landscape): the site then makes the toy "
                         "from the picture instead."},
        "breed": {"type": "string", "description": "A breed / coat preset id from <breeds> that matches the pet, "
                  "or an empty string."},
        "explanation": {"type": "string", "description": "One or two sentences for the owner, in their language."},
        "ops_json": {"type": "string", "description": "A JSON array of customisation ops applied after the breed "
                     "preset (as a string)."},
    },
    "required": ["seen", "subject_fits", "breed", "explanation", "ops_json"],
    "additionalProperties": False,
}

INSTRUCTIONS = """You turn an owner's description of their pet (their words, a photo, or both) into a crocheted toy
of that pet. The toy is already made in the style the owner chose (summary below); you only say what makes it
THEIR pet, in the engine's controls. The engine rebuilds the toy, its 3D view and its exact crochet pattern.

Your controls:
- "breed": the id of the closest preset in <breeds> when the pet clearly is that breed or coat; it applies the
  breed's tested look (coat, big markings, ears, tail, the one proportion that is the breed). Leave it empty for a
  mixed or unknown breed: then describe the coat yourself with ops.
- "ops_json": customisation ops applied AFTER the breed, for this pet's own traits (reference below):
  1. main coat colour only if it differs from the breed's ({"op": "colour", "target": "all", ...} wipes the breed's
     markings: use it only with no breed or when the whole coat is different, then re-add the markings);
  2. ears / tail kind and colour when they differ; inner ear colour for upright ears;
  3. big markings: muzzle, blaze, mask, chest, belly, saddle, socks, tail tip, ear tips, half face;
  4. small asymmetric details the owner will look for ("spot" near an eye, on the head top, on a side). A spot
     by an eye uses "near" + "place" and no size (it is made the eye's size, tucked against it); a mole, freckle
     or tiny dot is its own op with "size": "dot" (never merged into a bigger spot); a mark "above the lip" /
     on the muzzle is "near": "nose", "place": "outer" with its side; odd eyes (one blue, one green) are two
     "eyes" ops, each with its "side"; other small marks under
     ~14 mm use "method": "satin";
  5. eye colour if not dark, nose colour if not black.
Keep it a toy, not a portrait: at most ~10 ops, at most 6 colours. Add nothing the owner did not say or show
(no white chest, bib or socks on a plain-coated pet; the style's own accessories such as a bow stay as they are).
Every trait you list in "seen" must have its op (check them one by one before answering). Big patches
(calico, piebald) are big: "spot" ops on head, back, sides and rump with no size, or markings. Socks in the coat's
own colour show nothing: colour the legs first when the coat there differs. Pick a breed only when its markings are what the owner describes: a plain grey cat is "grey_cat", not a tabby. Keep the style: never change the toy's
proportions or construction unless it is the pet's defining trait.

Rules:
- Owner's words win over the photo. Words in any language.
- Sides: L / R are the PET's own left / right. When the pet faces the camera, its left eye is on the RIGHT of the
  image. Say the side in "seen" for every asymmetric marking and check it against the image.
- Colours: the yarn colour of the lit coat (not shadows / highlights), "#rrggbb" or a common name.
- Use only pieces this toy has (see <can_take>): a toy without legs takes no socks.
- If the base is a stand-in for another animal (<stand_in>), use ears, tail, colours and markings to make it read
  as the asked animal.
- "subject_fits": false only if the photo shows no animal / character (a mug, a car): describe nothing then.
Answer in the JSON format: seen, subject_fits, breed, explanation, ops_json."""


def system_prompt() -> str:
    return INSTRUCTIONS + "\n\n<customisation_ops>\n" + (custom.__doc__ or "") + "\n</customisation_ops>"


def breeds_text(species: str | None) -> str:
    rows = []
    for bid, b in starter.breeds().items():
        if species and b["species"] != species:
            continue
        rows.append(f"{bid}: {b['name']} / {b['name_ru']} ({b['species']})")
    return "\n".join(rows) or "(none for this animal)"


def user_text(start: dict, notes: str = "", model: str = "", has_photo: bool = False) -> str:
    spec = start["spec"]
    stand = ""
    if start.get("substitute"):
        stand = (f"<stand_in>The owner asked for a {model or 'different animal'}; this style has no {model} of its "
                 f"own, so the toy starts from its {start['species']}.</stand_in>\n\n")
    return ("<base_toy>\n" + edit.summary(spec) + "\n" + custom.describe(spec) + "\n</base_toy>\n\n"
            + f"<style>{start['style']}</style>\n\n"
            + f"<can_take>{starter.capability_text(spec)}</can_take>\n\n" + stand
            + "<breeds>\n" + breeds_text(start["species"]) + "\n</breeds>\n\n"
            + (f"<owner_words>\n{notes.strip()}\n</owner_words>\n\n" if notes and notes.strip() else "")
            + ("Describe the pet in the photo" + (" (the owner's words win)" if notes.strip() else "")
               if has_photo else "Describe the owner's pet from their words")
            + " as a breed preset and customisation ops.")


def parse_ops(data: dict) -> list[dict]:
    raw = str(data.get("ops_json") or "").strip()
    if not raw:
        return []
    ops = json.loads(raw)
    if not isinstance(ops, list) or not all(isinstance(o, dict) for o in ops):
        raise ValueError("ops_json must be a JSON array of op objects")
    return ops


def resolve(model: str, style: str, data: dict, *, cm: float | None = None, options: dict | None = None) -> dict:
    """The model's answer -> the toy: starter + breed preset + ops (skipping what the style cannot take).
    Returns starter.make's dict plus "ops", "seen", "explanation", "subject_fits"."""
    try:
        ops = parse_ops(data)
    except (ValueError, json.JSONDecodeError) as ex:
        ops, bad = [], str(ex)
    else:
        bad = ""
    breed = (data.get("breed") or "").strip() or None
    if breed and breed not in starter.breeds():
        breed = starter.find_breed(breed)
    res = starter.make(model, style, breed=breed, cm=cm, options=options, ops=ops)
    if bad:
        res["skipped"].append({"op": None, "error": f"ops_json: {bad}"})
    return {**res, "ops": ops, "seen": data.get("seen", ""), "explanation": data.get("explanation", ""),
            "subject_fits": bool(data.get("subject_fits", True))}


def retry_text(res: dict) -> str | None:
    """The correction request for an answer some of whose ops the toy could not take (None: nothing to fix)."""
    own = res.get("ops") or []
    # only the model's own ops: a breed preset's op that this style has no piece for is skipped by design
    errs = [s["error"] for s in res.get("skipped", []) if s.get("error") and (s.get("op") is None or s["op"] in own)]
    if not errs:
        return None
    return ("These ops could not be applied to this toy and were skipped:\n- " + "\n- ".join(errs[:8])
            + "\nReturn a corrected answer (same JSON format): drop what this toy cannot take, fix the rest.")


def _own_skips(res: dict) -> int:
    own = res.get("ops") or []
    return sum(1 for x in res.get("skipped", []) if x.get("op") is None or x["op"] in own)


def translate(ask, model: str, style: str, notes: str = "", photo=None, *, cm: float | None = None,
              options: dict | None = None) -> dict:
    """The whole step with any transport. `ask(system, user_content, history)` -> the model's JSON answer dict,
    where user_content is the text (and the photo when given) and history is a list of (answer, correction) pairs.
    Two rounds at most; the result with fewer skipped ops wins."""
    start = starter.make(model, style, cm=cm, options=options)
    text = user_text(start, notes, model, photo is not None)
    history: list[tuple[dict, str]] = []
    best = None
    for attempt in range(2):
        data = ask(system_prompt(), text, history)
        res = resolve(model, style, data, cm=cm, options=options)
        res["attempts"] = attempt + 1
        if best is None or _own_skips(res) < _own_skips(best):
            best = res
        fix = retry_text(res) if res["subject_fits"] else None
        if fix is None:
            break
        history.append((data, fix))
    return best


# ------------------------------------------------------------------------------------------------ offline
COLOUR_WORDS = (   # (stems EN / RU, yarn colour) - a coat named in words, when no model is at hand
    (("ginger", "orange", "red ", "рыж"), "ginger"), (("black", "чёрн", "черн"), "black"),
    (("white", "бел"), "white"), (("grey", "gray", "silver", "сер", "голуб"), "grey"),
    (("chocolate", "шоколад"), "chocolate"), (("brown", "коричн", "бур"), "brown"),
    (("cream", "кремов", "молочн"), "cream"), (("fawn", "beige", "палев", "бежев"), "fawn"),
    (("golden", "gold", "золот"), "golden"), (("sand", "песоч"), "sand"), (("apricot", "абрикос", "персик"), "apricot"),
)


def offline(model: str, style: str, notes: str = "", *, cm: float | None = None, options: dict | None = None) -> dict:
    """No model: the breed preset the words name, else the coat colour they name. Same result shape as resolve."""
    sp, _ = starter.resolve_species(model, style)
    breed = starter.find_breed(notes or "", species=starter._base_species(model) or sp) if notes else None
    ops = []
    if breed is None and notes:
        t = " " + notes.lower() + " "
        coat = re.sub(r"\w+\s+(eyes?|глаз\w*)", " ", t)   # "голубые глаза" names the eyes, not the coat
        for stems, col in COLOUR_WORDS:
            if any(s in coat for s in stems):
                ops.append({"op": "colour", "target": "all", "colour": col})
                break
        if re.search(r"blue eye|голуб\w* глаз|синие глаз", t):
            ops.append({"op": "eyes", "colour": "eye_blue"})
        if re.search(r"green eye|зелён\w* глаз|зелен\w* глаз", t):
            ops.append({"op": "eyes", "colour": "green"})
    data = {"seen": "", "subject_fits": True, "breed": breed or "",
            "explanation": "", "ops_json": json.dumps(ops)}
    res = resolve(model, style, data, cm=cm, options=options)
    return {**res, "attempts": 0}


# ------------------------------------------------------------------------------------------------ Claude API
def _image_block(path):
    data = Path(path).read_bytes()
    mt = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    if mt not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        raise ValueError(f"unsupported image type {mt}")
    return {"type": "image", "source": {"type": "base64", "media_type": mt,
                                        "data": base64.standard_b64encode(data).decode()}}


def claude_ask(photo=None, client=None):
    """An `ask` for translate() over the Claude API (amikit.llm_edit's client and model)."""
    from .llm_edit import LLMError, LLMUnavailable, MODEL, _client
    anthropic, cl = _client() if client is None else (__import__("anthropic"), client)

    def ask(system, text, history):
        first = [_image_block(photo)] if photo else []
        msgs = [{"role": "user", "content": first + [{"type": "text", "text": text}]}]
        for ans, fix in history:
            msgs += [{"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)},
                     {"role": "user", "content": fix}]
        try:
            resp = cl.messages.create(
                model=MODEL, max_tokens=8000,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=msgs,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}})
        except anthropic.AuthenticationError as ex:
            raise LLMUnavailable("the Claude API rejected the key (check ANTHROPIC_API_KEY)") from ex
        except anthropic.APIStatusError as ex:
            raise LLMError(f"Claude API error {ex.status_code}: {ex.message}") from ex
        except anthropic.APIConnectionError as ex:
            raise LLMError("cannot reach the Claude API (network)") from ex
        if resp.stop_reason in ("refusal", "max_tokens"):
            raise LLMError(f"the model stopped: {resp.stop_reason}")
        out = next((b.text for b in resp.content if b.type == "text"), None)
        if out is None:
            raise LLMError("empty answer from the model")
        return json.loads(out)
    return ask


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="model + style + owner's words / photo -> the pet's toy")
    ap.add_argument("model"); ap.add_argument("style"); ap.add_argument("out")
    ap.add_argument("--notes", default="")
    ap.add_argument("--photo")
    ap.add_argument("--cm", type=float)
    ap.add_argument("--offline", action="store_true", help="no model: breed / colour from the words")
    ap.add_argument("--build", action="store_true", help="build the toy (renders + pattern) into out")
    a = ap.parse_args(argv)
    if a.offline:
        res = offline(a.model, a.style, a.notes, cm=a.cm)
    else:
        from .llm_edit import LLMError, LLMUnavailable
        try:
            res = translate(claude_ask(a.photo), a.model, a.style, a.notes, a.photo, cm=a.cm)
        except (LLMUnavailable, LLMError) as ex:
            print(f"error: {ex}", file=sys.stderr)
            return 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec = res["spec"]
    spec["name"] = f"pet_{res['style']}_{res['species']}"
    sp = out / f"{spec['name']}.json"
    sp.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {k: v for k, v in res.items() if k != "spec"}
    (out / "traits.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    if a.build:
        from .build import build
        build(str(sp), str(out), a.photo, True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
