"""Real-crochet limits (craft.py): yarn counting, same-yarn merge, species caps, levels, simplify."""
from amikit import craft


def _bee(extra_colours=None, parts_extra=None, asm_extra=None):
    colours = {"yellow": "#ffd23f", "stripe": "#3a2a24", "wing": "#f4fbff"}
    colours.update(extra_colours or {})
    parts = [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 10", "dec 6 to 6"], "colour": "yellow",
         "colours": [{"rounds": [5, 6], "colour": "stripe"}, {"rounds": [10, 11], "colour": "stripe"}]},
        {"id": "wing", "rounds": ["mr 6", "inc 6 to 12"], "colour": "wing", "end": "open"},
    ] + (parts_extra or [])
    asm = [{"part": "body", "axis": [0, 1, 0]},
           {"part": "wing", "on": "body", "at": {"round": 12, "az": 120}, "mirror": True}] + (asm_extra or [])
    return {"name": "bee_t", "subject": "bee", "colours": colours, "parts": parts, "assembly": asm,
            "face": [{"type": "safety_eye", "on": "body", "at": {"round": 9, "az": 20}, "size_mm": 8, "mirror": True},
                     {"type": "stitch", "on": "body", "colour": "stripe", "points": [[8, -3], [8, 3]]}]}


def test_three_yarn_bee_is_ok_and_beginner():
    rep = craft.check(_bee())
    assert rep["yarns"] == 3 and rep["core_yarns"] == 3
    assert rep["sewn"] == 2 and rep["changes"] == 4
    assert rep["level"] == 1 and rep["ok"], rep


def test_same_yarn_under_two_names_is_one_yarn_and_a_problem():
    spec = _bee({"black": "#3b2b25"})
    spec["parts"][0]["colours"][1]["colour"] = "black"
    rep = craft.check(spec)
    assert rep["yarns"] == 3
    assert any("one yarn under 2 names" in p for p in rep["problems"])
    fixed, log = craft.simplify(spec)
    assert craft.check(fixed)["ok"] and log


def test_fourth_animal_yarn_breaks_bee_limit_and_simplify_merges_closest():
    spec = _bee({"orange": "#f2a33a"})
    spec["parts"][0]["colours"].append({"rounds": [14, 15], "colour": "orange"})
    rep = craft.check(spec)
    assert rep["core_yarns"] == 4 and not rep["ok"]
    fixed, log = craft.simplify(spec)
    rep2 = craft.check(fixed)
    assert rep2["core_yarns"] == 3 and rep2["ok"], (log, rep2)
    assert "orange -> yellow" in log[0]


def test_crocheted_cheeks_become_blush():
    spec = _bee({"blush": "#ff9e9e"}, [{"id": "cheek", "rounds": ["mr 6"], "colour": "blush", "end": "open"}],
                [{"part": "cheek", "on": "body", "at": {"round": 9, "az": 40}, "applique": True, "mirror": True}])
    assert craft.check(spec)["core_yarns"] == 4
    fixed, log = craft.simplify(spec)
    assert not any(p["id"] == "cheek" for p in fixed["parts"])
    assert any(f["type"] == "blush" for f in fixed["face"])
    assert craft.check(fixed)["ok"]


def test_declared_level_too_low_and_tiny_pieces():
    tiny = [{"id": f"dot{i}", "rounds": ["mr 3"], "colour": "stripe", "end": "open"} for i in range(5)]
    asm = [{"part": f"dot{i}", "on": "body", "at": {"round": 8, "az": 30 * i}} for i in range(5)]
    spec = _bee(None, tiny, asm)
    spec["craft"] = {"level": 1}
    rep = craft.check(spec)
    assert rep["sewn"] == 7 and len(rep["tiny"]) == 5
    assert rep["level"] >= 3
    assert any("declared beginner" in p for p in rep["problems"])


def test_crocheted_in_pieces_are_not_sewn():
    spec = _bee()
    spec["assembly"][1]["join"] = "crochet"
    rep = craft.check(spec)
    assert rep["sewn"] == 0 and rep["crocheted_in"] == ["wing"]


def test_outfit_band_on_body_is_not_an_animal_yarn():
    spec = {"name": "fox_overalls", "colours": {"orange": "#e2722e", "white": "#fbf8f2", "charcoal": "#3a3a3a",
                                                "garment": "#3f6fb5"},
            "parts": [{"id": "body", "rounds": ["mr 6", "12", "18", "even 6", "12", "6"], "colour": "orange",
                       "colours": [{"rounds": [4, 9], "colour": "garment"}]},
                      {"id": "ear", "rounds": ["mr 6", "9", "12"], "colour": "orange",
                       "colours": [{"rounds": [1, 1], "colour": "charcoal"}]},
                      {"id": "muzzle", "rounds": ["mr 6", "12"], "colour": "white"}],
            "assembly": [{"part": "body"}, {"part": "ear", "on": "body", "mirror": True},
                         {"part": "muzzle", "on": "body"}]}
    rep = craft.check(spec, "fox")
    assert rep["core_yarns"] == 3 and rep["accessory_yarns"] == 1
    out, log = craft.simplify(spec, "fox")
    assert not any("charcoal ->" in line for line in log)
