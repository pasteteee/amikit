from amikit.fixes import sack_legs, long_nose, flat_ears
from amikit.test_shapemath import Y


def _spec():
    return {"yarn": Y, "parts": [
        {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 6", "dec 6 to 24"], "colour": "main", "end": "open"},
        {"id": "leg", "rounds": ["ch 6", "inc 6 to 24", "blo", "even 1", "dec 6 to 12", "even 1"], "colour": "main", "end": "open"},
        {"id": "crochet_nose", "rounds": ["mr 6", "inc 3 to 9", "even 2", "dec 3 to 6"], "colour": "main", "end": "closed"},
        {"id": "ear", "rounds": ["mr 6", "inc 3 to 21 every 2"], "colour": "main", "end": "open", "spoon": 0.45}],
        "assembly": [{"part": "body"}, {"part": "leg", "on": "body", "at": {"round": 4, "az": 80}, "dir": [0, -1, 0]},
                     {"part": "crochet_nose", "on": "body", "at": {"round": 10, "az": 0}, "attach": "end", "dir": [0, 0, 1]},
                     {"part": "ear", "on": "body", "at": {"round": 3, "az": 70}, "dir": [1, 1, 0]}]}


def test_sack_leg_becomes_a_boot_and_nose_a_button():
    s = _spec(); notes = []
    sack_legs(s, notes); long_nose(s, notes); flat_ears(s, notes)
    leg = next(p for p in s["parts"] if p["id"] == "leg")
    assert not any(str(r).startswith("dec") for r in leg["rounds"])
    nose = next(p for p in s["parts"] if p["id"] == "crochet_nose")
    assert len(nose["rounds"]) < 4
    assert next(p for p in s["parts"] if p["id"] == "ear")["spoon"] == 0.6
    assert len(notes) == 3


def test_sitting_leg_is_left_alone():
    s = _spec(); s["assembly"][1]["dir"] = [0, -0.2, 1]; notes = []
    sack_legs(s, notes)
    assert notes == []
