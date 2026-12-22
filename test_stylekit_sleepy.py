"""Style 22 sleepy: closed eyes, a wrapped tail, and the fox keeps its wrap after the bushy-tail preset."""
from amikit import starter, stylekit


def test_sleepy_has_closed_eyes_and_a_wrapped_tail():
    for sp in stylekit.species("sleepy"):
        s = stylekit.build("sleepy", sp)
        assert not any(f["type"] == "safety_eye" for f in s["face"])
        assert sum(1 for f in s["face"] if str(f.get("id", "")).startswith("sleep_eye")) == 2
    tail = next(p for p in stylekit.build("sleepy", "cat")["parts"] if p["id"] == "tail")
    assert tail["bend"]["deg"] >= 180


def test_fox_bushy_tail_stays_wrapped():
    spec = starter.make("fox", "sleepy", breed="red_fox")["spec"]
    tail = next(p for p in spec["parts"] if p["id"] == "tail")
    assert tail["bend"]["toward"] == [-1, 0, 0]


def test_fox_gets_no_octopus():
    assert starter.resolve_species("fox", "reversible") == (None, False)
