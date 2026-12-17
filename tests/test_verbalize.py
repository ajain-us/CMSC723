from langwm.data.alfred_alfworld import mangle
from langwm.data.verbalize import (delta_prf, describe_delta, describe_state, fact_diff, parse_delta_text,
                                   parse_state_text)

BEFORE = {("agentat", "countertop 1"), ("inreceptacle", "mug 1", "countertop 1"),
          ("inreceptacle", "apple 2", "countertop 1"), ("inreceptacle", "egg 1", "fridge 1")}
AFTER_PICK = (BEFORE - {("inreceptacle", "mug 1", "countertop 1")}) | {("holds", "mug 1")}


def test_mangle_matches_alfworld_ids():
    assert mangle("Mug|+03.05|+00.97|+00.59") == "mug_bar__plus_03_dot_05_bar__plus_00_dot_97_bar__plus_00_dot_59"
    assert mangle("Sink|+01.10|+00.91|-01.60|SinkBasin").endswith("_bar_sinkbasin")


def test_local_state_only_shows_current_receptacle():
    s = describe_state(BEFORE, "local")
    assert "countertop 1" in s and "mug 1" in s and "egg 1" not in s
    assert parse_state_text(s) == {f for f in BEFORE if f[0] != "inreceptacle" or f[2] == "countertop 1"}


def test_closed_receptacle_hides_contents():
    facts = {("agentat", "fridge 1"), ("inreceptacle", "egg 1", "fridge 1")}
    s = describe_state(facts, "local", openable=["fridge 1"])
    assert "closed" in s and "egg" not in s
    s = describe_state(facts | {("opened", "fridge 1")}, "local", openable=["fridge 1"])
    assert "open" in s and "egg 1" in s


def test_delta_pickup_roundtrip():
    d = describe_delta(BEFORE, AFTER_PICK)
    assert d == "You pick up the mug 1 from the countertop 1."
    added, removed = fact_diff(BEFORE, AFTER_PICK)
    assert parse_delta_text(d) == (set(added), set(removed))
    assert delta_prf(d, added, removed)["f1"] == 1.0


def test_delta_move_put_and_states():
    after = (AFTER_PICK - {("agentat", "countertop 1"), ("holds", "mug 1")}) | {
        ("agentat", "microwave 1"), ("inreceptacle", "mug 1", "microwave 1"), ("ishot", "mug 1"),
        ("opened", "microwave 1")}
    d = describe_delta(AFTER_PICK, after)
    assert "You move from the countertop 1 to the microwave 1." in d
    assert "You put the mug 1 in the microwave 1." in d
    assert "The mug 1 is now hot." in d and "The microwave 1 is now open." in d
    added, removed = fact_diff(AFTER_PICK, after)
    assert parse_delta_text(d) == (set(added), set(removed))


def test_nothing_changes():
    assert describe_delta(BEFORE, BEFORE) == "Nothing changes."
    assert delta_prf("Nothing changes.", [], [])["f1"] == 1.0
    assert delta_prf("You pick up the mug 1.", [], [])["f1"] == 0.0


def test_real_alfworld_transitions_roundtrip():
    """Every template sentence produced on real ALFWorld data parses back exactly."""
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), "fixtures", "real_transitions.jsonl")
    for line in open(path):
        t = json.loads(line)
        added, removed = parse_delta_text(t["delta_text"])
        assert added == set(map(tuple, t["delta_added"])), t["id"]
        assert removed == set(map(tuple, t["delta_removed"])), t["id"]
        assert parse_state_text(t["global_text_t"]) == set(map(tuple, t["facts_t"])), t["id"]
