"""Turn symbolic world state (ALFWorld PDDL facts) into text, and back.

A *fact* is a tuple ``(predicate, *args)`` where args are ALFWorld display
names such as ``"mug 1"`` or ``"countertop 2"``. We only keep predicates that
can change during an episode (see ``DYNAMIC_PREDICATES``) plus a pseudo-fact
``("agentat", receptacle)`` that tracks which receptacle the agent stands at.

Three text views are produced:

* ``describe_state(facts, scope="local")``  -> what the agent can see right now
  (this is the Describer's training target).
* ``describe_state(facts, scope="global")`` -> every dynamic fact (used for the
  text-only world model baseline).
* ``describe_delta(before, after)``         -> only what changed (this is the
  ground-truth target for the Reasoner, delta_t in the proposal).

``parse_state_text`` and ``parse_delta_text`` invert the templates so that
generated text (from the Describer or the Reasoner) can be scored with
fact-level precision / recall / F1.
"""
from __future__ import annotations

import re
from typing import Iterable

Fact = tuple  # (predicate, *args)

DYNAMIC_PREDICATES = {
    "agentat",      # pseudo-fact: agent is standing at a receptacle
    "inreceptacle",  # object is in / on a receptacle
    "holds",        # agent holds object (agent argument dropped)
    "opened",       # receptacle is open
    "ishot", "iscool", "isclean", "ison", "issliced",
}
UNARY_STATE_WORDS = {
    "ishot": "hot",
    "iscool": "cold",
    "isclean": "clean",
    "ison": "on",
    "issliced": "sliced",
}
WORD_TO_STATE = {v: k for k, v in UNARY_STATE_WORDS.items()}

# Receptacles you put things *in* (everything else you put things *on*).
IN_RECEPTACLES = {
    "drawer", "cabinet", "fridge", "microwave", "garbagecan", "sinkbasin",
    "bathtubbasin", "safe", "box", "laundryhamper", "cup", "mug", "bowl", "pot", "pan",
}


def recep_class(name: str) -> str:
    return name.rsplit(" ", 1)[0] if name[-1:].isdigit() else name


def prep(recep: str) -> str:
    return "in" if recep_class(recep) in IN_RECEPTACLES else "on"


def _sorted(facts: Iterable[Fact]) -> list[Fact]:
    return sorted(set(map(tuple, facts)))


# --------------------------------------------------------------------------- #
# State text
# --------------------------------------------------------------------------- #
def describe_state(facts: Iterable[Fact], scope: str = "local", openable: Iterable[str] = ()) -> str:
    """Deterministic natural-language description of a set of dynamic facts."""
    facts = _sorted(facts)
    openable = set(openable)
    at = next((f[1] for f in facts if f[0] == "agentat"), None)
    held = sorted(f[1] for f in facts if f[0] == "holds")
    opened = {f[1] for f in facts if f[0] == "opened"}
    contents: dict[str, list[str]] = {}
    for f in facts:
        if f[0] == "inreceptacle":
            contents.setdefault(f[2], []).append(f[1])

    lines: list[str] = []
    if scope == "local":
        if at is None:
            lines.append("You are in the middle of the room.")
            visible = set(held)
        else:
            lines.append(f"You are at {at}.")
            visible_recep_closed = at in openable and at not in opened
            if at in opened:
                lines.append(f"The {at} is open.")
            elif at in openable:
                lines.append(f"The {at} is closed.")
            items = [] if visible_recep_closed else sorted(contents.get(at, []))
            if not visible_recep_closed:
                lines.append(_contents_sentence(at, items))
            visible = set(items) | set(held)
    elif scope == "global":
        lines.append(f"You are at {at}." if at else "You are in the middle of the room.")
        for r in sorted(opened):
            lines.append(f"The {r} is open.")
        for r in sorted(contents):
            lines.append(_contents_sentence(r, sorted(contents[r])))
        visible = None  # everything
    else:
        raise ValueError(f"unknown scope {scope!r}")

    lines.append(f"You are holding {held[0]}." if held else "You are holding nothing.")
    for pred, word in UNARY_STATE_WORDS.items():
        objs = sorted(f[1] for f in facts if f[0] == pred and (visible is None or f[1] in visible))
        for o in objs:
            lines.append(f"The {o} is {word}.")
    return " ".join(lines)


def _contents_sentence(recep: str, items: list[str]) -> str:
    p = prep(recep).capitalize()
    if not items:
        return f"{p} the {recep}, you see nothing."
    return f"{p} the {recep}, you see " + ", ".join(f"a {i}" for i in items) + "."


_NAME = r"([a-z]+(?: \d+)?)"


def parse_state_text(text: str) -> set[Fact]:
    """Inverse of ``describe_state`` (best effort; unknown sentences ignored)."""
    out: set[Fact] = set()
    text = text.strip()
    if m := re.search(rf"You are at {_NAME}\.", text):
        out.add(("agentat", m.group(1)))
    if m := re.search(rf"You are holding {_NAME}\.", text):
        if m.group(1) != "nothing":
            out.add(("holds", m.group(1)))
    for m in re.finditer(rf"The {_NAME} is (open|hot|cold|clean|on|sliced)\.", text):
        name, word = m.groups()
        out.add(("opened", name) if word == "open" else (WORD_TO_STATE[word], name))
    for m in re.finditer(rf"(?:In|On) the {_NAME}, you see ([^.]*)\.", text):
        recep, rest = m.groups()
        if rest.strip() == "nothing":
            continue
        for item in re.findall(rf"an? {_NAME}", rest):
            out.add(("inreceptacle", item, recep))
    return out


# --------------------------------------------------------------------------- #
# Delta text
# --------------------------------------------------------------------------- #
def fact_diff(before: Iterable[Fact], after: Iterable[Fact]) -> tuple[list[Fact], list[Fact]]:
    b, a = set(map(tuple, before)), set(map(tuple, after))
    return _sorted(a - b), _sorted(b - a)


def describe_delta(before: Iterable[Fact], after: Iterable[Fact]) -> str:
    """Describe only what changed between two fact sets."""
    added, removed = fact_diff(before, after)
    added, removed = set(added), set(removed)
    sents: list[str] = []

    # agent movement
    a_new = [f for f in added if f[0] == "agentat"]
    a_old = [f for f in removed if f[0] == "agentat"]
    if a_new:
        src = f" from the {a_old[0][1]}" if a_old else ""
        sents.append(f"You move{src} to the {a_new[0][1]}.")
    added -= set(a_new)
    removed -= set(a_old)

    # pick up: holds X added & inreceptacle X R removed
    for f in sorted(x for x in added if x[0] == "holds"):
        obj = f[1]
        src = [r for r in removed if r[0] == "inreceptacle" and r[1] == obj]
        if src:
            sents.append(f"You pick up the {obj} from the {src[0][2]}.")
            removed -= set(src)
        else:
            sents.append(f"You pick up the {obj}.")
        added.discard(f)
    # put down: holds X removed & inreceptacle X R added
    for f in sorted(x for x in removed if x[0] == "holds"):
        obj = f[1]
        dst = [r for r in added if r[0] == "inreceptacle" and r[1] == obj]
        if dst:
            sents.append(f"You put the {obj} {prep(dst[0][2])} the {dst[0][2]}.")
            added -= set(dst)
        else:
            sents.append(f"You are no longer holding the {obj}.")
        removed.discard(f)
    for f in sorted(added):
        if f[0] == "opened":
            sents.append(f"The {f[1]} is now open.")
        elif f[0] in UNARY_STATE_WORDS:
            sents.append(f"The {f[1]} is now {UNARY_STATE_WORDS[f[0]]}.")
        elif f[0] == "inreceptacle":
            sents.append(f"The {f[1]} is now {prep(f[2])} the {f[2]}.")
    for f in sorted(removed):
        if f[0] == "opened":
            sents.append(f"The {f[1]} is now closed.")
        elif f[0] in UNARY_STATE_WORDS:
            sents.append(f"The {f[1]} is no longer {UNARY_STATE_WORDS[f[0]]}.")
        elif f[0] == "inreceptacle":
            sents.append(f"The {f[1]} is no longer {prep(f[2])} the {f[2]}.")
    return " ".join(sents) if sents else "Nothing changes."


def parse_delta_text(text: str) -> tuple[set[Fact], set[Fact]]:
    """Inverse of ``describe_delta``: returns (added, removed) fact sets."""
    add: set[Fact] = set()
    rem: set[Fact] = set()
    for m in re.finditer(rf"You move(?: from the {_NAME})? to the {_NAME}\.", text):
        if m.group(1):
            rem.add(("agentat", m.group(1)))
        add.add(("agentat", m.group(2)))
    for m in re.finditer(rf"You pick up the {_NAME}(?: from the {_NAME})?\.", text):
        add.add(("holds", m.group(1)))
        if m.group(2):
            rem.add(("inreceptacle", m.group(1), m.group(2)))
    for m in re.finditer(rf"You put the {_NAME} (?:in|on) the {_NAME}\.", text):
        rem.add(("holds", m.group(1)))
        add.add(("inreceptacle", m.group(1), m.group(2)))
    for m in re.finditer(rf"You are no longer holding the {_NAME}\.", text):
        rem.add(("holds", m.group(1)))
    for m in re.finditer(rf"The {_NAME} is now (open|closed|hot|cold|clean|on|sliced)\.", text):
        name, word = m.groups()
        if word == "open":
            add.add(("opened", name))
        elif word == "closed":
            rem.add(("opened", name))
        else:
            add.add((WORD_TO_STATE[word], name))
    for m in re.finditer(rf"The {_NAME} is no longer (hot|cold|clean|on|sliced)\.", text):
        rem.add((WORD_TO_STATE[m.group(2)], m.group(1)))
    for m in re.finditer(rf"The {_NAME} is now (?:in|on) the {_NAME}\.", text):
        add.add(("inreceptacle", m.group(1), m.group(2)))
    for m in re.finditer(rf"The {_NAME} is no longer (?:in|on) the {_NAME}\.", text):
        rem.add(("inreceptacle", m.group(1), m.group(2)))
    return add, rem


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def set_prf(pred: set, gold: set) -> dict[str, float]:
    if not pred and not gold:
        return {"p": 1.0, "r": 1.0, "f1": 1.0}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"p": p, "r": r, "f1": f1}


def delta_prf(pred_text: str, gold_added, gold_removed) -> dict[str, float]:
    pa, pr = parse_delta_text(pred_text)
    pred = {("+",) + f for f in pa} | {("-",) + f for f in pr}
    gold = {("+",) + tuple(f) for f in gold_added} | {("-",) + tuple(f) for f in gold_removed}
    return set_prf(pred, gold)
