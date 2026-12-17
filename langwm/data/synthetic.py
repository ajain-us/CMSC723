"""A tiny synthetic household so the full pipeline can be smoke-tested offline.

It writes data in exactly the same layout as the real pipeline:
    <root>/images/<split>/<traj>/raw_images/000000000.png ...
    <root>/transitions/<split>.jsonl
and uses the same verbalizer, so every downstream script runs unchanged.
Images are 64x64 "egocentric" cartoons of the receptacle the agent is at.
"""
from __future__ import annotations

import json
import os
import random

from PIL import Image, ImageDraw

from .verbalize import describe_delta, describe_state, fact_diff

RECEPS = {  # name: (color, openable)
    "countertop 1": ((150, 110, 70), False), "countertop 2": ((170, 130, 90), False),
    "fridge 1": ((200, 200, 210), True), "microwave 1": ((60, 60, 60), True),
    "sinkbasin 1": ((120, 160, 200), False), "cabinet 1": ((110, 70, 40), True),
    "diningtable 1": ((90, 60, 30), False), "desk 1": ((130, 100, 60), False),
}
OBJECTS = {"apple 1": (220, 30, 30), "mug 1": (240, 240, 240), "potato 1": (180, 150, 60),
           "tomato 1": (250, 80, 50), "cup 1": (60, 180, 230), "plate 1": (230, 230, 180)}
LAMP = "desklamp 1"
IN_RECEPS = ["countertop 1", "countertop 2", "fridge 1", "cabinet 1", "diningtable 1", "sinkbasin 1"]


def render(facts: set, size: int = 64) -> Image.Image:
    at = next((f[1] for f in facts if f[0] == "agentat"), None)
    bg = RECEPS[at][0] if at else (128, 128, 128)
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    opened = {f[1] for f in facts if f[0] == "opened"}
    if at:
        if RECEPS[at][1] and at not in opened:
            d.rectangle([8, 8, size - 8, size - 24], fill=(40, 40, 40))
        else:
            items = sorted(f[1] for f in facts if f[0] == "inreceptacle" and f[2] == at)
            for i, o in enumerate(items):
                x, y = 10 + (i % 3) * 16, 10 + (i // 3) * 14
                _draw_obj(d, o, facts, x, y, 5)
    held = next((f[1] for f in facts if f[0] == "holds"), None)
    if held:
        _draw_obj(d, held, facts, size // 2, size - 11, 8)
    return im


def _draw_obj(d, o, facts, x, y, r):
    color = OBJECTS.get(o, (250, 250, 80) if ("ison", o) in facts else (120, 120, 40))
    d.ellipse([x - r, y - r, x + r, y + r], fill=color)
    if ("ishot", o) in facts:
        d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], outline=(255, 0, 0), width=2)
    if ("iscool", o) in facts:
        d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], outline=(0, 80, 255), width=2)
    if ("isclean", o) in facts:
        d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(255, 255, 255))


def _episode(rng: random.Random):
    facts = set()
    for o in OBJECTS:
        facts.add(("inreceptacle", o, rng.choice(IN_RECEPS)))
    facts.add(("inreceptacle", LAMP, "desk 1"))
    init = set(facts)
    obj = rng.choice(list(OBJECTS))
    kind = rng.choice(["heat", "cool", "clean", "place", "look"])
    steps = []  # (alfred action, args, command, new facts)

    def go(r):
        cur = next((f for f in facts if f[0] == "agentat"), None)
        new = set(facts) - ({cur} if cur else set()) | {("agentat", r)}
        steps.append(("GotoLocation", [r.split()[0]], f"go to {r}", new))
        return new

    src = next(f[2] for f in facts if f[0] == "inreceptacle" and f[1] == obj)
    facts = go(src)
    if src in ("fridge 1", "cabinet 1"):
        facts = facts | {("opened", src)}
    new = (facts - {("inreceptacle", obj, src)}) | {("holds", obj)}
    steps.append(("PickupObject", [obj.split()[0]], f"take {obj} from {src}", new))
    facts = new
    if kind in ("heat", "cool", "clean"):
        app = {"heat": "microwave 1", "cool": "fridge 1", "clean": "sinkbasin 1"}[kind]
        facts = go(app)
        pred = {"heat": "ishot", "cool": "iscool", "clean": "isclean"}[kind]
        new = set(facts) | {(pred, obj)}
        if kind == "heat":
            new.discard(("iscool", obj))
        if kind == "cool":
            new.discard(("ishot", obj))
        verb = {"heat": "HeatObject", "cool": "CoolObject", "clean": "CleanObject"}[kind]
        steps.append((verb, [obj.split()[0]], f"{kind} {obj} with {app}", new))
        facts = new
    if kind == "look":
        facts = go("desk 1")
        new = set(facts) | {("ison", LAMP)}
        steps.append(("ToggleObject", ["desklamp"], f"use {LAMP}", new))
        return init, steps
    dst = rng.choice([r for r in IN_RECEPS if r != src])
    facts = go(dst)
    if dst in ("fridge 1", "cabinet 1"):
        facts = facts | {("opened", dst)}
    new = (facts - {("holds", obj)}) | {("inreceptacle", obj, dst)}
    steps.append(("PutObject", [obj.split()[0], dst.split()[0]], f"move {obj} to {dst}", new))
    return init, steps


def generate(root: str, n_train: int = 200, n_val: int = 40, seed: int = 0) -> None:
    rng = random.Random(seed)
    openable = [r for r, (_, o) in RECEPS.items() if o]
    os.makedirs(os.path.join(root, "transitions"), exist_ok=True)
    for split, n in (("train", n_train), ("valid_seen", n_val), ("valid_unseen", n_val)):
        with open(os.path.join(root, "transitions", f"{split}.jsonl"), "w") as f:
            for e in range(n):
                traj = f"synthetic-{split}/trial_{e:05d}"
                img_dir = os.path.join(root, "images", split, traj, "raw_images")
                os.makedirs(img_dir, exist_ok=True)
                init, steps = _episode(rng)
                frames = [init] + [s[3] for s in steps]
                for i, fs in enumerate(frames):
                    render(fs).save(os.path.join(img_dir, f"{i:09d}.png"))
                for k, (act, args, cmd, after) in enumerate(steps):
                    before = frames[k]
                    added, removed = fact_diff(before, after)
                    t = {
                        "id": f"{traj}#{k}", "split": split, "traj": traj, "high_idx": k,
                        "action": act, "action_args": args,
                        "action_type": "nav" if act == "GotoLocation" else "interact",
                        "commands": [cmd], "command": cmd, "instruction": "",
                        "frame_t": f"{k:09d}.png", "frame_tp1": f"{k + 1:09d}.png",
                        "facts_t": [list(x) for x in sorted(before)],
                        "facts_tp1": [list(x) for x in sorted(after)],
                        "delta_added": [list(x) for x in added], "delta_removed": [list(x) for x in removed],
                        "state_text_t": describe_state(before, "local", openable),
                        "state_text_tp1": describe_state(after, "local", openable),
                        "global_text_t": describe_state(before, "global"),
                        "global_text_tp1": describe_state(after, "global"),
                        "delta_text": describe_delta(before, after),
                    }
                    f.write(json.dumps(t) + "\n")
