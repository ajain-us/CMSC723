#!/usr/bin/env python
"""Eyeball aligned data: print stats and examples, optionally save frame pairs.

    python scripts/inspect_transitions.py data/transitions/valid_seen.jsonl -n 5 --action PickupObject
    python scripts/inspect_transitions.py data/transitions/valid_seen.jsonl -n 8 \
        --images_root data/alfred/full_2.1.0 --save_dir runs/inspect      # writes side-by-side PNGs
"""
import argparse
import collections
import json
import os
import random
import sys
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--action", default=None, help="only this ALFRED action, e.g. HeatObject")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--images_root", default=None)
    ap.add_argument("--save_dir", default=None)
    args = ap.parse_args()

    trs = [json.loads(line) for line in open(args.jsonl)]
    print(f"{len(trs)} transitions from {len({t['traj'] for t in trs})} trajectories")
    print("by action:", dict(collections.Counter(t["action"] for t in trs)))
    nothing = sum(t["delta_text"] == "Nothing changes." for t in trs)
    print(f"'Nothing changes.' deltas: {nothing} ({nothing / len(trs):.1%})")
    lens = sorted(len(t["state_text_t"].split()) for t in trs)
    print(f"local scene text length (words): median {lens[len(lens) // 2]}, max {lens[-1]}")

    pool = [t for t in trs if not args.action or t["action"] == args.action]
    random.Random(args.seed).shuffle(pool)
    for t in pool[: args.n]:
        print("\n" + "-" * 80)
        print(f"{t['id']}  [{t['action']} {t['action_args']}]  cmd: {t['command']}")
        print(f"human: {t['instruction']}")
        print(f"s_t   : {t['state_text_t']}\ndelta : {t['delta_text']}\ns_t+1 : {t['state_text_tp1']}")
        if args.images_root and args.save_dir:
            save_pair(t, args.images_root, args.save_dir)


def save_pair(t, root, out):
    from PIL import Image, ImageDraw

    from langwm.data.datasets import find_image

    paths = [find_image(root, t["split"], t["traj"], f) for f in (t["frame_t"], t["frame_tp1"])]
    if None in paths:
        print("  (frames not found under images_root)")
        return
    a, b = (Image.open(p).convert("RGB").resize((300, 300)) for p in paths)
    canvas = Image.new("RGB", (600, 470), "white")
    canvas.paste(a, (0, 0))
    canvas.paste(b, (300, 0))
    text = f"{t['command']}\n" + "\n".join(textwrap.wrap("delta: " + t["delta_text"], 95))
    text += "\n" + "\n".join(textwrap.wrap("s_t: " + t["state_text_t"], 95))
    ImageDraw.Draw(canvas).multiline_text((6, 306), text, fill="black")
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, t["id"].replace("/", "__").replace("#", "_") + ".png")
    canvas.save(dst)
    print(f"  saved {dst}")


if __name__ == "__main__":
    main()
