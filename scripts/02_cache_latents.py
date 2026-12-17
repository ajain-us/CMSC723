#!/usr/bin/env python
"""Step 1b: run the frozen Encoder once over every frame we need and cache z.

Reads <paths.transitions>/<split>.jsonl, finds each frame under
<paths.images_root>/<split>/<traj>/raw_images/, and writes one file per
trajectory: <paths.latents>/<split>/<task>__<trial>.pt = {frame_name: fp16 [N, D]}.

ALFRED ships JPGs while traj_data.json lists PNG names, and ALFWorld's
valid_train split lives under ALFRED's train/ folder; both are handled.
"""
import argparse
import collections
import json
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.build import build_encoder  # noqa: E402
from langwm.config import load_config  # noqa: E402
from langwm.data.datasets import find_image, read_jsonl, traj_file  # noqa: E402
from langwm.utils import get_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    device = get_device(cfg.train.device)
    enc = build_encoder(cfg).to(device)
    print(f"encoder: {cfg.encoder.name} -> {enc.n_patches} patches x {enc.dim} dims")
    meta = {"n_patches": enc.n_patches, "dim": enc.dim, "encoder": cfg.encoder.name,
            "image_size": cfg.encoder.image_size}
    os.makedirs(cfg.paths.latents, exist_ok=True)
    json.dump(meta, open(os.path.join(cfg.paths.latents, "meta.json"), "w"), indent=2)

    bs = cfg.encoder.batch_size
    for split in cfg.data.splits:
        path = os.path.join(cfg.paths.transitions, f"{split}.jsonl")
        if not os.path.exists(path):
            print(f"skip {split}: {path} missing")
            continue
        frames = collections.defaultdict(set)
        for t in read_jsonl(path):
            frames[t["traj"]].update([t["frame_t"], t["frame_tp1"]])
        missing = done = 0
        for i, (traj, names) in enumerate(sorted(frames.items())):
            out = traj_file(cfg.paths.latents, split, traj)
            if os.path.exists(out):
                continue
            names = sorted(names)
            paths = [find_image(cfg.paths.images_root, split, traj, n) for n in names]
            if any(p is None for p in paths):
                missing += 1
                continue
            latents = {}
            for j in range(0, len(names), bs):
                ims = [Image.open(p).convert("RGB") for p in paths[j:j + bs]]
                z = enc(ims).half().cpu()
                latents.update({n: z[k].clone() for k, n in enumerate(names[j:j + bs])})
            os.makedirs(os.path.dirname(out), exist_ok=True)
            torch.save(latents, out)
            done += 1
            if (i + 1) % 100 == 0:
                print(f"  [{split}] {i + 1}/{len(frames)}")
        print(f"[{split}] encoded {done} trajectories, {missing} skipped (images not found)")


if __name__ == "__main__":
    main()
