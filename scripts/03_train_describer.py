#!/usr/bin/env python
"""Step 2a: train the Describer (z_t -> scene text) against ALFWorld text.

Validation reports teacher-forced loss and, on a subset, generated-text
fact-level F1 (generated text is parsed back to facts with the verbalizer
templates). With describer.dump=true the best checkpoint then writes a
description for every frame of every split, which the Reasoner can consume
(reasoner.state_source=describer).
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.build import build_describer, trainable_state_dict  # noqa: E402
from langwm.config import load_config, to_plain  # noqa: E402
from langwm.data.datasets import FrameTextDataset, LatentStore, collate, read_jsonl  # noqa: E402
from langwm.data.verbalize import parse_state_text, set_prf  # noqa: E402
from langwm.utils import Logger, get_device, seed_all  # noqa: E402


def text_f1(model, loader, device, max_batches):
    scores = []
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        preds = model.generate(b["z"].to(device))
        for p, g in zip(preds, b["text"]):
            scores.append(set_prf(parse_state_text(p), parse_state_text(g))["f1"])
    return sum(scores) / max(1, len(scores)), preds[:2], b["text"][:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dump_only", nargs="*", default=None, metavar="SPLIT",
                    help="skip training: load describer.pt and write descriptions for these splits")
    ap.add_argument("--gen_batch_size", type=int, default=None, help="batch size for the description dump")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_all(cfg.train.seed)
    device = get_device(cfg.train.device)
    d, out = cfg.describer, cfg.paths.describer_out
    os.makedirs(out, exist_ok=True)

    store = LatentStore(cfg.paths.latents)
    tr = read_jsonl(os.path.join(cfg.paths.transitions, f"{cfg.data.train_split}.jsonl"))
    va = read_jsonl(os.path.join(cfg.paths.transitions, f"{cfg.data.val_split}.jsonl"))
    train_ds, val_ds = FrameTextDataset(tr, store), FrameTextDataset(va, store)
    print(f"describer data: {len(train_ds)} train frames, {len(val_ds)} val frames")
    meta = json.load(open(os.path.join(cfg.paths.latents, "meta.json")))

    corpus = [t["state_text_t"] for t in tr] + [t["state_text_tp1"] for t in tr]
    model = build_describer(cfg, meta["dim"], corpus, out).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=d.lr, weight_decay=0.01)
    kw = dict(batch_size=d.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    total = d.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=d.lr, total_steps=max(1, total), pct_start=0.05)
    log = Logger(out, cfg, run_name="describer")
    use_amp = cfg.train.amp and device.type == "cuda"

    best, step = -1.0, 0
    for ep in range(0 if args.dump_only is not None else d.epochs):
        model.train()
        for b in train_dl:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(b["z"].to(device), b["text"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % cfg.train.log_every == 0:
                log.log(step, train_loss=loss.item(), lr=sched.get_last_lr()[0])
        model.eval()
        with torch.no_grad():
            vl = [model(b["z"].to(device), b["text"]).item() for b in val_dl]
        f1, pred, gold = text_f1(model, val_dl, device, d.eval_gen_batches)
        log.log(step, epoch=ep, val_loss=sum(vl) / max(1, len(vl)), val_fact_f1=f1)
        print(f"  pred: {pred[0]!r}\n  gold: {gold[0]!r}")
        if f1 > best:
            best = f1
            torch.save({"state_dict": trainable_state_dict(model), "cfg": to_plain(cfg)},
                       os.path.join(out, "describer.pt"))
    log.finish()

    if d.get("dump", True) or args.dump_only is not None:
        ck = torch.load(os.path.join(out, "describer.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        if args.gen_batch_size:
            kw["batch_size"] = args.gen_batch_size
        for split in args.dump_only or cfg.data.splits:
            p = os.path.join(cfg.paths.transitions, f"{split}.jsonl")
            if not os.path.exists(p):
                continue
            ds = FrameTextDataset(read_jsonl(p), store)
            with open(os.path.join(out, f"descriptions_{split}.jsonl"), "w") as f:
                for b in DataLoader(ds, shuffle=False, **kw):
                    for k, pred, gold in zip(b["key"], model.generate(b["z"].to(device)), b["text"]):
                        f.write(json.dumps({"key": k, "text": pred, "gold": gold}) + "\n")
            print(f"wrote descriptions for {split} ({len(ds)} frames)")


if __name__ == "__main__":
    main()
