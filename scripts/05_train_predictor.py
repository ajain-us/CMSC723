#!/usr/bin/env python
"""Step 3: train the Predictor (+ Delta encoder) on cached latents.

Pick the model with predictor.cond_mode and where its language comes from with
predictor.delta_source:

  ours, ground-truth deltas  : cond_mode=action+delta delta_source=gold
  ours, Reasoner deltas      : cond_mode=action+delta delta_source=reasoner predictor.reasoner_run=runs/reasoner/hf_describer
  DINO-WM-style baseline     : cond_mode=action
  ThinkJEPA-style baseline   : cond_mode=action+hidden predictor.reasoner_run=... (needs reasoner.save_hidden)
  language-only ablation     : cond_mode=delta

Each run goes to <paths.predictor_out>/<run_name>/ (run_name defaults to
"<cond_mode>_<delta_source>").
"""
import argparse
import json
import math
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langwm.build import build_delta_encoder, build_predictor  # noqa: E402
from langwm.config import load_config, to_plain  # noqa: E402
from langwm.data.datasets import collate, read_jsonl  # noqa: E402
from langwm.engine import evaluate, forward_batch, loss_fn, make_dataset  # noqa: E402
from langwm.models import ActionVocab, Validator  # noqa: E402
from langwm.utils import Logger, get_device, seed_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_all(cfg.train.seed)
    device = get_device(cfg.train.device)
    p = cfg.predictor
    run_name = p.get("run_name") or f"{p.cond_mode}_{p.delta_source}".replace("+", "-")
    out = os.path.join(cfg.paths.predictor_out, run_name)
    os.makedirs(out, exist_ok=True)

    train_trs = read_jsonl(os.path.join(cfg.paths.transitions, f"{cfg.data.train_split}.jsonl"))
    vocab = ActionVocab.build(train_trs)
    vocab.save(os.path.join(out, "actions.json"))
    train_ds, val_ds = make_dataset(cfg, cfg.data.train_split), make_dataset(cfg, cfg.data.val_split)
    print(f"predictor data: {len(train_ds)} train / {len(val_ds)} val transitions")
    meta = json.load(open(os.path.join(cfg.paths.latents, "meta.json")))
    hidden_dim = None
    if p.cond_mode == "action+hidden":
        hidden_dim = train_ds[0]["hidden"].shape[-1]

    corpus = [t["delta_text"] for t in train_trs]
    delta_enc = build_delta_encoder(cfg, corpus, out).to(device)
    pred = build_predictor(cfg, meta["dim"], meta["n_patches"], vocab, hidden_dim).to(device)
    params = [q for q in list(pred.parameters()) + list(delta_enc.parameters()) if q.requires_grad]
    print(f"[{run_name}] trainable params: {sum(q.numel() for q in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=p.lr, weight_decay=p.weight_decay)
    kw = dict(batch_size=p.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > p.batch_size, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    total = max(1, p.epochs * len(train_dl))
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    use_amp = cfg.train.amp and device.type == "cuda"
    log = Logger(out, cfg, run_name=f"predictor/{run_name}")

    best, step = float("inf"), 0
    for ep in range(p.epochs):
        pred.train()
        delta_enc.train()
        for b in train_dl:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                z_hat = forward_batch(b, pred, delta_enc, vocab, device)
                loss = loss_fn(z_hat.float(), b["z_tp1"].to(device), p.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % cfg.train.log_every == 0:
                log.log(step, train_loss=loss.item(), lr=sched.get_last_lr()[0])
        rows, _ = evaluate(pred, delta_enc, vocab, val_dl, device)
        agg = Validator.aggregate(rows)
        log.log(step, epoch=ep, **{f"val_{k}": v for k, v in agg.items() if k != "n"})
        if agg["mse"] < best:
            best = agg["mse"]
            torch.save({"predictor": pred.state_dict(), "delta_encoder": delta_enc.state_dict(),
                        "cfg": to_plain(cfg), "hidden_dim": hidden_dim, "epoch": ep, "val": agg},
                       os.path.join(out, "predictor.pt"))
    log.finish()
    print(f"best val mse {best:.5f} -> {out}/predictor.pt")


if __name__ == "__main__":
    main()
