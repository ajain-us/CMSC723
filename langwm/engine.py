"""Shared training / evaluation helpers for the Predictor + Delta encoder."""
from __future__ import annotations

import os

import torch

from .data.datasets import LatentStore, TransitionDataset, read_jsonl
from .models import Validator


def load_deltas(cfg, split: str) -> tuple[dict | None, dict | None]:
    """Return (delta text by id or None for gold, hidden by id or None)."""
    p = cfg.predictor
    deltas = hidden = None
    if p.delta_source == "reasoner":
        path = os.path.join(p.reasoner_run, f"{split}.jsonl")
        deltas = {r["id"]: r["delta_pred"] for r in read_jsonl(path)}
    elif p.delta_source == "none":
        deltas = {}
    if p.cond_mode == "action+hidden":
        hidden = torch.load(os.path.join(p.reasoner_run, f"hidden_{split}.pt"))
    return deltas, hidden


def make_dataset(cfg, split: str) -> TransitionDataset:
    trs = read_jsonl(os.path.join(cfg.paths.transitions, f"{split}.jsonl"))
    deltas, hidden = load_deltas(cfg, split)
    return TransitionDataset(trs, LatentStore(cfg.paths.latents), deltas, hidden)


def forward_batch(b, predictor, delta_enc, vocab, device):
    verb, args = vocab.encode_batch(b["verb"], b["args"])
    c = delta_enc(b["delta"]) if predictor.use_delta else None
    h = b["hidden"].to(device) if "hidden" in b else None
    z_hat = predictor(b["z_t"].to(device), verb.to(device), args.to(device), c, h)
    return z_hat


def loss_fn(z_hat, z_next, kind: str = "mse"):
    if kind == "mse":
        return torch.nn.functional.mse_loss(z_hat, z_next)
    if kind == "smooth_l1":
        return torch.nn.functional.smooth_l1_loss(z_hat, z_next)
    if kind == "mse+cos":
        cos = torch.nn.functional.cosine_similarity(z_hat, z_next, dim=-1).mean()
        return torch.nn.functional.mse_loss(z_hat, z_next) + (1 - cos)
    raise ValueError(kind)


@torch.no_grad()
def evaluate(predictor, delta_enc, vocab, loader, device, keep_preds: bool = False):
    """Returns per-transition metric rows (and optionally predicted latents)."""
    predictor.eval()
    delta_enc.eval()
    rows, preds = [], []
    for b in loader:
        z_next = b["z_tp1"].to(device)
        z_hat = forward_batch(b, predictor, delta_enc, vocab, device)
        s = Validator.score(z_hat, z_next, b["z_t"].to(device))
        for i in range(len(b["id"])):
            rows.append({"id": b["id"][i], "action_type": b["action_type"][i], "action": b["verb"][i],
                         **{k: v[i].item() for k, v in s.items()}})
        if keep_preds:
            preds.append(z_hat.cpu())
    return rows, (torch.cat(preds) if keep_preds else None)
