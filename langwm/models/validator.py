"""Validator (no training): score a predicted latent z_hat_{t+1} against z_{t+1}.

Following Berg et al. (2025), we score in latent space instead of decoding to
pixels. Metrics (all per transition, aggregated by the caller):

  mse          mean squared error over patches and channels (lower is better)
  cos          mean per-patch cosine similarity (higher is better)
  gain_mse     1 - mean mse(pred) / mean mse(copy), where copy = z_t. >0 means
               the model beats "nothing changes". This matters: many transitions
               change only a small part of the frame, so raw MSE flatters
               everyone. (Computed as a ratio of means when aggregating, since
               per-transition ratios blow up when the frame does not change.)
  rank / r@1   retrieval: is the true z_{t+1} the nearest candidate to z_hat
               among all next-latents in the batch / pool? (lower rank is better)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Validator:
    @staticmethod
    @torch.no_grad()
    def score(z_hat: torch.Tensor, z_next: torch.Tensor, z_t: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z_hat, z_next = z_hat.float(), z_next.float()
        mse = ((z_hat - z_next) ** 2).mean(dim=(1, 2))
        cos = F.cosine_similarity(z_hat, z_next, dim=-1).mean(1)
        out = {"mse": mse, "cos": cos}
        if z_t is not None:
            copy = ((z_t.float() - z_next) ** 2).mean(dim=(1, 2))
            out["copy_mse"] = copy
            out["gain_mse"] = 1 - mse / copy.clamp(min=1e-8)
        # retrieval among the batch
        a = F.normalize(z_hat.flatten(1), dim=-1)
        b = F.normalize(z_next.flatten(1), dim=-1)
        sim = a @ b.T
        true = sim.diag().unsqueeze(1)
        rank = (sim > true).sum(1).float()
        out["rank"] = rank
        out["r@1"] = (rank == 0).float()
        return out

    @staticmethod
    def aggregate(rows: list[dict[str, float]], keys=("mse", "cos", "copy_mse", "rank", "r@1")) -> dict:
        res = {}
        for k in keys:
            vals = [r[k] for r in rows if k in r]
            if vals:
                res[k] = sum(vals) / len(vals)
        if "copy_mse" in res:
            res["gain_mse"] = 1 - res["mse"] / max(res["copy_mse"], 1e-12)
        res["n"] = len(rows)
        return res
