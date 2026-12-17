"""Predictor (trained): (z_t, a_t, c_t) -> z_hat_{t+1}.

A ViT over the frozen patch tokens, conditioned two ways (both cheap):
  1. conditioning tokens (action token, delta token) prepended to the sequence
  2. adaLN-zero modulation of every block from the summed conditioning vector (DiT)

``cond_mode`` selects the model / baseline:
  "action"         DINO-WM-style latent-only baseline (no language)
  "action+delta"   ours: action + encoded text delta
  "delta"          ablation: language delta only, no action token
  "action+hidden"  ThinkJEPA-style baseline: action + LLM hidden state (no readable text)

The network predicts a residual: z_hat_{t+1} = z_t + f(z_t, a_t, c_t).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(int(d * mlp_ratio), d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, g1, b1, s2, g2, b2 = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.n1(x), s1, g1)
        x = x + b1.unsqueeze(1) * self.attn(h, h, h, need_weights=False)[0]
        h = modulate(self.n2(x), s2, g2)
        return x + b2.unsqueeze(1) * self.mlp(h)


class Predictor(nn.Module):
    MODES = ("action", "action+delta", "delta", "action+hidden")

    def __init__(self, latent_dim: int, n_patches: int, n_verbs: int, n_args: int, d_cond: int = 256,
                 cond_mode: str = "action+delta", d_model: int = 384, depth: int = 6, heads: int = 6,
                 mlp_ratio: float = 4.0, dropout: float = 0.0, hidden_dim: int | None = None):
        super().__init__()
        assert cond_mode in self.MODES, cond_mode
        self.cond_mode = cond_mode
        self.use_action = "action" in cond_mode
        self.use_delta = cond_mode in ("action+delta", "delta")
        self.use_hidden = cond_mode == "action+hidden"

        self.inp = nn.Linear(latent_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.verb_emb = nn.Embedding(n_verbs, d_model)
        self.arg_emb = nn.Embedding(n_args, d_model, padding_idx=0)
        self.delta_proj = nn.Linear(d_cond, d_model)
        if self.use_hidden:
            assert hidden_dim, "action+hidden needs hidden_dim (LLM hidden size)"
            self.hidden_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, d_model))
        self.type_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)  # [action, language] token types
        self.blocks = nn.ModuleList(Block(d_model, heads, mlp_ratio, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)  # starts as the identity / copy baseline

    def cond_tokens(self, verb, args, c_delta=None, hidden=None):
        toks = []
        if self.use_action:
            a = self.verb_emb(verb) + (self.arg_emb(args).sum(1) / (args > 0).sum(1, keepdim=True).clamp(min=1))
            toks.append(a + self.type_emb[0])
        if self.use_delta:
            toks.append(self.delta_proj(c_delta) + self.type_emb[1])
        if self.use_hidden:
            toks.append(self.hidden_proj(hidden) + self.type_emb[1])
        return torch.stack(toks, 1)  # B, n_cond, d

    def forward(self, z_t, verb, args, c_delta=None, hidden=None):
        ct = self.cond_tokens(verb, args, c_delta, hidden)
        x = self.inp(z_t) + self.pos
        x = torch.cat([ct, x], 1)
        c = ct.sum(1)
        for blk in self.blocks:
            x = blk(x, c)
        x = self.norm(x[:, ct.shape[1]:])
        return z_t + self.out(x)
