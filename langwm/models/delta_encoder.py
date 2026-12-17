"""Delta encoder (trained): delta text -> conditioning vector c_t.

    backend "hf"  : sentence encoder (default all-MiniLM-L6-v2), mean pooled,
                    frozen unless ``finetune=True``, then a trainable MLP.
    backend "bow" : trainable bag-of-words embedding (offline / smoke tests,
                    and a useful "is word order even needed?" ablation).

c_t is NOT projected into the encoder's latent space (see proposal): it is a
conditioning vector that the Predictor consumes.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..text_codec import TextCodec


class DeltaEncoder(nn.Module):
    def __init__(self, d_cond: int = 256, backend: str = "hf", model: str | None = None,
                 finetune: bool = False, codec: TextCodec | None = None, bow_dim: int = 128,
                 max_len: int = 96):
        super().__init__()
        self.backend, self.max_len = backend, max_len
        if backend == "hf":
            from transformers import AutoModel, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model)
            self.text_model = AutoModel.from_pretrained(model)
            self.text_model.requires_grad_(finetune)
            self.finetune = finetune
            d_in = self.text_model.config.hidden_size
        elif backend == "bow":
            assert codec is not None, "bow backend needs a codec"
            self.codec = codec
            self.bag = nn.EmbeddingBag(codec.vocab_size, bow_dim, mode="mean", padding_idx=codec.pad_id)
            d_in = bow_dim
        else:
            raise ValueError(backend)
        self.proj = nn.Sequential(nn.Linear(d_in, d_cond), nn.GELU(), nn.Linear(d_cond, d_cond),
                                  nn.LayerNorm(d_cond))
        # learned embedding used when the delta is empty (e.g. reasoner backend "none")
        self.empty = nn.Parameter(torch.zeros(d_cond))

    def _embed(self, texts: list[str], device) -> torch.Tensor:
        if self.backend == "hf":
            enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len,
                           return_tensors="pt").to(device)
            with torch.set_grad_enabled(self.finetune and self.training):
                h = self.text_model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        ids = [self.codec.encode(t)[: self.max_len] or [self.codec.pad_id] for t in texts]
        L = max(map(len, ids))
        x = torch.full((len(ids), L), self.codec.pad_id, dtype=torch.long)
        for i, s in enumerate(ids):
            x[i, : len(s)] = torch.tensor(s)
        return self.bag(x.to(device))

    def forward(self, texts: list[str]) -> torch.Tensor:
        device = self.proj[0].weight.device
        out = self.proj(self._embed([t or "." for t in texts], device))
        empty = torch.tensor([not t for t in texts], device=device).unsqueeze(-1)
        return torch.where(empty, self.empty.expand_as(out), out)
