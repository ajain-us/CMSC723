"""Describer (trained): latent z_t -> natural-language scene description s_t.

Architecture (BLIP-2 / LLaVA style, kept small):
    patch latents (N x D) --Resampler--> K query tokens --Linear--> LM embedding space
    then a causal LM continues from that soft prefix and writes the description.

Trained with teacher forcing against ALFWorld text (``state_text_t``).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..text_codec import TextCodec


class Resampler(nn.Module):
    """K learnable queries cross-attending to the patch latents (Perceiver-style)."""

    def __init__(self, latent_dim: int, d_model: int, n_queries: int = 32, layers: int = 2, heads: int = 8):
        super().__init__()
        self.inp = nn.Linear(latent_dim, d_model)
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, batch_first=True, norm_first=True,
                                           dropout=0.0)
        self.blocks = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mem = self.inp(z)
        q = self.queries.unsqueeze(0).expand(z.shape[0], -1, -1)
        return self.norm(self.blocks(q, mem))


def build_lm(name: str, tiny: bool, vocab_size: int | None = None, train_mode: str = "lora", lora_r: int = 16,
             eos_id: int | None = None):
    """Return a causal LM. ``train_mode`` in {lora, full, frozen}."""
    from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

    if tiny:
        lm = GPT2LMHeadModel(GPT2Config(vocab_size=vocab_size, n_embd=64, n_layer=2, n_head=2, n_positions=512,
                                          bos_token_id=eos_id, eos_token_id=eos_id, pad_token_id=eos_id))
        return lm
    # fp32 master weights (small LM); the training loop uses bf16 autocast on GPU
    lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    if train_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lm = get_peft_model(lm, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                           target_modules="all-linear", task_type="CAUSAL_LM"))
    elif train_mode == "frozen":
        lm.requires_grad_(False)
    return lm


class Describer(nn.Module):
    def __init__(self, latent_dim: int, lm: nn.Module, codec: TextCodec, n_queries: int = 32,
                 resampler_layers: int = 2, max_text_len: int = 128):
        super().__init__()
        self.lm, self.codec, self.max_text_len = lm, codec, max_text_len
        d_lm = lm.get_input_embeddings().embedding_dim
        heads = 8 if d_lm % 8 == 0 else 2
        self.resampler = Resampler(latent_dim, d_lm, n_queries, resampler_layers, heads)
        self.proj = nn.Linear(d_lm, d_lm)

    def prefix(self, z: torch.Tensor) -> torch.Tensor:
        emb = self.lm.get_input_embeddings()
        return self.proj(self.resampler(z.float())).to(emb.weight.dtype)

    def _tokenize(self, texts: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
        ids = [self.codec.encode(t)[: self.max_text_len - 1] + [self.codec.eos_id] for t in texts]
        L = max(map(len, ids))
        out = torch.full((len(ids), L), self.codec.pad_id, dtype=torch.long)
        mask = torch.zeros(len(ids), L, dtype=torch.long)
        for i, s in enumerate(ids):
            out[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return out.to(device), mask.to(device)

    def forward(self, z: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """Returns the teacher-forced cross-entropy loss."""
        pre = self.prefix(z)
        ids, mask = self._tokenize(texts, z.device)
        tok = self.lm.get_input_embeddings()(ids)
        inputs = torch.cat([pre, tok], dim=1)
        attn = torch.cat([torch.ones(pre.shape[:2], dtype=torch.long, device=z.device), mask], dim=1)
        labels = torch.cat([torch.full(pre.shape[:2], -100, dtype=torch.long, device=z.device),
                            ids.masked_fill(mask == 0, -100)], dim=1)
        return self.lm(inputs_embeds=inputs, attention_mask=attn, labels=labels).loss

    @torch.no_grad()
    def generate(self, z: torch.Tensor, max_new_tokens: int | None = None) -> list[str]:
        """Greedy decoding with a KV cache (works for any HF causal LM)."""
        max_new_tokens = max_new_tokens or self.max_text_len
        emb = self.lm.get_input_embeddings()
        inputs = self.prefix(z)
        B = z.shape[0]
        past, out = None, []
        done = torch.zeros(B, dtype=torch.bool, device=z.device)
        # newer transformers renamed past_key_values -> cache
        import inspect

        fwd = getattr(self.lm, "get_base_model", lambda: self.lm)().forward
        cache_kw = "cache" if "cache" in inspect.signature(fwd).parameters else "past_key_values"
        for _ in range(max_new_tokens):
            res = self.lm(inputs_embeds=inputs, use_cache=True, **{cache_kw: past})
            past = getattr(res, "cache", None) or res.past_key_values
            nxt = res.logits[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, self.codec.eos_id)
            out.append(nxt)
            done |= nxt == self.codec.eos_id
            if done.all():
                break
            inputs = emb(nxt).unsqueeze(1)
        ids = torch.stack(out, 1).tolist()
        return [self.codec.decode(s) for s in ids]
