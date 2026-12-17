"""Construct pipeline components from a config (shared by all scripts)."""
from __future__ import annotations

import os

import torch

from .models import ActionVocab, DeltaEncoder, Describer, FrozenEncoder, Predictor, build_lm
from .text_codec import HFCodec, WordCodec


def build_encoder(cfg) -> FrozenEncoder:
    e = cfg.encoder
    return FrozenEncoder(e.name, e.image_size, e.get("tiny", False))


def build_describer(cfg, latent_dim: int, corpus: list[str] | None, out_dir: str) -> Describer:
    d = cfg.describer
    codec_path = os.path.join(out_dir, "codec.json")
    if d.get("tiny", False):
        codec = WordCodec.load(codec_path) if os.path.exists(codec_path) else WordCodec.build(corpus)
        os.makedirs(out_dir, exist_ok=True)
        codec.save(codec_path)
    else:
        codec = HFCodec(d.lm)
    lm = build_lm(d.lm, d.get("tiny", False), codec.vocab_size, d.lm_train, d.get("lora_r", 16), codec.eos_id)
    return Describer(latent_dim, lm, codec, d.n_queries, d.resampler_layers, d.max_text_len)


def build_delta_encoder(cfg, corpus: list[str] | None, out_dir: str) -> DeltaEncoder:
    de = cfg.delta_encoder
    codec = None
    if de.backend == "bow":
        codec_path = os.path.join(out_dir, "delta_codec.json")
        codec = WordCodec.load(codec_path) if os.path.exists(codec_path) else WordCodec.build(corpus)
        os.makedirs(out_dir, exist_ok=True)
        codec.save(codec_path)
    return DeltaEncoder(de.d_cond, de.backend, de.get("model"), de.get("finetune", False), codec)


def build_predictor(cfg, latent_dim: int, n_patches: int, vocab: ActionVocab,
                    hidden_dim: int | None = None) -> Predictor:
    p = cfg.predictor
    return Predictor(latent_dim, n_patches, len(vocab.verbs), len(vocab.args), cfg.delta_encoder.d_cond,
                     p.cond_mode, p.d_model, p.depth, p.heads, p.mlp_ratio, p.dropout, hidden_dim)


def trainable_state_dict(module: torch.nn.Module) -> dict:
    names = {n for n, p in module.named_parameters() if p.requires_grad}
    return {k: v for k, v in module.state_dict().items() if k in names}
