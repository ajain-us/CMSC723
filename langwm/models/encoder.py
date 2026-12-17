"""Encoder (frozen): image frame o_t -> patch latent z_t  (N patches x D)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrozenEncoder(nn.Module):
    """Wraps DINOv2 (as in DINO-WM). Returns patch tokens without the CLS token.

    ``tiny=True`` builds a small randomly initialised DINOv2 so the pipeline can be
    smoke-tested offline; never use it for real experiments.
    """

    def __init__(self, name: str = "facebook/dinov2-small", image_size: int = 224, tiny: bool = False):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if tiny:
            cfg = Dinov2Config(image_size=image_size, patch_size=8, hidden_size=48, num_hidden_layers=2,
                               num_attention_heads=2, mlp_ratio=2)
            torch.manual_seed(0)
            self.model = Dinov2Model(cfg)
        else:
            self.model = Dinov2Model.from_pretrained(name)
        self.model.eval().requires_grad_(False)
        self.image_size = image_size
        self.patch_size = self.model.config.patch_size
        self.dim = self.model.config.hidden_size
        self.n_patches = (image_size // self.patch_size) ** 2
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, images) -> torch.Tensor:
        """images: list of PIL images / HxWx3 uint8 arrays, or a float tensor Bx3xHxW in [0,1]."""
        if not torch.is_tensor(images):
            images = torch.stack([torch.from_numpy(np.array(im.convert("RGB") if hasattr(im, "convert") else im))
                                  for im in images]).permute(0, 3, 1, 2).float() / 255.0
        images = images.to(self.mean.device)
        images = F.interpolate(images, size=(self.image_size, self.image_size), mode="bilinear",
                               align_corners=False, antialias=True)
        return (images - self.mean) / self.std

    @torch.no_grad()
    def forward(self, images) -> torch.Tensor:
        x = self.preprocess(images)
        h = self.model(pixel_values=x).last_hidden_state  # B, 1+N, D
        return h[:, 1:, :]
