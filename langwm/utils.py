from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Logger:
    """Prints, appends JSON lines to <out>/log.jsonl, and mirrors to W&B if enabled."""

    def __init__(self, out_dir: str, cfg=None, run_name: str | None = None):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "log.jsonl")
        self.wandb = None
        if cfg is not None and cfg.get("wandb", {}).get("enabled"):
            import wandb

            self.wandb = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.get("entity"),
                                    name=run_name, config=dict(cfg), dir=out_dir)
        self.t0 = time.time()

    def log(self, step: int, **metrics):
        rec = {"step": step, "time": round(time.time() - self.t0, 1), **metrics}
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
              flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.wandb:
            self.wandb.log(metrics, step=step)

    def finish(self):
        if self.wandb:
            self.wandb.finish()
