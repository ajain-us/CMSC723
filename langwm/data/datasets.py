"""Torch datasets over transitions.jsonl + cached encoder latents."""
from __future__ import annotations

import json
import os
from collections import OrderedDict

import torch
from torch.utils.data import Dataset


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def find_image(images_root: str, split: str, traj: str, frame: str) -> str | None:
    """Locate an ALFRED frame. traj_data lists .png but the full dataset ships .jpg,
    and ALFWorld's valid_train split lives under ALFRED's train/ folder."""
    stem = os.path.splitext(frame)[0]
    for s in dict.fromkeys([split, "train", "valid_seen", "valid_unseen"]):
        for ext in (".jpg", ".png"):
            p = os.path.join(images_root, s, traj, "raw_images", stem + ext)
            if os.path.exists(p):
                return p
    return None


def traj_file(latent_root: str, split: str, traj: str) -> str:
    return os.path.join(latent_root, split, traj.replace("/", "__") + ".pt")


class LatentStore:
    """Per-trajectory latent files ``{frame_name: fp16 tensor [N, D]}`` with a small LRU cache."""

    def __init__(self, root: str, cache_size: int = 256):
        self.root, self.cache_size = root, cache_size
        self._cache: OrderedDict[str, dict] = OrderedDict()

    def get(self, split: str, traj: str, frame: str) -> torch.Tensor:
        path = traj_file(self.root, split, traj)
        if path not in self._cache:
            self._cache[path] = torch.load(path, map_location="cpu")
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        self._cache.move_to_end(path)
        return self._cache[path][frame].float()

    def has(self, split: str, traj: str) -> bool:
        return os.path.exists(traj_file(self.root, split, traj))


class TransitionDataset(Dataset):
    """Items for the Predictor: (z_t, z_{t+1}, action, delta text [, hidden])."""

    def __init__(self, transitions: list[dict], store: LatentStore, deltas: dict[str, str] | None = None,
                 hidden: dict[str, torch.Tensor] | None = None):
        self.items = [t for t in transitions if store.has(t["split"], t["traj"])]
        self.store, self.deltas, self.hidden = store, deltas, hidden

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        t = self.items[i]
        item = {
            "id": t["id"], "action_type": t["action_type"], "verb": t["action"], "args": t["action_args"],
            "z_t": self.store.get(t["split"], t["traj"], t["frame_t"]),
            "z_tp1": self.store.get(t["split"], t["traj"], t["frame_tp1"]),
            "delta": self.deltas.get(t["id"], "") if self.deltas is not None else t["delta_text"],
            "state_text_tp1": t["state_text_tp1"],
        }
        if self.hidden is not None:
            item["hidden"] = self.hidden[t["id"]]
        return item


class FrameTextDataset(Dataset):
    """Items for the Describer: (z, local scene text). One item per unique frame."""

    def __init__(self, transitions: list[dict], store: LatentStore):
        seen, self.items = set(), []
        for t in transitions:
            if not store.has(t["split"], t["traj"]):
                continue
            for frame, text in ((t["frame_t"], t["state_text_t"]), (t["frame_tp1"], t["state_text_tp1"])):
                key = (t["split"], t["traj"], frame)
                if key not in seen:
                    seen.add(key)
                    self.items.append((*key, text))
        self.store = store

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        split, traj, frame, text = self.items[i]
        return {"key": f"{split}|{traj}|{frame}", "z": self.store.get(split, traj, frame), "text": text}


def collate(batch: list[dict]) -> dict:
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        out[k] = torch.stack(vals) if torch.is_tensor(vals[0]) else vals
    return out
