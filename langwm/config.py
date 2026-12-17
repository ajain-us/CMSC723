"""Tiny YAML config loader with ``key.sub=value`` command-line overrides."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml


class Cfg(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _wrap(d: dict) -> Cfg:
    return Cfg({k: _wrap(v) if isinstance(v, dict) else v for k, v in d.items()})


def load_config(path: str, overrides: list[str] | None = None) -> Cfg:
    """Load ``path``; a top-level ``base:`` key names another YAML to inherit from."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _merge(dict(load_config(base_path)), cfg)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    for k, v in list((cfg.get("paths") or {}).items()):
        if isinstance(v, str):
            cfg["paths"][k] = os.path.expanduser(v)
    return _wrap(cfg)


def to_plain(cfg) -> dict:
    """Plain-dict copy (safe for torch.save / json)."""
    import json

    return json.loads(json.dumps(cfg))
