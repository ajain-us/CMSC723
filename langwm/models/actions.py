"""Action token a_t: ALFRED discrete action (verb + up to 2 object-class args)."""
from __future__ import annotations

import json

import torch


class ActionVocab:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, verbs: list[str], args: list[str]):
        self.verbs = [self.UNK] + sorted(set(verbs) - {self.UNK})
        self.args = [self.PAD, self.UNK] + sorted(set(args) - {self.PAD, self.UNK})
        self.v2i = {v: i for i, v in enumerate(self.verbs)}
        self.a2i = {a: i for i, a in enumerate(self.args)}

    @classmethod
    def build(cls, transitions) -> "ActionVocab":
        verbs, args = set(), set()
        for t in transitions:
            verbs.add(t["action"])
            args.update(t["action_args"])
        return cls(sorted(verbs), sorted(args))

    def encode(self, verb: str, args: list[str], max_args: int = 2) -> tuple[int, list[int]]:
        a = [self.a2i.get(x, 1) for x in args[:max_args]]
        return self.v2i.get(verb, 0), a + [0] * (max_args - len(a))

    def encode_batch(self, verbs, argss) -> tuple[torch.Tensor, torch.Tensor]:
        enc = [self.encode(v, a) for v, a in zip(verbs, argss)]
        return torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc])

    def save(self, path):
        json.dump({"verbs": self.verbs, "args": self.args}, open(path, "w"))

    @classmethod
    def load(cls, path) -> "ActionVocab":
        d = json.load(open(path))
        return cls(d["verbs"], d["args"])
