"""Tokenizer abstraction so every text component works with either a real
Hugging Face tokenizer or a tiny offline word-level vocabulary (smoke tests)."""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Iterable

_TOK = re.compile(r"[a-z]+|\d+|[^\sa-z\d]", re.I)


class TextCodec:
    vocab_size: int
    pad_id: int
    eos_id: int
    bos_id: int | None = None

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: Iterable[int]) -> str:
        raise NotImplementedError


class WordCodec(TextCodec):
    """Word-level codec built from a corpus. Fully offline."""

    SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>"]

    def __init__(self, vocab: list[str]):
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id, self.eos_id, self.bos_id, self.unk_id = 0, 1, 2, 3
        self.vocab_size = len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 1) -> "WordCodec":
        c = Counter(t for s in texts for t in _TOK.findall(s.lower()))
        words = sorted(w for w, n in c.items() if n >= min_count)
        return cls(cls.SPECIALS + words)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in _TOK.findall(text.lower())]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i])
        s = " ".join(out)
        s = re.sub(r" ([.,])", r"\1", s)
        # restore sentence capitalisation for template parsing
        return re.sub(r"(^|[.] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)

    def save(self, path: str):
        json.dump(self.itos, open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "WordCodec":
        return cls(json.load(open(path)))


class HFCodec(TextCodec):
    def __init__(self, name_or_tok):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name_or_tok) if isinstance(name_or_tok, str) else name_or_tok
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = self.tok.pad_token_id
        self.eos_id = self.tok.eos_token_id
        self.vocab_size = len(self.tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: Iterable[int]) -> str:
        ids = list(ids)
        if self.eos_id in ids:
            ids = ids[: ids.index(self.eos_id)]
        return self.tok.decode(ids, skip_special_tokens=True).strip()
