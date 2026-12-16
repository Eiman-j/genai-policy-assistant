"""
A small word-level tokenizer written from scratch (no HuggingFace tokenizers).

text --(lowercase, regex split)--> tokens --(vocab lookup)--> integer ids

Special tokens:
  <pad>=0  padding (ignored by attention via the padding mask and by the loss)
  <unk>=1  out-of-vocabulary word
  <bos>=2  start of a target sequence      <eos>=3 end of sequence
  <cls>=4  sentence summary token for the encoder classifier
"""
from __future__ import annotations

import json
import re
from collections import Counter

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<cls>"]
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\sa-z\d]")


class WordTokenizer:
    def __init__(self, itos: list[str] | None = None):
        self.itos = list(itos) if itos else list(SPECIALS)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # ids of special tokens
    pad_id, unk_id, bos_id, eos_id, cls_id = 0, 1, 2, 3, 4

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    @classmethod
    def train(cls, texts, max_vocab: int = 8000, min_freq: int = 2) -> "WordTokenizer":
        counts = Counter(tok for t in texts for tok in cls.tokenize(t))
        vocab = [w for w, c in counts.most_common(max_vocab) if c >= min_freq]
        return cls(SPECIALS + vocab)

    def encode(self, text: str, add_bos=False, add_eos=False, add_cls=False, max_len=None) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_cls:
            ids = [self.cls_id] + ids
        if max_len is not None:
            ids = ids[: max_len - (1 if add_eos else 0)]
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True) -> str:
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id and skip_special:
                break
            tok = self.itos[i] if i < len(self.itos) else "<unk>"
            if skip_special and tok in ("<pad>", "<bos>", "<cls>"):
                continue
            words.append(tok)
        text = " ".join(words)
        return re.sub(r" ([.,;:!?%)'])", r"\1", text).replace("( ", "(")

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


def pad_batch(seqs: list[list[int]], pad_id: int = 0, max_len: int | None = None):
    """Right-pad a list of id lists into a LongTensor (B, T)."""
    import torch

    T = max(len(s) for s in seqs) if max_len is None else max_len
    out = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:T]
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out
