"""
Dataset formatting for QLoRA supervised fine-tuning.

Each example is a chat: [system, user(context + question), assistant(JSON answer)].
We render it with the model's own chat template and train ONLY on the assistant tokens:
the labels of the system/user tokens are set to -100 so the loss ignores them
("completion-only" loss).  The model therefore learns to *produce* the cited JSON,
not to reproduce the context.
"""
from __future__ import annotations

import json

IGNORE = -100


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_example(ex: dict, tok, max_len: int = 2048) -> dict:
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = prompt + msgs[-1]["content"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [IGNORE] * len(p_ids) + f_ids[len(p_ids):]
    if len(f_ids) > max_len:
        # Keep the answer intact; cut the context from the left side of the prompt instead.
        cut = len(f_ids) - max_len
        f_ids, labels = f_ids[cut:], labels[cut:]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


class CompletionCollator:
    """Right-pads input_ids/attention_mask/labels to the longest sequence in the batch."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch

        T = max(len(f["input_ids"]) for f in feats)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in feats:
            n = T - len(f["input_ids"])
            out["input_ids"].append(f["input_ids"] + [self.pad_id] * n)
            out["attention_mask"].append(f["attention_mask"] + [0] * n)
            out["labels"].append(f["labels"] + [IGNORE] * n)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def trainable_report(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total}
