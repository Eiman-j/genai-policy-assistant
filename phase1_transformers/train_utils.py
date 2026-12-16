"""Shared training loop + loss-curve plotting for the three Phase-1 models."""
from __future__ import annotations

import math
import time

import torch


def batches(data, batch_size, shuffle=True, seed=0):
    idx = list(range(len(data)))
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(data), generator=g).tolist()
    for i in range(0, len(idx), batch_size):
        yield [data[j] for j in idx[i: i + batch_size]]


def train(model, train_data, val_data, collate, step_loss, epochs=10, batch_size=32, lr=3e-4,
          weight_decay=0.01, device="cpu", grad_clip=1.0, log=print):
    """Generic loop.

    collate(list_of_examples) -> batch tensors (any structure)
    step_loss(model, batch)   -> scalar loss tensor
    Returns history = {"epoch": [...], "train_loss": [...], "val_loss": [...]}.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(train_data) / batch_size)
    # Linear warm-up (5% of steps) then cosine decay.
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    hist = {"epoch": [], "train_loss": [], "val_loss": []}
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in batches(train_data, batch_size, seed=ep):
            loss = step_loss(model, _to(collate(b), device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        val = evaluate(model, val_data, collate, step_loss, batch_size, device)
        hist["epoch"].append(ep)
        hist["train_loss"].append(tot / max(n, 1))
        hist["val_loss"].append(val)
        log(f"epoch {ep:2d} | train {tot / max(n, 1):.4f} | val {val:.4f} | {time.time() - t0:.1f}s")
    return hist


@torch.no_grad()
def evaluate(model, data, collate, step_loss, batch_size=64, device="cpu"):
    model.eval()
    tot, n = 0.0, 0
    for b in batches(data, batch_size, shuffle=False):
        tot += step_loss(model, _to(collate(b), device)).item()
        n += 1
    return tot / max(n, 1)


def _to(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to(b, device) for b in batch)
    return batch


def plot_losses(hist, title, path=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(hist["epoch"], hist["train_loss"], marker="o", label="train")
    ax.plot(hist["epoch"], hist["val_loss"], marker="s", label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
