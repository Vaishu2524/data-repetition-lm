"""A small character-level GPT and one training run. Plain PyTorch, runs on a laptop CPU."""
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab: int
    context: int = 64
    layers: int = 4
    width: int = 128
    heads: int = 4
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attn = nn.Linear(c.width, 3 * c.width)
        self.proj = nn.Linear(c.width, c.width)
        self.mlp = nn.Sequential(nn.Linear(c.width, 4 * c.width), nn.GELU(), nn.Linear(4 * c.width, c.width))
        self.heads, self.drop = c.heads, nn.Dropout(c.dropout)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.attn(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.tok, self.pos = nn.Embedding(c.vocab, c.width), nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.ln, self.head = nn.LayerNorm(c.width), nn.Linear(c.width, c.vocab)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    def params(self):
        return sum(p.numel() for p in self.parameters())


def batches(data: torch.Tensor, context: int, batch: int, gen: torch.Generator):
    """Random windows from `data`, forever. Each window gives inputs and next-character targets."""
    while True:
        i = torch.randint(0, len(data) - context - 1, (batch,), generator=gen)
        x = torch.stack([data[j:j + context] for j in i])
        y = torch.stack([data[j + 1:j + context + 1] for j in i])
        yield x, y


@torch.no_grad()
def evaluate(model, val_windows):
    model.eval()
    losses = [model(x, y)[1].item() for x, y in val_windows]
    model.train()
    return sum(losses) / len(losses)


def train(train_data, val_windows, cfg: ModelConfig, steps: int, batch: int, seed: int,
          lr: float = 3e-3, eval_every: int = 250):
    """Train for a fixed number of steps; return the validation curve."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    gen = torch.Generator().manual_seed(seed)
    stream, curve, t0 = batches(train_data, cfg.context, batch, gen), [], time.time()
    for step in range(1, steps + 1):
        x, y = next(stream)
        loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            curve.append({"step": step, "train_loss": round(loss.item(), 4),
                          "val_loss": round(evaluate(model, val_windows), 4)})
    return {"params": model.params(), "seconds": round(time.time() - t0, 1), "curve": curve}
