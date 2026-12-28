"""Two follow-up experiments, same 1.5M-token budget as run_experiments.py.

1. Dropout: does regularisation stop the medium model from memorising repeated data?
2. Variety: is the damage from repetition itself, or from a small slice holding fewer plays?
   The "spread" slice has the same size as the "contiguous" slice, but is built from
   2,000-character pieces taken evenly from across the whole training text.

Results go to results/ablations.jsonl. Finished runs are skipped.
"""
import json

import torch

from lm import ModelConfig, train
from run_experiments import BATCH, BUDGET, CONTEXT, MODELS, ROOT, SEEDS, STEPS, fixed_val_windows, load

PIECE = 2_000


def spread_slice(pool: torch.Tensor, size: int) -> torch.Tensor:
    """`size` characters made of PIECE-long pieces spaced evenly across `pool`."""
    n = size // PIECE
    starts = torch.linspace(0, len(pool) - PIECE, n).long()
    return torch.cat([pool[s:s + PIECE] for s in starts])


def plans():
    for unique in (96_000, 24_000):
        for dropout in (0.1, 0.3):
            yield {"experiment": "dropout", "model": "medium", "unique_chars": unique, "dropout": dropout, "slice": "contiguous"}
    for unique in (384_000, 96_000):
        yield {"experiment": "variety", "model": "small", "unique_chars": unique, "dropout": 0.0, "slice": "spread"}


def main():
    torch.set_num_threads(2)
    pool, val, vocab = load()
    val_windows = fixed_val_windows(val)
    out = ROOT / "results" / "ablations.jsonl"
    done = set()
    if out.exists():
        done = {json.dumps({k: r[k] for k in ("experiment", "model", "unique_chars", "dropout", "slice", "seed")}, sort_keys=True)
                for r in map(json.loads, out.read_text().splitlines())}
    for plan in plans():
        for seed in SEEDS:
            key = json.dumps({**plan, "seed": seed}, sort_keys=True)
            if key in done:
                continue
            u = plan["unique_chars"]
            data = spread_slice(pool[:-1], u) if plan["slice"] == "spread" else pool[:u]
            assert len(data) == u
            cfg = ModelConfig(vocab=vocab, context=CONTEXT, dropout=plan["dropout"], **MODELS[plan["model"]])
            result = train(data, val_windows, cfg, steps=STEPS, batch=BATCH, seed=seed)
            row = {**plan, "seed": seed, "budget_tokens": BUDGET, "epochs": round(BUDGET / u, 1), **result}
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(plan, seed, result["curve"][-1], min(p["val_loss"] for p in result["curve"]), result["seconds"], flush=True)


if __name__ == "__main__":
    main()
