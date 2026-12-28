"""Run every (model size, unique data, seed) combination. Same token budget for all.

Results go to results/runs.jsonl, one line per run. Finished runs are skipped, so the
script can be stopped and started again.
"""
import json
import pathlib

import torch

from lm import ModelConfig, batches, train

ROOT = pathlib.Path(__file__).parent
STEPS, BATCH, CONTEXT = 1500, 16, 64          # 1,536,000 training tokens per run
BUDGET = STEPS * BATCH * CONTEXT
VAL_CHARS = 100_000                           # last 100K characters, never trained on
UNIQUE = [1_000_000, 384_000, 96_000, 24_000] # about 1.5, 4, 16 and 64 epochs
MODELS = {"small": dict(layers=4, width=128), "medium": dict(layers=4, width=256)}
SEEDS = [0, 1]


def load():
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    chars = sorted(set(text))
    data = torch.tensor([chars.index(c) for c in text])
    return data[:-VAL_CHARS], data[-VAL_CHARS:], len(chars)


def fixed_val_windows(val, n_batches=10, batch=64):
    gen = torch.Generator().manual_seed(1234)
    stream = batches(val, CONTEXT, batch, gen)
    return [next(stream) for _ in range(n_batches)]


def main():
    torch.set_num_threads(2)
    pool, val, vocab = load()
    val_windows = fixed_val_windows(val)
    out = ROOT / "results" / "runs.jsonl"
    done = set()
    if out.exists():
        done = {(r["model"], r["unique_chars"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())}
    for model in MODELS:
        for unique in UNIQUE:
            for seed in SEEDS:
                if (model, unique, seed) in done:
                    continue
                # The same first `unique` characters for every seed and model: only repetition changes.
                result = train(pool[:unique], val_windows, ModelConfig(vocab=vocab, context=CONTEXT, **MODELS[model]),
                               steps=STEPS, batch=BATCH, seed=seed)
                row = {"model": model, "unique_chars": unique, "seed": seed, "budget_tokens": BUDGET,
                       "epochs": round(BUDGET / unique, 1), **result}
                with out.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                last = result["curve"][-1]
                print(f"{model:6} unique={unique:>9,} epochs={row['epochs']:>5} seed={seed} "
                      f"val={last['val_loss']:.3f} train={last['train_loss']:.3f} {result['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
