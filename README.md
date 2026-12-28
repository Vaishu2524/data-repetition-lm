# Data Repetition in Small Language Models

When there is not enough fresh text, is it better to repeat the data you have, and does model size change the answer? I trained 16 small character-level GPT models from scratch in PyTorch, all on **the same budget of 1.5M training tokens**, and changed only two things: how many times the data was repeated (1.5 to 64 epochs) and model size (0.8M or 3.2M parameters).

![tests](https://github.com/Vaishu2524/data-repetition-lm/actions/workflows/ci.yml/badge.svg)

## What I found

![Held-out loss against repetition](results/loss_vs_repetition.png)

1. **The bigger model wins on fresh data and loses on repeated data.** At 1.5 epochs the 3.2M model has a lower held-out loss than the 0.8M model (1.714 vs 1.769). At 4 epochs they are equal (1.969 vs 1.979). At 16 epochs the bigger model is worse (2.296 vs 2.209), and at 64 epochs much worse (4.509 vs 3.726). With little unique data, extra parameters go into memorising it.
2. **At 64 epochs the models memorise.** Training loss falls to 0.18 while held-out loss rises from 2.42 to 4.52. The best checkpoint comes at step 250 of 1,500.
3. **Early stopping saves most of the damage, but not the missing data.** With the best checkpoint, the 64-epoch medium model reaches 2.449 instead of 4.509. That is still far behind the 1.714 it reaches with 1.5 epochs: no stopping rule makes up for text the model never saw.
4. **Here even 4 epochs cost something.** At much larger scale, [Muennighoff et al. (2023)](https://arxiv.org/abs/2305.16264) found that up to about 4 epochs of repeated data is almost as good as new data. In my runs 4 epochs raised held-out loss by about 0.21 to 0.25. The checkpoint was still improving at the end, so this is not memorisation. My guess is that the smaller slices simply cover fewer plays and characters (see Limits).

![Medium model curves](results/val_curves_medium.png)

All numbers are in [results/results.md](results/results.md), and every run's full curve is in `results/runs.jsonl`.

## Setup

| | |
| --- | --- |
| Data | Tiny Shakespeare, 1.1M characters. The last 100K characters are held out and never trained on |
| Unique training data | The first 1,000K, 384K, 96K or 24K characters, so each condition repeats them 1.5, 4, 16 or 64 times |
| Budget | 1,500 steps × 16 sequences × 64 characters = 1,536,000 tokens for every run |
| Models | Decoder-only transformer written from scratch: 4 layers, width 128 (0.82M params) or 256 (3.21M params) |
| Training | AdamW, learning rate 3e-3 with warm-up and cosine decay, weight decay 0.1, 2 seeds per setting |
| Compute | A 2-core laptop CPU. Small runs take about 70 s, medium about 200 s |

## Run it

```bash
pip install -r requirements.txt
python run_experiments.py   # 16 runs, about 40 minutes on 2 CPU cores; skips runs already done
python analyze.py           # results/results.md and the charts
python -m pytest -q         # 5 tests, about 30 seconds
```

## Limits and next steps

- **Repetition and variety are mixed together.** A smaller slice is repeated more, but it also holds fewer plays. A cleaner test would compare a fixed slice size taken from different parts of the corpus, or shuffle the corpus by scene first.
- **Tiny scale.** Character-level models with at most 3.2M parameters, 2 seeds, one corpus. The trend should be checked on word-level tokens and larger models.
- **No regularisation tuned for repetition.** Dropout is off. Raising it, or weight decay, may shrink the gap in the high-repetition runs, and that is the next experiment I would run.

## Data and references

- Tiny Shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), a public-domain text of about 40,000 lines of Shakespeare.
- Muennighoff et al. (2023), [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264).
