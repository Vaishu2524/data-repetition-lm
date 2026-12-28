# Data Repetition in Small Language Models

When there is not enough fresh text, is it better to repeat the data you have, and does model size change the answer? I trained **28 small character-level GPT models** from scratch in PyTorch, all on **the same budget of 1.5M training tokens**. The main grid changes only how many times the data is repeated (1.5 to 64 epochs) and model size (0.8M or 3.2M parameters). Two follow-up experiments test dropout and data variety.

**Report:** [report/report.pdf](report/report.pdf) (5 pages, with method, results and limits).

![tests](https://github.com/Vaishu2524/data-repetition-lm/actions/workflows/ci.yml/badge.svg)

## What I found

![Held-out loss against repetition](results/loss_vs_repetition.png)

1. **The bigger model wins on fresh data and loses on repeated data.** At 1.5 epochs the 3.2M model has a lower held-out loss than the 0.8M model (1.714 vs 1.769). At 4 epochs they are equal (1.969 vs 1.979). At 16 epochs the bigger model is worse (2.296 vs 2.209), and at 64 epochs much worse (4.509 vs 3.726). With little unique data, extra parameters go into memorising it.
2. **Most of the apparent cost of repetition was lack of variety.** In the main grid a smaller slice is also a narrower one: the first 384K characters hold fewer plays than the first 1M. When the same number of characters is taken in 2,000-character pieces spread across the whole corpus, 4 epochs reach a held-out loss of **1.750**, as good as 1.5 epochs of 1M characters (1.769). That matches what [Muennighoff et al. (2023)](https://arxiv.org/abs/2305.16264) found at far larger scale. At 16 epochs, spreading the slice removes 78% of the gap (2.209 to 1.865), so some real cost of repetition remains.
3. **At 64 epochs the models memorise.** Training loss falls to 0.18 while held-out loss rises from 2.42 to 4.52. The best checkpoint comes at step 250 of 1,500.
4. **Dropout delays memorisation but does not add information.** For the 3.2M model at 64 epochs, dropout 0.3 cuts the final held-out loss from 4.509 to 3.315, but the best checkpoint stays the same (2.461 vs 2.449). Dropout and early stopping reach the same floor, and neither beats fresh data.

![Variety experiment](results/variety.png)

![Medium model curves](results/val_curves_medium.png)

All numbers are in [results/results.md](results/results.md). Every run's full curve is in `results/runs.jsonl` and `results/ablations.jsonl`.

## Setup

| | |
| --- | --- |
| Data | Tiny Shakespeare, 1.1M characters. The last 100K characters are held out and never trained on |
| Unique training data | The first 1,000K, 384K, 96K or 24K characters, so each condition repeats them 1.5, 4, 16 or 64 times |
| Budget | 1,500 steps × 16 sequences × 64 characters = 1,536,000 tokens for every run |
| Models | Decoder-only transformer written from scratch: 4 layers, width 128 (0.82M params) or 256 (3.21M params) |
| Training | AdamW, learning rate 3e-3 with warm-up and cosine decay, weight decay 0.1, 2 seeds per setting |
| Follow-ups | Dropout 0.1 and 0.3 for the 3.2M model at 16 and 64 epochs; a "spread" slice of 384K or 96K characters for the 0.8M model |
| Compute | A 2-core laptop CPU. Small runs take about 70 s, medium about 200 s |

## Run it

```bash
pip install -r requirements.txt
python run_experiments.py   # main grid: 16 runs, about 40 minutes on 2 CPU cores; skips runs already done
python run_ablations.py     # follow-ups: 12 runs, about 40 minutes
python analyze.py           # results/results.md and the charts
python -m pytest -q         # 5 tests, about 30 seconds
```

## Limits and next steps

- **Tiny scale.** Character-level models with at most 3.2M parameters, 2 seeds, one corpus. The trends should be checked on word-level tokens and larger models.
- **The spread slice is not a perfect control.** Its 2,000-character pieces join at seams, and about 1 in 31 training windows crosses one. The held-out text is the end of the file, so pieces from late in the corpus may also sit closer to it in style.
- **Next experiment:** fix the variety and change only the number of repeats, by spreading every slice size the same way, and test a larger model where the 4-epoch result of Muennighoff et al. should hold most clearly.

## Data and references

- Tiny Shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), a public-domain text of about 40,000 lines of Shakespeare.
- Muennighoff et al. (2023), [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264).
