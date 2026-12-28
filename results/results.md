# Results

Written by `python analyze.py`. Mean of the seeds; ± is half the range.

| Model | Params | Unique chars | Epochs | Final held-out loss | Best held-out loss | Held-out minus train |
| --- | --- | --- | --- | --- | --- | --- |
| small | 0.82M | 1,000,000 | 1.5 | 1.769 ± 0.011 | 1.769 | +0.106 |
| small | 0.82M | 384,000 | 4 | 1.979 ± 0.020 | 1.979 | +0.478 |
| small | 0.82M | 96,000 | 16 | 2.209 ± 0.002 | 2.209 | +0.869 |
| small | 0.82M | 24,000 | 64 | 3.726 ± 0.027 | 2.467 | +3.317 |
| medium | 3.21M | 1,000,000 | 1.5 | 1.714 ± 0.004 | 1.714 | +0.142 |
| medium | 3.21M | 384,000 | 4 | 1.969 ± 0.009 | 1.969 | +0.553 |
| medium | 3.21M | 96,000 | 16 | 2.296 ± 0.009 | 2.250 | +1.111 |
| medium | 3.21M | 24,000 | 64 | 4.509 ± 0.014 | 2.449 | +4.326 |

## Follow-up experiments

Baseline = the same model and slice from the main grid (contiguous slice, no dropout).

| Experiment | Model | Epochs | Setting | Final held-out loss | Best | Baseline final | Baseline best |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dropout | medium | 64 | dropout 0.1 | 4.155 ± 0.006 | 2.453 | 4.509 | 2.449 |
| dropout | medium | 64 | dropout 0.3 | 3.315 ± 0.016 | 2.461 | 4.509 | 2.449 |
| dropout | medium | 16 | dropout 0.1 | 2.271 ± 0.005 | 2.259 | 2.296 | 2.250 |
| dropout | medium | 16 | dropout 0.3 | 2.250 ± 0.001 | 2.249 | 2.296 | 2.250 |
| variety | small | 16 | spread slice | 1.865 ± 0.008 | 1.865 | 2.209 | 2.209 |
| variety | small | 4 | spread slice | 1.750 ± 0.012 | 1.750 | 1.979 | 1.979 |
