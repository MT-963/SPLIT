# Clean-logit margins of the archived seed-0 models, before the cap m is fixed

Written 2027-01-01, before any phase 4 training. margin = (2y - 1) * s, y = 1 for spoof. Percentiles and saturation are
among correct samples (margin > 0). Nothing was trained or scored again.

## Measured: selected checkpoints, clean dev_probe views

Archived `scores.csv` of the three controls, reference rows only (9,333 bona fide, 30,360 spoof). F1-F5 rows were not used here.

| model (update) | class | correct % | p10 | p25 | p50 | p75 | p90 | p95 | >= 2 % | >= 5 % | >= 10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B (1000) | bona fide | 99.92 | 8.50 | 8.56 | 8.56 | 8.63 | 8.63 | 8.63 | 99.95 | 99.88 | 0.00 |
| B (1000) | spoof | 82.77 | 5.53 | 8.06 | 8.38 | 8.50 | 8.50 | 8.50 | 96.65 | 91.24 | 0.00 |
| C (2000) | bona fide | 99.96 | 9.06 | 9.06 | 9.13 | 9.13 | 9.13 | 9.13 | 100.00 | 99.92 | 0.00 |
| C (2000) | spoof | 78.92 | 4.66 | 8.19 | 8.94 | 9.00 | 9.00 | 9.00 | 96.46 | 89.12 | 0.00 |
| E (6000) | bona fide | 99.99 | 10.13 | 10.13 | 10.13 | 10.19 | 10.19 | 10.19 | 100.00 | 99.99 | 99.81 |
| E (6000) | spoof | 78.74 | 9.13 | 9.94 | 10.06 | 10.06 | 10.06 | 10.06 | 98.82 | 96.46 | 74.64 |

Limits: evaluation speakers, not training views; averaged weights; scores rounded by bf16 (steps of 0.0625 above 8).

## Measured: clean dev_cal views, exact float64 scores, both checkpoints

`scripts/margin_audit.py` on the volume, 2027-01-01 (stored scores; the recomputed T0, FRR and SAR equal the recorded ones).
9,282 bona fide and 32,984 spoof files. E and INV-REAL: best and last are the same weights.

| model, checkpoint | class | correct % | p10 | p25 | p50 | p75 | p90 | p95 | >= 2 % | >= 5 % | >= 10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B, 6000 | bona fide | 100.00 | 12.19 | 12.22 | 12.24 | 12.25 | 12.26 | 12.27 | 99.99 | 99.97 | 99.78 |
| B, 6000 | spoof | 71.71 | 6.70 | 11.54 | 12.04 | 12.08 | 12.11 | 12.11 | 97.24 | 92.78 | 83.84 |
| B, 1000 | bona fide | 99.99 | 8.48 | 8.55 | 8.58 | 8.60 | 8.61 | 8.63 | 99.99 | 99.91 | 0.00 |
| B, 1000 | spoof | 83.03 | 5.66 | 8.11 | 8.40 | 8.47 | 8.50 | 8.51 | 96.82 | 91.44 | 0.00 |
| C, 6000 | bona fide | 99.98 | 10.33 | 10.38 | 10.40 | 10.42 | 10.43 | 10.44 | 99.99 | 99.95 | 99.39 |
| C, 6000 | spoof | 77.16 | 5.03 | 9.58 | 10.27 | 10.29 | 10.29 | 10.30 | 96.12 | 90.07 | 68.64 |
| E, 6000 | bona fide | 100.00 | 10.13 | 10.14 | 10.15 | 10.16 | 10.17 | 10.17 | 100.00 | 100.00 | 99.70 |
| E, 6000 | spoof | 79.04 | 9.17 | 9.97 | 10.05 | 10.06 | 10.06 | 10.06 | 98.84 | 96.59 | 72.34 |
| INV-MSE, 6000 | bona fide | 99.99 | 10.32 | 10.35 | 10.37 | 10.38 | 10.39 | 10.40 | 99.97 | 99.96 | 99.26 |
| INV-MSE, 6000 | spoof | 79.96 | 8.18 | 9.95 | 10.12 | 10.15 | 10.16 | 10.16 | 98.30 | 94.96 | 71.79 |
| INV-COS, 6000 | bona fide | 100.00 | 11.99 | 12.00 | 12.01 | 12.02 | 12.02 | 12.03 | 100.00 | 99.99 | 99.74 |
| INV-COS, 6000 | spoof | 77.23 | 8.37 | 11.31 | 11.62 | 11.64 | 11.65 | 11.65 | 97.72 | 94.19 | 87.42 |
| INV-REAL, 6000 | bona fide | 99.99 | 10.08 | 10.13 | 10.16 | 10.18 | 10.19 | 10.20 | 100.00 | 99.98 | 95.29 |
| INV-REAL, 6000 | spoof | 78.25 | 8.13 | 10.47 | 10.64 | 10.65 | 10.66 | 10.66 | 97.78 | 94.69 | 83.46 |
| INV-FAKE, 6000 | bona fide | 100.00 | 10.83 | 10.85 | 10.86 | 10.87 | 10.87 | 10.88 | 100.00 | 100.00 | 99.86 |
| INV-FAKE, 6000 | spoof | 79.74 | 7.44 | 9.89 | 10.11 | 10.13 | 10.14 | 10.14 | 98.17 | 93.97 | 71.44 |
| SPLIT-GRL, 6000 | bona fide | 100.00 | 10.26 | 10.27 | 10.27 | 10.28 | 10.29 | 10.29 | 100.00 | 99.99 | 99.69 |
| SPLIT-GRL, 6000 | spoof | 80.82 | 9.05 | 10.01 | 10.09 | 10.11 | 10.11 | 10.12 | 98.90 | 96.63 | 75.46 |

What the margin terms would see in B, on pairs of clean and processed dev_cal files (% of all pairs of the class):

| checkpoint | class | target of D2 and D3 differs, m = 2 / 5 / 10 | D3 penalty active on F1, m = 2 / 5 / 10 | on F2 |
|---|---|---|---|---|
| 1000 | bona fide | 0.01 / 0.09 / 99.99 | 0.12 / 0.23 / 55.86 | 0.13 / 0.32 / 59.62 |
| 1000 | spoof | 2.64 / 7.11 / 83.03 | 1.99 / 3.58 / 35.50 | 5.60 / 8.63 / 49.79 |
| 6000 | bona fide | 0.01 / 0.03 / 0.22 | 0.02 / 0.06 / 0.29 | 0.02 / 0.05 / 0.42 |
| 6000 | spoof | 1.98 / 5.18 / 11.58 | 2.61 / 4.09 / 6.71 | 5.50 / 7.57 / 11.63 |

## Inferred: training views

The logged BCE bounds the share of training views with a margin below m by BCE / log(1 + exp(-m)). For B, updates 2000-3000:
at most 1.2 % below 2 and 23 % below 5; 4500-6000: at most 0.02 % and 0.4 %. For m = 10 the bound says nothing.

## Consequences

- m = 2 is saturated for almost every correct sample from update 1000 on. D2 and D3 then share the same target.
- The first argument for m = 10 (that it separates D2, D3 and D5) was inferred, not measured, and holds only in part: early on
  nothing reaches 10, at update 6000 nearly all bona fide margins exceed it, so D2 and D3 coincide again for that class.
- Where nothing reaches m, D2 pushes all logits up towards m. That is a confound of its own.
- Within bona fide the margins are almost constant (p10 to p95 span 0.08 for B at update 6000), so shuffling targets (D5) changes little for
  that class at any m. D5 against D3 can be informative mainly through spoof.
- m is not chosen from dev_probe. Of 2, 5 and 10 only 10 separates the targets of D2 and D3 clearly, and mainly while the
  ceiling of the logits is still below 10.
