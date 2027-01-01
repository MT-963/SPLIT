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

## Measured bound: update 6000, clean dev_cal views, exact scores

A bona fide file is accepted at T0 iff s < T0, so its margin exceeds |T0|. Shares of all bona fide files of dev_cal:

| model | T0 | margin above abs(T0), % |
|---|---|---|
| B | -11.95 | 98.23 |
| C | -10.12 | 98.72 |
| E | -10.08 | 99.14 |
| INV-MSE | -10.20 | 98.06 |
| INV-COS | -11.65 | 98.76 |
| INV-REAL | -9.78 | 98.58 |
| INV-FAKE | -10.61 | 99.42 |
| SPLIT-GRL | -10.22 | 98.95 |

There is no such bound for spoof. The full distribution at update 6000 is computed by `scripts/margin_audit.py` from the exact
dev_cal scores on the volume.

## Inferred: training views

The logged BCE bounds the share of training views with a margin below m by BCE / log(1 + exp(-m)). For B, updates 2000-3000:
at most 1.2 % below 2 and 23 % below 5; 4500-6000: at most 0.02 % and 0.4 %. For m = 10 the bound says nothing.

## Consequences

- m = 2 is saturated for almost every correct sample from update 1000 on. D2 and D3 then share the same target.
- The first argument for m = 10 (that it separates D2, D3 and D5) was inferred, not measured, and holds only in part: early on
  nothing reaches 10, at update 6000 nearly all bona fide margins exceed it, so D2 and D3 coincide again for that class.
- Where nothing reaches m, D2 pushes all logits up towards m. That is a confound of its own.
- Within bona fide the margins are almost constant (p10 to p95 span 0.13 for B), so shuffling targets (D5) changes little for
  that class at any m. D5 against D3 can be informative mainly through spoof.
- m is not chosen from dev_probe. The decision waits for the exact dev_cal distribution.
