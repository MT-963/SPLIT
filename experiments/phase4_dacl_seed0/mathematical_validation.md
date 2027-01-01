# Mathematical validation

Done before training. Checks marked T are automatic (`tests/test_phase4.py`); numbers on fixed outputs come from `scripts/phase4_validate.py`
(64 made-up pairs, the same for all variants) with m set to 2, 5 and 10; measured margins are in `margin_audit.md`.

## Identities
- SKL = 0.5 (sigmoid(s) - sigmoid(s')) (s - s') equals half the sum of both divergences computed from the definition. T
- ‖u - v‖² = 2 (1 - cos(u, v)) for normalised vectors, so the feature term of H2 is cosine distance with a factor. T
- The gradient of every DAC form at the original logit is exactly 0; the original still gets its classification gradient. T
- Every variant has the parameters, the start and the classification loss of B on the same batch. T

## Degenerate cases asked for in the brief
| Question | Answer |
|---|---|
| Does D3 become D2 when original margins exceed m? | Yes, exactly: both targets are m. T. Share of dev_cal pairs of B where they differ: see the table below |
| Is D3 inactive when few originals are correct? | Yes: incorrect originals give 0, and the mean still divides by all parents. With none correct the term is 0 with a finite gradient. T |
| Does D3 drive logit growth? | Not directly: its target never exceeds the margin the original already has. D2 and, in part, D5 can pull a logit above its original |
| Can rescaling satisfy D3? | Scaling logits **down** shrinks the penalty with the square while margins are below m, so a small scale is a trivial way to lower it; the classification loss opposes that. Above m, scaling **up** lowers it. Hence geometric margins are reported beside raw ones |
| Does D3 differ from D5 on realistic batches? | Only where eligible margins within a class differ below the cap. Bona fide margins are almost equal in the archived models |
| Is tau_train = 0 far from T0 and T1? | Yes, and it matters. T1 of the archived models at update 6000 is between -11.95 (B) and -9.65, just above the dense bona fide scores. A processed bona fide file is rejected as soon as its logit rises above T1, but DAC reacts only when it rises above -m. With m = 2 every rise from -12 to -2 is free; with m = 10 only the rise from -12 to -10 is |
| Does class balance affect eligibility? | 32 + 32 parents per update. About 100 % of bona fide and 72 to 85 % of spoof were correct on dev_cal, so bona fide would fill slightly more of the eligible pairs; on training data the shares are logged |
| Near-zero embeddings? | The cosine and the normalisation use eps = 1e-8; zero vectors give finite values and gradients. T |

Share of clean/processed dev_cal pairs of B (F1) in which the targets of D2 and D3 differ, %:

| update | class | m = 2 | m = 5 | m = 10 |
|---|---|---|---|---|
| 1000 | bona fide | 0.01 | 0.09 | 99.99 |
| 1000 | spoof | 2.64 | 7.11 | 83.03 |
| 6000 | bona fide | 0.01 | 0.03 | 0.22 |
| 6000 | spoof | 1.98 | 5.18 | 11.58 |

Before update 1000 no scores were stored, so early training is not measured.

## Strength of each weighted term on fixed outputs
Norm of the gradient at the logits, divided by that of the classification loss:

| term | logits near 1 | logits near 10 |
|---|---|---|
| H1, 0.5 SKL | 0.2 | 0.8 |
| H2, 0.5 weighted SKL | 0.1 | 0.7 |
| D1, 0.1 directional | 0.4 | 0.5 |
| D2, m = 2 / 5 / 10 | 1.1 / 3.5 / 7.5 | 1.5 / 2.8 / 6.0 |
| D3 and D4, m = 2 / 5 / 10 | 0.2 / 0.2 / 0.2 | 1.2 / 1.7 / 2.5 |
| D5, m = 2 / 5 / 10 | 0.5 / 0.6 / 0.6 | 1.5 / 2.6 / 4.8 |

So **D2 dominates classification early at a large m**, and equal coefficients do not mean equal strength. The made-up batch has larger shifts than
most real pairs, so the "near 10" column is an upper range and not a forecast. The coefficients stay as defined in the brief. The real ratio is
logged in every run, as is the share of clipped updates.

## Consequence for reading the results
- A tie of D2, D3 and D5 with a high saturated share is not evidence about the mechanism.
- D3 better than D2 needs a look at logit scale and clipping before it is credited to the adaptive target.
- A gain in DCF at T1 is split into minDCF and transfer gap: delta DCF = delta minDCF + delta gap (`tests/test_phase4_scripts.py`).
