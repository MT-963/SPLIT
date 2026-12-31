# Phase 3 protocol: five new variants, seed 0

Written and frozen on 2026-12-31, before any of these runs. `experiment_manifest.json` holds its hash, the hash of every
configuration and the hash of the `splitlib` source; `scripts/phase3.py run` refuses to start if one of them changed.

## Question
Which mechanism, if any, makes the detector more robust to a processing family it never saw? All results are a **screening
with one training seed and one held-out family** (generated white and pink noise). They can select candidates for new seeds.
They cannot confirm anything: on this fold two seeds of the same model B differ by up to 2.1 points of F5 EER, and a gain
of 1.94 points at seed 0 did not reproduce with seeds 1 and 2.

## What is fixed
Archived seed-0 runs B, C and E are the controls and are not retrained. Every new configuration is generated from the
archived `config.json` of its control plus the listed changes, so nothing else can differ (`configuration_diffs/`).

| Order | Id | Derived from | Objective |
|---|---|---|---|
| 1 | INV-MSE | C | L_cls + 0.1 L_mse |
| 2 | INV-COS | C | L_cls + 0.1 L_cos, L_cos = mean(1 - cosine(z_ref, z_proc)) |
| 3 | INV-REAL | C | L_cls + 0.1 (0.75 L_real + 0.25 L_fake) |
| 4 | INV-FAKE | C | L_cls + 0.1 (0.25 L_real + 0.75 L_fake) |
| 5 | SPLIT-GRL | E | L_E + L_adv, source adversary on z_p behind gradient reversal |

- Data: ASVspoof 5 Track 1, fold LOFO-F5-REDUCED-without-F3: trained on reference, F1, F2, F4; F5 held out; F3 omitted.
- Seed 0, 6000 updates, no early stopping, no parameter search, no extra runs between or after the five.
- Gradient reversal: alpha = 0.1 (2 / (1 + exp(-10 p)) - 1), p = completed updates / 6000 (0 at the first update).
- The official evaluation set is not used and is not on the machine.

## Checkpoint policies, reported separately
- **Policy B, primary for this screening:** averaged weights at update 6000 (`last.pt`).
- **Policy A, historical:** lowest dev_select mean EER over reference, F1 and F2 (`best.pt`), ranked with the same bf16 scores
  as the controls (`train.select_scores: autocast`). The EER from exact scores is logged beside it.

Neither is chosen by its result. The controls' own numbers at update 6000 were seen before this protocol, so comparisons with
them under policy B stay exploratory.

## Thresholds
T0 from dev_cal reference; T1 from dev_cal reference, F1 and F2 pooled. Chosen per checkpoint with `select_threshold`
(ASVspoof 5 Track 1 costs, largest threshold among the minimisers). Never on F5, F3 or dev_probe.

## Measures
Primary: F5 EER of dev_probe under policy B, each variant against its primary control (INV-MSE: B; INV-COS, INV-REAL: INV-MSE;
INV-FAKE: INV-REAL; SPLIT-GRL: E). Secondary: F5 DCF, FRR and SAR at T1; reference and F3 EER; geometry of z_a; leakage probes.

- FRR is never read without SAR.
- Less leakage from z_p counts only if processing can still be read from z_p and its effective rank has not collapsed.
- Smaller paired distance A alone is not robustness; S is reported beside it.

## How a variant becomes a candidate for more seeds
Fixed now. Both must hold under policy B at seed 0:
1. F5 EER is lower than that of B **and** of its primary control by at least **2.1 points**, the largest gap seen between two
   seeds of B on this fold under policy A;
2. F5 DCF at T1 is not higher than that of B, and reference EER is not more than 1 point higher.

INV-REAL and INV-FAKE are also judged as a pair: a class effect is only suggested if they move in opposite directions from
INV-MSE. A variant that meets nothing is reported as such. No outcome starts a run by itself.

## Uncertainty
Paired speaker bootstrap, 2000 draws, percentile intervals, same speakers for both models. It covers the choice of the 236 test
speakers, not training seeds, and is not corrected for the number of comparisons.

## Order of work
All five trainings end before any dev_probe result is computed. A failed run is recorded; the others go on; the held-out table
stays closed until the failure is retried or explicitly accepted.
