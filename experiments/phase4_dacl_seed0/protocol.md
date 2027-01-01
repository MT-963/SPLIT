# Phase 4 protocol: seven decision-aware and prediction-consistency variants, seed 0

Written before any of these runs. `experiment_manifest.json` holds the hash of this file, of `hypothesis_and_comparisons.md`, of every
configuration and of the `splitlib` source; `scripts/phase4.py run` refuses to start if one of them changed.

## What this can and cannot show
One training seed and one held-out family (generated white and pink noise): a **screening**. It can select candidates for new seeds and can
contradict a hypothesis in this setting. It cannot confirm one.

**The primary endpoint varies strongly between seeds.** Three seeds of the same model B gave F5 DCF at T1 of 0.64, 1.02 and 1.41 (selected
checkpoints, `experiments/2026-12-28_f3_pilot_seed0/README.md`), a range of 0.77. The gap between INV-COS and B that motivates this phase is
0.26 at seed 0. No speaker interval accounts for this.

## Runs
Every configuration is generated from the archived `config.json` of INV-COS plus the listed changes (`configuration_diffs/`).
s, s' are the raw logits of the original and the processed view, t = 2y - 1 (bona fide y = 0, spoof y = 1).

| Order | Id | Added to L_cls |
|---|---|---|
| 1 | H1-PRED-KL | 0.5 mean SKL(s, s') |
| 2 | H2-HAN-ADAPTED | 0.5 mean alpha SKL + 0.1 mean alpha ‖u - v‖², u and v L2-normalised embeddings, alpha = 0.4 bona fide, 1.0 spoof |
| 3 | D1-DIRECTIONAL | 0.1 mean ReLU(t (sg(s) - s')) |
| 4 | D2-FIXED-MARGIN | 0.1 mean e ReLU(m - t s')², e = [t sg(s) > 0] |
| 5 | D3-ADAPTIVE-DAC | 0.1 mean e ReLU(min(t sg(s), m) - t s')² |
| 6 | D4-COS-DAC | D3 + 0.1 mean(1 - cos(z, z')) |
| 7 | D5-SHUFFLED-DAC | D3 with the targets exchanged between eligible parents of one class |

- **m = 10**, tau_train = 0 for D2 to D5. **Changed from the brief, which had m = 2.** The user decided this on 2027-01-01, before any phase 4
  training, after a measurement on stored dev_cal scores of the archived models (`margin_audit.md`), not on F5. At m = 2 the targets of D2 and D3
  differ for 0.01 % of bona fide and 2 to 3 % of spoof pairs of B, so D2, D3 and D5 would be nearly the same run. At m = 10 they differ for almost every
  correctly classified pair at update 1000 and for 0.2 % (bona fide) and 12 % (spoof) at update 6000. The price is a strong D2, see
  `hypothesis_and_comparisons.md`. No other value was trained or will be.
- Data: ASVspoof 5 Track 1, fold LOFO-F5-REDUCED-without-F3: trained on reference, F1, F2, F4; F5 held out; F3 omitted from training.
- Seed 0, 6000 updates, 64 parents (32 + 32) per update, no early stopping, no search, no other runs. Same pretrained start, parent order,
  processing schedule and crops as the archived models; the trainer checks the hashes.
- The eight archived models (B, C, E, INV-MSE, INV-COS, INV-REAL, INV-FAKE, SPLIT-GRL) are only read.
- The official evaluation set is not used and is not on the machine.

## Checkpoint policies, reported separately
- **Policy B, primary:** averaged weights at update 6000 (`last.pt`).
- **Policy A:** lowest dev_select mean EER over reference, F1 and F2 (`best.pt`), same rule and bf16 ranking as the archived models.

A model under one policy is never compared with a model under the other without saying so.

## Thresholds
T0 from dev_cal reference; T1 from dev_cal reference, F1 and F2 pooled; chosen per checkpoint by `select_threshold` (ASVspoof 5 Track 1 costs,
largest threshold among the minimisers; spoof if score >= threshold). Never from F5, F3, F4 or dev_probe. tau_train = 0 is a proxy inside the
loss. It is not T0 or T1, which were between -12.0 and -7.6 for the archived models (both policies). DCF(T1) is an empirical cost, not the official actDCF.

## Endpoints
**Primary:** F5 DCF at T1, policy B. **Primary historical comparison:** INV-COS.
**Key secondary:** F5 EER, minDCF, FRR and SAR at T1, transfer gap DCF(T1) - minDCF, reference EER, negative flip rate of bona fide and of spoof.
FRR is never read without SAR.

## Rule for a candidate for more seeds (fixed now)
Under policy B at seed 0, all of:
1. F5 DCF at T1 lower than INV-COS **and** lower than B, each with a 95 % paired speaker interval of the difference that excludes 0;
2. F5 SAR at T1 not more than 5 points above INV-COS, so that a lower cost is not bought by accepting spoofs;
3. reference EER not more than 1 point above INV-COS.

A claim about the **mechanism** needs more, each judged by the same interval on F5 DCF at T1:
- adaptive margin: D3 better than D2; own reference margin: D3 better than D5; margin beyond direction: D3 better than D1;
- DAC adds to embedding consistency: D4 better than INV-COS; embedding consistency adds to DAC: D4 better than D3;
- better than the adapted published objective: D3 or D4 better than H2.

If a condition fails, the claim is not made. Passing all of them at one seed is still only a reason for new seeds. If several pass, the
lowest F5 DCF at T1 goes first. No outcome starts a run by itself.

## Uncertainty
Paired speaker bootstrap, 2000 draws, percentile intervals, the same speakers for all models, thresholds fixed, minDCF recomputed in each
draw. The intervals cover the choice of dev_probe speakers only: not training seeds, not the calibration sample, not the choice of the
settings. They are exploratory and not corrected for the number of comparisons.

## Order of work
Validation and smoke tests (training data only), then the seven runs one after the other, then the evaluation of all fifteen models. No
dev_probe result is computed before the seventh run has finished. A failed run is recorded and the others go on; the held-out comparison
stays closed until the failure is retried or explicitly accepted. Nothing is made smaller after an out-of-memory error.
