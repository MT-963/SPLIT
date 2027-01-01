# Implementation notes

Branch `phase4-dacl`, started from `phase3-seed0` (9511f14).

## What changed in `splitlib`
- `objective.py`: one new preset, `DACL`: classification plus each paired term whose weight is set (`lambda_inv`, `lambda_skl`, `lambda_feat`,
  `lambda_dir`, `lambda_dac`). It has no head of its own, so its parameters are those of B. Options are required with their term and
  rejected without it. Every term is a mean over all parents of the batch, also those that contribute zero, in float32 without autocast.
- Pairs are matched by parent identity, and shapes are checked, so nothing can broadcast.
- D5: the eligible parents of a class are ordered by a hash of (namespace, seed, update, micro-batch, class, parent) and shifted by one place. Nobody
  keeps their own target when there are two or more. No random generator is used, so the training randomness is untouched and a resumed run
  repeats the same exchange. With one eligible parent the own target stays and is counted (`self_matches`).
- `trainer.py`: passes (update, micro-batch) to the objective; logs for DACL runs the matched logits and margins per class, correct and flipped
  shares at tau_train, penalty activity, capped share, gradient sizes at the logits and at z_a, the cosine of each term's gradient with the
  classification gradient, ‖w‖, bias, clipping, learning rates and GPU memory. Monitors only read the graph.
- `config.py`: new fields default to None and are left out of the hash at their default, so archived configurations keep their `config_sha256`.
- Phase 3 scripts refuse to start a phase 3 run with this changed source, as intended.

## Evidence that history is unchanged
Losses and gradients of the older presets are bit-identical to the code of phase 3, and the archived configurations still give their recorded
hashes (`tests/test_phase4.py`).

## H2-HAN-ADAPTED is not a reproduction
Source: Han, Fang, Yao, Chen, Wen, ICONIP 2026, doi:10.1007/978-981-92-8146-6_35, sections 3.5 to 3.10 and 4.2, equations 3 to 9. **No official
code was found** (chapter, publisher page, GitHub and web search, 2027-01-01), so H2 is written from the equations.

| | Han et al. | H2 here |
|---|---|---|
| Objective | classification on both views + 0.5 prediction + 0.1 feature consistency, alpha 0.4 / 1.0 | the same weights |
| Front end | WavLM-Large | wav2vec 2.0 Base, as in all archived models |
| Classifier | mean pooling, two-layer MLP (256), two logits, softmax | AASIST, projection to 128, one logit, sigmoid |
| Where features are aligned | pooled vector before the MLP | z_a, the 128-dimensional classifier input |
| Training data | ASVspoof 2019 LA | ASVspoof 5 Track 1, train |
| Views | weak and strong degradation; noise is part of training | original and F1, F2 or F4; noise (F5) is held out |
| Batch, length of training | 12; up to 30 epochs, 3 warm-up, early stopping | 64 parents; 6000 updates, 300 warm-up, none |
| Weight decay | 1e-2 | 1e-4 |
| Seeds | 3 | 1 |
| Test crop, measures | centre crop, EER | the protocol of this project, EER and costs at transferred thresholds |

Undefined in the paper and chosen here, as the brief requires: half the sum of both KL divergences; L2-normalised embeddings; squared distance summed over
dimensions; mean over parents without dividing by the mean of alpha; gradients through both views.

With normalised embeddings ‖u - v‖² = 2 (1 - cos), so the feature term is 0.2 (1 - cos) for spoof and 0.08 (1 - cos) for bona fide. Against
INV-COS (0.1 (1 - cos)) this is the same geometry with other class weights, plus the prediction term.

## Evaluation
- `scripts/phase4_evaluate.py` writes only below `<store>/phase4`. For the archived models it reuses the exact scores and embeddings stored by
  phase 3. Measures that did not exist then are computed again from those and stored in phase 4. What is missing stays N/A.
- Flips, recovery and margins are computed at T0 and T1 with the real tie rule (score >= threshold is spoof). Denominators are reported.
- FRR at a fixed SAR uses labelled target data. It is a diagnostic, not a usable threshold.

## Decisions to know when reading the results
1. Checkpoint ranking uses bf16 scores as for the archived models. Final scores and thresholds are exact.
2. One clip at norm 5 for the whole model: a large paired term can shrink the classification step. The clipped share is logged.
3. The cost of a transferred threshold moves with few files: bona fide scores are very dense near the threshold.

4. **D2 starts in another regime.** In its ten-update smoke test on the GPU (2027-01-01, before training) the weighted margin term was 4.4 against 0.74 for
   classification, its gradient at the logits 3.6 times as large, and 10 of 10 updates were clipped (0 or 1 of 10 for the others). Nothing
   was changed. D3 against D2 is therefore confounded by strength and clipping, as declared in `hypothesis_and_comparisons.md`.

## Run log
- Pod, RTX A5000, commit 7bbc8b5 (after the freeze only the GPU test was corrected). All 15 preflight checks and the validation passed.
- H1-PRED-KL started 2027-01-01 12:07 UTC.
- H1-PRED-KL finished 14:46 UTC (610 to 630 of 6000 updates clipped in H1 and H2, none skipped), H2-HAN-ADAPTED 17:26 UTC.
- **D1-DIRECTIONAL: logits run away** (seen in the training log during the run, no held-out result involved). Mean bona fide / spoof logit: -8 / 8 at
  update 300, -42 / 43 at 500, -313 / 317 at 1000, -1204 / 1206 at 2140 (H1 then: -8 / 9). Classification loss is 0 from about update 800, so only the
  directional term still trains; 1735 of 2140 updates were clipped. Explanation from the formula: the reference margin is detached, so the gradient
  only raises the processed margin; the views share all weights, so the original margin rises too, and no cap stops it. D2, D3 and D5 have the cap m.
  This is a property of the loss that the validation before training missed. The run goes on as frozen. Consequences: raw margins and shifts of D1 are
  not comparable with the other models, and policy A for D1 can suffer from ties, because its ranking uses bf16 scores (steps of 8 near 1200).
- D1 finished 20:05 UTC (mean logits -2954 / 2942, 5595 of 6000 updates clipped), D2 finished 22:45 UTC (-10.8 / 10.7, 744 clipped). None skipped.
- **Saturation in training, seen before any held-out result.** Median clean training margins of D2 and D3 are 10.3 to 10.7 from about update 600 on, so
  their targets are then the same and the margin term is mostly 0. On training data the two differ mainly in the first several hundred updates. A
  small difference between D2, D3 and D5 on F5 says little about the adaptive target or about the recording's own margin. The dev_cal margins of B
  at update 1000 (about 8.5) had suggested a longer active phase.

## Known limits
One seed, one held-out family, synthetic noise, F3 not in training, protocol written after the archived F5 results were known.
