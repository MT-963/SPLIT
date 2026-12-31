# Implementation notes

Branch `phase3-seed0`, started from the reviewed commit 7811f05 (no difference to the state the brief was written for).

## What changed in `splitlib`
- `objective.py`: each term is now switched on by itself. The invariance term used to be computed only together with the variance
  term. `PRESETS` (A to E) is untouched; two mechanism presets sit beside it: `INV` (cls + inv) and `E-ADV` (E + adv).
- `INV` options: `inv_distance` (mse, cosine), `inv_weight_bonafide` / `inv_weight_spoof` (positive, sum 1). Without weights it is
  the plain mean over pairs. A batch without one of the two classes raises an error when weights are set.
- `heads.py`, `model.py`: gradient reversal and the adversary Linear(32, 64), ReLU, Linear(64, 1), in float32, with its own
  initialisation seed. It exists only with `E-ADV` and runs only in training. `E-ADV` without `proc_stop_gradient` is refused.
- `trainer.py`: alpha per update, clipped-update counter, peak memory, and for the new presets `monitors` (loss per class, gradient size of
  each weighted term at z_a, processing and adversary accuracy, variance and effective rank of z_p). Monitors only read the graph.
- `config.py`: the new fields default to None and are left out of `config_sha256` at their default, so archived runs keep their identity.
- `diagnostics.probe` can run on a GPU; the default (CPU) is unchanged.

## Evidence that history is unchanged
- Losses and gradients of A to E equal those of the reviewed `objective.py` bit for bit (`tests/test_phase3.py`).
- A to E trained 4 updates with the reviewed code and with this code on the synthetic corpus (EMA, bf16): final weights, averaged weights,
  threshold, losses and dev_select EER are bit-identical.
- The archived configurations of B, C and E still hash to the `config_sha256` in their `run.json`.

## Decisions to know when reading the results
1. **Checkpoint selection.** The controls were ranked with scores rounded by bf16 (fixed later in commit d773043). To keep policy A the same,
   the new runs use `train.select_scores: autocast` and also log the exact EER. Final scores and thresholds are exact for every model.
2. **Same lambda is not the same strength.** MSE depends on the scale of z_a, cosine distance does not. `monitors.grad_norm_z_a` shows how
   hard each term pulls. INV-COS against INV-MSE therefore compares two forms at one coefficient, not two forms at equal strength.
3. **L_mse is the mean over the 128 dimensions**, as in the controls, so its size is 1/128 of the squared distance.
4. **Removing L_var can look like nothing.** In C its weighted value was about 0.001 and almost constant. INV-MSE against C tests this small
   term, not the variance term of the original design (weight 1).
5. **One gradient clip for the whole model.** In E and SPLIT-GRL the branch adds to the norm that is clipped at 5, so it can shrink the
   updates of the shared network even though its gradient never reaches it. The share of clipped updates is reported.
6. **L_orth still trains the shared network through z_a** in E and SPLIT-GRL, as before; its size was about 0.0003.
7. The adversary's label is balanced in every batch, so its chance accuracy is 50 %.
8. **p = completed updates / 6000**: 0 at the first update, 5999/6000 at the last, like the learning-rate schedule.

## Evaluation
`scripts/phase3_evaluate.py` writes only below `<store>/phase3`. Archived runs on the volume are read only. For their best.pt it reuses the saved
dev_probe embeddings and exact dev_cal scores; only last.pt of B and C has to be scored (for E both checkpoints are update 6000; equality of
the weights is checked). Leakage probes are computed again for all models with one call; the archived values stay beside them in `results.json`.

## Known limits
- One seed, one held-out family, synthetic noise.
- T1 for the controls was known before this phase.
- The probes show what a small classifier can read, not that information is absent.
