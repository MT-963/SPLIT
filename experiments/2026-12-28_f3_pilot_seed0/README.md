# F3 pilot, seed 0: preset B against preset E

Status: exploratory, one seed, one held-out codec (DAC). Not a thesis result. The official eval set was not opened.
The run folders are the primary record; this page copies their main numbers.

## Setup
- RunPod, NVIDIA RTX A5000 (24 GB), 2026-12-28. `configs/pilot_f3.yaml`: P=64, 6000 updates, wav2vec 2.0 Base + AASIST, bf16.
- Split seed 20261217, `data_splits/report.json`. All loss weights 1 in E.
- Runs on the volume: `/workspace/split/runs/f3-pilot-{B,E}-LOFO-F3-s0-*` (config, data audit, code hash, package versions, every
  logged loss, checkpoints). Scores and reports: `/workspace/split/results`.
- Code: commit d404b38, clean. Python 3.12 on the pod, while the README names 3.11. Logs and package list: `/workspace/split/logs`.
- Speed, B: 1.12 s per update with audio loading. No technical error was logged.

## Selection on dev_select (reference views), EER in %
| update | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 | 5500 | 6000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 3.83 | 4.80 | 3.66 | 5.28 | 7.44 | 3.72 | **2.91** | 23.15 | 4.69 | 8.70 | 8.04 | 5.04 |
| E | 19.73 | 21.48 | 30.11 | 29.05 | 25.09 | 24.84 | 22.46 | 42.79 | **19.45** | 25.19 | 32.28 | 31.04 |

B is unstable between checkpoints (2.91 to 23.15), so a small B/E difference from one seed means nothing.
E fits the training data (cls loss about 0.004) but does not generalise to dev_select. Cause unknown.

## dev_probe, in % (best.pt: B update 3500, E update 4500; thresholds from dev_cal)
| condition | EER B | EER E | FRR B | FRR E | SAR B | SAR E |
|---|---|---|---|---|---|---|
| reference | 2.64 | 17.44 | 1.58 | 0.55 | 3.71 | 20.14 |
| F1 | 3.09 | 17.75 | 2.60 | 2.01 | 3.53 | 20.13 |
| F2 | 2.87 | 16.41 | 1.76 | 0.39 | 4.33 | 21.97 |
| F3 (held out) | 3.59 | 14.08 | 5.51 | 2.27 | 2.37 | 15.72 |
| F4 | 3.62 | 18.30 | 3.26 | 0.60 | 4.01 | 23.55 |
| F5 | 8.62 | 26.66 | 45.83 | 1.97 | 0.70 | 36.04 |

**Result: E as designed is worse than B in every condition.** Its FRR on F3 is lower (2.27 against 5.51), but only at a threshold
that accepts 16 to 36 % of the spoofs in every condition, so this is not an advantage.

## What the embeddings show (`diagnostics.json`, dev_probe)
| | B | E |
|---|---|---|
| share of the first principal component of z_a, bona fide / spoof | 0.937 / 0.982 | 0.9997 / 0.9993 |
| mean distance between bona fide parents (S) | 0.75 | 13.03 |
| processing family from z_a, linear probe (chance 0.20) | 0.31 | 0.89 |
| source class from z_p, linear probe (chance 0.50) | - | 0.87 |

z_a of E has 128 dimensions that are copies of one direction. L_var asks every dimension for a within-group standard deviation of 1 and
nothing forbids copies, so the hinge is met by stretching both classes along the one direction the classifier uses.
Hypothesis: this stretching is what mixes the classes on new speakers and attacks. VICReg pairs the variance term with a covariance term
that forbids it; the design had that term only as an ablation (L_cov).

## Decisions and why
- E was left to finish with unchanged settings, so that B and E stay matched.
- Code review (objective, pairing, evaluation path) on 2026-12-28 found no error that explains E. It was a reading, not a proof.
- Next, decided after seeing E on dev_select and before any E result on F3: `scripts/screen.py`, 500 updates each of C, D, E with all
  extra weights 0.1, and E with lambda_var 0.1, compared on dev_select only. The held-out family is not used to choose weights.
- After E's result: two more screening runs, chosen before the first four were known: E with gamma 0.1 and E with lambda_var 0.01.
- L_cov added to the code (`objective.lambda_cov`, off by default, presets unchanged). To be screened with 0.04, the ratio of VICReg's
  published weights (25 : 25 : 1), and with 0.2.
- All choices use dev_select only. These changes were made after seeing E fail and have to be reported as such.

## Screening on dev_select
Short runs with the data order and seed of the full runs, stopped after 500 updates (two after 1000). Each number is one checkpoint.
`screen/<name>/config.json` has the exact settings. EER in %.

| run | active extra terms | change | seed | 500 | 1000 |
|---|---|---|---|---|---|
| B (full run) | none | | 0 | 3.83 | 4.80 |
| B | none | | 1 | 4.60 | |
| C-only-inv | inv | lambda_var 0.001 | 0 | 5.24 | |
| C-only-inv | inv | lambda_var 0.001 | 1 | 4.81 | |
| C-only-var | var | lambda_inv 0.001 | 0 | 7.85 | |
| C | inv, var | | 0 | 13.22 | |
| D-novar | inv, proc | lambda_var 0.001 | 0 | 8.14 | |
| D | inv, var, proc | | 0 | 13.98 | |
| E (full run) | inv, var, proc, orth | | 0 | 19.73 | 21.48 |
| E-var0.1 | all | lambda_var 0.1 | 0 | 11.33 | |
| E-var0.01 | all | lambda_var 0.01 | 0 | 12.73 | |
| E-all0.1 | all | all four weights 0.1 | 0 | 12.84 | |
| E-gamma0.1 | all | gamma 0.1 | 0 | 7.80 | |
| E-gamma0.1 | all | gamma 0.1 | 1 | 8.76 | |
| E-cov0.04 | all + cov | lambda_cov 0.04 | 0 | 12.22 | 14.62 |
| E-cov0.2 | all + cov | lambda_cov 0.2 | 0 | 12.25 | 11.58 |
| E-sg-novar | all | lambda_var 0.001, stop-gradient into the shared layers | 0 | 5.85 | |
| E-sg-gamma0.1 | all | gamma 0.1, stop-gradient into the shared layers | 0 | 5.59 | |
| E-tap3-gamma0.1 | all | gamma 0.1, branch reads SSL layer 3, stop-gradient | 0 | 9.23 | |
| E-tap3-novar | inv, proc, orth | lambda_var 0.001, branch reads SSL layer 3, stop-gradient | 0 | **4.04** | |

Seeds of the same setting differ by 0.4 to 1.0 points here, so gaps of a point or two are not evidence.

Reading (hypotheses with one or two seeds, not findings):
1. The invariance term alone is not clearly worse than B (mean 5.0 against 4.2).
2. The variance term with gamma 1 hurts, most of all together with inv (5.2 to 13.2). B's own z_a has a much smaller spread than 1.
   With gamma 0.1 the hinge is met at little cost.
3. The processing branch hurts through its gradients into the shared network (5.2 to 8.1 with proc, 12.7 with proc and orth).
   With a stop-gradient the harm is gone, **but the branch then learns nothing**: its loss stays at chance (1.38 to 1.39; the prior alone gives
   1.386), so these two runs are in effect inv + var and are no evidence for the separation idea.
4. The covariance term helps against the original E but does not close the gap while the branch keeps training the shared layers.

5. When the branch reads SSL layer 3 with the gradient stopped, it does learn the processing (proc loss 0.24 to 0.29) without steering the
   shared network. Without the variance term this variant is at B's level (4.04); with it (gamma 0.1) it is not (9.23).

## Full runs chosen from the screening
Chosen on dev_select on 2026-12-29 at 03:21 UTC, before any dev_probe result of a changed variant was known:

| run | what it is | why |
|---|---|---|
| f3-tap3nv, E, seed 0 | inv + proc + orth, branch on SSL layer 3, stop-gradient, no variance term | best E variant on dev_select |
| B, seed 1 | baseline again | how much does B move by chance |
| f3-inv, C, seed 0 | inv only | the same as the first run without the processing branch: does the branch add anything |

A full run with gamma 0.1 (`f3-tap3`) was started at 03:19 and stopped at 03:21, before any checkpoint, when E-tap3-novar came out better.

Limit of the selection: dev_select holds unprocessed audio only, so it cannot show robustness to processing. It can reject variants that
damage the detector; it cannot show that a variant is better than B.

### Result of f3-tap3nv, seed 0 (best.pt from update 500), dev_probe, in %
| condition | EER B | EER new E | FRR B | FRR new E | SAR B | SAR new E |
|---|---|---|---|---|---|---|
| reference | 2.64 | 3.94 | 1.58 | 2.24 | 3.71 | 5.86 |
| F1 | 3.09 | 4.17 | 2.60 | 3.14 | 3.53 | 5.29 |
| F2 | 2.87 | 4.38 | 1.76 | 4.07 | 4.33 | 4.56 |
| F3 (held out) | 3.59 | 4.37 | 5.51 | 5.98 | 2.37 | 3.46 |
| F4 | 3.62 | 5.78 | 3.26 | 3.70 | 4.01 | 7.97 |
| F5 | 8.62 | 12.38 | 45.83 | 14.15 | 0.70 | 10.66 |

- The collapse of the original E is gone, but the new E is behind B in EER in every condition. One seed each.
- dev_select of the new E over the 12 checkpoints: 4.04, then 5.56 to 8.88. The best checkpoint is the first one, for B it is the seventh.
  The training itself is unstable for both (B jumps to 23.15 once), so the comparison depends on which checkpoint is picked.
- The processing branch works (linear probe of the family from z_a 0.275, B 0.310, chance 0.20), but z_p still carries the source class
  (0.743, chance 0.50).

## Next: a more stable training policy, the same for every preset
Average of the weights (`train.ema` 0.999), cosine learning rate with 300 warm-up updates (`optim.schedule`, `optim.warmup`). Reason:
the jumps between checkpoints. The policy is fixed now, before any run with it, and is judged on B by the spread of dev_select over the
later checkpoints. Then B, the repaired E and inv-only are run with it. The planned f3-inv run with the old policy is dropped.

## B seed 1, old policy (finished 2026-12-29 09:05 UTC, best.pt from update 5000), dev_probe, in %
| condition | EER s0 | EER s1 | FRR s0 | FRR s1 | SAR s0 | SAR s1 |
|---|---|---|---|---|---|---|
| reference | 2.64 | 2.40 | 1.58 | 1.60 | 3.71 | 3.55 |
| F1 | 3.09 | 2.72 | 2.60 | 2.35 | 3.53 | 3.15 |
| F2 | 2.87 | 2.63 | 1.76 | 3.70 | 4.33 | 1.97 |
| F3 (held out) | 3.59 | 3.31 | 5.51 | 4.81 | 2.37 | 2.24 |
| F4 | 3.62 | 3.22 | 3.26 | 2.55 | 4.01 | 3.96 |
| F5 | 8.62 | 9.02 | 45.83 | 46.38 | 0.70 | 0.47 |

- dev_select every 500 updates: 4.60, 6.09, 5.37, 5.79, 8.22, 5.00, 3.66, 3.44, 2.92, **2.56**, 7.04, 5.47.
- With the best checkpoint, the EER of the two seeds differs by at most 0.40 points, although dev_select jumps during training.
- The repaired E (one seed) is above both B seeds in EER in every condition; on F3 4.37 against 3.59 and 3.31.
- B loses only about 0.9 points of EER from reference to F3, so this fold leaves little room for a gain.
- The family can be read from B's z_a only slightly above chance (linear probe 0.310 and 0.260, chance 0.20).
- FRR of B on F5 is about 46 % in both seeds at the threshold from dev_cal, although F5 is seen in training.

## B with the new training policy p2 (EMA 0.999, cosine, 300 warm-up), seed 0, best.pt from update 2500, dev_probe, in %
| condition | EER p2 | EER old s0 | EER old s1 | FRR p2 | FRR old s0 | FRR old s1 | SAR p2 | SAR old s0 | SAR old s1 |
|---|---|---|---|---|---|---|---|---|---|
| reference | 3.21 | 2.64 | 2.40 | 1.96 | 1.58 | 1.60 | 4.63 | 3.71 | 3.55 |
| F1 | 3.43 | 3.09 | 2.72 | 2.80 | 2.60 | 2.35 | 4.14 | 3.53 | 3.15 |
| F2 | 3.30 | 2.87 | 2.63 | 3.16 | 1.76 | 3.70 | 3.44 | 4.33 | 1.97 |
| F3 (held out) | 4.04 | 3.59 | 3.31 | 5.01 | 5.51 | 4.81 | 3.33 | 2.37 | 2.24 |
| F4 | 3.95 | 3.62 | 3.22 | 3.05 | 3.26 | 2.55 | 4.65 | 4.01 | 3.96 |
| F5 | 10.26 | 8.62 | 9.02 | 35.48 | 45.83 | 46.38 | 2.34 | 0.70 | 0.47 |

- dev_select every 500 updates: 4.59, 3.66, 4.17, 3.89, **3.45**, 4.39, 3.99, 3.97, 3.84, 3.75, 4.00, 4.15.
- Range over updates 3500 to 6000: p2 3.75 to 4.15; old policy 2.91 to 23.15 (seed 0) and 2.56 to 7.04 (seed 1).
- By the criterion fixed beforehand (spread over the later checkpoints) the policy is kept. It has a cost: EER is higher than both old
  B seeds in every condition. One seed; EMA, cosine and warm-up changed together, so the cause of the cost is unknown.
- p2 runs of E and C are compared with p2 B only, not with the old B.

## Plan fixed on 2026-12-29 before any of its runs: noise (F5) held out
Why this fold: B loses under 1 point of EER on the held-out DAC, so the F3 fold leaves little to gain, and F5 is B's weak point. The
choice was made after seeing dev_probe results of the F3 fold, so this is exploratory. F3 is omitted from training (there are no DAC pairs
for the training files) and is a second unseen family in the evaluation.

- Common to all runs: `processing.held_out=F5 processing.omit=[F3]`, policy p2 (EMA 0.999, cosine, 300 warm-up), and a new selection rule,
  the lowest mean EER on dev_select over reference, F1 and F2 (`train.select_on`; 2000 parents per class for F1 and F2). F4 is seen but has
  no dev_select pairs. F5 and F3 are never used to choose anything.
- Step 1, screening to update 1000, seed 0: B; inv-only with lambda_inv 1, 0.3, 0.1; repaired E (tap3nv) with lambda_inv 1.
- Step 2, full runs, seed 0: B; then inv-only and repaired E, both with the lambda_inv of the best inv-only screening run.
- Decision on F5 of dev_probe: if a SPLIT variant has an EER at least 0.4 points below B (the largest gap between two B seeds so far), it
  and B get two more seeds. Otherwise SPLIT is not changed any further. FRR is reported together with SAR, never alone.

## Score analysis on dev_probe (2026-12-29, exploratory; explains, does not choose settings)
Models: B seed 0, B seed 1, B p2, repaired E (tap3nv). One run per column.

- F5, FRR / SAR in %, tau from dev_cal: 45.8 / 0.7, 46.4 / 0.5, 35.5 / 2.3, 14.2 / 10.7. With an **oracle** threshold chosen on F5 itself:
  5.7 / 12.7, 3.8 / 15.7, 4.7 / 17.2, 7.0 / 19.7. Most of the FRR on F5 comes from the threshold, not from lost separation. With the oracle
  threshold the repaired E is the worst of the four (normalised DCF 0.33 against 0.23 to 0.26), so its low FRR on F5 is a matter of where tau lies.
- F5 here is white and pink noise at 5, 10 and 20 dB only. It says nothing about real background noise or reverberation.
- A12, A13 and A15 make 72 to 94 % of the missed spoofs on reference audio (at the EER threshold). They are not in the training set.
- Averaging scores: B0 + tap3nv gives about the same EER as B0 + B1, so the repaired E shows no errors that complement B.

Literature review and proposals for a changed SPLIT (Arabic): https://claude.ai/artifact/W7Wp26ZsWg3iTzgAhc98QX
Its ideas came after these dev_probe results, so they need the sealed eval set for confirmation. The plan for the noise fold is unchanged.

## Repaired E (tap3nv) with policy p2, seed 0, best.pt from update 1000, dev_probe, in %, against p2 B
| condition | EER E | EER B | FRR E | FRR B | SAR E | SAR B |
|---|---|---|---|---|---|---|
| reference | 5.52 | 3.21 | 1.95 | 1.96 | 8.57 | 4.63 |
| F1 | 5.10 | 3.43 | 2.41 | 2.80 | 7.73 | 4.14 |
| F2 | 4.71 | 3.30 | 2.75 | 3.16 | 6.46 | 3.44 |
| F3 (held out) | 5.37 | 4.04 | 4.37 | 5.01 | 6.11 | 3.33 |
| F4 | 6.80 | 3.95 | 2.73 | 3.05 | 10.37 | 4.65 |
| F5 (seen) | 10.38 | 10.26 | 6.58 | 35.48 | 14.49 | 2.34 |

- dev_select every 500 updates: 6.80, **5.67**, 6.37, 6.58, 6.56, 7.25, 8.23, 7.08, 6.50, 6.01, 6.27, 6.60.
- E separates worse in five conditions (1.3 to 2.9 points of EER) and equally on F5.
- At the fixed tau E costs less on F5 (normalised DCF 0.27 against 0.70), more on reference (0.12 against 0.08) and about the same on F3
  (0.14 against 0.13). With oracle thresholds on F5 both cost the same (0.27 and 0.26): E moves less, it does not separate better.
- One seed. F5 was seen in training. A tau calibrated on processed audio could give B the same.

## Secondary outcome for the noise fold, written on 2026-12-29 at about 14:45 UTC, before any run of that fold
Prompted by the result above, so exploratory. The primary rule (EER on F5, 0.4 points) stays as it is and alone decides about more seeds.
- Measure: normalised DCF at a fixed tau on F5 and F3 of dev_probe, with FRR, SAR and the DCF on reference beside it.
- Two thresholds for every model: T0, from reference dev_cal (as now); T1, from dev_cal reference, F1 and F2 pooled with equal weight.
  F4 has no dev_cal pairs; F5 and F3 are never used for a threshold.
- SPLIT is said to give a more stable decision only if its DCF on F5 is at least 0.10 below that of B **with both at T1**. An advantage at
  T0 that disappears at T1 is reported as a calibration effect that needs no new loss.

## Inv-only C with policy p2 (f3-p2-inv), seed 0, best.pt from update 500, dev_probe, in %
| condition | EER C | EER E (tap3nv) | EER B | FRR C | SAR C |
|---|---|---|---|---|---|
| reference | 5.33 | 5.52 | 3.21 | 1.86 | 9.49 |
| F1 | 5.58 | 5.10 | 3.43 | 2.64 | 8.55 |
| F2 | 5.44 | 4.71 | 3.30 | 2.64 | 10.07 |
| F3 (held out) | 6.07 | 5.37 | 4.04 | 4.77 | 6.85 |
| F4 | 7.38 | 6.80 | 3.95 | 3.08 | 13.19 |
| F5 (seen) | 13.69 | 10.38 | 10.26 | 12.74 | 14.38 |

- dev_select every 500 updates: **5.69**, 6.42, 5.78, 6.36, 6.52, 8.20, 7.82, 8.73, 7.66, 7.35, 7.40, 8.93.
- The gap to B is there without the processing branch, so the invariance term at weight 1 is the main suspect, not the branch.
- E is better than C in five of six conditions, most on F5. Weak evidence for the branch: one seed, and best.pt is update 1000 for E, 500 for C.
- The n5 screening started at 17:27:58 UTC, after the secondary outcome above was committed (6dcbe28, 14:40 UTC).

## Noise fold, screening to update 1000, seed 0, dev_select EER in %, mean (reference / F1 / F2)
| run | update 500 | update 1000 |
|---|---|---|
| n5-B | 5.75 (5.51 / 6.03 / 5.73) | 3.70 (3.70 / 3.70 / 3.70) |
| n5-inv1 | 6.09 (6.04 / 6.55 / 5.68) | 8.07 (7.85 / 8.13 / 8.23) |
| n5-inv0.3 | 5.80 (5.88 / 5.98 / 5.55) | 4.14 (4.30 / 4.03 / 4.10) |
| n5-inv0.1 | 5.42 (5.57 / 5.83 / 4.85) | 3.79 (3.96 / 3.80 / 3.60) |

- By the written rule lambda_inv = 0.1 for both full SPLIT runs (n5-p2-inv0.1, n5-p2-tap3nv0.1), chosen before the n5-tap3nv screen ended.
- The error falls with the weight. 0.1 is the smallest value tried, so the trend may only be a return to B. It does not show a benefit.
- Not changed after seeing this: no smaller weight is added. Whether the steadier decision under noise survives at 0.1 is open.

Last screen, n5-tap3nv (lambda_inv 1): update 500 5.62 (5.14 / 5.58 / 6.15), update 1000 **3.55** (3.49 / 3.70 / 3.45), 0.15 below B, too
small to count with one seed. With the same weight and no branch the value is 8.07, so the branch may protect against the strong invariance
term, or 8.07 is a single-checkpoint jump. On the F3 fold the same setting was behind B.

**Addition on 2026-12-29 at about 19:50 UTC, before any full run of this fold ended:** a fourth full run, n5-p2-tap3nv1 (lambda_inv 1), chosen on
dev_select. It is **exploratory**: the decision rule applies to n5-p2-inv0.1 and n5-p2-tap3nv0.1 only. If only this run passes the
0.4-point margin, that is a reason for new seeds of it and B, not a result.

## Noise fold, full run of B (n5-p2-B), seed 0, best.pt from update 1000, dev_probe, in %
| condition | EER | FRR at T0 | SAR at T0 |
|---|---|---|---|
| reference | 3.46 | 1.76 | 4.86 |
| F1 | 3.35 | 2.53 | 4.08 |
| F2 | 3.01 | 2.24 | 3.61 |
| F3 (unseen, omitted) | 3.61 | 4.58 | 3.03 |
| F4 | 4.13 | 3.00 | 4.97 |
| F5 (held out) | **18.77** | 33.88 | 9.93 |

- dev_select mean EER every 500 updates: 5.75, **3.70**, 4.05, 4.24, 5.79, 5.41, 5.10, 4.70, 4.56, 4.71, 4.81, 4.92.
- F5 EER at 5 / 10 / 20 dB: pink 25.3 / 17.8 / 7.2, white 31.6 / 20.1 / 10.3.
- DCF on F5 at T0 0.74, oracle 0.47 (0.26 for p2 B that saw noise in training). For **unseen** noise most of the loss is separation: the mean
  spoof score falls from 5.36 to -2.00, bona fide only moves from -8.53 to -8.09. The earlier finding "mostly the threshold" holds for seen
  noise only, and a processing-aware threshold can recover less here than it seemed to.
- Rule: a SPLIT variant needs 18.37 % or less on F5. Written before any SPLIT result: at this error level 0.4 points may lie inside seed
  noise (it was measured at 9 %), so passing it only triggers the seeds and is not a result.

## Noise fold, inv-only with lambda_inv 0.1 (n5-p2-inv0.1), seed 0, best.pt from update 2000, dev_probe, in %
| condition | EER C | EER B |
|---|---|---|
| reference | 2.88 | 3.46 |
| F1 | 3.03 | 3.35 |
| F2 | 2.39 | 3.01 |
| F3 (unseen, omitted) | 4.18 | 3.61 |
| F4 | 3.62 | 4.13 |
| F5 (held out) | **16.83** | 18.77 |

- **The primary rule is met** (1.94 points below B, limit 0.4). First variant to be below B on a held-out family. It has no processing branch,
  so it says nothing yet for the separation idea.
- No gain at the fixed threshold T0: F5 FRR / SAR / DCF 37.48 / 5.29 / 0.765 for C, 33.88 / 9.93 / 0.743 for B. Oracle DCF 0.43 and 0.47. T1 is open.
- F5 EER at 5 / 10 / 20 dB, C: pink 21.7 / 14.9 / 7.2, white 24.9 / 18.1 / 9.5. The gain is at 5 and 10 dB. C is worse on A12 and A13.
- Speaker bootstrap (236 speakers, 400 draws), C minus B on F5: EER -2.72 to -1.14. It covers test speakers, not training variation.
- Not evidence of invariance: R of bona fide on F5 is 6.82 for C and 2.32 for B.
- dev_select mean EER: 5.42, 3.79, 3.19, **3.06**, 3.68, 4.49, 5.07, 4.58, 4.08, 4.00, 4.19, 4.05. Checkpoints differ (update 2000 and 1000).

**Seeds, fixed on 2026-12-30 after this result and before any seed run:** B and inv0.1 with seeds 1 and 2, same settings and code, in the order
B s1, C s1, B s2, C s2, right after n5-p2-tap3nv0.1. The exploratory n5-p2-tap3nv1 moves behind them. If tap3nv0.1 also meets the rule it gets
seeds 1 and 2 too, before the exploratory run. All seeds are reported, with the per-seed difference to B, whatever they show. Two of the three
pairs are new; seed 0 triggered the seeds and is therefore biased upwards, so seeds 1 and 2 are also reported on their own.

## Noise fold, repaired E with lambda_inv 0.1 (n5-p2-tap3nv0.1), seed 0, best.pt from update 6000, dev_probe EER in %
| condition | E | C inv0.1 | B |
|---|---|---|---|
| reference | 2.77 | 2.88 | 3.46 |
| F1 | 2.89 | 3.03 | 3.35 |
| F2 | 2.56 | 2.39 | 3.01 |
| F3 (unseen, omitted) | 3.00 | 4.18 | 3.61 |
| F4 | 4.03 | 3.62 | 4.13 |
| F5 (held out) | **20.95** | 16.83 | 18.77 |

- **The primary rule is missed** (2.18 points above B), so no extra seeds. E is below B in the other five conditions, F3 included.
- Speaker bootstrap on F5, E minus B: +1.49 to +2.85 (test speakers only).
- Branch: processing from z_a 0.215 / 0.217 (chance 0.20), but bona fide or spoof from z_p 0.771 / 0.881 (chance 0.50). The separation is one-sided.
- Checkpoints are from updates 6000, 2000 and 1000 (E, C, B), so branch effect and training length cannot be told apart.
- dev_select mean EER: 6.45, 4.19, 4.61, 3.37, 4.35, 4.57, 4.85, 3.93, 4.61, 4.13, 3.61, **3.29**.

## Error found on 2026-12-30: scores were rounded by bf16
The last layer ran under bf16 autocast, so scores between 8 and 16 had steps of 0.0625. Bona fide scores lie there, very close together, and
tau sits one or two steps above them. For E one step moves FRR on F5 from 72 to 45 %.

- **All FRR, SAR and DCF values at a fixed threshold above are affected**, those of the F3 fold too, and must not be quoted before rescoring.
- EER barely moves: exact last layer on saved z_a gives F5 18.78 (B), 16.84 (C), 20.98 (E); the largest change is 0.28 (E, reference 3.05).
  Both rule decisions stay.
- Checkpoint selection used the same rounded scores; close calls (E: 3.29 against 3.37) may have gone the other way. Not changed.
- Fix: `spoof_scores` computes the last layer in float64; `scripts/processed_threshold.py` recomputes T0 and T1 and rescores the evaluations.
  The seed runs keep the old code (379a6d4), so training and selection are the same for all seeds. The rescored values are the ones
  reported for every seed; this was fixed before any seed result.

## Noise fold, B seed 1 (n5-p2-s1), best.pt from update 5500, dev_probe EER in %, rescored
| run | update | reference | F1 | F2 | F3 | F4 | F5 (held out) |
|---|---|---|---|---|---|---|---|
| B seed 1 | 5500 | 1.98 | 2.26 | 2.63 | 2.58 | 2.70 | **20.85** |
| B seed 0 | 1000 | 3.41 | 3.39 | 3.10 | 3.61 | 4.12 | 18.78 |
| C inv0.1 seed 0 | 2000 | 2.87 | 3.04 | 2.37 | 4.17 | 3.61 | 16.84 |
| E tap3nv0.1 seed 0 | 6000 | 3.05 | 3.14 | 2.74 | 2.83 | 4.09 | 20.98 |

- **Two seeds of B differ by 2.1 points on F5**, more than the 1.94 points that made inv0.1 pass. The 0.4-point margin was far too small here.
  tap3nv0.1 missed against B seed 0 but is level with B seed 1.
- Runs with an early best.pt have the lower F5 error, late ones the higher (four runs, so only a pattern). Longer training improves the seen
  conditions and may cost robustness to unseen noise. dev_select cannot see this.
- R of bona fide on F5 is 10.93 here and 2.32 for seed 0: R varies too much between seeds to compare methods with one seed.

**Written before any inv0.1 seed result:**
- inv0.1 is called better than B on F5 only if it is below B in seed 1 and in seed 2, and by at least 0.4 points on their mean. Seed 0 does not
  count for this. Even then the claim is "three seeds, one fold, synthetic noise". Otherwise the seed 0 gain is reported as not reproduced.
- Post hoc and exploratory: `scripts/score_last.py` scores the averaged weights at update 6000 for every n5-p2 run (reference, F3, F5), to
  compare at equal training length. It does not change the decision above.

## Noise fold, inv0.1 seed 1 (n5-p2-inv0.1-s1), best.pt from update 5500, dev_probe EER in %, rescored
| run | update | reference | F1 | F2 | F3 | F4 | F5 (held out) |
|---|---|---|---|---|---|---|---|
| inv0.1 seed 1 | 5500 | 2.20 | 2.34 | 2.44 | 2.55 | 2.85 | **17.80** |
| B seed 1 | 5500 | 1.98 | 2.26 | 2.63 | 2.58 | 2.70 | 20.85 |

- **3.05 points below B on F5: the first of the two required seeds is met.** Both checkpoints are from update 5500, so training length does not
  explain it. Speaker bootstrap -4.07 to -2.02 (test speakers only). The other conditions differ by about 0.2 points, in both directions.
- If seed 2 is also below B, the criterion is met whatever the size, because the mean condition is already secured by seed 1.
- **At the fixed threshold T0 it is worse than B on F5** (stored, rounded scores, provisional): FRR 87.9 against 57.3, SAR 0.6 against 2.8, DCF 1.68
  against 1.12. Bona fide reference scores have an SD of only 0.03, tau sits just above them, and a small shift crosses it. T1 will test this.
- R of bona fide on F5 is 18.3 and the effective rank of spoof z_a 1.03: better ranking, not invariance.

## Noise fold, B seed 2 (n5-p2-B-s2), best.pt from update 4000, dev_probe EER in %, rescored
| run | update | reference | F1 | F2 | F3 | F4 | F5 (held out) |
|---|---|---|---|---|---|---|---|
| B seed 2 | 4000 | 3.77 | 3.96 | 3.75 | 4.82 | 4.76 | **19.41** |

- B on F5 over three seeds: mean 19.68, range 18.78 to 20.85. **inv0.1 seed 2 must be below 19.41 to meet the criterion.**
- Weakest B seed on reference and F1 to F4; it learned slowly (dev_select 6.41 at update 1000, best 4.07 at 4000).
- T0 on F5 (stored, rounded scores, provisional): FRR 77.0, SAR 1.3, DCF 1.48. High rejection on noise is therefore not special to inv0.1.

## Noise fold, inv0.1 seed 2 (n5-p2-inv0.1-s2) and the verdict of the seed check
best.pt from update 2500, dev_probe EER in %, rescored: reference 5.38, F1 5.43, F2 4.58, F3 5.64, F4 4.65, **F5 23.50**.

| F5 EER | B | inv0.1 | inv0.1 - B | speaker bootstrap (stored scores) |
|---|---|---|---|---|
| seed 0 (does not count) | 18.78 | 16.84 | -1.94 | |
| seed 1 | 20.85 | 17.80 | -3.05 | -4.07 to -2.02 |
| seed 2 | 19.41 | 23.50 | **+4.09** | +2.81 to +5.39 |
| mean of seeds 1 and 2 | 20.13 | 20.65 | +0.52 | |
| mean of all three | 19.68 | 19.38 | -0.30 | |

- **Verdict by the rule written beforehand: not reproduced.** Both parts fail (below B in both seeds; at least 0.4 lower on average).
- The sign changes between seeds although each speaker interval excludes zero: seed variation is larger than the effect, and a speaker bootstrap on
  one pair of models cannot show that. inv0.1 varies more (16.84 to 23.50) than B (18.78 to 20.85). A single-seed comparison is not evidence here.
- Seed 2 is worse than B on every condition except F4. dev_select was best at 2500 (4.72) and rose to 6.25 at 6000: this run became worse with training.
- T1 (job 95) and update 6000 (job 97) still run. Both are reported, neither can change this verdict; update 6000 is post hoc.

## Second threshold T1 (job 95), noise-fold runs, exact scores
T1 = tau from dev_cal reference + F1 + F2; T0 = tau from dev_cal reference. F5 (held-out noise), FRR and SAR in %:

| run | T0 FRR / SAR / DCF | T1 FRR / SAR / DCF |
|---|---|---|
| B seed 0 | 32.4 / 10.7 / 0.72 | 26.6 / 13.5 / 0.64 |
| B seed 1 | 57.1 / 2.9 / 1.11 | 51.6 / 4.0 / 1.02 |
| B seed 2 | 75.5 / 1.4 / 1.45 | 73.4 / 1.8 / 1.41 |
| inv0.1 seed 0 | 40.1 / 4.6 / 0.81 | 36.9 / 5.4 / 0.76 |
| inv0.1 seed 1 | 83.0 / 0.8 / 1.59 | 79.0 / 1.0 / 1.51 |
| inv0.1 seed 2 | 51.3 / 12.2 / 1.10 | 51.4 / 12.2 / 1.10 |
| tap3nv0.1 seed 0 | 65.4 / 2.4 / 1.27 | 65.4 / 2.4 / 1.27 |

- **Secondary outcome not met:** DCF at T1, mean over three seeds, B 1.02 and inv0.1 1.12; inv0.1 is at least 0.10 lower only in seed 2.
- Calibrating on processed audio of the seen families hardly moves tau, so it does not repair the rejection of unseen noise, for any model.
- These exact values replace the provisional FRR/SAR/DCF from rounded scores given earlier on this page.
- On 2026-12-30 (about 18:35 UTC) the T1 evaluation of the three F3-fold runs was moved behind job 97, for budget reasons, before any of their results existed.

## All noise-fold runs at update 6000 (job 97), post hoc and exploratory
EER in %, averaged weights at the last update; in brackets F5 of the selected best.pt.

| run | reference | F3 | F5 (held out) |
|---|---|---|---|
| B seed 0 / 1 / 2 | 4.67 / 1.92 / 3.93 | 5.39 / 2.53 / 4.52 | 19.61 (18.78) / 20.53 (20.85) / 19.15 (19.41) |
| inv0.1 seed 0 / 1 / 2 | 4.08 / 2.06 / 5.76 | 5.08 / 2.54 / 5.93 | 15.95 (16.84) / 17.66 (17.80) / 18.39 (23.50) |
| tap3nv0.1 seed 0 | 3.05 | 2.83 | 20.98 (20.98, same checkpoint: check passed) |

- F5, inv0.1 - B: -3.66 (-4.48 to -2.86), -2.87 (-3.89 to -1.83), -0.76 (-1.29 to -0.21); mean -2.43 (17.33 against 19.76). Intervals cover test speakers only.
- Against inv0.1: worse on average on reference (3.97 against 3.51) and F3 (4.52 against 4.15), mostly from seed 2; no advantage at a fixed threshold.
- **The verdict stays "not reproduced"**: it was fixed for best.pt, and this table was seen after the results.
- Hypothesis for a new test: dev_select holds no noise and can pick an early checkpoint that is weak on F5. It needs new seeds, with "evaluate at
  update 6000" written down first. It would support the consistency term, not the processing branch.

## Exact EER of the F3-fold runs (float64, recomputed on 2026-12-30 from saved z_a), dev_probe, in %
| run | reference | F1 | F2 | F3 (held out) | F4 | F5 |
|---|---|---|---|---|---|---|
| pilot B seed 0 | 2.64 | 3.10 | 2.85 | 3.59 | 3.62 | 8.60 |
| pilot B seed 1 | 2.39 | 2.71 | 2.63 | 3.30 | 3.24 | 9.01 |
| pilot E seed 0 | 17.23 | 17.97 | 16.58 | 14.21 | 18.38 | 26.73 |
| tap3nv E seed 0 | 3.89 | 4.22 | 4.34 | 4.37 | 5.76 | 12.36 |
| p2 B seed 0 | 3.20 | 3.45 | 3.32 | 4.04 | 3.87 | 10.25 |
| p2 inv C seed 0 | 5.28 | 5.54 | 5.41 | 6.07 | 7.31 | 13.68 |
| p2 tap3nv E seed 0 | 5.46 | 5.30 | 4.65 | 5.51 | 6.65 | 10.38 |

No conclusion changes. Full report with figures (Arabic): https://claude.ai/artifact/H74EmZNpz3pMC6ecb2tskf

## T0 and T1 for f3-p2-B (job 98), exact scores, FRR / SAR in % and DCF
| condition | T0 | T1 |
|---|---|---|
| reference | 2.18 / 4.09 / 0.082 | 1.15 / 6.41 / 0.086 |
| F3 (held out) | 5.71 / 2.83 / 0.137 | 3.45 / 4.69 / 0.112 |
| F5 (seen in training) | 38.84 / 1.95 / 0.758 | 27.93 / 3.58 / 0.567 |

Job 98 was stopped on 2026-12-30 at 21:58:57 UTC at the user's request to stop the pod. **Not done:** T1 for f3-p2-tap3nv-E and f3-p2-inv-C.
Everything from the container disk is on the volume; the rest is in `/workspace/split/archive_root_20261230` (SHA-256 verified).
