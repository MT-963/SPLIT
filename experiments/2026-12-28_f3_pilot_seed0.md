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
| E | 19.73 | 21.48 | 30.11 | 29.05 | 25.09 | 24.84 | 22.46 | 42.79 | **19.45** | see run | see run | 31.04 |

B is unstable between checkpoints (2.91 to 23.15), so a small B/E difference from one seed means nothing.
E fits the training data (cls loss about 0.004) but does not generalise to dev_select. Cause unknown.

## dev_probe, B (best.pt, update 3500; threshold from dev_cal), in %
| condition | EER | FRR | SAR |
|---|---|---|---|
| reference | 2.64 | 1.58 | 3.71 |
| F1 | 3.09 | 2.60 | 3.53 |
| F2 | 2.87 | 1.76 | 4.33 |
| F3 (held out) | 3.59 | 5.51 | 2.37 |
| F4 | 3.62 | 3.26 | 4.01 |
| F5 | 8.62 | 45.83 | 0.70 |

dev_probe, E: pending.

## Decisions and why
- E was left to finish with unchanged settings, so that B and E stay matched.
- Code review (objective, pairing, evaluation path) on 2026-12-28 found no error that explains E. It was a reading, not a proof.
- Next, decided after seeing E on dev_select and before any E result on F3: `scripts/screen.py`, 500 updates each of C, D, E with all
  extra weights 0.1, and E with lambda_var 0.1, compared on dev_select only. The held-out family is not used to choose weights.
