# SPLIT: speech deepfake detection under unseen processing families

Research code for the first experiment: **ASVspoof 5 Track 1, neural codecs (F3) held out, preset B against
preset E**. Frontend, backend, corpus, processing, objective and training policy are changed in YAML only.

**Status.** Everything runs and is tested on synthetic fixtures and randomly initialised encoders. No real
corpus, pretrained checkpoint or GPU has been used yet, and there is no research result in this repository.

## Setup

Python 3.11. ffmpeg with libmp3lame and libopus must be on PATH (F1 codecs).

```bash
# Linux
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
```powershell
# Windows PowerShell. PyPI's Windows torch is CPU-only: install the CUDA build first (selector: pytorch.org)
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
winget install Gyan.FFmpeg
```

Every command below is one line and is the same in bash and PowerShell.

## Offline check (no data, no downloads)

```
python -m pytest -q tests
python -m splitlib smoke --out smoke_out
python -m splitlib swaps --out swaps_out
```

`smoke` trains B and E on generated tones, interrupts and resumes both, calibrates, evaluates a frozen plan,
exports scores and embeddings, and checks single-file inference. Its numbers mean nothing for speech.

## Local paths: `configs/local.yaml`

This is the only file with machine paths. Copy `configs/local.example.yaml` to `configs/local.yaml`
(git-ignored) and edit the corpus protocols, audio folders, pair manifests and `run.out_dir`.

## Get ASVspoof 5 and split it

```
python scripts/get_asvspoof5.py --out /data/asvspoof5
python -m splitlib split -c configs/pilot_f3.yaml -c configs/local.yaml --out data_splits
python -m splitlib audit -c configs/pilot_f3.yaml -c configs/local.yaml
```

The first command downloads protocols, train and dev from Zenodo (58 GB), checks the MD5 sums, unpacks, and prints
the paths for `configs/local.yaml`. After an interruption run it again. `--parts protocols` (21 MB) is enough for
`split`; the evaluation audio (`--parts eval`, 85 GB) is only needed at the very end.

| Partition | From | Used for |
|---|---|---|
| train | official train | training; the held-out family is never applied here |
| dev_select (40 % of dev speakers) | official dev | checkpoint and backbone choice |
| dev_cal (30 %) | official dev | threshold tau, once |
| dev_probe (30 %) | official dev | pilot evaluation, including the held-out family |
| eval | official eval | sealed until `FREEZE.json` exists |

No speaker is in two partitions, and each dev partition has the same share of female and male speakers. `split`
writes one CSV per partition, `speakers.csv` and `report.json`. Training derives the same partitions from the same
seed: `splits_sha256` in `report.json` must equal the value in every `run.json`.

## F3 pilot, B against E

```
python -m splitlib trace -c configs/pilot_f3.yaml -c configs/local.yaml
```

**Processed views.** F1, F2 and F5 run online. F4 (training) and F3 (evaluation only) need files:

```
# F3, dev only: DAC through transformers. Training never opens this manifest.
python -m splitlib make-pairs -c configs/pilot_f3.yaml -c configs/local.yaml --operator dac_16k --split dev --params n_codebooks=12 --out /data/split_pairs/dac --device cuda

# F4, train and dev: enhance every file with your tool (e.g. MetricGAN+), keep the names <utt>.wav or <utt>.flac, 16 kHz mono
python -m splitlib register-pairs -c configs/pilot_f3.yaml -c configs/local.yaml --operator metricganplus --family F4 --split train --split dev --processed-dir /data/split_pairs/metricgan --tool "speechbrain/metricgan-plus-voicebank <version>" --preserves-source yes

python -m splitlib audit -c configs/pilot_f3.yaml -c configs/local.yaml --pairs
```

Without F4 files, add `-c configs/reduced_no_f4.yaml` to every command. That is the reduced exploratory fold
of design v3.2, not a full LOFO fold, and the run is labelled as such.

**Train.** `tau` is calibrated once on dev_cal when training ends.

```
python -m splitlib train -c configs/pilot_f3.yaml -c configs/local.yaml --set objective.preset=B --set run.seed=0
python -m splitlib train -c configs/pilot_f3.yaml -c configs/local.yaml --set objective.preset=E --set run.seed=0
```

Small GPU: add `-c configs/low_memory.yaml` (real groups of 8 instead of 32; not equivalent to the main batch).
An out-of-memory error stops the run; batches are never shrunk silently.

**Resume, calibrate by hand, evaluate.**

```
python -m splitlib train --resume <run_dir>
python -m splitlib calibrate --run <run_dir>
python -m splitlib plan-eval -c configs/pilot_f3.yaml -c configs/local.yaml --partition dev_probe --conditions reference,F1,F2,F3,F5 --out plans/f3_dev_probe.jsonl
python -m splitlib evaluate --run <run_dir_B> --plan plans/f3_dev_probe.jsonl --embeddings
python -m splitlib evaluate --run <run_dir_E> --plan plans/f3_dev_probe.jsonl --embeddings
python -m splitlib diagnose --eval-dir <run_dir>/eval/<plan folder>
python -m splitlib infer --checkpoint <run_dir>/best.pt some.wav
```

`--resume` always continues with the stored configuration. `calibrate` is only needed if training was finished
without it. Use the same plan for B and E. After at least two matched seeds:
`python -m splitlib compare <report.json of every B and E run>`.

**Official evaluation set.** It stays sealed: `plan-eval --partition eval` refuses in tracks O-C and C1-C until
`FREEZE.json` exists. Freezing is one-way.

```
python -m splitlib freeze -c configs/pilot_f3.yaml --runs <all run dirs> --splits-dir data_splits
python -m splitlib plan-eval -c configs/pilot_f3.yaml -c configs/local.yaml --partition eval --conditions native --splits-dir data_splits --out plans/eval_native.jsonl
python -m splitlib export-official --scores <eval dir>/scores.csv --out cm_scores.tsv
```

`native` scores every file as distributed (C00 as `reference`, C01 to C11 separately) and never processes a coded
file again. `export-official` flips the sign, because the official scorer expects higher = bona fide.

**CoSG.** Describe the corpus in a manifest with `provenance: cosg`, evaluate it with `-c <that config>` and
`--cosg-comparison reference`. Without a named bona fide condition only the acceptance rate is reported.

## Swapping components

Add one file or override; the trainer does not change.

| Change | Add to the command |
|---|---|
| WavLM Base / HuBERT Base | `-c configs/swaps/frontend_wavlm.yaml` / `frontend_hubert.yaml` |
| Frozen encoder + learned layer mixture | `-c configs/swaps/frontend_frozen_mixture.yaml` |
| Last 4 blocks trainable | `-c configs/swaps/frontend_last4.yaml` |
| Log-Mel frontend | `-c configs/swaps/frontend_logmel.yaml` |
| Mean/std control backend | `-c configs/swaps/backend_meanstd.yaml` |
| ASVspoof 2019 LA (edit paths) | `-c configs/swaps/corpus_asvspoof2019_la.yaml` |
| Another fold | `--set processing.held_out=F1` |

wav2vec 2.0 Large and data2vec Audio are fairseq releases. Convert them to the transformers format, set
`model.frontend.checkpoint` to the folder and `model.frontend.input_normalize` from its
`preprocessor_config.json`. The first load records the SHA-256; later mismatches are errors.

A new component needs a config dataclass, a class, one line in its table (`FRONTENDS`, `BACKENDS`, `CORPORA`,
`ONLINE`) and tests.

Full matrix, dry run only: `python -m splitlib matrix -c configs/pilot_f3.yaml -c configs/local.yaml --out matrix.json`.

## Rules the code enforces

- Labels: bona fide 0, spoof 1. Score `s = w'z_a + b`; spoof when `s >= tau`.
- Training opens seen-family operators only. The held-out family has no class index anywhere.
- dev is split by speaker into dev_select (checkpoint choice), dev_cal (tau) and dev_probe (pilot evaluation).
- The schedule (parents, crops, families, parameters) is a SHA-256 function of ids, seed and batch index. It is
  identical for A to E and independent of workers and of `PYTHONHASHSEED`.
- L_var and L_orth use sample statistics (correction 1) within source x view groups, in float32. A group with n < 2,
  a missing pair or a non-finite value stops the run. Accumulation does not enlarge the groups.
- Pair files are hashed. A stale file, a missing pair or a wrong family is an error, never identity.
- BatchNorm is replaced by LayerNorm. Axes and other changes from upstream: top of `splitlib/backends.py`.

## Decisions to check

| Topic | Specification | Earlier design (v3.2) | In this code |
|---|---|---|---|
| Pilot backbone | wav2vec 2.0 Base | WavLM Base, final choice on Dev-Select | wav2vec 2.0 Base; WavLM is one swap file |
| F3 fold | F1, F2, F4, F5 seen (5 classes) | F4 omitted in the pilot | full fold; `reduced_no_f4.yaml` gives the old one |
| Small groups | error | skipped and counted | error |
| wav2vec 2.0 Base corpus | check eligibility | fairseq file listed | HF file marked compliant by inference: its card only tags LibriSpeech |
| AASIST readout dropout | open | open | 0 instead of 0.5: independent masks on two views add noise to L_inv and can satisfy L_var |
| Update budget | explicit | set after S1 | 6000 updates, a starting value and not tuned |

## Layout

`splitlib/`: `config`, `records`, `corpora`, `audio`, `processing`, `pairs`, `schedule`, `views`, `frontends`,
`backends`, `heads`, `model`, `objective`, `trainer`, `metrics`, `evaluate`, `diagnostics`, `stats`, `matrix`,
`fixtures`, `smoke`. From S0 and still used: `registry`, `protocol`, `splits`, `lock`, `checkpoints`, and
`scripts/`. `dist_stats` (S0 multi-GPU statistics) is only a cross-check in the tests; training is single-GPU.
