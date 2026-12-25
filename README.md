# SPLIT — S0 implementation (registries, configs, protocol tools, distributed-statistics losses)

Status: **S0 code only.** No model has been trained. Nothing here measures or claims any SPLIT
performance. Full training is not started.

## Layout

| Path | Content |
|---|---|
| `registries/backbones.yaml` | Backbone compliance registry: shortlist of 5 LibriSpeech-pretrained checkpoints, their Libri-Light/MLS counterparts (Track X only), pinned HF revisions, LFS sha256, fairseq URLs, evidence links |
| `registries/checkpoint_lock.json` | Written by `verify_checkpoints.py` on the first download of a fairseq file (no published hash) |
| `registries/datasets.yaml` | Dataset registry with licence status and allowed tracks |
| `registries/operators.yaml` | Operator registry: "one home" per implementation, composites, official C00–C11 mapping, LOFO folds incl. the reduced F3 pilot fold |
| `configs/` | `base.yaml` → `hardware/*.yaml` → `experiment/*.yaml` → `--set a.b=v` |
| `splitlib/config.py` | Config merge and validation (global `per_group_n`, compliance gate, BatchNorm ban, L_cov ablation-only, lock check) |
| `splitlib/registry.py` | Registry loading, compliance check, one-home check, per-fold operator sets with leak check |
| `splitlib/protocol.py` | Track 1 protocol parser, root mapping via `CODEC_SEED`, E-paired extraction with consistency checks |
| `splitlib/splits.py` | Speaker-disjoint Dev-Select / Dev-Cal / Dev-Probe split (gender-stratified, seeded) |
| `splitlib/lock.py` | E-paired lock: refuses access until `data_splits/FREEZE.json` exists |
| `splitlib/dist_stats.py` | L_inv, L_var (per class × view), L_orth, L_cov (ablation) on the global batch with autograd all_gather |
| `splitlib/checkpoints.py` | sha256 verification against registry or lock file |
| `scripts/` | `check_registries.py`, `resolve_config.py`, `verify_checkpoints.py`, `extract_protocol.py`, `make_dev_splits.py` |
| `tests/` | 29 tests, incl. single- vs multi-process (2 and 4 ranks, gloo) loss and gradient equivalence |

## Requirements

Python ≥ 3.10, PyYAML, PyTorch ≥ 2.1 (tested here with 2.15 CPU), pytest.

## Run

```bash
python -m pytest -q tests                      # all tests (CPU, ~10 s)
python scripts/check_registries.py             # registry validation and fold operator sets
python scripts/resolve_config.py configs/base.yaml configs/hardware/multi_gpu_ddp.yaml \
       configs/experiment/s2_pilot_f3_reduced.yaml --out run/config.json

# After downloading ASVspoof5_protocols.tar.gz (Zenodo 10.5281/zenodo.14498691):
python scripts/extract_protocol.py --protocol <eval track 1 protocol file>
python scripts/make_dev_splits.py  --protocol <dev track 1 protocol file>

# After downloading a checkpoint:
python scripts/verify_checkpoints.py --backbone wavlm_base --file pytorch_model.bin --path <local file>
```

The protocol file names inside the tarball were not visible from here; pass the paths explicitly.

## Key rules enforced in code

- Tracks O-C and C1-C accept only backbones with verdict `compliant` and a pinned revision.
- `batch.per_group_n` is the **global** number of samples per (class, view) group; it must divide by `world_size`.
- Gradient accumulation triggers a warning: it never enlarges the statistical batch. A test shows accumulation gives a different gradient.
- Batch-statistics losses gather embeddings from all ranks with `torch.distributed.nn.functional.all_gather`; tests confirm the DDP-averaged gradient equals the single-process full-batch gradient (to 1e-10, float64), and that the test fails if gathering is removed.
- E-paired root ids are written to `data_splits/locked/`; `open_locked_subset` refuses until FREEZE.json exists. Config `data.allow_locked_eval=true` is rejected without it.
- Dev split files are written once and never overwritten by the script.

## What is still placeholder

- Operator parameter values and tool versions in `operators.yaml` (proposed, to be frozen in S0).
- fairseq checkpoint hashes (recorded at first download).
- Noise/RIR corpora (not chosen).
- Training loop, data loader, models and metrics are not in this S0 package yet.
