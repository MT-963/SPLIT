# Experiments

One folder per experiment: `README.md` (setup, results, decisions and reasons) and the small original files of every run.

| Date | Experiment | Question | State |
|---|---|---|---|
| 2026-12-28 | [F3 pilot, seed 0](2026-12-28_f3_pilot_seed0/README.md) | Does SPLIT (E) beat plain augmentation (B) on an unseen neural codec? | E as designed fails; repaired E is close to B but behind it; stable training next |
| 2026-12-31 | [Phase 3, seed 0](phase3_seed0/protocol.md) | Which mechanism helps on unseen noise: consistency form, class weighting, source adversary? | done 2027-01-01: INV-COS and INV-REAL pass the screening rule (one seed, not confirmed); [analysis](phase3_seed0/final_analysis.md) |

Layout of a folder:

```
README.md              what was done, why, and the result
<run>/config.json      every setting
<run>/run.json         code version, packages, GPU, data fingerprints
<run>/metrics.jsonl    losses every 20 updates, dev_select EER at every checkpoint
<run>/calibration.json decision threshold from dev_cal
<run>/report.json      EER, FRR and SAR per condition on dev_probe
<run>/diagnostics.json what the embeddings still reveal about the processing
summary.csv            EER of all runs
```

Checkpoints (`best.pt`, `last.pt`), `embeddings.npz` and the per-file `scores.csv` are too large for git. They stay on the
RunPod volume in `/workspace/split/runs`.
