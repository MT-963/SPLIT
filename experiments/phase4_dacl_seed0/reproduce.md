# How to reproduce phase 4

Needs the project volume at `/workspace` (pairs, corpus, archived runs) and one 24 GB GPU. About 3.2 h per run, measured in phase 3.

```bash
git clone --branch phase4-dacl <repository> /root/split_p4 && cd /root/split_p4
bash scripts/phase4.sh                  # everything: validation, seven runs, evaluation, report. Stops the pod at the end
bash scripts/phase4.sh validate         # checks and a ten-update smoke test per variant, trains nothing
bash scripts/phase4.sh train            # the runs without the evaluation
bash scripts/phase4.sh evaluate         # all fifteen models, needs the seven finished runs
bash scripts/phase4.sh import-history   # the archived models alone
bash scripts/phase4.sh statistics       # bootstrap again from stored scores
bash scripts/phase4.sh report           # tables and figures again
bash scripts/phase4.sh status           # the queue
```

- **Resume:** the same command as the start. Finished runs are skipped, an interrupted run continues from its own last checkpoint.
- The design is frozen in `experiment_manifest.json`. Code or documents that differ are refused.
- Runs: `/workspace/split/runs/p4-*`. Analysis, scores, figures, queue status: `/workspace/split/phase4`. Log: `/root/split_work/phase4.log`.
- Tests: `python -m pytest -q`. Without a GPU the GPU tests are skipped.
- Margins of the archived models: `python scripts/margin_audit.py /workspace/split`.
