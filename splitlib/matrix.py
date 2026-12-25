"""Dry-run generator for the A-E x five folds x matched seeds matrix. It never launches anything."""
from __future__ import annotations

import shlex

from .folds import FAMILIES
from .objective import PRESETS

ANALYSIS_PLAN = {
    "primary_endpoint": "bona fide FRR on the held-out family at the threshold transferred from dev_cal",
    "comparison": "E - B, paired by seed within each fold; 95% t interval; Holm correction across the five folds",
    "hypotheses_not_results": ["FRR(E) < FRR(B) in at least 3 of 5 folds",
                               "CoSG EER(E) - CoSG EER(B) <= +1 percentage point"],
}


def generate(configs: list[str], seeds: list[int], presets=tuple(PRESETS), folds=FAMILIES) -> dict:
    if len(set(seeds)) < 5:
        raise ValueError("the matrix needs at least 5 distinct matched seeds")
    base = " ".join(f"-c {shlex.quote(c)}" for c in configs)
    runs = [{"fold": f, "preset": p, "seed": s, "command":
             f"python -m splitlib train {base} --set processing.held_out={f} --set objective.preset={p} --set run.seed={s}"}
            for f in folds for s in sorted(set(seeds)) for p in presets]
    return {"dry_run": True, "n_runs": len(runs), "runs": runs, "analysis_plan": ANALYSIS_PLAN}
