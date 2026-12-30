"""EER of the averaged weights at the end of training (last.pt), to compare runs at equal training length.

    python scripts/score_last.py --run runs/NAME --plan plans/f5_dev_probe.jsonl --conditions reference,F3,F5

Reads last.pt and a frozen plan; writes last_eer.json and last_scores.csv beside it. No threshold is chosen or used.
"""
import argparse
import csv
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from splitlib.config import Config, build
from splitlib.evaluate import _corpus_for, read_plan
from splitlib.folds import FAMILIES
from splitlib.metrics import eer
from splitlib.model import SplitModel
from splitlib.processing import OperatorSet
from splitlib.trainer import RunError, code_state, load_checkpoint, resolve_device, score_views, write_json
from splitlib.views import ViewBuilder


def score_last(run_dir, plan, conditions, device="auto") -> dict:
    run_dir = Path(run_dir)
    target = run_dir / "last_eer.json"
    if target.exists():
        raise RunError(f"{target} exists")
    ckpt = load_checkpoint(run_dir / "last.pt")
    cfg, dev = build(Config, ckpt["config"]), resolve_device(device)
    if ckpt["update"] != cfg.train.max_updates:
        raise RunError(f"training stopped at update {ckpt['update']}")
    model = SplitModel(cfg, architecture=ckpt["architecture"])
    model.load_state_dict(ckpt["model"] if ckpt["average"] is None else ckpt["average"])
    model = model.to(dev).eval()
    views, meta = read_plan(plan)
    if missing := set(conditions) - {v.condition for v in views}:
        raise RunError(f"the plan has no {sorted(missing)}")
    families = tuple(f for f in FAMILIES if any(v.operator and v.family == f for v in views))
    operators = OperatorSet(cfg.processing.operators, families) if families else None
    if (operators.fingerprint() if operators else None) != meta["operators_sha256"]:
        raise RunError("operators or pair files changed since the plan was frozen")
    views = [v for v in views if v.condition in conditions]
    builder = ViewBuilder(_corpus_for(cfg, meta["partition"]), operators, cfg.data.duration_s, cfg.data.short_clip)
    scores = score_views(model, builder, views, cfg, dev)
    with open(run_dir / "last_scores.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["view_id", "condition", "label", "score"])
        w.writerows([v.view_id, v.condition, v.label, repr(float(s))] for v, s in zip(views, scores))
    out = {"update": ckpt["update"], "averaged_weights": ckpt["average"] is not None, "plan_sha256": meta["plan_sha256"],
           "code": code_state(), "eer": {}}
    for c in conditions:
        i = np.array([v.condition == c for v in views])
        out["eer"][c] = eer(scores[i], np.array([v.label for v in views])[i])
    write_json(target, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--conditions", default="reference,F3,F5")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    r = score_last(a.run, a.plan, a.conditions.split(","), a.device)
    print(a.run, "update", r["update"], "  ".join(f"{c} {100 * e:.2f}" for c, e in r["eer"].items()))
