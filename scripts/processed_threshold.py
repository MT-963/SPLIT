"""Second threshold T1 for a finished run: chosen on dev_cal reference, F1 and F2 together (T0 is reference only).

    python scripts/processed_threshold.py --run runs/NAME

Writes calibration_processed.json (both thresholds, and all conditions of existing evaluations at T0 and T1) and
dev_cal_processed.csv next to the checkpoint. best.pt and calibration.json are not changed. Every condition holds the
same parents, so pooling weights them equally. Families that are held out or omitted in the run are refused.
"""
import argparse
import csv
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from splitlib.evaluate import write_scores
from splitlib.folds import REFERENCE
from splitlib.metrics import DCF, rates, select_threshold
from splitlib.processing import OperatorSet
from splitlib.schedule import choose_view
from splitlib.trainer import ExperimentData, RunError, code_state, restore_model, score_views, write_json
from splitlib.views import EvalView, ViewBuilder, reference_views


def processed_threshold(run_dir, families=("F1", "F2"), device="auto") -> dict:
    run_dir = Path(run_dir)
    target = run_dir / "calibration_processed.json"
    if target.exists():
        raise RunError(f"{target} exists; a threshold is chosen once")
    model, cfg, ckpt, dev = restore_model(run_dir / "best.pt", device)
    if ckpt["calibration"] is None:
        raise RunError(f"{run_dir}: not calibrated")
    data = ExperimentData(cfg, training=False)
    if data.splits_sha256 != ckpt["identity"]["splits_sha256"]:
        raise RunError("dev partitions differ from the ones used in training")
    if bad := [f for f in families if f not in data.fold.seen]:
        raise RunError(f"{bad} not seen in this run; a threshold must not use them")
    operators = OperatorSet(cfg.processing.operators, tuple(families))
    refs = [r for r in data.corpus.split("dev_cal") if r.view == REFERENCE]
    views = reference_views(refs)
    for f in families:
        if missing := operators.availability([r.key for r in refs], f)["missing"]:
            raise RunError(f"no {f} pairs for dev_cal ({', '.join(missing)})")
        for r in refs:
            op, params, seed = choose_view(operators, r.key, f, "calibrate", 0)
            views.append(EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, r.provenance, f, f, op, params, seed))
    scores = score_views(model, ViewBuilder(data.corpus, operators, cfg.data.duration_s, cfg.data.short_clip), views, cfg, dev)
    dcf = DCF(cfg.dcf.cost_reject_bonafide, cfg.dcf.cost_accept_spoof, cfg.dcf.prior_spoof)
    t1 = select_threshold(scores, [v.label for v in views], dcf)
    t0 = ckpt["calibration"]
    write_scores(run_dir / "dev_cal_processed.csv", views, scores, t1["tau"])
    out = {"T0": t0, "T1": {**t1, "partition": "dev_cal, " + ", ".join([REFERENCE, *families])},
           "code": code_state(), "evaluations": {}}
    for path in sorted(run_dir.glob("eval/*/scores.csv")):
        by = {}
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                s, l = by.setdefault(row["condition"], ([], []))
                s.append(float(row["score"]))
                l.append({"bonafide": 0, "spoof": 1}.get(row["label"]))
        out["evaluations"][path.parent.name] = {
            c: {name: rates(np.array(s), l, t["tau"], dcf) for name, t in (("T0", t0), ("T1", t1))} for c, (s, l) in by.items()}
    write_json(target, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    r = processed_threshold(a.run, device=a.device)
    print(f"T0 {r['T0']['tau']:.4f}  T1 {r['T1']['tau']:.4f}")
    for name, conditions in r["evaluations"].items():
        print(name)
        for c, m in conditions.items():
            print(f"  {c:10s}" + "".join(f"  {t}: FRR {100 * m[t]['frr']:.2f} SAR {100 * m[t]['sar']:.2f} DCF {m[t]['dcf_at_tau']:.4f}"
                                        for t in ("T0", "T1") if m[t]["dcf_at_tau"] is not None))
