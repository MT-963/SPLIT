"""Signed clean-logit margins of the archived seed-0 models, from stored scores only. Nothing is trained or scored.

    python scripts/margin_audit.py /workspace/split --out /workspace/split/phase4/margin_audit.json

Reads the exact float64 dev_cal scores that phase 3 stored (phase3/embeddings/cal-*/<model>.<policy>.npz) and, for the
selected checkpoints of B, C and E, dev_cal_processed.csv of their archived run. dev_cal only: no dev_probe, no F3, F4 or F5.
margin = (2 y - 1) * s, y = 1 for spoof. "Correct" means margin > 0, the eligibility rule of D2, D3 and D5 at threshold 0.
Labels come from the archived CSV of B. Their order is checked by recomputing T0 and comparing it, its FRR and its SAR with
the value recorded in experiments/phase3_seed0/evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from phase3_evaluate import CAL, dcf_of, find_controls, load  # noqa: E402
from splitlib.config import Config, build  # noqa: E402
from splitlib.metrics import select_threshold  # noqa: E402

DESIGN = ROOT / "experiments/phase3_seed0"
MODELS = ("B", "C", "E", "INV-MSE", "INV-COS", "INV-REAL", "INV-FAKE", "SPLIT-GRL")
PERCENTILES = (10, 25, 50, 75, 90, 95)
LEVELS = (2.0, 5.0, 10.0)
CLASSES = {"bonafide": 0, "spoof": 1}


def read_csv(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """condition -> (labels, scores), in file order."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    column = next(k for k in rows[0] if k in ("label", "source_label", "true_label"))
    out = {}
    for c in CAL:
        part = [r for r in rows if r["condition"] == c]
        out[c] = (np.array([CLASSES[r[column]] for r in part]), np.array([float(r["score"]) for r in part]))
    return out


def describe(margin: np.ndarray) -> dict:
    """Distribution among correct samples, and the share of them at or above each level."""
    ok = margin[margin > 0]
    return {"n": int(margin.size), "correct": float(np.mean(margin > 0)),
            "percentiles": {f"p{p}": float(v) for p, v in zip(PERCENTILES, np.percentile(ok, PERCENTILES))},
            "saturated": {f"{m:g}": float(np.mean(ok >= m)) for m in LEVELS}}


def penalties(clean: np.ndarray, processed: np.ndarray) -> dict:
    """What D2 (target m) and D3 (target min(clean margin, m)) would do on these pairs, per level."""
    out = {}
    for m in LEVELS:
        eligible = clean > 0
        fixed = np.where(eligible, np.maximum(m - processed, 0), 0)
        adaptive = np.where(eligible, np.maximum(np.minimum(clean, m) - processed, 0), 0)
        out[f"{m:g}"] = {"fixed_active": float(np.mean(fixed > 0)), "adaptive_active": float(np.mean(adaptive > 0)),
                         "targets_differ": float(np.mean(eligible & (clean < m))),
                         "fixed_mean": float(np.mean(fixed**2)), "adaptive_mean": float(np.mean(adaptive**2))}
    return out


def audit(store: Path) -> dict:
    runs = find_controls(store, DESIGN)
    files = {m: next((f for f in (r / "dev_cal_processed.csv", r.parent / "dev_cal_processed.csv") if f.exists()), None)
             for m, r in runs.items()}
    reference = read_csv(files["B"])
    dcf = dcf_of(build(Config, load(runs["B"] / "config.json")))
    out = {}
    for model in MODELS:
        for policy in ("last", "best"):
            recorded = load(DESIGN / "evaluation" / f"{model}.{policy}.json")["thresholds"]["T0"]
            stored = {c: store / "phase3/embeddings" / f"cal-{c}" / f"{model}.{policy}.npz" for c in CAL}
            if all(f.exists() for f in stored.values()):
                scores, source = {c: np.load(f)["score"] for c, f in stored.items()}, str(stored[CAL[0]].relative_to(store))
            elif policy == "best" and files.get(model):
                scores, source = {c: s for c, (_, s) in read_csv(files[model]).items()}, str(files[model].relative_to(store))
            else:
                out[f"{model}.{policy}"] = {"missing": "no stored scores (identical weights to the other policy, or never stored)"}
                continue
            labels = {c: reference[c][0] for c in CAL}
            t0 = select_threshold(scores[CAL[0]], labels[CAL[0]], dcf)
            for k in ("tau", "frr", "sar"):
                if abs(t0[k] - recorded[k]) > 1e-9:
                    raise SystemExit(f"{model}.{policy}: T0 {k} {t0[k]} differs from the recorded {recorded[k]}")
            margin = {c: (2 * labels[c] - 1) * scores[c] for c in CAL}
            pick = {n: labels[CAL[0]] == c for n, c in CLASSES.items()}
            out[f"{model}.{policy}"] = {
                "source": source, "T0": t0["tau"], "clean": {n: describe(margin[CAL[0]][i]) for n, i in pick.items()},
                "pairs": {c: {n: penalties(margin[CAL[0]][i], margin[c][i]) for n, i in pick.items()} for c in CAL[1:]}}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = audit(a.store)
    print("model.policy    class     correct% " + " ".join(f"{'p%d' % q:>7}" for q in PERCENTILES) + "   >=2%   >=5%  >=10%")
    for key, r in result.items():
        for n, d in r.get("clean", {}).items():
            print(f"{key:15} {n:9} {100 * d['correct']:7.2f}  " + " ".join(f"{v:7.2f}" for v in d["percentiles"].values())
                  + " " + " ".join(f"{100 * v:6.2f}" for v in d["saturated"].values()))
    print("\nshare of clean/processed pairs, % : penalty active D2, active D3, targets differ")
    for key, r in result.items():
        for c, by in r.get("pairs", {}).items():
            for n, levels in by.items():
                print(f"{key:15} {c} {n:9} " + "  ".join(f"m={m}: {100 * v['fixed_active']:5.2f} {100 * v['adaptive_active']:5.2f} "
                                                         f"{100 * v['targets_differ']:5.2f}" for m, v in levels.items()))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
