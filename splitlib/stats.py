"""Planned B-vs-E comparison: seed-paired differences per fold, 95 % t intervals, Holm across folds."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_difference(b, e, confidence: float = 0.95) -> dict:
    """E - B over matched seeds. The interval describes seed-to-seed variation only, not test-set sampling."""
    d = np.asarray(e, dtype=float) - np.asarray(b, dtype=float)
    if d.ndim != 1 or d.size < 2 or len(b) != len(e):
        raise ValueError("at least two matched seeds are required")
    se = d.std(ddof=1) / np.sqrt(d.size)
    half = stats.t.ppf((1 + confidence) / 2, d.size - 1) * se
    if se == 0:
        p = 1.0 if d.mean() == 0 else 0.0
    else:
        p = float(2 * stats.t.sf(abs(d.mean() / se), d.size - 1))
    return {"n_seeds": int(d.size), "mean_difference": float(d.mean()),
            "ci95": [float(d.mean() - half), float(d.mean() + half)], "p": p}


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p_values[name]))
        adjusted[name] = running
    return adjusted


def compare_runs(reports: list[dict]) -> dict:
    """`reports`: evaluation reports of presets B and E. Fold, seed, evaluation plan and split must match."""
    table: dict[str, dict[str, dict[int, dict]]] = {}
    for r in reports:
        cell = table.setdefault(r["fold"], {}).setdefault(r["preset"], {})
        if r["seed"] in cell:
            raise ValueError(f"two reports for {r['fold']} preset {r['preset']} seed {r['seed']}")
        cell[r["seed"]] = r
    folds, p = {}, {}
    for fold, presets in sorted(table.items()):
        if set(presets) != {"B", "E"} or set(presets["B"]) != set(presets["E"]):
            raise ValueError(f"{fold}: needs presets B and E with identical seeds, got "
                             f"{ {k: sorted(v) for k, v in presets.items()} }")
        for field in ("plan_sha256", "splits_sha256", "batch_parents", "max_updates"):
            if len({r[field] for v in presets.values() for r in v.values()}) != 1:
                raise ValueError(f"{fold}: runs differ in {field}; the comparison is not matched")
        seeds, held = sorted(presets["B"]), presets["B"][min(presets["B"])]["held_out"]

        def values(preset, metric):
            out = [presets[preset][s]["conditions"][held][metric] for s in seeds]
            if None in out:
                raise ValueError(f"{fold}: {metric} is missing for condition {held}")
            return out
        res = {"held_out": held, "seeds": seeds,
               "frr_held_out": paired_difference(values("B", "frr"), values("E", "frr")),
               "sar_held_out": paired_difference(values("B", "sar"), values("E", "sar"))}
        cosg = [presets[k][s].get("cosg", {}).get("eer") for k in ("B", "E") for s in seeds]
        if None not in cosg:
            res["cosg_eer"] = paired_difference(cosg[:len(seeds)], cosg[len(seeds):])
        folds[fold], p[fold] = res, res["frr_held_out"]["p"]
    adj = holm(p)
    for fold in folds:
        folds[fold]["frr_held_out"]["p_holm"] = adj[fold]
    return {"difference": "E - B (negative FRR difference favours E)", "correction": "Holm across folds",
            "folds": folds, "synthetic": any(r["synthetic"] for r in reports)}
