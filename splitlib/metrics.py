"""Metrics for spoof detection. Internal polarity: higher score = more spoof-like; spoof iff s >= tau."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

POLARITY = "higher = spoof; predict spoof when score >= threshold"


class MetricError(ValueError):
    pass


@dataclass(frozen=True)
class DCF:
    """Normalised detection cost (ASVspoof 5 evaluation package convention)."""
    cost_reject_bonafide: float
    cost_accept_spoof: float
    prior_spoof: float

    def __call__(self, frr, sar):
        r = self.cost_reject_bonafide * (1 - self.prior_spoof)
        a = self.cost_accept_spoof * self.prior_spoof
        return (r * np.asarray(frr) + a * np.asarray(sar)) / min(r, a)


def _split(scores, labels):
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise MetricError("scores and labels must be 1-D and aligned")
    if not np.isfinite(scores).all():
        raise MetricError("non-finite scores")
    bona, spoof = scores[labels == 0], scores[labels == 1]
    if bona.size + spoof.size != scores.size:
        raise MetricError("labels must be 0 (bona fide) or 1 (spoof)")
    return bona, spoof


def error_curve(scores, labels):
    """(thresholds, FRR, SAR) at every distinct operating point. Tied scores always move together.
    FRR = share of bona fide with s >= tau; SAR = share of spoof with s < tau. The last threshold lies
    just above the maximum score (accept everything as bona fide)."""
    bona, spoof = _split(scores, labels)
    if not bona.size or not spoof.size:
        raise MetricError("both classes are required")
    values = np.unique(np.concatenate([bona, spoof]))
    thr = np.append(values, np.nextafter(values[-1], np.inf))
    frr = (bona.size - np.searchsorted(np.sort(bona), thr, side="left")) / bona.size
    sar = np.searchsorted(np.sort(spoof), thr, side="left") / spoof.size
    return thr, frr, sar


def eer(scores, labels) -> float:
    """Mean of FRR and SAR at the operating point where they are closest (ASVspoof convention; if two
    points are equally close, the one with the lower FRR, as in the official package)."""
    _, frr, sar = error_curve(scores, labels)
    gap = np.abs(frr - sar)
    i = int(np.flatnonzero(gap <= gap.min() + 1e-12)[-1])
    return float((frr[i] + sar[i]) / 2)


TIE_RULE = "largest threshold among minimisers of the DCF (fewest bona fide rejections)"


def select_threshold(scores, labels, dcf: DCF) -> dict:
    thr, frr, sar = error_curve(scores, labels)
    cost = dcf(frr, sar)
    i = int(np.flatnonzero(cost <= cost.min() + 1e-12)[-1])
    return {"tau": float(thr[i]), "dcf": float(cost[i]), "frr": float(frr[i]), "sar": float(sar[i]),
            "n_bonafide": int(np.sum(np.asarray(labels) == 0)), "n_spoof": int(np.sum(np.asarray(labels) == 1)),
            "tie_rule": TIE_RULE, "score_direction": POLARITY}


def rates(scores, labels, tau: float, dcf: DCF) -> dict:
    """All metrics that the available labels allow, with counts and a reason for each missing one."""
    scores = np.asarray(scores, dtype=np.float64)
    known = np.array([l is not None for l in labels], dtype=bool)
    lab = np.array([l for l in labels if l is not None], dtype=int)
    bona, spoof = _split(scores[known], lab)
    out = {"n_bonafide": int(bona.size), "n_spoof": int(spoof.size), "n_unlabeled": int((~known).sum()),
           "bonafide_rejected": int((bona >= tau).sum()), "spoof_accepted": int((spoof < tau).sum()),
           "frr": None, "sar": None, "eer": None, "dcf_at_tau": None}
    if bona.size:
        out["frr"] = out["bonafide_rejected"] / bona.size
    if spoof.size:
        out["sar"] = out["spoof_accepted"] / spoof.size
    if bona.size and spoof.size:
        out["eer"] = eer(scores[known], lab)
        out["dcf_at_tau"] = float(dcf(out["frr"], out["sar"]))
    else:
        out["missing_reason"] = "EER and DCF need labeled bona fide and spoof trials in the same condition"
    return out


def condition_report(rows: list[dict], tau: float, dcf: DCF, cosg_comparison: str | None = None) -> dict:
    """`rows`: score, label, condition, parent_key, provenance. Condition 'reference' is the baseline of the
    processed-minus-reference FRR, computed on parents present in both conditions."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"]].append(r)
    ref_bona = {r["parent_key"]: r["score"] for r in groups.get("reference", []) if r["label"] == 0}
    conditions = {}
    for name in sorted(groups, key=lambda c: (c != "reference", c)):
        g = groups[name]
        m = rates([r["score"] for r in g], [r["label"] for r in g], tau, dcf)
        if name != "reference":
            pairs = [(ref_bona[r["parent_key"]], r["score"]) for r in g
                     if r["label"] == 0 and r["parent_key"] in ref_bona]
            m["frr_change_pp"] = None
            m["n_matched_bonafide_parents"] = len(pairs)
            if pairs:
                a = np.array(pairs)
                m["frr_change_pp"] = float(100 * (np.mean(a[:, 1] >= tau) - np.mean(a[:, 0] >= tau)))
        conditions[name] = m
    out = {"tau": tau, "score_direction": POLARITY, "conditions": conditions}
    cosg = [r for r in rows if r["provenance"] == "cosg"]
    if cosg:
        s = np.array([r["score"] for r in cosg])
        block = {"n": len(cosg), "accepted": int((s < tau).sum()), "acceptance_rate": float((s < tau).mean()),
                 "eer": None}
        if cosg_comparison is None:
            block["missing_reason"] = "EER needs an explicitly named bona fide condition (--cosg-comparison)"
        else:
            bona = [r["score"] for r in groups.get(cosg_comparison, []) if r["label"] == 0]
            if not bona:
                raise MetricError(f"no bona fide trials in comparison condition {cosg_comparison!r}")
            block |= {"eer": eer([*bona, *s], [0] * len(bona) + [1] * len(s)),
                      "comparison_population": f"bona fide, condition {cosg_comparison}", "n_comparison": len(bona)}
        out["cosg"] = block
    return out
