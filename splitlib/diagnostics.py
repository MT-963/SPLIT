"""Embedding diagnostics and frozen leakage probes. Never used for checkpoint selection."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .folds import REFERENCE
from .schedule import stable_hash


def spread(z: np.ndarray, parents) -> float:
    """S: mean Euclidean distance between embeddings of different parents (all pairs)."""
    parents = np.asarray(parents)
    if len(set(parents.tolist())) < 2:
        raise ValueError("S needs at least two parents")
    total, count = 0.0, 0
    for i in range(len(z) - 1):
        other = parents[i + 1:] != parents[i]
        total += float(np.linalg.norm(z[i + 1:][other] - z[i], axis=1).sum())
        count += int(other.sum())
    return total / count


def spectrum(z: np.ndarray) -> dict:
    """Effective rank exp(-sum p log p) and first-PC share of the sample covariance."""
    zc = z.astype(np.float64) - z.mean(0, dtype=np.float64)
    lam = np.linalg.svd(zc, compute_uv=False) ** 2
    if lam.sum() <= 1e-20:
        return {"effective_rank": None, "pc1_share": None, "note": "zero spread: spectrum undefined"}
    p = lam / lam.sum()
    q = p[p > 0]
    return {"effective_rank": float(np.exp(-(q * np.log(q)).sum())), "pc1_share": float(p[0])}


def geometry(z: np.ndarray, parents, labels, conditions, max_n: int = 2000) -> dict:
    """Per class c and condition f: A_{c,f}, S_c on reference views, R = A / S (audit section B.2)."""
    z = np.asarray(z, dtype=np.float64)
    parents, labels, conditions = map(np.asarray, (parents, labels, conditions))
    out = {}
    for c, cname in ((0, "bonafide"), (1, "spoof")):
        ref = np.flatnonzero((labels == c) & (conditions == REFERENCE))
        if len(ref) < 2:
            out[cname] = {"note": "fewer than two reference parents"}
            continue
        order = sorted(ref, key=lambda i: stable_hash("geometry", parents[i]))[:max_n]
        s = spread(z[order], parents[order])
        where = {parents[i]: i for i in ref}
        entry = {"S": s, "n_reference": len(ref), "n_used_for_S": len(order), **spectrum(z[ref]), "conditions": {}}
        for f in sorted(set(conditions[labels == c]) - {REFERENCE}):
            idx = [i for i in np.flatnonzero((labels == c) & (conditions == f)) if parents[i] in where]
            if not idx:
                continue
            a = float(np.linalg.norm(z[idx] - z[[where[parents[i]] for i in idx]], axis=1).mean())
            entry["conditions"][f] = {"A": a, "n_pairs": len(idx), "R": a / s if s > 0 else None,
                                      **({} if s > 0 else {"note": "zero spread (collapse): R undefined"})}
        out[cname] = entry
    return out


def probe(x, y, groups, kind: str, seed: int = 0, steps: int = 300, device: str = "cpu") -> dict:
    """Balanced accuracy of a probe trained on frozen embeddings; fit and test groups are disjoint."""
    x, groups = np.asarray(x, dtype=np.float32), np.asarray(groups)
    names, target = np.unique(np.asarray(y), return_inverse=True)
    test = np.array([stable_hash("probe", seed, g) % 10 < 4 for g in groups])
    fit = ~test
    if len(names) < 2 or len(np.unique(target[fit])) != len(names) or len(np.unique(target[test])) != len(names):
        return {"balanced_accuracy": None, "note": "a class is missing from the fit or test groups"}
    mean, std = x[fit].mean(0), x[fit].std(0) + 1e-6
    xf, xt = torch.from_numpy((x[fit] - mean) / std), torch.from_numpy((x[test] - mean) / std)
    yf = torch.from_numpy(target[fit]).to(device)
    xf, xt = xf.to(device), xt.to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d, k = x.shape[1], len(names)
        net = nn.Linear(d, k) if kind == "linear" else nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, k))
        net = net.to(device)                                # initialised on the CPU: the same start on every device
        weight = 1.0 / torch.bincount(yf, minlength=k).float()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            nn.functional.cross_entropy(net(xf), yf, weight=weight).backward()
            opt.step()
        with torch.no_grad():
            pred = net(xt).argmax(1).cpu().numpy()
    truth = target[test]
    recall = [float((pred[truth == j] == j).mean()) for j in range(len(names))]
    return {"balanced_accuracy": float(np.mean(recall)), "chance": 1 / len(names), "classes": names.tolist(),
            "n_fit": int(fit.sum()), "n_test": int(test.sum()),
            "fit_test_groups_disjoint": not set(groups[fit]) & set(groups[test])}


def diagnose(data: dict, held_out: str, seed: int = 0) -> dict:
    """`data` holds aligned arrays: z_a, optional z_p, label, condition, parent_key, speaker."""
    label = np.asarray(data["label"])
    cond, parent, speaker = (np.asarray(data[k]) for k in ("condition", "parent_key", "speaker"))
    use = label >= 0
    out = {"geometry_z_a": geometry(data["z_a"][use], parent[use], label[use], cond[use])}
    # Speaker groups are stricter than parent groups; use them whenever every row has a speaker.
    groups = speaker if (speaker != "").all() else parent
    seen = cond != held_out                                 # the held-out family never enters a probe fit
    out["probe_grouping"] = "speaker" if (speaker != "").all() else "parent"
    out["probe_excluded_condition"] = held_out
    out["processing_from_z_a"] = {k: probe(data["z_a"][seen], cond[seen], groups[seen], k, seed)
                                  for k in ("linear", "mlp")}
    if "z_p" in data:
        m = seen & use
        out["source_from_z_p"] = {k: probe(data["z_p"][m], label[m], groups[m], k, seed) for k in ("linear", "mlp")}
    else:
        out["source_from_z_p"] = "not available: this preset has no processing branch"
    return out
