"""Speaker-disjoint Dev-Select / Dev-Cal / Dev-Probe split of the ASVspoof 5 dev partition.

Roles (v3.2):
  dev_select : model selection, backbone choice, early stopping, hyperparameters
  dev_cal    : threshold selection and score calibration only
  dev_probe  : H1 processing-shift measurement and S2 pilot evaluation only
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .protocol import Row

DEFAULT_FRACTIONS = {"dev_select": 0.4, "dev_cal": 0.3, "dev_probe": 0.3}


def split_speakers(rows: list[Row], fractions: dict[str, float] | None = None,
                   seed: int = 20261217) -> dict[str, list[str]]:
    fractions = fractions or DEFAULT_FRACTIONS
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    gender: dict[str, set] = defaultdict(set)
    for r in rows:
        gender[r.SPEAKER_ID].add(r.SPEAKER_GENDER)
    multi = [s for s, g in gender.items() if len(g) != 1]
    if multi:
        raise ValueError(f"speakers with inconsistent gender: {multi[:5]}")

    rng = random.Random(seed)
    names = list(fractions)
    out: dict[str, list[str]] = {n: [] for n in names}
    for g in sorted({next(iter(v)) for v in gender.values()}):
        spk = sorted(s for s, v in gender.items() if next(iter(v)) == g)
        rng.shuffle(spk)
        n = len(spk)
        bounds, acc = [], 0.0
        for name in names[:-1]:
            acc += fractions[name]
            bounds.append(round(acc * n))
        start = 0
        for name, end in zip(names, bounds + [n]):
            out[name].extend(spk[start:end])
            start = end
    return {k: sorted(v) for k, v in out.items()}


def check_splits(rows: list[Row], speaker_splits: dict[str, list[str]]) -> dict:
    """Disjointness, coverage and composition report. Raises on overlap or missing speakers."""
    all_spk = {r.SPEAKER_ID for r in rows}
    sets = {k: set(v) for k, v in speaker_splits.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sets[a] & sets[b]:
                raise ValueError(f"speaker overlap between {a} and {b}")
    covered = set().union(*sets.values())
    if covered != all_spk:
        raise ValueError(f"{len(all_spk - covered)} speakers not assigned")

    spk2split = {s: k for k, v in sets.items() for s in v}
    report = {}
    attacks_all = {r.ATTACK_LABEL for r in rows}
    for k in names:
        rs = [r for r in rows if spk2split[r.SPEAKER_ID] == k]
        attacks = Counter(r.ATTACK_LABEL for r in rs)
        report[k] = {
            "n_speakers": len(sets[k]),
            "n_utterances": len(rs),
            "key_counts": dict(Counter(r.KEY for r in rs)),
            "gender_counts_speakers": dict(Counter(
                next(r.SPEAKER_GENDER for r in rs if r.SPEAKER_ID == s) for s in sets[k])) if rs else {},
            "missing_attacks": sorted(attacks_all - set(attacks)),
            "attack_counts": dict(sorted(attacks.items())),
        }
    return report
