"""Registries: backbone compliance, operators ("one home" rule), datasets."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml

COMPLIANT_TRACKS = {"O-C", "C1-C"}


class ComplianceError(RuntimeError):
    pass


class RegistryError(ValueError):
    pass


def _load(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------- backbones
def load_backbones(path: str | Path) -> dict[str, dict]:
    reg = _load(path)
    out = {}
    for b in reg["backbones"]:
        if b["id"] in out:
            raise RegistryError(f"duplicate backbone id {b['id']}")
        if b["verdict"] not in {"compliant", "non_compliant", "unverified"}:
            raise RegistryError(f"{b['id']}: bad verdict {b['verdict']}")
        out[b["id"]] = b
    for b in out.values():
        cp = b.get("counterpart_libri_light")
        if cp and cp not in out:
            raise RegistryError(f"{b['id']}: counterpart {cp} missing from registry")
        if cp and out[cp]["verdict"] == "compliant":
            raise RegistryError(f"{b['id']}: Libri-Light counterpart {cp} marked compliant")
    return out


def check_backbone_allowed(backbones: dict[str, dict], backbone_id: str, track: str) -> None:
    if backbone_id not in backbones:
        raise ComplianceError(f"backbone {backbone_id!r} is not in the compliance registry")
    b = backbones[backbone_id]
    if track in COMPLIANT_TRACKS and b["verdict"] != "compliant":
        raise ComplianceError(
            f"backbone {backbone_id!r} has verdict {b['verdict']!r}; only 'compliant' backbones "
            f"may be used in track {track}. Use track X for exploratory runs."
        )
    if track in COMPLIANT_TRACKS and b["source"] == "huggingface" and not b.get("revision"):
        raise ComplianceError(f"backbone {backbone_id!r} has no pinned revision")


def shortlist(backbones: dict[str, dict]) -> list[str]:
    return [k for k, b in backbones.items() if b.get("shortlist")]


# ---------------------------------------------------------------- operators
def load_operators(path: str | Path) -> dict:
    reg = _load(path)
    check_one_home(reg)
    return reg


def check_one_home(reg: dict) -> None:
    """Every implementation id has exactly one family; composites reference known ids."""
    fams = set(reg["families"])
    seen: dict[str, str] = {}
    for imp in reg["implementations"]:
        i, f = imp["id"], imp["family"]
        if f not in fams or f == "composite":
            raise RegistryError(f"implementation {i}: invalid family {f}")
        if i in seen:
            raise RegistryError(f"implementation {i} appears twice (families {seen[i]} and {f})")
        seen[i] = f
    for c in reg.get("composites", []):
        if c["id"] in seen:
            raise RegistryError(f"composite id {c['id']} clashes with an implementation id")
        parts_f = {seen.get(p) for p in c["parts"]}
        if None in parts_f:
            raise RegistryError(f"composite {c['id']} references an unknown implementation")


def fold_operators(reg: dict, fold: str) -> dict[str, list[str]]:
    """Return training / L1 / L2 / L3 implementation ids for a fold and check leakage."""
    fdef = reg["folds"][fold]
    train_f = set(fdef["train_families"])
    held = fdef["heldout_family"]
    by_family = defaultdict(list)
    for imp in reg["implementations"]:
        by_family[imp["family"]].append(imp)

    train, l1, l2 = [], [], []
    for f in train_f:
        for imp in by_family[f]:
            if imp.get("held_out_L2"):
                l2.append(imp["id"])
            elif imp.get("train"):
                train.append(imp["id"])
                if imp.get("heldout_L1"):
                    l1.append(imp["id"])
    l3 = [imp["id"] for imp in by_family[held]]

    leak = set(train) & set(l3)
    if leak:
        raise RegistryError(f"fold {fold}: implementations in both training and L3: {sorted(leak)}")
    # composites whose parts include a training implementation are never L3-clean
    composites = []
    for c in reg.get("composites", []):
        composites.append({"id": c["id"], "contains_train_impl": bool(set(c["parts"]) & set(train))})
    return {"train": sorted(train), "L1": sorted(l1), "L2": sorted(l2), "L3": sorted(l3),
            "composites": composites, "test_only": ["asv5_C11_call"]}


# ---------------------------------------------------------------- datasets
def load_datasets(path: str | Path) -> dict[str, dict]:
    reg = _load(path)
    return {d["id"]: d for d in reg["datasets"]}


def check_dataset_allowed(datasets: dict[str, dict], dataset_id: str, track: str) -> None:
    d = datasets.get(dataset_id)
    if d is None:
        raise ComplianceError(f"dataset {dataset_id!r} not in registry")
    if track not in d.get("allowed_tracks", []):
        raise ComplianceError(f"dataset {dataset_id!r} not allowed in track {track}")
