"""Evaluation lock for the official E-paired subset.

E-paired root ids are written during S0 (metadata only) to data_splits/locked/. Any code that
needs E-paired audio or scores must call `open_locked_subset`, which refuses unless
data_splits/FREEZE.json exists. FREEZE.json is written only after the full experiment design
and all trained models are frozen, and records their hashes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class LockedSubsetError(PermissionError):
    pass


def freeze_path(splits_dir: str | Path) -> Path:
    return Path(splits_dir) / "FREEZE.json"


def open_locked_subset(splits_dir: str | Path, name: str = "E_paired_roots.txt") -> list[str]:
    fp = freeze_path(splits_dir)
    if not fp.exists():
        raise LockedSubsetError(
            f"{name} is locked: the design and trained models are not frozen "
            f"({fp} does not exist). E-paired must not be used in S0-S3 for any model run.")
    freeze = json.loads(fp.read_text())
    target = Path(splits_dir) / "locked" / name
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != freeze["locked_files"][name]:
        raise LockedSubsetError(f"{name} changed after freezing")
    return data.decode().split()


def write_freeze(splits_dir: str | Path, design_hash: str, model_hashes: dict[str, str]) -> Path:
    locked = Path(splits_dir) / "locked"
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(locked.glob("*.txt"))}
    fp = freeze_path(splits_dir)
    if fp.exists():
        raise FileExistsError("FREEZE.json already exists; freezing is one-way")
    fp.write_text(json.dumps({"design_hash": design_hash, "model_hashes": model_hashes,
                              "locked_files": files}, indent=2))
    return fp
