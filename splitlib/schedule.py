"""Deterministic processing schedule.

Everything random about the data (parent order, crop position, family, operator, parameters, noise
seed) is a pure function of stable identifiers, the run seed and the micro-batch index via SHA-256.
It does not depend on Python's hash seed, on the number of workers, or on model RNG, and it is the same
for presets A-E (A ignores the processed views).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from .folds import Fold
from .records import BONAFIDE, SPOOF, Record

SCHEDULE_VERSION = 1


class ScheduleError(ValueError):
    pass


def stable_hash(*parts) -> int:
    """64-bit integer from the string form of `parts`."""
    text = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


@dataclass(frozen=True)
class ViewSpec:
    """One parent segment and one processed view of it."""
    key: str               # parent record key
    slot: int              # position in the batch; also the parent id used for pairing
    epoch: int             # pass over this parent's source class
    crop: int              # stable integer mapped to a start sample once the length is known
    family: str
    operator: str
    params: str            # canonical JSON
    op_seed: int


def choose_view(operators, key: str, family: str, *salt) -> tuple[str, str, int]:
    """Deterministic (operator id, params JSON, seed) for one parent and family."""
    ops = [o for o in operators.by_family[family] if o.id not in operators.pairs or key in operators.pairs[o.id].rows]
    if not ops:
        raise ScheduleError(f"no usable {family} view for {key}")
    op = ops[stable_hash("operator", *salt, key, family) % len(ops)]
    if op.id in operators.pairs:
        rows = operators.pairs[op.id].rows[key]
        params = rows[stable_hash("pair", *salt, key, op.id) % len(rows)].params
    else:
        params = json.dumps({n: v[stable_hash("param", n, *salt, key, op.id) % len(v)]
                             for n, v in sorted(op.params.items())}, sort_keys=True)
    return op.id, params, stable_hash("op-seed", *salt, key, op.id)


class TrainingSchedule:
    def __init__(self, records: list[Record], operators, fold: Fold, seed: int, parents: int):
        self.operators, self.fold, self.seed, self.half = operators, fold, seed, parents // 2
        self.keys = {c: sorted(r.key for r in records if r.label == c) for c in (BONAFIDE, SPOOF)}
        for c, keys in self.keys.items():
            if len(keys) < self.half:
                raise ScheduleError(f"source class {c} has {len(keys)} parents, a batch needs {self.half}")
        if tuple(operators.by_family) != fold.seen:
            raise ScheduleError("training operators must cover exactly the seen families of the fold")
        self._cache: dict[int, tuple[int, list[str]]] = {}

    def _pass(self, label: int, epoch: int) -> list[str]:
        """Order of one pass over a class. The incomplete tail is dropped, so a batch never repeats a parent."""
        cached = self._cache.get(label)
        if cached is None or cached[0] != epoch:
            order = sorted(self.keys[label], key=lambda k: stable_hash("order", self.seed, label, epoch, k))
            self._cache[label] = cached = (epoch, order)
        return cached[1]

    def batches_per_pass(self, label: int) -> int:
        return len(self.keys[label]) // self.half

    def batch(self, index: int) -> list[ViewSpec]:
        specs = []
        for label in (BONAFIDE, SPOOF):
            epoch, pos = divmod(index, self.batches_per_pass(label))
            keys = self._pass(label, epoch)[pos * self.half:(pos + 1) * self.half]
            seen = self.fold.seen
            # identical family counts in both classes; the remainder rotates over micro-batches
            families = [seen[(index * self.half + i) % len(seen)] for i in range(self.half)]
            order = sorted(range(self.half), key=lambda i: stable_hash("family", self.seed, label, index, i))
            for i, key in enumerate(keys):
                family = families[order[i]]
                op, params, op_seed = choose_view(self.operators, key, family, self.seed, epoch)
                specs.append(ViewSpec(key, len(specs), epoch, stable_hash("crop", self.seed, epoch, key),
                                      family, op, params, op_seed))
        return specs

    def fingerprint(self) -> str:
        """Hash of every input of the pure schedule function plus the first realised batches."""
        from .config import digest
        return digest({"version": SCHEDULE_VERSION, "seed": self.seed, "half": self.half, "fold": self.fold.label,
                       "keys": {str(c): k for c, k in self.keys.items()}, "operators": self.operators.fingerprint(),
                       "head": [[asdict(s) for s in self.batch(i)] for i in (0, 1)]})
