"""View builder: scheduled parents -> aligned reference / processed audio with labels and metadata."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .audio import SAMPLE_RATE, AudioError, pad_segment, read_audio, segment_bounds
from .corpora import Corpus
from .folds import REFERENCE, Fold
from .processing import OperatorSet, apply_online


@dataclass
class TrainBatch:
    wave: torch.Tensor           # [N, L]
    lengths: torch.Tensor        # [N] valid samples
    label: torch.Tensor          # [N] 0 bona fide, 1 spoof (processed views keep the source label)
    view: torch.Tensor           # [N] 0 reference, 1 processed
    parent_id: torch.Tensor      # [N] equal for the two views of one parent
    family_index: torch.Tensor   # [N] processing class; reference = 0
    keys: list[str]              # parent key per row

    def to(self, device) -> "TrainBatch":
        moved = {f.name: v.to(device, non_blocking=True) for f in dataclasses.fields(self)
                 if isinstance(v := getattr(self, f.name), torch.Tensor)}
        return dataclasses.replace(self, **moved)


class ViewBuilder:
    """Loads one parent segment and derives the processed view from the same segment."""

    def __init__(self, corpus: Corpus, operators: OperatorSet | None, duration_s: float, short_clip: str):
        self.corpus, self.operators, self.short_clip = corpus, operators, short_clip
        self.target = int(round(duration_s * SAMPLE_RATE))
        self.records = {r.key: r for r in corpus.records}

    def _pair_row(self, operator: str, key: str, params: str):
        rows = [r for r in self.operators.pairs[operator].rows.get(key, []) if r.params == params]
        if len(rows) != 1:
            raise AudioError(f"{key}: expected one {operator} pair with params {params}, found {len(rows)}")
        return rows[0]

    def build(self, key: str, crop: int, family: str, operator: str = "", params: str = "{}", op_seed: int = 0,
              with_reference: bool = True) -> dict:
        path = self.corpus.audio_path(self.records[key])
        precomputed = family != REFERENCE and operator in self.operators.pairs
        row = self._pair_row(operator, key, params) if precomputed else None
        x = read_audio(path, expected_sha256=row.parent_sha256 if row else None)
        start, stop = segment_bounds(x.size, self.target, crop)
        out = {"info": {"start": start, "stop": stop}}
        if with_reference or family == REFERENCE:
            out["reference"], out["length"] = pad_segment(x[start:stop], self.target, self.short_clip)
        if family != REFERENCE:
            if precomputed:
                y = self.operators.pairs[operator].load(row, x.size, self.operators.tolerance[operator])[start:stop]
            else:
                y, info = apply_online(operator, x[start:stop], json.loads(params), op_seed)
                out["info"] |= info
            out["processed"], out["length"] = pad_segment(y, self.target, self.short_clip)
        return out


class TrainViews(Dataset):
    """Indexed by ViewSpec (the batch sampler yields lists of specs)."""

    def __init__(self, builder: ViewBuilder, processed: bool):
        self.builder, self.processed = builder, processed

    def __getitem__(self, spec):
        if not self.processed:                    # preset A: same parents and crops, reference view only
            item = self.builder.build(spec.key, spec.crop, REFERENCE)
        else:
            item = self.builder.build(spec.key, spec.crop, spec.family, spec.operator, spec.params, spec.op_seed)
        return spec, self.builder.records[spec.key].label, item


class PairCollate:
    def __init__(self, fold: Fold, processed: bool):
        self.class_map, self.processed = fold.class_map, processed

    def __call__(self, items) -> TrainBatch:
        views = ("reference", "processed") if self.processed else ("reference",)
        rows = [(v, spec, label, item) for v in range(len(views)) for spec, label, item in items]
        return TrainBatch(
            wave=torch.from_numpy(np.stack([item[views[v]] for v, _, _, item in rows])),
            lengths=torch.tensor([item["length"] for _, _, _, item in rows]),
            label=torch.tensor([label for _, _, label, _ in rows]),
            view=torch.tensor([v for v, *_ in rows]),
            parent_id=torch.tensor([spec.slot for _, spec, _, _ in rows]),
            family_index=torch.tensor([self.class_map[spec.family if v else REFERENCE] for v, spec, _, _ in rows]),
            keys=[spec.key for _, spec, _, _ in rows])


class ScheduleSampler:
    """Yields the spec lists of micro-batches [start, stop)."""

    def __init__(self, schedule, start: int, stop: int):
        self.schedule, self.start, self.stop = schedule, start, stop

    def __iter__(self):
        return (self.schedule.batch(i) for i in range(self.start, self.stop))

    def __len__(self):
        return self.stop - self.start


def _loader(dataset, num_workers: int, **kwargs) -> DataLoader:
    # A private generator: creating an iterator must not consume the global (model) RNG.
    return DataLoader(dataset, num_workers=num_workers, generator=torch.Generator().manual_seed(0),
                      pin_memory=torch.cuda.is_available(), prefetch_factor=2 if num_workers else None, **kwargs)


def train_loader(builder, schedule, fold, processed: bool, start: int, stop: int, num_workers: int) -> DataLoader:
    return _loader(TrainViews(builder, processed), num_workers, batch_sampler=ScheduleSampler(schedule, start, stop),
                   collate_fn=PairCollate(fold, processed))


# ------------------------------------------------------------------ evaluation views
@dataclass(frozen=True)
class EvalView:
    key: str
    parent_key: str
    label: int | None
    speaker: str
    attack: str
    provenance: str
    condition: str             # "reference", a family (F1..F5) or a native corpus condition (C01..C11)
    family: str
    operator: str = ""
    params: str = "{}"
    op_seed: int = 0

    @property
    def view_id(self) -> str:
        return "|".join((self.key, self.condition, self.operator, self.params))


class EvalViews(Dataset):
    """Deterministic scoring views: always the first segment of the utterance, one view per item."""

    def __init__(self, builder: ViewBuilder, views: list[EvalView]):
        self.builder, self.views = builder, views
        if len({v.view_id for v in views}) != len(views):
            raise ValueError("duplicate evaluation views")

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        v = self.views[i]
        family = v.family if v.operator else REFERENCE       # native coded files are scored as distributed
        item = self.builder.build(v.key, 0, family, v.operator, v.params, v.op_seed, with_reference=False)
        return i, item["processed" if v.operator else "reference"], item["length"]


def _collate_eval(items):
    idx, waves, lengths = zip(*items)
    return torch.tensor(idx), torch.from_numpy(np.stack(waves)), torch.tensor(lengths)


def eval_loader(builder, views, batch: int, num_workers: int) -> DataLoader:
    return _loader(EvalViews(builder, views), num_workers, batch_size=batch, shuffle=False, collate_fn=_collate_eval)


def reference_views(records) -> list[EvalView]:
    return [EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, r.provenance, REFERENCE, REFERENCE)
            for r in records if r.view == REFERENCE]


def views_fingerprint(views: list[EvalView]) -> str:
    h = hashlib.sha256()
    for v in views:
        h.update(json.dumps(dataclasses.asdict(v), sort_keys=True).encode() + b"\n")
    return h.hexdigest()
