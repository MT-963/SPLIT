"""Full training steps on random audio with the real model: does the batch fit this GPU, and how fast is it?

Needs no corpus. If the batch does not fit, gradient checkpointing (same gradients, more time) is tried.
  python scripts/gpu_check.py -c configs/pilot_f3.yaml -c configs/local.yaml --out gpu_check.json
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

import _path  # noqa: F401
from splitlib.audio import SAMPLE_RATE
from splitlib.config import load_config
from splitlib.folds import Fold
from splitlib.model import SplitModel
from splitlib.objective import SplitObjective, uses_processed_views, uses_processing_branch, uses_source_adversary
from splitlib.trainer import autocast, parameter_groups, resolve_device
from splitlib.views import TrainBatch


def random_batch(cfg, device) -> TrainBatch:
    parents, views = cfg.batch.parents, 2 if uses_processed_views(cfg.objective.preset) else 1
    n, classes = int(cfg.data.duration_s * SAMPLE_RATE), len(Fold(cfg.processing.held_out, tuple(cfg.processing.omit)).class_map)
    slot = torch.arange(parents)
    view = torch.arange(views).repeat_interleave(parents)
    return TrainBatch(
        wave=0.05 * torch.randn(parents * views, n), lengths=torch.full((parents * views,), n),
        label=(slot >= parents // 2).long().repeat(views), view=view, parent_id=slot.repeat(views),
        family_index=torch.where(view == 1, 1 + slot.repeat(views) % (classes - 1), 0), keys=[]).to(device)


def measure(cfg, device, updates: int) -> dict:
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    model = SplitModel(cfg).to(device).train()
    objective = SplitObjective(cfg.objective)
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg.optim), weight_decay=cfg.optim.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp == "fp16")
    batch, branch = random_batch(cfg, device), uses_processing_branch(cfg.objective.preset)
    warmup = 3
    for i in range(warmup + updates):
        if i == warmup:
            sync()
            start = time.time()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.batch.accumulate):
            with autocast(cfg.train.amp, device):
                out = model(batch.wave, batch.lengths, processing=branch,
                            grl_alpha=0.1 if uses_source_adversary(cfg.objective.preset) else None)
            scaler.scale(objective(out, batch, (0, 0)).total / cfg.batch.accumulate).backward()
        scaler.step(optimizer)
        scaler.update()
    sync()
    train = (time.time() - start) / updates
    model.eval()
    wave, lengths = batch.wave[:cfg.train.eval_batch], batch.lengths[:cfg.train.eval_batch]
    with torch.no_grad(), autocast(cfg.train.amp, device):
        model(wave, lengths, processing=False)
        sync()
        start = time.time()
        for _ in range(updates):
            model(wave, lengths, processing=False)
        sync()
    return {"seconds_per_update": train, "scored_files_per_second": updates * len(wave) / (time.time() - start)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.run.device)
    result, fits = {}, False
    for checkpointing in (False, True):
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(
            cfg.model, frontend={**cfg.model.frontend, "gradient_checkpointing": checkpointing}))
        try:
            result, fits = measure(cfg, device, a.updates), True
            break
        except torch.OutOfMemoryError:
            print(f"out of memory with gradient_checkpointing={checkpointing}", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if not fits:
        raise SystemExit("the batch does not fit on this GPU, even with gradient checkpointing")
    gpu = device.type == "cuda"
    result |= {"gradient_checkpointing": checkpointing, "device": torch.cuda.get_device_name(0) if gpu else "cpu",
               "peak_memory_gb": torch.cuda.max_memory_reserved() / 1e9 if gpu else None,
               "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 if gpu else None}
    print(json.dumps(result, indent=2))
    if a.out:
        a.out.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
