"""The single training loop for every preset, plus run directories, checkpoints and resume."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .config import REPO_ROOT, SYNTHETIC, Config, build, digest, identity_dict, to_dict, validate_for_training
from .corpora import load_corpus, partition_dev
from .diagnostics import spectrum
from .folds import REFERENCE, Fold
from .metrics import DCF, eer, select_threshold
from .model import SplitModel
from .objective import (MECHANISM_PRESETS, SplitObjective, grl_alpha, uses_processed_views, uses_processing_branch,
                        uses_source_adversary)
from .processing import OperatorSet
from .records import DEV, TRAIN, audit, fingerprint
from .schedule import TrainingSchedule, choose_view, stable_hash
from .views import EvalView, ViewBuilder, eval_loader, reference_views, train_loader

CHECKPOINT_VERSION = 1


class RunError(RuntimeError):
    pass


# ------------------------------------------------------------------ small I/O helpers
def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("version") != CHECKPOINT_VERSION:
        raise RunError(f"{path}: not a SPLIT checkpoint of version {CHECKPOINT_VERSION}")
    return ckpt


def code_state() -> dict:
    """Git revision and dirty flag if available, and always a hash of the package source."""
    h = hashlib.sha256()
    for p in sorted((REPO_ROOT / "splitlib").glob("*.py")):
        h.update(p.name.encode() + p.read_bytes().replace(b"\r\n", b"\n"))
    state = {"source_sha256": h.hexdigest(), "git_revision": None, "git_dirty": None}
    try:
        def git(*a):
            return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True, check=True).stdout
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() == REPO_ROOT:
            state["git_revision"], state["git_dirty"] = git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        pass
    return state


def environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ("torch", "transformers", "numpy", "scipy", "soundfile", "PyYAML"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RunError("run.device=cuda but CUDA is not available")
    return torch.device(name)


def rng_state() -> dict:
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    version, internal, gauss = random.getstate()
    return {"python": [version, list(internal), gauss], "numpy": [kind, keys.tolist(), pos, has_gauss, cached],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(s: dict) -> None:
    random.setstate((s["python"][0], tuple(s["python"][1]), s["python"][2]))
    np.random.set_state((s["numpy"][0], np.array(s["numpy"][1], dtype=np.uint32), *s["numpy"][2:]))
    torch.set_rng_state(s["torch"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ------------------------------------------------------------------ optimiser
def parameter_groups(model: SplitModel, optim) -> list[dict]:
    """SSL encoder weights at lr_ssl, everything else trainable at lr_other. Disjoint and exhaustive."""
    encoder = getattr(model.frontend, "encoder", None) if model.frontend.is_ssl else None
    ssl = [p for p in encoder.parameters() if p.requires_grad] if encoder is not None else []
    ssl_ids = {id(p) for p in ssl}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in ssl_ids]
    groups = [{"name": "ssl", "params": ssl, "lr": optim.lr_ssl}, {"name": "other", "params": other, "lr": optim.lr_other}]
    ids = [id(p) for g in groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RunError("optimiser parameter groups are not disjoint and exhaustive")
    return [g for g in groups if g["params"]]


def lr_factor(update: int, optim, max_updates: int) -> float:
    """Multiplier of both learning rates for the update with this 0-based index."""
    warm = min(1.0, (update + 1) / optim.warmup) if optim.warmup else 1.0
    return warm * (0.5 * (1 + math.cos(math.pi * update / max_updates)) if optim.schedule == "cosine" else 1.0)


@torch.no_grad()
def update_average(average: SplitModel, model: SplitModel, decay: float, update: int) -> None:
    """Exponential moving average of the weights. The decay grows from 0.18, so the start is forgotten quickly."""
    decay = min(decay, (1 + update) / (10 + update))
    for a, p in zip(average.parameters(), model.parameters()):
        a.lerp_(p, 1 - decay)
    for a, b in zip(average.buffers(), model.buffers()):
        a.copy_(b)


def monitors(out, batch, res) -> dict:
    """What the mechanism presets log beside the losses: consistency per class, the size of each weighted term's gradient at
    z_a, and for the processing branch its accuracy, the adversary's accuracy and the health of z_p."""
    row = {k: float(v) for k, v in res.monitors.items()}
    row["grad_norm_z_a"] = {}
    for name, term in res.weighted.items():
        g = torch.autograd.grad(term, out.z_a, retain_graph=True, allow_unused=True)[0]
        if g is not None:
            row["grad_norm_z_a"][name] = float(torch.linalg.vector_norm(g.float()))
    if out.z_p is not None:
        z = out.z_p.detach().float()
        row["proc_accuracy"] = float((out.proc_logits.argmax(1) == batch.family_index).float().mean())
        row["z_p_variance"] = float(z.var(0).mean())
        row["z_p_effective_rank"] = spectrum(z.cpu().numpy())["effective_rank"]
    if out.adv_logit is not None:
        row["adv_accuracy"] = float(((out.adv_logit > 0).long() == batch.label).float().mean())
    return row


def decision_monitors(model, objective, out, batch, res, step) -> dict:
    """Preset DACL: margins and penalties of this batch, the size of every weighted term's gradient at the logits, its
    direction against the classification gradient at z_a, and the scale of the last layer. Reads the graph, changes nothing."""
    row = {"pairs": objective.describe(out, batch, step), "grad_norm_logit": {}, "grad_cosine_with_cls": {}}
    at_z = {}
    for name, term in res.weighted.items():
        logit, z = torch.autograd.grad(term, (out.spoof_logit, out.z_a), retain_graph=True, allow_unused=True)
        row["grad_norm_logit"][name] = 0.0 if logit is None else float(torch.linalg.vector_norm(logit.float()))
        at_z[name] = z.float().flatten()
    for name, g in at_z.items():
        size = float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(at_z["cls"]))
        if name != "cls":
            row["grad_cosine_with_cls"][name] = float(g @ at_z["cls"]) / size if size > 0 else None
    c = model.spoof_classifier
    row |= {"classifier_norm": float(torch.linalg.vector_norm(c.weight.detach().float())), "classifier_bias": float(c.bias.detach())}
    return row


# ------------------------------------------------------------------ data of one experiment
class ExperimentData:
    """Audited corpus, dev partitions, seen-family operators and the training schedule."""

    def __init__(self, cfg: Config, training: bool = True):
        self.fold = Fold(cfg.processing.held_out, tuple(cfg.processing.omit))
        corpus = load_corpus(cfg, (TRAIN, DEV))
        self.audit = audit(corpus.records, corpus.roots, cfg.data.allowed_speaker_overlap)
        if not self.audit["ok"]:
            raise RunError("data audit failed:\n  " + "\n  ".join(self.audit["errors"]))
        self.corpus, self.dev_partition = partition_dev(corpus, cfg.data.dev_split)
        self.splits_sha256 = fingerprint(self.corpus.records)
        if not training:
            return
        self.operators = OperatorSet(cfg.processing.operators, self.fold.seen)
        if cfg.track != SYNTHETIC:
            self.operators.check_training_parameters()
        pool = [r for r in self.corpus.split(TRAIN) if r.view == REFERENCE]
        avail = self.operators.availability([r.key for r in pool])
        if avail["missing"]:
            detail = {op: f"{len(k)} missing, e.g. {k[0]}" for op, k in avail["missing"].items()}
            raise RunError(f"precomputed pairs are missing for training parents: {detail}")
        self.excluded = sorted(avail["excluded"])          # dropped for every preset, so A-E stay matched
        self.train_records = [r for r in pool if r.key not in avail["excluded"]]
        self.schedule = TrainingSchedule(self.train_records, self.operators, self.fold, cfg.run.seed, cfg.batch.parents)
        self.schedule_sha256 = self.schedule.fingerprint()
        self.builder = ViewBuilder(self.corpus, self.operators, cfg.data.duration_s, cfg.data.short_clip)


def selection_views(data: ExperimentData, conditions: list[str], per_class: int) -> list[EvalView]:
    """dev_select views for choosing the checkpoint. Families are seen ones, on a fixed subset of parents."""
    refs = [r for r in data.corpus.split("dev_select") if r.view == REFERENCE]
    subset = [r for c in (0, 1) for r in sorted((r for r in refs if r.label == c),
                                                key=lambda r: stable_hash("select-parents", r.key))[:per_class]]
    views = reference_views(refs)
    for f in (c for c in conditions if c != REFERENCE):
        if missing := data.operators.availability([r.key for r in subset], f)["missing"]:
            raise RunError(f"train.select_on: no {f} pairs for dev_select ({', '.join(missing)}); leave {f} out")
        for r in subset:
            op, params, op_seed = choose_view(data.operators, r.key, f, "select", 0)
            views.append(EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, r.provenance, f, f, op, params, op_seed))
    return views


def spoof_scores(model: SplitModel, z_a: torch.Tensor) -> torch.Tensor:
    """The last layer in float64. Under bf16 autocast its output has steps of 0.0625 between 8 and 16, so bona fide
    scores pile up on a few values and a fixed threshold becomes meaningless."""
    c = model.spoof_classifier
    return torch.nn.functional.linear(z_a.double(), c.weight.double(), c.bias.double()).squeeze(-1)


@torch.no_grad()
def score_views(model, builder, views, cfg: Config, device, embeddings: bool = False, autocast_scores=None):
    """Scores (float64) in the order of `views`; optionally embeddings. The processing branch runs only
    when embeddings are exported. `autocast_scores`, an array of the same length, receives the last layer's own output."""
    was_training = model.training
    model.eval()
    scores = np.full(len(views), np.nan)
    emb: dict[str, np.ndarray] = {}
    want_p = embeddings and model.head_p is not None
    for idx, wave, lengths in eval_loader(builder, views, cfg.train.eval_batch, cfg.train.num_workers):
        with autocast(cfg.train.amp, device):
            out = model(wave.to(device), lengths.to(device), processing=want_p)
        scores[idx.numpy()] = spoof_scores(model, out.z_a).cpu().numpy()
        if autocast_scores is not None:
            autocast_scores[idx.numpy()] = out.spoof_logit.double().cpu().numpy()
        if embeddings:
            for name in ("h", "z_a", "z_p"):
                v = getattr(out, name)
                if v is not None:
                    v = v.float().cpu().numpy()
                    emb.setdefault(name, np.zeros((len(views), v.shape[1]), np.float32))[idx.numpy()] = v
    model.train(was_training)
    if not np.isfinite(scores).all():
        raise RunError(f"{int((~np.isfinite(scores)).sum())} views have missing or non-finite scores")
    return (scores, emb) if embeddings else scores


def autocast(amp: str, device):
    if amp == "fp16" and device.type != "cuda":
        raise RunError("train.amp=fp16 needs CUDA")
    return torch.autocast(device.type, dtype={"fp16": torch.float16}.get(amp, torch.bfloat16), enabled=amp != "off")


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, cfg: Config, run_dir: Path | None = None):
        """`run_dir=None` starts a new run in a unique directory; otherwise that run is resumed."""
        validate_for_training(cfg)
        self.cfg, self.device = cfg, resolve_device(cfg.run.device)
        autocast(cfg.train.amp, self.device)
        if cfg.run.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
        self.processed = uses_processed_views(cfg.objective.preset)
        self.branch = uses_processing_branch(cfg.objective.preset)
        self.adversary = uses_source_adversary(cfg.objective.preset)
        self.data = ExperimentData(cfg)
        self.selection = selection_views(self.data, cfg.train.select_on, cfg.train.select_parents)
        self.dcf = DCF(cfg.dcf.cost_reject_bonafide, cfg.dcf.cost_accept_spoof, cfg.dcf.prior_spoof)
        resume = load_checkpoint(run_dir / "last.pt") if run_dir else None
        self.model = SplitModel(cfg, architecture=resume["architecture"] if resume else None).to(self.device)
        self.average = copy.deepcopy(self.model).eval().requires_grad_(False) if cfg.train.ema else None
        self.objective = SplitObjective(cfg.objective, cfg.run.seed)
        self.optimizer = torch.optim.AdamW(parameter_groups(self.model, cfg.optim), weight_decay=cfg.optim.weight_decay)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=cfg.train.amp == "fp16")
        self.update, self.skipped, self.clipped, self.best = 0, 0, 0, None
        self.identity = {
            "config_sha256": digest(identity_dict(cfg)), "splits_sha256": self.data.splits_sha256,
            "schedule_sha256": self.data.schedule_sha256, "class_map": self.data.fold.class_map,
            "fold": self.data.fold.label}
        if resume is None:
            seed = stable_hash("train-rng", cfg.run.seed) % 2**63
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            self.run_dir = self._new_run_dir()
        else:
            self.run_dir = run_dir
            self._restore(resume)

    # ---- run directory
    def _new_run_dir(self) -> Path:
        c = self.cfg
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        prefix = "SYNTHETIC-" if c.track == SYNTHETIC else ""
        path = Path(c.run.out_dir) / (f"{prefix}{c.run.name}-{c.objective.preset}-{self.data.fold.label}-s{c.run.seed}-"
                                      f"{stamp}-{os.urandom(3).hex()}")
        path.mkdir(parents=True, exist_ok=False)
        d = self.data
        write_json(path / "config.json", to_dict(c))
        write_json(path / "data_audit.json", {**d.audit, "dev_partition": d.dev_partition})
        write_json(path / "run.json", {
            "synthetic": c.track == SYNTHETIC, "track": c.track, "preset": c.objective.preset,
            "active_weights": self.objective.weights, "seed": c.run.seed, **self.identity,
            "code": code_state(), "environment": environment(), "frontend": self.model.frontend.provenance(),
            "operators": d.operators.provenance(), "parameters": self.model.parameter_counts(),
            "batch": {"parents": c.batch.parents, "views": c.batch.parents * (2 if self.processed else 1),
                      "group_size": c.batch.parents // 2, "accumulate": c.batch.accumulate,
                      "note": "main batch" if c.batch.parents == 64 else
                      "REDUCED GROUPS: group statistics are not equivalent to the P=64 main batch"},
            "train_parents": len(d.train_records), "excluded_parents": len(d.excluded),
            "selection_rule": f"lowest mean EER over {'+'.join(c.train.select_on)} on dev_select; earlier update wins ties"})
        (path / "excluded_parents.txt").write_text("".join(k + "\n" for k in d.excluded), encoding="utf-8")
        return path

    # ---- checkpoints
    def _state(self, full: bool) -> dict:
        s = {"version": CHECKPOINT_VERSION, "config": to_dict(self.cfg), "identity": self.identity,
             "architecture": self.model.frontend.architecture(),
             "model": (self.model if full or self.average is None else self.average).state_dict(),
             "update": self.update, "best": self.best, "calibration": None}
        if full:
            s |= {"optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(), "rng": rng_state(),
                  "average": self.average.state_dict() if self.average is not None else None,
                  "skipped": self.skipped, "clipped": self.clipped, "next_micro_batch": self.update * self.cfg.batch.accumulate}
        return s

    def _restore(self, s: dict) -> None:
        for k, v in self.identity.items():
            if s["identity"][k] != v:
                raise RunError(f"incompatible resume: {k} differs from the checkpoint")
        self.model.load_state_dict(s["model"])
        if self.average is not None:
            self.average.load_state_dict(s["average"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.scaler.load_state_dict(s["scaler"])
        self.update, self.best, self.skipped = s["update"], s["best"], s["skipped"]
        self.clipped = s.get("clipped", 0)               # not recorded before phase 3
        if s["next_micro_batch"] != self.update * self.cfg.batch.accumulate:
            raise RunError("incompatible resume: sampler position")
        # Rows logged after the last checkpoint belong to updates that are repeated now.
        path = self.run_dir / "metrics.jsonl"
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if json.loads(line)["update"] <= self.update]
        path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
        set_rng_state(s["rng"])

    def _log(self, row: dict) -> None:
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")

    # ---- loop
    def _step(self, batches) -> dict:
        acc = self.cfg.batch.accumulate
        self.optimizer.zero_grad(set_to_none=True)
        raw, weighted, total, counts, families, extra = {}, {}, 0.0, {}, {}, {}
        alpha = grl_alpha(self.cfg.objective, self.update, self.cfg.train.max_updates) if self.adversary else None
        monitor = self.cfg.objective.preset in MECHANISM_PRESETS and self._logs(self.update + 1)
        for micro in range(acc):
            batch = next(batches).to(self.device)
            with autocast(self.cfg.train.amp, self.device):
                out = self.model(batch.wave, batch.lengths, processing=self.branch, grl_alpha=alpha)
            res = self.objective(out, batch, (self.update, micro))
            if monitor:                                  # of the last micro-batch; reads the graph, changes nothing
                extra = {"monitors": monitors(out, batch, res), **({"grl_alpha": alpha} if self.adversary else {})}
                if self.cfg.objective.preset == "DACL":
                    extra["monitors"] |= decision_monitors(self.model, self.objective, out, batch, res, (self.update, micro))
            self.scaler.scale(res.total / acc).backward()
            total += float(res.total.detach()) / acc
            for k in res.raw:
                raw[k] = raw.get(k, 0.0) + float(res.raw[k].detach()) / acc
                weighted[k] = weighted.get(k, 0.0) + float(res.weighted[k].detach()) / acc
            counts = res.counts
            for f, n in zip(*np.unique(batch.family_index.cpu().numpy(), return_counts=True)):
                families[str(f)] = families.get(str(f), 0) + int(n)
        self.scaler.unscale_(self.optimizer)
        norms = {name: float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ps])))
                 for name, child in self.model.named_children()
                 if (ps := [p for p in child.parameters() if p.grad is not None])}
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        clip = self.cfg.optim.grad_clip or float("inf")
        norm = float(torch.nn.utils.clip_grad_norm_(params, clip))
        if not np.isfinite(norm) and not self.scaler.is_enabled():
            raise RunError(f"non-finite gradient norm at update {self.update + 1}")
        self.clipped += norm > clip
        factor = lr_factor(self.update, self.cfg.optim, self.cfg.train.max_updates)
        for g in self.optimizer.param_groups:
            g["lr"] = factor * (self.cfg.optim.lr_ssl if g["name"] == "ssl" else self.cfg.optim.lr_other)
        if monitor and self.cfg.objective.preset == "DACL":
            extra |= {"clipped": norm > clip, "learning_rates": {g["name"]: g["lr"] for g in self.optimizer.param_groups}}
            if self.device.type == "cuda":
                extra["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        self.scaler.step(self.optimizer)                 # with fp16, an overflow skips this step
        self.scaler.update()
        if self.average is not None:
            update_average(self.average, self.model, self.cfg.train.ema, self.update)
        self.skipped += not np.isfinite(norm)
        finite = {k: v if np.isfinite(v) else None for k, v in norms.items()}
        return {"loss": total, "raw": raw, "weighted": weighted, "grad_norm": norm if np.isfinite(norm) else None,
                "grad_norms": finite, "micro_batch_counts": counts, "family_views": families,
                "clipped_updates": self.clipped, **extra}

    def _logs(self, update: int) -> bool:
        t = self.cfg.train
        return update % t.log_every == 0 or update == 1 or update % t.eval_every == 0 or update == t.max_updates

    def _select(self) -> dict:
        views = self.selection
        chosen = self.model if self.average is None else self.average
        rounded = np.full(len(views), np.nan) if self.cfg.train.select_scores == "autocast" else None
        exact = score_views(chosen, self.data.builder, views, self.cfg, self.device, autocast_scores=rounded)

        def errors(scores):
            return {c: eer(scores[rows], [views[i].label for i in rows]) for c in self.cfg.train.select_on
                    for rows in [[i for i, v in enumerate(views) if v.condition == c]]}
        by_condition = errors(exact if rounded is None else rounded)
        value = sum(by_condition.values()) / len(by_condition)
        extra = {} if rounded is None else {"exact_by_condition": errors(exact)}
        if self.device.type == "cuda":
            extra["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        improved = self.best is None or value < self.best["dev_select_mean_eer"]
        if improved:
            self.best = {"dev_select_mean_eer": value, "update": self.update}
            save_atomic(self._state(full=False), self.run_dir / "best.pt")
        return {"dev_select_eer": by_condition[REFERENCE], "dev_select_mean_eer": value, "by_condition": by_condition,
                "improved": improved, **extra}

    def fit(self, stop_after: int | None = None) -> bool:
        """Train to max_updates, or pause at the first checkpoint at/after `stop_after`. True = finished."""
        t, acc = self.cfg.train, self.cfg.batch.accumulate
        if self.update < t.max_updates:
            batches = iter(train_loader(self.data.builder, self.data.schedule, self.data.fold, self.processed,
                                        self.update * acc, t.max_updates * acc, t.num_workers))
            self.model.train()
            start = time.time()
            while self.update < t.max_updates:
                row = self._step(batches)
                self.update += 1
                checkpoint = self.update % t.eval_every == 0 or self.update == t.max_updates
                if self._logs(self.update):
                    micro = self.update * acc
                    self._log({"type": "train", "update": self.update, **row, "skipped_updates": self.skipped,
                               "epoch_bonafide": (micro - 1) // self.data.schedule.batches_per_pass(0),
                               "epoch_spoof": (micro - 1) // self.data.schedule.batches_per_pass(1),
                               "parents_total": micro * self.cfg.batch.parents,
                               "views_total": micro * self.cfg.batch.parents * (2 if self.processed else 1),
                               "seconds": round(time.time() - start, 2)})
                    print(f"[{self.cfg.objective.preset}] update {self.update}/{t.max_updates} loss {row['loss']:.4f} "
                          + " ".join(f"{k}={v:.4f}" for k, v in row["raw"].items()), flush=True)
                if checkpoint:
                    sel = self._select()
                    self._log({"type": "select", "update": self.update, **sel})
                    print(f"[{self.cfg.objective.preset}] update {self.update} dev_select EER "
                          f"{100 * sel['dev_select_mean_eer']:.2f}%{' *' if sel['improved'] else ''}", flush=True)
                    save_atomic(self._state(full=True), self.run_dir / "last.pt")
                    if stop_after is not None and self.update >= stop_after and self.update < t.max_updates:
                        return False
        return True


def start_run(cfg: Config) -> Trainer:
    return Trainer(cfg)


def resume_run(run_dir: str | Path) -> Trainer:
    """Continue a run with exactly the configuration it was started with."""
    run_dir = Path(run_dir)
    if not (run_dir / "last.pt").is_file():
        raise RunError(f"{run_dir}: no last.pt to resume from")
    from .config import validate
    cfg = build(Config, json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    validate(cfg)
    return Trainer(cfg, run_dir)


# ------------------------------------------------------------------ calibration
def restore_model(checkpoint: str | Path, device: str = "auto") -> tuple[SplitModel, Config, dict, torch.device]:
    ckpt = load_checkpoint(checkpoint)
    cfg = build(Config, ckpt["config"])
    dev = resolve_device(device)
    model = SplitModel(cfg, architecture=ckpt["architecture"])
    model.load_state_dict(ckpt["model"])
    return model.to(dev).eval(), cfg, ckpt, dev


def calibrate(run_dir: str | Path, device: str = "auto") -> dict:
    """Choose tau once for best.pt on reference views of the dev_cal speakers and store it in best.pt."""
    run_dir = Path(run_dir)
    model, cfg, ckpt, dev = restore_model(run_dir / "best.pt", device)
    if ckpt["calibration"] is not None:
        raise RunError(f"{run_dir}: already calibrated; tau is chosen once and then frozen")
    last = load_checkpoint(run_dir / "last.pt")
    if last["update"] != cfg.train.max_updates:
        raise RunError(f"training stopped at update {last['update']} of {cfg.train.max_updates}; finish it first")
    data = ExperimentData(cfg, training=False)
    if data.splits_sha256 != ckpt["identity"]["splits_sha256"]:
        raise RunError("dev partitions differ from the ones used in training")
    views = reference_views(data.corpus.split("dev_cal"))
    builder = ViewBuilder(data.corpus, None, cfg.data.duration_s, cfg.data.short_clip)
    scores = score_views(model, builder, views, cfg, dev)
    dcf = DCF(cfg.dcf.cost_reject_bonafide, cfg.dcf.cost_accept_spoof, cfg.dcf.prior_spoof)
    cal = {**select_threshold(scores, [v.label for v in views], dcf), "dcf_settings": asdict(cfg.dcf),
           "partition": "dev_cal, reference views only", "checkpoint_update": ckpt["update"],
           "synthetic": cfg.track == SYNTHETIC}
    ckpt["calibration"] = cal
    save_atomic(ckpt, run_dir / "best.pt")
    write_json(run_dir / "calibration.json", cal)
    return cal
