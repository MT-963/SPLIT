"""Frozen evaluation plans, scoring at the transferred threshold, score export and single-file inference."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .audio import SAMPLE_RATE, pad_segment, read_audio, segment_bounds
from .config import SYNTHETIC, Config
from .corpora import load_corpus, partition_dev
from .folds import FAMILIES, REFERENCE, Fold
from .lock import freeze_path
from .metrics import DCF, POLARITY, condition_report
from .processing import OperatorSet
from .records import DEV, DEV_PARTITIONS, EVAL, TRAIN, audit, fingerprint
from .schedule import choose_view
from .trainer import RunError, code_state, restore_model, score_views, write_json
from .views import EvalView, ViewBuilder, reference_views, views_fingerprint

SCORE_COLUMNS = ["view_id", "key", "parent_key", "condition", "family", "operator", "params", "label", "attack",
                 "provenance", "speaker", "score", "predicted"]
NAMES = {0: "bonafide", 1: "spoof", None: ""}


# ------------------------------------------------------------------ plans
def _corpus_for(cfg: Config, partition: str):
    if partition in DEV_PARTITIONS:
        # Partition from train + dev exactly as in training, so speakers cannot move between roles.
        return partition_dev(load_corpus(cfg, (TRAIN, DEV)), cfg.data.dev_split)[0]
    if partition != EVAL:
        raise RunError(f"evaluation partition must be one of {(*DEV_PARTITIONS, EVAL)}")
    return load_corpus(cfg, (EVAL,))


def make_plan(cfg: Config, partition: str, conditions: list[str], out: Path, seed: int = 0,
              splits_dir: str | None = None) -> dict:
    """Write an immutable list of views. `conditions`: 'reference', families F1..F5 (our operators, applied to
    reference records only) or 'native' (every record exactly as the corpus distributes it)."""
    if partition in ("dev_cal", "dev_select"):
        raise RunError(f"{partition} is reserved for {'calibration' if partition == 'dev_cal' else 'model selection'} "
                       "on reference views; evaluate on dev_probe or eval")
    if partition == EVAL and cfg.track in ("O-C", "C1-C"):
        if not splits_dir or not freeze_path(splits_dir).exists():
            raise RunError("the evaluation partition is sealed until the design and models are frozen: run "
                           "`python -m splitlib freeze` first and pass --splits-dir")
    if "native" in conditions and len(conditions) > 1:
        raise RunError("'native' cannot be combined with other conditions")
    bad = [c for c in conditions if c not in (REFERENCE, "native", *FAMILIES)]
    if bad or not conditions or len(set(conditions)) != len(conditions):
        raise RunError(f"invalid condition list {conditions}")
    meta_path = out.with_suffix(".meta.json")
    if out.exists() or meta_path.exists():
        raise RunError(f"{out} exists; evaluation plans are never overwritten")
    corpus = _corpus_for(cfg, partition)
    records = corpus.split(partition)
    report = audit(corpus.records, corpus.roots, cfg.data.allowed_speaker_overlap)
    if not report["ok"]:
        raise RunError("data audit failed:\n  " + "\n  ".join(report["errors"]))
    views, excluded, operators = [], {}, None
    refs = [r for r in records if r.view == REFERENCE]
    if conditions == ["native"]:
        views = [EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, r.provenance,
                          r.transform or r.family, r.family) for r in records]
    else:
        families = tuple(c for c in conditions if c != REFERENCE)
        operators = OperatorSet(cfg.processing.operators, families) if families else None
        if REFERENCE in conditions:
            views += reference_views(refs)
        for f in families:
            avail = operators.availability([r.key for r in refs], f)
            if avail["missing"]:
                raise RunError(f"{f}: precomputed pairs missing for {partition} parents: "
                               f"{ {op: len(k) for op, k in avail['missing'].items()} }")
            usable = [r for r in refs if r.key not in avail["excluded"]]
            excluded[f] = len(refs) - len(usable)
            for r in usable:
                op, params, op_seed = choose_view(operators, r.key, f, "eval", seed)
                # Neural resynthesis of bona fide speech is CoRS; a processed spoof keeps its own provenance.
                provenance = "cors" if f == "F3" and r.label == 0 else r.provenance
                views.append(EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, provenance, f, f, op,
                                      params, op_seed))
    if not views:
        raise RunError("the plan contains no views")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(asdict(v), sort_keys=True) + "\n" for v in views)
    meta = {"plan_sha256": views_fingerprint(views), "partition": partition, "conditions": conditions, "seed": seed,
            "n_views": len(views), "excluded_not_source_preserving": excluded, "corpus": cfg.data.corpus["name"],
            "records_sha256": fingerprint(records), "duration_s": cfg.data.duration_s,
            "short_clip": cfg.data.short_clip, "synthetic": cfg.track == SYNTHETIC, "audit": report["not_performed"],
            "operators_sha256": operators.fingerprint() if operators else None}
    write_json(meta_path, meta)
    return meta


def read_plan(path: str | Path) -> tuple[list[EvalView], dict]:
    path = Path(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    with open(path, encoding="utf-8") as fh:
        views = [EvalView(**json.loads(line)) for line in fh]
    if views_fingerprint(views) != meta["plan_sha256"]:
        raise RunError(f"{path} was modified after it was frozen")
    return views, meta


# ------------------------------------------------------------------ evaluation
def write_scores(path: Path, views: list[EvalView], scores, tau: float) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SCORE_COLUMNS)
        for v, s in zip(views, scores):
            w.writerow([v.view_id, v.key, v.parent_key, v.condition, v.family, v.operator, v.params, NAMES[v.label],
                        v.attack, v.provenance, v.speaker, repr(float(s)), NAMES[int(s >= tau)]])


def evaluate(run_dir: str | Path, plan: str | Path, data_cfg: Config | None = None, device: str = "auto",
             cosg_comparison: str | None = None, embeddings: bool = False) -> tuple[Path, dict]:
    """Score a frozen plan with the calibrated best checkpoint. tau is read, never chosen, here.
    `data_cfg` supplies corpus roots and pair manifests if they differ from the training configuration."""
    run_dir = Path(run_dir)
    model, cfg, ckpt, dev = restore_model(run_dir / "best.pt", device)
    cal = ckpt["calibration"]
    if cal is None:
        raise RunError(f"{run_dir}: not calibrated; run `python -m splitlib calibrate --run {run_dir}`")
    views, meta = read_plan(plan)
    source = data_cfg or cfg
    if meta["synthetic"] != (cfg.track == SYNTHETIC):
        raise RunError("synthetic fixtures and research runs must not be mixed")
    if (meta["duration_s"], meta["short_clip"]) != (cfg.data.duration_s, cfg.data.short_clip):
        raise RunError("the plan was frozen with a different segment policy than the model was trained with")
    if meta["corpus"] != source.data.corpus["name"]:
        raise RunError(f"the plan belongs to corpus {meta['corpus']!r}")
    corpus = _corpus_for(source, meta["partition"])
    if fingerprint(corpus.split(meta["partition"])) != meta["records_sha256"]:
        raise RunError("the corpus records changed since the plan was frozen")
    families = tuple(f for f in FAMILIES if any(v.operator and v.family == f for v in views))
    operators = OperatorSet(source.processing.operators, families) if families else None
    if (operators.fingerprint() if operators else None) != meta["operators_sha256"]:
        raise RunError("operators or pair files changed since the plan was frozen")
    out = run_dir / "eval" / f"{Path(plan).stem}-{meta['plan_sha256'][:8]}"
    if cosg_comparison:
        out = out.with_name(out.name + f"-cosg-vs-{cosg_comparison}")
    out.mkdir(parents=True, exist_ok=False)
    builder = ViewBuilder(corpus, operators, cfg.data.duration_s, cfg.data.short_clip)
    scores, emb = score_views(model, builder, views, cfg, dev, embeddings=True) if embeddings else \
        (score_views(model, builder, views, cfg, dev), None)
    write_scores(out / "scores.csv", views, scores, cal["tau"])
    if emb is not None:
        np.savez_compressed(out / "embeddings.npz", **emb, score=scores,
                            label=np.array([-1 if v.label is None else v.label for v in views]),
                            **{k: np.array([getattr(v, k) for v in views])
                               for k in ("view_id", "parent_key", "speaker", "condition", "operator", "params")})
    dcf = DCF(**{k: cal["dcf_settings"][k] for k in ("cost_reject_bonafide", "cost_accept_spoof", "prior_spoof")})
    rows = [{"score": float(s), "label": v.label, "condition": v.condition, "parent_key": v.parent_key,
             "provenance": v.provenance} for v, s in zip(views, scores)]
    fold = Fold(cfg.processing.held_out, tuple(cfg.processing.omit))
    report = {"synthetic": cfg.track == SYNTHETIC, "preset": cfg.objective.preset, "seed": cfg.run.seed,
              "fold": fold.label, "held_out": fold.held_out, "seen": list(fold.seen),
              "partition": meta["partition"], "corpus": meta["corpus"], "plan_sha256": meta["plan_sha256"],
              "splits_sha256": ckpt["identity"]["splits_sha256"], "checkpoint_update": ckpt["update"],
              "batch_parents": cfg.batch.parents, "max_updates": cfg.train.max_updates, "code": code_state(),
              "threshold_source": cal["partition"], "dcf_settings": cal["dcf_settings"],
              **condition_report(rows, cal["tau"], dcf, cosg_comparison)}
    write_json(out / "report.json", report)
    return out, report


def export_official(scores_csv: str | Path, out: str | Path, condition: str | None = None) -> int:
    """ASVspoof 5 evaluation-package format (`filename<TAB>cm-score`). The official scorer expects
    higher = bona fide, so the sign is flipped here and nowhere else."""
    with open(scores_csv, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if condition is None or r["condition"] == condition]
    names = [r["key"].rsplit("/", 1)[1] for r in rows]
    if not rows or len(set(names)) != len(names):
        raise RunError("official export needs exactly one score per utterance; select one --condition")
    if Path(out).exists():
        raise RunError(f"{out} exists")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("filename\tcm-score\n")
        fh.writelines(f"{n}\t{-float(r['score'])!r}\n" for n, r in zip(names, rows))
    return len(rows)


@torch.no_grad()
def infer(checkpoint: str | Path, audio: str | Path, device: str = "auto") -> dict:
    """Score one file. Needs no pair, no processing label, and never runs the processing branch."""
    model, cfg, ckpt, dev = restore_model(checkpoint, device)
    x = read_audio(audio, resample=True)
    target = int(round(cfg.data.duration_s * SAMPLE_RATE))
    start, stop = segment_bounds(x.size, target)
    wave, n = pad_segment(x[start:stop], target, cfg.data.short_clip)
    out = model(torch.from_numpy(wave)[None].to(dev), torch.tensor([n], device=dev))
    score, cal = float(out.spoof_logit.double()), ckpt["calibration"]
    return {"audio": str(audio), "score": score, "score_direction": POLARITY,
            "tau": cal["tau"] if cal else None,
            "prediction": NAMES[int(score >= cal["tau"])] if cal else None,
            "note": None if cal else "checkpoint is not calibrated: no decision",
            "segment_samples": [start, stop], "file_samples_16k": int(x.size), "synthetic": cfg.track == SYNTHETIC}
