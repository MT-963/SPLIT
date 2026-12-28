"""Command line: python -m splitlib <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PAIR_SPLITS = ["train", "dev", "dev_probe", "eval"]


def _show(obj) -> None:
    print(json.dumps(obj, indent=2))


def _params(text: str) -> dict:
    """`name=value,name=value` (no JSON: Windows PowerShell strips inner quotes)."""
    import yaml
    out = {}
    for part in filter(None, text.split(",")):
        name, eq, value = part.partition("=")
        if not eq:
            raise ValueError(f"--params expects name=value, got {part!r}")
        out[name.strip()] = yaml.safe_load(value)
    return out


def _config(a):
    from .config import load_config
    return load_config(a.config, a.set)


def cmd_config(a):
    from .config import to_dict
    _show(to_dict(_config(a)))


def cmd_audit(a):
    from .corpora import load_corpus, partition_dev
    from .records import DEV, EVAL, TRAIN, audit
    cfg = _config(a)
    corpus = load_corpus(cfg, (TRAIN, DEV, EVAL) if a.include_eval else (TRAIN, DEV))
    report = audit(corpus.records, corpus.roots, cfg.data.allowed_speaker_overlap)
    if report["ok"]:
        corpus, report["dev_partition"] = partition_dev(corpus, cfg.data.dev_split)
    if a.pairs and report["ok"]:
        from .folds import Fold
        from .processing import OperatorSet
        fold = Fold(cfg.processing.held_out, tuple(cfg.processing.omit))
        for name, families, split in (("training", fold.seen, TRAIN), ("held_out", (fold.held_out,), "dev_probe")):
            ops = OperatorSet(cfg.processing.operators, families)
            av = ops.availability([r.key for r in corpus.split(split) if r.view == "reference"])
            report[f"pairs_{name}"] = {"families": list(families), "split": split, "excluded": len(av["excluded"]),
                                       "missing": {k: len(v) for k, v in av["missing"].items()}, **ops.provenance()}
            report["ok"] &= not av["missing"]
    _show(report)
    return 0 if report["ok"] else 1


def cmd_split(a):
    from .corpora import write_splits
    _show(write_splits(_config(a), a.out))


def cmd_trace(a):
    import dataclasses

    import torch

    from .config import SYNTHETIC
    from .model import SplitModel
    cfg = _config(a)
    if a.random_init:
        from .registry import load_backbones
        from .config import REGISTRY_DIR
        entry = load_backbones(REGISTRY_DIR / "backbones.yaml")[cfg.model.frontend["backbone"]]
        front = {**cfg.model.frontend, "random_init": entry.get("architecture") or {}, "checkpoint": None}
        cfg = dataclasses.replace(cfg, track=SYNTHETIC, model=dataclasses.replace(cfg.model, frontend=front))
    model, trace = SplitModel(cfg).eval(), {}
    n = int(cfg.data.duration_s * 16000)
    wave = 0.01 * torch.randn(a.batch, n, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        model(wave, torch.full((a.batch,), n), processing=model.head_p is not None, trace=trace)
    _show({"frontend": model.frontend.provenance(), "trace": trace, "parameters": model.parameter_counts()})


def cmd_train(a):
    from .trainer import calibrate, resume_run, start_run
    if bool(a.resume) == bool(a.config):
        raise SystemExit("train needs either -c <config> or --resume <run_dir>")
    if a.resume and a.set:
        raise SystemExit("--set cannot change a resumed run; it continues with its stored configuration")
    trainer = resume_run(a.resume) if a.resume else start_run(_config(a))
    print(f"run directory: {trainer.run_dir}", flush=True)
    if trainer.fit(a.stop_after):
        from .trainer import load_checkpoint
        if load_checkpoint(trainer.run_dir / "best.pt")["calibration"] is None:
            _show(calibrate(trainer.run_dir, trainer.cfg.run.device))
    else:
        print(f"paused; continue with: python -m splitlib train --resume {trainer.run_dir}")


def cmd_calibrate(a):
    from .trainer import calibrate
    _show(calibrate(a.run, a.device))


def cmd_plan(a):
    from .evaluate import make_plan
    _show(make_plan(_config(a), a.partition, a.conditions.split(","), Path(a.out), a.seed, a.splits_dir))


def cmd_evaluate(a):
    from .evaluate import evaluate
    folder, report = evaluate(a.run, a.plan, _config(a) if a.config else None, a.device, a.cosg_comparison, a.embeddings)
    _show(report)
    print(f"written to {folder}")


def cmd_export(a):
    from .evaluate import export_official
    print(f"{export_official(a.scores, a.out, a.condition)} scores written (higher = bona fide)")


def cmd_infer(a):
    from .evaluate import infer
    for path in a.audio:
        _show(infer(a.checkpoint, path, a.device))


def cmd_diagnose(a):
    import numpy as np

    from .diagnostics import diagnose
    folder = Path(a.eval_dir)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    with np.load(folder / "embeddings.npz") as z:
        out = {"synthetic": report["synthetic"], **diagnose(dict(z), report["held_out"], a.seed)}
    (folder / "diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _show(out)


def _pair_corpus(a):
    """Records of the requested splits. dev_probe is cut out of dev exactly as in training."""
    from .corpora import load_corpus, partition_dev
    from .records import DEV
    cfg = _config(a)
    corpus = load_corpus(cfg, tuple(dict.fromkeys(DEV if s == "dev_probe" else s for s in a.split)))
    return partition_dev(corpus, cfg.data.dev_split)[0] if "dev_probe" in a.split else corpus


def cmd_make_pairs(a):
    from .pairs import make_pairs, processor
    corpus = _pair_corpus(a)
    k, n = map(int, a.shard.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"--shard {a.shard}: expected k/n with 0 <= k < n")
    fn, tool, family = processor(a.operator, a.source, a.device)
    _show(make_pairs(corpus, a.split, a.operator, family, fn, tool, [_params(p) for p in a.params or [""]], a.out,
                     shard=(k, n)))


def cmd_register_pairs(a):
    from .pairs import register_pairs
    corpus = _pair_corpus(a)
    _show(register_pairs(corpus, a.split, a.operator, a.family, a.processed_dir, a.tool, _params(a.params),
                         a.preserves_source == "yes", a.delay))


def cmd_freeze(a):
    import hashlib

    from .lock import write_freeze
    from .protocol import sha256_file
    models = {str(r): sha256_file(Path(r) / "best.pt") for r in a.runs}
    design = hashlib.sha256(b"".join(Path(c).read_bytes() for c in a.config)).hexdigest()
    print(f"written: {write_freeze(a.splits_dir, design, models)}")


def cmd_matrix(a):
    from .matrix import generate
    m = generate(a.config, [int(s) for s in a.seeds.split(",")])
    if a.out:
        Path(a.out).write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"dry run: {m['n_runs']} runs, nothing launched")
    for r in m["runs"][:None if a.all else 5]:
        print(r["command"])


def cmd_compare(a):
    from .stats import compare_runs
    _show(compare_runs([json.loads(Path(p).read_text(encoding="utf-8")) for p in a.reports]))


def cmd_smoke(a):
    from .smoke import smoke
    _show(smoke(a.out, a.updates))


def cmd_swaps(a):
    from .smoke import swaps
    _show(swaps(a.out))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m splitlib")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, text, config=None):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        if config is not None:
            s.add_argument("-c", "--config", action="append", default=[], required=config, help="YAML file (repeatable)")
            s.add_argument("--set", action="append", default=[], metavar="a.b=value", help="override (repeatable)")
        return s

    add("config", cmd_config, "print the resolved, validated configuration", True)
    s = add("audit", cmd_audit, "check protocols, files, speakers and leakage", True)
    s.add_argument("--include-eval", action="store_true")
    s.add_argument("--pairs", action="store_true", help="also check precomputed pair coverage")
    s = add("split", cmd_split, "write the train / dev_select / dev_cal / dev_probe lists (needs protocols only)", True)
    s.add_argument("--out", required=True)
    s = add("trace", cmd_trace, "print tensor shapes and parameter counts", True)
    s.add_argument("--random-init", action="store_true", help="same architecture without pretrained weights")
    s.add_argument("--batch", type=int, default=2)
    s = add("train", cmd_train, "train one run, then calibrate tau; or --resume", False)
    s.add_argument("--resume", metavar="RUN_DIR")
    s.add_argument("--stop-after", type=int, help="pause at the first checkpoint at/after this update")
    s = add("calibrate", cmd_calibrate, "choose tau once on dev_cal")
    s.add_argument("--run", required=True)
    s.add_argument("--device", default="auto")
    s = add("plan-eval", cmd_plan, "freeze an evaluation plan", True)
    s.add_argument("--partition", required=True, choices=["dev_probe", "eval"])
    s.add_argument("--conditions", required=True, help="comma list: reference,F1..F5 or native")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--splits-dir", help="directory with FREEZE.json (needed for eval)")
    s = add("evaluate", cmd_evaluate, "score a frozen plan at the transferred threshold", False)
    s.add_argument("--run", required=True)
    s.add_argument("--plan", required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("--embeddings", action="store_true")
    s.add_argument("--cosg-comparison", help="condition whose bona fide trials are compared with CoSG")
    s = add("export-official", cmd_export, "ASVspoof 5 score file (sign flipped)")
    s.add_argument("--scores", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--condition")
    s = add("infer", cmd_infer, "score single audio files")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("audio", nargs="+")
    s = add("diagnose", cmd_diagnose, "geometry and leakage probes on exported embeddings")
    s.add_argument("--eval-dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s = add("make-pairs", cmd_make_pairs, "run a built-in codec or enhancer over a split and index the pairs", True)
    s.add_argument("--operator", required=True)
    s.add_argument("--split", action="append", required=True, choices=PAIR_SPLITS, help="repeatable; dev includes dev_probe")
    s.add_argument("--params", action="append", help="e.g. n_codebooks=8 (repeat for several settings)")
    s.add_argument("--out", required=True)
    s.add_argument("--source", help="local model directory instead of the default repository")
    s.add_argument("--device", default="cpu")
    s.add_argument("--shard", default="0/1", metavar="K/N", help="only part K (from 0) of N; one --out per part")
    s = add("register-pairs", cmd_register_pairs, "index processed files made with another tool", True)
    for flag in ("--operator", "--processed-dir", "--tool"):
        s.add_argument(flag, required=True)
    s.add_argument("--family", required=True, choices=["F1", "F2", "F3", "F4", "F5"])
    s.add_argument("--split", action="append", required=True, choices=PAIR_SPLITS, help="repeatable; dev includes dev_probe")
    s.add_argument("--preserves-source", required=True, choices=["yes", "no"], help="speaker and content preserved?")
    s.add_argument("--params", default="", help="name=value,name=value")
    s.add_argument("--delay", type=int, help="known delay in samples; default: estimated per file")
    s = add("freeze", cmd_freeze, "write FREEZE.json (one-way) before opening the evaluation set")
    s.add_argument("-c", "--config", action="append", required=True)
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--splits-dir", required=True)
    s = add("matrix", cmd_matrix, "print the A-E x folds x seeds matrix (never launches)")
    s.add_argument("-c", "--config", action="append", required=True)
    s.add_argument("--seeds", default="0,1,2,3,4")
    s.add_argument("--out")
    s.add_argument("--all", action="store_true")
    s = add("compare", cmd_compare, "paired B-E comparison with 95%% intervals and Holm correction")
    s.add_argument("reports", nargs="+")
    s = add("smoke", cmd_smoke, "offline synthetic end-to-end run")
    s.add_argument("--out", required=True)
    s.add_argument("--updates", type=int, default=30)
    s = add("swaps", cmd_swaps, "offline demonstration of component swaps by configuration")
    s.add_argument("--out", required=True)
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
