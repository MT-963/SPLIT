"""Offline end-to-end run on synthetic fixtures. Output proves wiring only; it says nothing about SPLIT."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from .config import Config, build, validate
from .diagnostics import diagnose
from .evaluate import evaluate, export_official, infer, make_plan
from .fixtures import fixture_config, make_fixtures, tiny_ssl
from .trainer import Trainer, calibrate, resume_run

BANNER = "SYNTHETIC FIXTURES - wiring check only, not a research result"


def make_config(raw: dict) -> Config:
    cfg = build(Config, raw)
    validate(cfg)
    return cfg


def smoke(out: str | Path, updates: int = 30) -> dict:
    out = Path(out)
    fx = make_fixtures(out / "fixtures")
    print(BANNER, flush=True)
    (out / "config.yaml").write_text(yaml.safe_dump(fixture_config(fx, preset="B", out_dir=out / "runs")), encoding="utf-8")
    summary = {"synthetic": True, "note": BANNER, "runs": {}}
    plan = out / "plans" / "dev_probe_all.jsonl"
    for preset in ("B", "E"):
        cfg = make_config(fixture_config(fx, preset=preset, out_dir=out / "runs", max_updates=updates,
                                         eval_every=updates // 3))
        trainer = Trainer(cfg)
        trainer.fit(stop_after=updates // 3)                       # interrupt, then continue from last.pt
        resume_run(trainer.run_dir).fit()
        cal = calibrate(trainer.run_dir)
        if not plan.exists():
            make_plan(cfg, "dev_probe", ["reference", "F1", "F2", "F3", "F4", "F5"], plan)
        folder, report = evaluate(trainer.run_dir, plan, embeddings=True)
        export_official(folder / "scores.csv", folder / "official_reference.tsv", "reference")
        with np.load(folder / "embeddings.npz") as z:
            diag = diagnose(dict(z), cfg.processing.held_out)
        (folder / "diagnostics.json").write_text(json.dumps({"synthetic": True, **diag}, indent=2), encoding="utf-8")
        with open(folder / "scores.csv", encoding="utf-8", newline="") as fh:
            first = next(csv.DictReader(fh))
        audio = Path(fx["corpora"]["asvspoof5"]["audio_roots"]["dev"]) / f"{first['key'].rsplit('/', 1)[1]}.flac"
        single = infer(trainer.run_dir / "best.pt", audio)
        if abs(single["score"] - float(first["score"])) > 1e-4:
            raise RuntimeError("single-file inference disagrees with the scored evaluation view")
        rows = [json.loads(line) for line in open(trainer.run_dir / "metrics.jsonl", encoding="utf-8")]
        losses = [r for r in rows if r["type"] == "train"]
        summary["runs"][preset] = {
            "run_dir": str(trainer.run_dir), "loss_first_last": [losses[0]["loss"], losses[-1]["loss"]],
            "components_last": losses[-1]["raw"], "tau": cal["tau"],
            "conditions": {c: {k: m[k] for k in ("frr", "sar", "eer")} for c, m in report["conditions"].items()},
            "inference": single}
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


SWAPS = {
    "logmel + aasist + asvspoof5": {},
    "frontend -> tiny wav2vec2": {"frontend": tiny_ssl()},
    "backend -> meanstd": {"backend": {"name": "meanstd", "proj_dim": 32}},
    "adapter -> asvspoof2019_la": {"corpus": "asvspoof2019_la"},
    "adapter -> manifest": {"corpus": "manifest"},
}


def swaps(out: str | Path) -> dict:
    """Train two updates per single-component swap with the same trainer; only the configuration changes."""
    import hashlib

    import torch
    out = Path(out)
    fx = make_fixtures(out / "fixtures")
    source = Path(__file__).with_name("trainer.py")
    result = {"synthetic": True, "note": BANNER, "swaps": {}}
    for name, change in SWAPS.items():
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        t = Trainer(make_config(fixture_config(fx, out_dir=out / "runs", max_updates=2, eval_every=2, **change)))
        t.fit()
        trace: dict = {}
        with torch.no_grad():
            t.model.eval()(torch.zeros(2, 16000) + 0.01 * torch.randn(2, 16000, generator=torch.Generator().manual_seed(0)),
                           torch.tensor([16000, 16000]), processing=True, trace=trace)
        result["swaps"][name] = {"trace": trace, "parameters": t.model.parameter_counts(),
                                 "best": t.best, "trainer_sha256": before}
    if len({s["trainer_sha256"] for s in result["swaps"].values()}) != 1:
        raise RuntimeError("trainer source changed between swaps")
    (out / "swaps.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
