"""Phase 4 (DACL): seven new variants with seed 0 against the eight archived models of the noise fold.

  python scripts/phase4.py freeze           write configs, diffs, inventory and manifest (once, before training)
  python scripts/phase4.py validate         preflight and a ten-update smoke test of every variant; trains nothing
  python scripts/phase4.py run              validate, the seven runs one after the other, evaluation, report. The same command
                                            continues after an interruption (started by scripts/phase4.sh)
  python scripts/phase4.py train            the same without the evaluation
  python scripts/phase4.py evaluate         score and analyse all fifteen models (needs the seven finished runs)
  python scripts/phase4.py import-history   the eight archived models alone, from stored scores where they exist
  python scripts/phase4.py statistics       the paired speaker bootstrap again, from stored scores
  python scripts/phase4.py report           tables and figures again, from the stored analysis
  python scripts/phase4.py status           the queue, from the volume

New files go to <store>/runs/p4-* and <store>/phase4 only. Everything older on the volume is only read. Nothing of dev_probe
is scored before the seventh run has finished.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import phase3                                                                          # noqa: E402
from phase3 import TimeLimit, difference, load, nested, sha                            # noqa: E402
from pod import CONDITIONS, newest_slot, read_marker, say, stop_pod                    # noqa: E402

HERE = ROOT / "experiments/phase4_dacl_seed0"
PHASE3 = ROOT / "experiments/phase3_seed0"
SOURCE = PHASE3 / "training_logs/INV-COS/config.json"       # every new configuration is this one plus the declared changes
HISTORICAL = ("B", "C", "E", "INV-MSE", "INV-COS", "INV-REAL", "INV-FAKE", "SPLIT-GRL")
MARGIN = 10.0                                                # m of D2-D5; the brief had 2, changed before training (protocol.md)
BASE = {"objective.preset": "DACL", "objective.lambda_inv": None, "objective.inv_distance": None}
DAC = {"objective.lambda_dac": 0.1, "objective.dac_margin": MARGIN, "objective.dac_threshold": 0.0}
# id -> (run name, changed settings), in execution order
VARIANTS = {
    "H1-PRED-KL": ("p4-h1-pred-kl", {**BASE, "objective.lambda_skl": 0.5}),
    "H2-HAN-ADAPTED": ("p4-h2-han-adapted", {**BASE, "objective.lambda_skl": 0.5, "objective.lambda_feat": 0.1,
                                             "objective.pair_weight_bonafide": 0.4, "objective.pair_weight_spoof": 1.0}),
    "D1-DIRECTIONAL": ("p4-d1-directional", {**BASE, "objective.lambda_dir": 0.1, "objective.dir_delta": 0.0}),
    "D2-FIXED-MARGIN": ("p4-d2-fixed-margin", {**BASE, **DAC, "objective.dac_target": "fixed"}),
    "D3-ADAPTIVE-DAC": ("p4-d3-adaptive-dac", {**BASE, **DAC, "objective.dac_target": "adaptive"}),
    "D4-COS-DAC": ("p4-d4-cos-dac", {"objective.preset": "DACL", **DAC, "objective.dac_target": "adaptive"}),
    "D5-SHUFFLED-DAC": ("p4-d5-shuffled-dac", {**BASE, **DAC, "objective.dac_target": "shuffled"}),
}
MODELS = (*HISTORICAL, *VARIANTS)
# variant -> the models it is compared with (brief, sections 9 and 17); INV-COS is the primary historical comparison
COMPARISONS = {
    "H1-PRED-KL": ["INV-COS", "B", "INV-REAL"],
    "H2-HAN-ADAPTED": ["INV-COS", "B", "H1-PRED-KL", "INV-REAL", "INV-FAKE"],
    "D1-DIRECTIONAL": ["INV-COS", "B", "H1-PRED-KL"],
    "D2-FIXED-MARGIN": ["INV-COS", "B"],
    "D3-ADAPTIVE-DAC": ["INV-COS", "B", "D2-FIXED-MARGIN", "D5-SHUFFLED-DAC", "D1-DIRECTIONAL", "H1-PRED-KL", "H2-HAN-ADAPTED",
                        "INV-REAL", "C"],
    "D4-COS-DAC": ["INV-COS", "B", "D3-ADAPTIVE-DAC", "H2-HAN-ADAPTED", "INV-REAL", "C"],
    "D5-SHUFFLED-DAC": ["INV-COS", "B"],
}


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ freeze
def inventory() -> dict:
    """The eight archived models: identity, and the hash of every file about them that the repository holds."""
    controls, out = load(PHASE3 / "historical_controls.json"), {}
    for m in HISTORICAL:
        logs = ROOT / controls[m]["folder"] if m in controls else PHASE3 / "training_logs" / m
        run = load(logs / "run.json")
        files = [f for f in sorted(logs.iterdir()) if f.is_file()]
        files += [f for d in ("evaluation", "diagnostics") for f in sorted((PHASE3 / d).glob(f"{m}.*"))]
        out[m] = {"preset": run["preset"], "active_weights": run["active_weights"], "seed": run["seed"],
                  **{k: run[k] for k in ("config_sha256", "splits_sha256", "schedule_sha256", "fold", "train_parents")},
                  "training_source_sha256": run["code"]["source_sha256"], "logs": str(logs.relative_to(ROOT)),
                  "archived_evaluation": controls.get(m, {}).get("evaluation"),
                  "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files}}
    return out


def variant_config(name: str) -> dict:
    from splitlib.config import Config, build, to_dict, validate
    run_name, changes = VARIANTS[name]
    raw = load(SOURCE)
    for k, v in {"run.name": run_name, **changes}.items():
        nested(raw, k, v)
    cfg = build(Config, raw)
    validate(cfg)
    return to_dict(cfg)


def freeze(out: Path = HERE) -> dict:
    from splitlib.config import Config, build, digest, identity_dict, to_dict
    from splitlib.trainer import code_state
    if (out / "experiment_manifest.json").exists():
        raise SystemExit(f"{out}/experiment_manifest.json exists: the design is frozen once")
    history = inventory()
    for field in ("splits_sha256", "schedule_sha256", "fold", "train_parents", "seed"):
        if len({r[field] for r in history.values()}) != 1:
            raise SystemExit(f"the archived models differ in {field}")
    write(out / "historical_control_inventory.json", history)
    experiments = []
    for d in ("configs", "configuration_diffs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for order, (name, (run_name, changes)) in enumerate(VARIANTS.items(), 1):
        cfg = variant_config(name)
        path = out / "configs" / f"{run_name}.yaml"
        path.write_text(f"# {name}: frozen before training. Derived from {SOURCE.relative_to(ROOT)}.\n"
                        + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        for other in ("INV-COS", "B"):
            old = to_dict(build(Config, load(ROOT / history[other]["logs"] / "config.json")))
            changed = difference(old, cfg)
            if other == "INV-COS" and set(changed) - {"run.name", *changes}:
                raise SystemExit(f"{name}: undeclared differences {changed}")
            lines = [f"# {name} against {other}", "", f"| setting | {other} | {name} |", "|---|---|---|",
                     *(f"| `{k}` | {a} | {b} |" for k, (a, b) in changed.items()), "", "Every setting that is not listed is identical."]
            (out / "configuration_diffs" / f"{name}_vs_{other}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        experiments.append({"order": order, "id": name, "run_name": run_name, "seed": 0, "changes": changes,
                            "config": f"configs/{run_name}.yaml", "config_file_sha256": sha(path),
                            "config_sha256": digest(identity_dict(build(Config, cfg))), "compared_with": COMPARISONS[name]})
    shared = history["INV-COS"]
    manifest = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seeds": [0], "updates": 6000,
                "splitlib_source_sha256": code_state()["source_sha256"],
                "expected": {**{k: shared[k] for k in ("splits_sha256", "schedule_sha256", "fold", "train_parents")},
                             "plan_sha256": load(PHASE3 / "experiment_manifest.json")["expected"]["plan_sha256"]},
                "checkpoint_policies": {"A": "best.pt, lowest dev_select mean EER over reference, F1, F2",
                                        "B": "last.pt, averaged weights at update 6000 (primary)"},
                "primary_endpoint": "F5 DCF at T1, policy B", "primary_historical_comparison": "INV-COS",
                "documents_sha256": {n: sha(out / n) for n in ("protocol.md", "hypothesis_and_comparisons.md")},
                "experiments": experiments}
    write(out / "experiment_manifest.json", manifest)
    return manifest


def check_frozen(out: Path = HERE) -> dict:
    """Refuse to run anything that is not what was frozen, and notice any change to an archived result."""
    from splitlib.trainer import code_state
    manifest, history = load(out / "experiment_manifest.json"), load(out / "historical_control_inventory.json")
    problems = [f"{e['config']} changed" for e in manifest["experiments"] if sha(out / e["config"]) != e["config_file_sha256"]]
    problems += [f"{n} changed" for n, h in manifest["documents_sha256"].items() if sha(out / n) != h]
    problems += [f"archived {f} changed" for r in history.values() for f, h in r["files_sha256"].items() if sha(ROOT / f) != h]
    if code_state()["source_sha256"] != manifest["splitlib_source_sha256"]:
        problems.append("splitlib changed")
    if [e["id"] for e in manifest["experiments"]] != list(VARIANTS):
        problems.append("the list of experiments changed")
    if problems:
        raise RuntimeError("not the frozen design: " + "; ".join(problems))
    return manifest


# ------------------------------------------------------------------ the pod
class Queue(phase3.Queue):
    """The phase 3 queue with the phase 4 design. Training, saving to the volume and resuming are the same code."""

    def __init__(self, a):
        self.a, self.store, self.local = a, a.store.resolve(), a.local.resolve()
        self.out = self.store / "phase4"
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest = check_frozen(a.design)
        self.started, self.took = time.time(), []

    def note(self, **event) -> None:
        super().note(**event)
        self.queue_status()

    def queue_status(self) -> dict:
        """queue_status.json: one row per experiment, from the journal and the copies on the volume."""
        journal, rows = read_marker(self.out / "journal.json") or [], []
        for e in self.manifest["experiments"]:
            mine = [r for r in journal if r.get("id") == e["id"]]
            saved = [s for s in (self.store / "runs").glob(f"{e['run_name']}-*") for s in [newest_slot(s)] if s]
            row = {"order": e["order"], "id": e["id"], "state": "waiting", "update": 0, "starts": [r["utc"] for r in mine if r["event"] == "start"]}
            if mine:
                row["state"] = {"start": "running or interrupted", "finished": "finished", "FAILED": "failed"}[mine[-1]["event"]]
                row |= {k: mine[-1][k] for k in ("error", "run", "hours", "seconds_per_update") if k in mine[-1]}
                row["ended"] = mine[-1]["utc"] if mine[-1]["event"] != "start" else None
            if saved:
                log = [json.loads(x) for x in (saved[0][0] / "metrics.jsonl").read_text().splitlines()]
                train = [r for r in log if r["type"] == "train"]
                row |= {"update": log[-1]["update"], "skipped_updates": train[-1]["skipped_updates"] if train else None}
            rows.append(row)
        status = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiments": rows,
                  "last_event": journal[-1] if journal else None}
        write(self.out / "queue_status.json", status)
        return status

    def restore(self) -> None:
        for saved in sorted((self.store / "runs").glob("p4-*")):
            last, target = newest_slot(saved), self.local / "runs" / saved.name
            if last is None or target.exists():
                continue
            partial = target.with_name(f".{saved.name}")
            shutil.rmtree(partial, ignore_errors=True)
            for name in last[1]["files"]:
                (partial / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(last[0] / name, partial / name)
            partial.rename(target)
            say(f"restored {saved.name}")

    def preflight(self, plan: Path) -> None:
        import torch
        from splitlib.config import Config, build
        from splitlib.model import SplitModel
        from splitlib.trainer import ExperimentData, environment, lr_factor, parameter_groups
        history, rows = load(self.a.design / "historical_control_inventory.json"), []

        def check(name, found, expected):
            rows.append({"check": name, "expected": expected, "found": found, "ok": found == expected})

        def start(cfg) -> dict:
            model = SplitModel(cfg)
            h = hashlib.sha256()
            for k, v in model.state_dict().items():
                h.update(k.encode() + v.cpu().numpy().tobytes())
            return {"initial_weights_sha256": h.hexdigest(), "parameters": model.parameter_counts()["all"],
                    "groups": [[g["name"], g["lr"], sum(p.numel() for p in g["params"])] for g in parameter_groups(model, cfg.optim)],
                    "learning_rate_factors": [lr_factor(u, cfg.optim, cfg.train.max_updates) for u in (0, 299, 300, 3000, 5999)]}
        want = self.manifest["expected"]
        data = ExperimentData(self.cfg(self.manifest["experiments"][0]))
        for k, v in {"splits_sha256": data.splits_sha256, "schedule_sha256": data.schedule_sha256, "fold": data.fold.label,
                     "train_parents": len(data.train_records), "plan_sha256": load(plan.with_suffix(".meta.json"))["plan_sha256"]}.items():
            check(k, v, want[k])
        check("held-out family absent from training and selection", sorted({"F3", "F5"} & {*data.fold.seen, *self.cfg(
            self.manifest["experiments"][0]).train.select_on}), [])
        old_run = load(ROOT / history["INV-COS"]["logs"] / "run.json")
        check("processing operators", json.loads(json.dumps(data.operators.provenance())), old_run["operators"])
        del data
        with torch.no_grad():
            base = start(build(Config, load(ROOT / history["B"]["logs"] / "config.json")))
            check("trainable parameters of B", base["parameters"], old_run["parameters"]["all"])
            for e in self.manifest["experiments"]:
                check(f"initial weights, parameter groups and learning rates of {e['id']} equal those of B", start(self.cfg(e)), base)
        env, then = environment(), old_run["environment"]
        notes = difference({k: then[k] for k in ("python", "packages", "cuda", "gpu")}, {k: env[k] for k in ("python", "packages", "cuda", "gpu")})
        write(self.out / "environment.json", {**env, "differences_from_INV-COS": notes, "free_container_disk_gb": round(
            shutil.disk_usage(self.local).free / 1e9, 1)})
        write(self.out / "preflight.json", {"checks": rows})
        if notes:
            say(f"software or GPU differs from the archived runs (recorded): {notes}")
        if bad := [r["check"] for r in rows if not r["ok"]]:
            raise RuntimeError(f"preflight failed: {bad}; see {self.out / 'preflight.json'}")
        say("preflight passed: same data, schedule, operators, evaluation plan, initial weights and optimiser as the archived runs")

    def validate(self) -> Path:
        """Everything short of training. Returns the evaluation plan."""
        self.restore()
        self.gpu()
        first = self.pipeline(self.manifest["experiments"][0])
        first.data()
        first.pairs()
        plan = self.local / "plans" / "f3_dev_probe.jsonl"                # the name the archived evaluations carry
        if not plan.with_suffix(".meta.json").exists():
            plan.unlink(missing_ok=True)
            first.splitlib("plan-eval", *first.configs, "--partition", "dev_probe", "--conditions", CONDITIONS, "--out", plan)
        self.preflight(plan)
        self.smoke()
        from phase4_validate import report
        write(self.out / "validation_report.json", report(load(self.out / "preflight.json"), load(self.out / "smoke.json"),
                                                          [self.cfg(e) for e in self.manifest["experiments"]], list(VARIANTS)))
        say(f"validation report: {self.out / 'validation_report.json'}")
        return plan

    def train_all(self) -> list[str]:
        failed = []
        for e in self.manifest["experiments"]:
            try:
                self.train(e)
            except TimeLimit:
                raise
            except RuntimeError as error:
                failed.append(e["id"])
                self.note(event="FAILED", id=e["id"], error=str(error))
                say(f"{e['id']} FAILED, the queue goes on: {error}")
        if failed and not self.a.evaluate_partial:
            raise RuntimeError(f"failed: {failed}. The held-out table stays closed. Repeat the command to retry, or add "
                               "--evaluate-partial to evaluate the others")
        return failed

    def finished(self, skip=()) -> dict[str, Path]:
        runs = {e["id"]: self.pipeline(e).find_run("DACL", 0) for e in self.manifest["experiments"] if e["id"] not in skip}
        if open_ := [k for k, r in runs.items() if r is None or not (r / "calibration.json").exists()]:
            if not self.a.evaluate_partial:
                raise RuntimeError(f"not finished: {open_}. Nothing of dev_probe is scored before all seven runs are")
            runs = {k: r for k, r in runs.items() if k not in open_}
        return runs

    def __call__(self) -> None:
        import phase4_evaluate as pe
        command = self.a.command
        if command in ("statistics", "report"):
            pe.again(self.out, self.a.design, self.a.replicates if command == "statistics" else None)
            return
        plan = self.validate()
        if command == "validate":
            return
        failed = self.train_all() if command in ("run", "train") else []
        if command == "train":
            return
        self.affordable(self.a.hours_evaluation, "the evaluation")
        history_only = command == "import-history"
        pe.main(self.store, self.local, plan, {} if history_only else self.finished(failed), self.a.design, self.a.device,
                self.a.replicates, self.out / "historical" if history_only else self.out)
        self.note(event="history imported" if history_only else "evaluated", hours=round(self.hours(), 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["freeze", "validate", "run", "train", "evaluate", "import-history", "statistics", "report", "status"])
    ap.add_argument("--store", type=Path, default=Path("/workspace/split"))
    ap.add_argument("--local", type=Path, default=Path("/root/split_work"))
    ap.add_argument("--design", type=Path, default=HERE)
    ap.add_argument("--splits-report", type=Path, default=ROOT / "data_splits/report.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-hours", type=float, default=30, help="no new step starts if it would end later; 0 = no limit")
    ap.add_argument("--hours-per-run", type=float, default=2.8)
    ap.add_argument("--hours-evaluation", type=float, default=4.5)
    ap.add_argument("--price", type=float, default=0.27)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--evaluate-partial", action="store_true")
    ap.add_argument("--keep-on", action="store_true", help="do not stop the pod at the end")
    ap.add_argument("--poll", type=float, default=20, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.command == "freeze":
        print(json.dumps(freeze(a.design), indent=1))
        return 0
    if a.command == "status":
        print(json.dumps(read_marker(a.store / "phase4/queue_status.json") or "nothing has started", indent=1))
        return 0
    a.local.mkdir(parents=True, exist_ok=True)
    lock = open(a.local / "phase4.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("phase 4 is already running on this machine")
    code = 0
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        Queue(a)()
        say("ALL DONE")
    except (Exception, KeyboardInterrupt) as e:
        code = 1
        say(f"STOPPED: {type(e).__name__}: {e}")
    if (a.local / "phase4.log").exists():
        shutil.copyfile(a.local / "phase4.log", a.store / "phase4" / f"phase4-{time.strftime('%Y%m%d-%H%M%S')}.log")
    if not a.keep_on and a.command in ("run", "train", "evaluate"):
        stop_pod(a.local, 15 if code else 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
