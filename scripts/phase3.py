"""Phase 3: five new variants with seed 0 against the archived B, C and E runs of the noise fold.

  python scripts/phase3.py freeze      write configs, configuration diffs, controls and manifest (once, before training)
  python scripts/phase3.py run         on the pod: preflight, the five runs one after the other, evaluation, tables
                                       (started by scripts/phase3.sh; the same command continues after an interruption)
  python scripts/phase3.py status      what is finished, from the volume

Everything new goes to <store>/runs/p3-* and <store>/phase3. Archived runs are only read. Held-out results are computed
after the last training run, never between runs.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pod import CONDITIONS, Pipeline, newest_slot, read_marker, say, speed, stop_pod     # noqa: E402

HERE = ROOT / "experiments/phase3_seed0"
ARCHIVE = ROOT / "experiments/2026-12-28_f3_pilot_seed0/full"
CONTROLS = {"B": "n5-p2-B-seed0", "C": "n5-p2-inv0.1-C-seed0", "E": "n5-p2-tap3nv0.1-E-seed0"}
INV = {"objective.preset": "INV", "objective.lambda_var": None}
# id -> (historical control its configuration is derived from, run name, changed settings), in execution order
VARIANTS = {
    "INV-MSE": ("C", "p3-inv-mse", {**INV, "objective.inv_distance": "mse"}),
    "INV-COS": ("C", "p3-inv-cos", {**INV, "objective.inv_distance": "cosine"}),
    "INV-REAL": ("C", "p3-inv-real", {**INV, "objective.inv_distance": "mse", "objective.inv_weight_bonafide": 0.75,
                                      "objective.inv_weight_spoof": 0.25}),
    "INV-FAKE": ("C", "p3-inv-fake", {**INV, "objective.inv_distance": "mse", "objective.inv_weight_bonafide": 0.25,
                                      "objective.inv_weight_spoof": 0.75}),
    "SPLIT-GRL": ("E", "p3-split-grl", {"objective.preset": "E-ADV", "objective.lambda_adv": 1.0,
                                        "objective.grl_alpha_max": 0.1, "objective.grl_steepness": 10.0,
                                        "model.heads.adv_hidden": 64}),
}
COMMON = {"train.select_scores": "autocast"}
# variant -> the models it is compared with; the first one is the primary control
COMPARISONS = {"INV-MSE": ["B", "C"], "INV-COS": ["INV-MSE", "B", "C"], "INV-REAL": ["INV-MSE", "B", "C"],
               "INV-FAKE": ["INV-REAL", "INV-MSE", "B", "C"], "SPLIT-GRL": ["E", "C", "B"]}


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) and v else {f"{prefix}{k}": v}
    return out


def nested(d: dict, key: str, value) -> None:
    *parents, name = key.split(".")
    for p in parents:
        d = d[p]
    d[name] = value


def difference(a: dict, b: dict) -> dict:
    a, b = flat(a), flat(b)
    return {k: [a.get(k, "absent"), b.get(k, "absent")] for k in sorted({*a, *b}) if a.get(k, "absent") != b.get(k, "absent")}


# ------------------------------------------------------------------ freeze
def control_record(name: str) -> dict:
    """Everything later steps compare with, read from the archived files of one control."""
    d = ARCHIVE / CONTROLS[name]
    run, cal, last = load(d / "run.json"), load(d / "calibration_processed.json"), load(d / "last_eer.json")
    report, diag = load(d / "report.json"), load(d / "diagnostics.json")
    (evaluation,), by = cal["evaluations"].keys(), next(iter(cal["evaluations"].values()))
    return {"folder": str(d.relative_to(ROOT)), "preset": run["preset"], "active_weights": run["active_weights"],
            "config_sha256": run["config_sha256"], "splits_sha256": run["splits_sha256"],
            "schedule_sha256": run["schedule_sha256"], "class_map": run["class_map"], "fold": run["fold"],
            "train_parents": run["train_parents"], "training_source_sha256": run["code"]["source_sha256"],
            "environment": run["environment"], "plan_sha256": report["plan_sha256"], "evaluation": evaluation,
            "selected_update": report["checkpoint_update"],
            "selected_eer_exact_scores": {c: m["T1"]["eer"] for c, m in by.items()},
            "last_update": last["update"], "last_eer": last["eer"],
            "leakage_probes": {k: diag[k] for k in ("processing_from_z_a", "source_from_z_p")},
            "files_sha256": {f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file()}}


def variant_config(name: str) -> dict:
    """The archived configuration of the control plus the declared changes: nothing else can differ."""
    from splitlib.config import Config, build, to_dict, validate
    control, run_name, changes = VARIANTS[name]
    raw = load(ARCHIVE / CONTROLS[control] / "config.json")
    for k, v in {"run.name": run_name, **COMMON, **changes}.items():
        nested(raw, k, v)
    cfg = build(Config, raw)
    validate(cfg)
    return to_dict(cfg)


def freeze(out: Path = HERE) -> dict:
    from splitlib.config import Config, build, digest, identity_dict, to_dict
    from splitlib.trainer import code_state
    if (out / "experiment_manifest.json").exists():
        raise SystemExit(f"{out}/experiment_manifest.json exists: the design is frozen once")
    for d in ("configs", "configuration_diffs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    controls = {c: control_record(c) for c in CONTROLS}
    for field in ("splits_sha256", "schedule_sha256", "plan_sha256", "class_map", "fold", "train_parents"):
        if len({json.dumps(c[field]) for c in controls.values()}) != 1:
            raise SystemExit(f"the archived controls differ in {field}")
    (out / "historical_controls.json").write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")
    experiments = []
    for order, (name, (control, run_name, changes)) in enumerate(VARIANTS.items(), 1):
        cfg = variant_config(name)
        path = out / "configs" / f"{run_name}.yaml"
        path.write_text(f"# {name}: frozen before training. Derived from {CONTROLS[control]}/config.json.\n"
                        + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        for c in sorted({control, *(m for m in COMPARISONS[name] if m in CONTROLS)}):
            old = to_dict(build(Config, load(ARCHIVE / CONTROLS[c] / "config.json")))
            changed = difference(old, cfg)
            if c == control and set(changed) - {"run.name", *COMMON, *changes}:
                raise SystemExit(f"{name}: undeclared differences {changed}")
            lines = [f"# {name} against {c} ({CONTROLS[c]})", "", "| setting | control | new |", "|---|---|---|",
                     *(f"| `{k}` | {a} | {b} |" for k, (a, b) in changed.items()), "",
                     "Every setting that is not listed is identical. `train.select_scores: autocast` makes checkpoint",
                     "selection use the same bf16 scores as the control did; see implementation_notes.md."]
            (out / "configuration_diffs" / f"{name}_vs_{c}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        experiments.append({"order": order, "id": name, "run_name": run_name, "seed": 0, "derived_from": control,
                            "changes": changes, "config": f"configs/{run_name}.yaml", "config_file_sha256": sha(path),
                            "config_sha256": digest(identity_dict(build(Config, cfg))), "compared_with": COMPARISONS[name]})
    shared = controls["B"]
    manifest = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seeds": [0],
                "splitlib_source_sha256": code_state()["source_sha256"],
                "expected": {k: shared[k] for k in ("splits_sha256", "schedule_sha256", "plan_sha256", "fold", "train_parents")},
                "updates": 6000, "checkpoint_policies": {"A": "best.pt, lowest dev_select mean EER over reference, F1, F2",
                                                          "B": "last.pt, averaged weights at update 6000 (primary)"},
                "protocol_sha256": sha(out / "protocol.md"), "experiments": experiments}
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_frozen(out: Path = HERE, source: bool = True) -> dict:
    """Refuse to run anything that is not what was frozen. `source=False` leaves splitlib out: later phases extend it."""
    from splitlib.trainer import code_state
    manifest, controls = load(out / "experiment_manifest.json"), load(out / "historical_controls.json")
    problems = [f"{e['config']} changed" for e in manifest["experiments"] if sha(out / e["config"]) != e["config_file_sha256"]]
    if sha(out / "protocol.md") != manifest["protocol_sha256"]:
        problems.append("protocol.md changed")
    if source and code_state()["source_sha256"] != manifest["splitlib_source_sha256"]:
        problems.append("splitlib changed")
    for c, r in controls.items():
        problems += [f"archived {r['folder']}/{f} changed" for f, h in r["files_sha256"].items() if sha(ROOT / r["folder"] / f) != h]
    if [e["id"] for e in manifest["experiments"]] != list(VARIANTS):
        problems.append("the list of experiments changed")
    if problems:
        raise RuntimeError("not the frozen design: " + "; ".join(problems))
    return manifest


# ------------------------------------------------------------------ the pod
class TimeLimit(RuntimeError):
    pass


class Queue:
    def __init__(self, a):
        self.a, self.store, self.local = a, a.store.resolve(), a.local.resolve()
        self.out = self.store / "phase3"
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest = check_frozen(a.design)
        self.started = time.time()
        self.took: list[float] = []

    def pipeline(self, experiment: dict) -> Pipeline:
        """scripts/pod.py with the frozen configuration instead of configs/pilot_f3.yaml."""
        a = Namespace(store=self.store, local=self.local, name=experiment["run_name"], set=[], poll=self.a.poll,
                      splits_report=self.a.splits_report, device=self.a.device, presets=[], seeds=[0], price=self.a.price)
        p = Pipeline(a)
        p.configs = ["-c", str(self.a.design / experiment["config"])]
        p.gpu = {"gradient_checkpointing": False}                  # as in the controls; checked in preflight
        return p

    def cfg(self, experiment: dict):
        from splitlib.config import load_config
        return load_config([self.a.design / experiment["config"]])

    def note(self, **event) -> None:
        """Append-only journal; rewritten as a whole file because the volume is object storage."""
        path = self.out / "journal.json"
        rows = read_marker(path) or []
        rows.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event})
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def hours(self) -> float:
        return (time.time() - self.started) / 3600

    def affordable(self, needed: float, what: str) -> None:
        if self.a.max_hours and self.hours() + needed > self.a.max_hours:
            self.note(event="stopped for the time limit", before=what, hours=round(self.hours(), 2))
            raise TimeLimit(f"{what} needs about {needed:.1f} h, {self.hours():.1f} of {self.a.max_hours} h are used. "
                               "Finished work is on the volume; the same command continues")

    # ---- before anything is trained
    def restore(self) -> None:
        for saved in sorted((self.store / "runs").glob("p3-*")):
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

    def gpu(self) -> None:
        """The largest variant must fit without gradient checkpointing, because the controls ran without it."""
        out = self.local / f"gpu_check_{self.out.name}.json"
        if not out.exists():
            largest = self.pipeline(self.manifest["experiments"][-1])
            largest.python("scripts/gpu_check.py", *largest.configs, "--out", out)
        g = load(out)
        if g["gradient_checkpointing"]:
            raise RuntimeError("the batch does not fit this GPU without gradient checkpointing; the controls did not use it")
        say(f"GPU check: {g['device']}, {g['seconds_per_update']:.2f} s per update, peak {g['peak_memory_gb'] or 0:.1f} GB")
        shutil.copyfile(out, self.out / "gpu_check.json")

    def preflight(self, plan: Path) -> None:
        import torch
        from splitlib.config import Config, build
        from splitlib.model import SplitModel
        from splitlib.trainer import ExperimentData, environment
        first, want = self.manifest["experiments"][0], self.manifest["expected"]
        data = ExperimentData(self.cfg(first))
        got = {"splits_sha256": data.splits_sha256, "schedule_sha256": data.schedule_sha256, "fold": data.fold.label,
               "train_parents": len(data.train_records), "plan_sha256": load(plan.with_suffix(".meta.json"))["plan_sha256"]}
        rows = [{"check": k, "expected": want[k], "found": v, "ok": want[k] == v} for k, v in got.items()]

        def initial(cfg) -> dict:
            h = {}
            with torch.no_grad():
                for k, v in SplitModel(cfg).state_dict().items():
                    h.setdefault(k.split(".")[0], hashlib.sha256()).update(k.encode() + v.cpu().numpy().tobytes())
            return {k: v.hexdigest() for k, v in h.items()}
        old = initial(build(Config, load(ARCHIVE / CONTROLS["E"] / "config.json")))         # E contains every module of B and C
        for e in self.manifest["experiments"]:
            new = initial(self.cfg(e))
            rows.append({"check": f"initial weights {e['id']}", "found": sorted(new), "expected": "same as the control",
                         "ok": all(old[k] == h for k, h in new.items() if k in old)
                         and set(new) - set(old) == ({"source_adversary"} if e["id"] == "SPLIT-GRL" else set())})
        env, then = environment(), load(self.a.design / "historical_controls.json")["B"]["environment"]
        notes = difference({k: then[k] for k in ("python", "packages", "cuda", "gpu")},
                           {k: env[k] for k in ("python", "packages", "cuda", "gpu")})
        (self.out / "preflight.json").write_text(json.dumps(
            {"checks": rows, "environment": env, "environment_differences": notes}, indent=1), encoding="utf-8")
        if notes:
            say(f"software or GPU differs from the controls (recorded): {notes}")
        if bad := [r["check"] for r in rows if not r["ok"]]:
            raise RuntimeError(f"preflight failed: {bad}; see {self.out / 'preflight.json'}")
        say("preflight passed: same parents, schedule, partitions, evaluation plan and initial weights as the controls")

    def smoke(self) -> None:
        """Ten real updates of every variant in its own process, away from the runs. A broken variant shows here, not at night."""
        target = self.out / "smoke.json"
        done = read_marker(target) or {}
        if done.get("source") != self.manifest["splitlib_source_sha256"]:
            done = {"note": "wiring check, not a result", "source": self.manifest["splitlib_source_sha256"], "variants": {}}
        for e in self.manifest["experiments"]:
            if e["id"] in done["variants"]:
                continue
            out = self.local / "smoke" / f"{e['run_name']}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            self.pipeline(e).python(ROOT / "scripts/phase3.py", "smoke", "--config", self.a.design / e["config"], "--out", out,
                                    "--local", self.local)
            row = done["variants"][e["id"]] = load(out)
            target.write_text(json.dumps(done, indent=1), encoding="utf-8")
            say(f"smoke {e['id']}: {row['updates']} updates, loss {row['loss'][0]:.3f} to {row['loss'][-1]:.3f}, "
                f"{row['seconds_per_update']:.2f} s per update, peak {row['peak_memory_gb'] or 0:.1f} GB")

    # ---- training
    def train(self, e: dict) -> None:
        p, t = self.pipeline(e), self.cfg(e).train
        preset = e["changes"]["objective.preset"]
        run = p.find_run(preset, 0)
        if run and (run / "calibration.json").exists():
            say(f"{e['id']}: already trained")
            return
        done = max((json.loads(x)["update"] for x in (run / "metrics.jsonl").read_text().splitlines()), default=0) if run else 0
        full = max(self.took, default=self.a.hours_per_run)
        self.affordable(full * (1 - done / t.max_updates), e["id"])
        begin = time.time()
        self.note(event="start", id=e["id"], from_update=done)
        p.train(preset, 0)
        run, want = p.find_run(preset, 0), self.manifest["expected"]
        got = load(run / "run.json")
        wrong = [k for k in ("splits_sha256", "schedule_sha256") if got[k] != want[k]]
        if got["config_sha256"] != e["config_sha256"]:
            wrong.append("config_sha256")
        if wrong:
            raise RuntimeError(f"{e['id']} is not comparable: {wrong}")
        if not done:
            self.took.append((time.time() - begin) / 3600)
        self.note(event="finished", id=e["id"], run=run.name, hours=round((time.time() - begin) / 3600, 2),
                  seconds_per_update=speed(run))

    def __call__(self) -> None:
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
        if self.a.preflight_only:
            return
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
        self.affordable(self.a.hours_evaluation, "the evaluation")
        runs = {e["id"]: r for e in self.manifest["experiments"] if e["id"] not in failed
                for r in [self.pipeline(e).find_run(e["changes"]["objective.preset"], 0)]}
        import phase3_evaluate
        phase3_evaluate.main(self.store, self.local, plan, runs, self.a.design, self.a.device, self.a.replicates)
        self.note(event="evaluated", hours=round(self.hours(), 2))


def smoke_one(config: Path, out: Path, local: Path, updates: int = 10) -> None:
    """Real batches, the real step (finite losses and gradients are enforced there), then a checkpoint round trip."""
    import torch
    from splitlib.config import load_config
    from splitlib.trainer import Trainer, load_checkpoint, resume_run, save_atomic
    from splitlib.views import train_loader
    t = Trainer(load_config([config], [f"run.out_dir={local / 'smoke' / 'runs'}"]))
    batches = iter(train_loader(t.data.builder, t.data.schedule, t.data.fold, t.processed, 0, updates, t.cfg.train.num_workers))
    t.model.train()
    rows = []
    for _ in range(updates):
        begin = time.time()
        rows.append(t._step(batches) | {"seconds": time.time() - begin})
        t.update += 1
    (t.run_dir / "metrics.jsonl").touch()
    save_atomic(t._state(full=True), t.run_dir / "last.pt")
    again = resume_run(t.run_dir)
    for a, b in ((t.model, again.model), (t.average, again.average)):
        if not all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())):
            raise RuntimeError("the checkpoint does not restore the same weights")
    assert load_checkpoint(t.run_dir / "last.pt")["update"] == updates
    (t.run_dir / "last.pt").unlink()                                       # this smoke run's own file, 1.5 GB
    pace = sorted(r["seconds"] for r in rows[3:])
    out.write_text(json.dumps({"updates": updates, "loss": [r["loss"] for r in rows], "first": rows[0], "last": rows[-1],
                               "seconds_per_update": pace[len(pace) // 2], "schedule_sha256": t.data.schedule_sha256,
                               "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if t.device.type == "cuda" else None},
                              indent=1), encoding="utf-8")


def status(store: Path) -> None:
    for r in read_marker(store / "phase3" / "journal.json") or []:
        print(r)
    for saved in sorted((store / "runs").glob("p3-*")):
        if last := newest_slot(saved):
            rows = [json.loads(x) for x in (last[0] / "metrics.jsonl").read_text().splitlines()]
            print(saved.name, "update", rows[-1]["update"], "calibrated" if "calibration.json" in last[1]["files"] else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["freeze", "run", "status", "smoke"])
    ap.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--store", type=Path, default=Path("/workspace/split"))
    ap.add_argument("--local", type=Path, default=Path("/root/split_work"))
    ap.add_argument("--design", type=Path, default=HERE)
    ap.add_argument("--splits-report", type=Path, default=ROOT / "data_splits/report.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-hours", type=float, default=18, help="no new step starts if it would end later; 0 = no limit")
    ap.add_argument("--hours-per-run", type=float, default=2.8)
    ap.add_argument("--hours-evaluation", type=float, default=3.0)
    ap.add_argument("--price", type=float, default=0.27)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--evaluate-partial", action="store_true")
    ap.add_argument("--keep-on", action="store_true", help="do not stop the pod at the end")
    ap.add_argument("--poll", type=float, default=20, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.command == "freeze":
        print(json.dumps(freeze(a.design), indent=1))
        return 0
    if a.command == "status":
        status(a.store)
        return 0
    if a.command == "smoke":
        smoke_one(a.config, a.out, a.local)
        return 0
    a.local.mkdir(parents=True, exist_ok=True)
    lock = open(a.local / "phase3.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("phase 3 is already running on this machine")
    code = 0
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        Queue(a)()
        say("ALL DONE")
    except (Exception, KeyboardInterrupt) as e:
        code = 1
        say(f"STOPPED: {type(e).__name__}: {e}")
    if (a.local / "phase3.log").exists():
        shutil.copyfile(a.local / "phase3.log", a.store / "phase3" / f"phase3-{time.strftime('%Y%m%d-%H%M%S')}.log")
    if not a.keep_on:
        stop_pod(a.local, 15 if code else 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
