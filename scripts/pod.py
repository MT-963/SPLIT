"""The whole F3 pilot on a rented GPU: GPU check, data, pairs, training of every preset and seed, evaluation.

Normally started by scripts/runpod.sh. Two places are used:
  --local  the pod's own disk: fast, erased when the pod stops. All work happens here.
  --store  persistent volume (RunPod global volume): corpus archives, packed pairs, checkpoints and results,
           about 115 GB in total.
The store is only written with whole files, each confirmed by a small .json file written after it, because a global
volume has no atomic rename and is slow with many small files. Run the same command on a new pod and it continues.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONDITIONS = "reference,F1,F2,F3,F4,F5"
#        operator, splits, parameters, parts, parts built at the same time
PAIRS = [("metricganplus", ["train", "dev_probe"], [], 8, 4),
         ("dac_16k", ["dev_probe"], ["--params", "n_codebooks=12"], 2, 2)]


def say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def write_marker(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content), encoding="utf-8")


def read_marker(path: Path) -> dict | None:
    """Content of a confirmation file, or None if it is missing or was cut off."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


# ---------------------------------------------------------------- store
def pack(folder: Path, archive: Path) -> None:
    marker = Path(f"{archive}.json")
    marker.unlink(missing_ok=True)
    with open(archive, "wb") as fh:
        with tarfile.open(fileobj=fh, mode="w|") as tar:
            tar.add(folder, arcname=".")
        size = fh.tell()
    if archive.stat().st_size != size:
        raise RuntimeError(f"{archive}: {archive.stat().st_size} bytes stored, {size} written")
    write_marker(marker, {"bytes": size})


def packed(archive: Path) -> bool:
    marker = read_marker(Path(f"{archive}.json"))
    return bool(marker) and archive.is_file() and archive.stat().st_size == marker["bytes"]


def unpack(archive: Path, folder: Path) -> None:
    with open(archive, "rb") as fh, tarfile.open(fileobj=fh, mode="r|") as tar:
        tar.extractall(folder, filter="data")


def newest_slot(saved: Path) -> tuple[Path, dict] | None:
    """The latest complete copy of a run. A slot counts only if every file has the size its marker gives."""
    found = []
    for slot in (saved / "a", saved / "b"):
        marker = read_marker(slot / "COMPLETE.json")
        if marker and all((slot / f).is_file() and (slot / f).stat().st_size == n for f, n in marker["files"].items()):
            found.append((marker["number"], slot, marker))
    return max(found)[1:] if found else None


def save_run(run: Path, saved: Path) -> None:
    """Copy a run into the older of two slots, so an interrupted copy never destroys the previous one."""
    last = newest_slot(saved)
    slot = saved / ("b" if last and last[0].name == "a" else "a")
    slot.mkdir(parents=True, exist_ok=True)
    (slot / "COMPLETE.json").unlink(missing_ok=True)
    files = {}
    for f in sorted(p for p in run.rglob("*") if p.is_file() and p.suffix != ".tmp"):
        name = f.relative_to(run).as_posix()
        (slot / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, slot / name)
        files[name] = (slot / name).stat().st_size
    write_marker(slot / "COMPLETE.json", {"number": last[1]["number"] + 1 if last else 1, "files": files})


def restore_runs(store: Path, runs: Path) -> None:
    for saved in sorted(p for p in (store / "runs").glob("*") if p.is_dir()):
        if (runs / saved.name).exists():
            continue
        last = newest_slot(saved)
        if last is None:
            say(f"no complete copy of {saved.name} on the volume; ignored")
            continue
        partial = runs / f".{saved.name}"
        shutil.rmtree(partial, ignore_errors=True)
        for name in last[1]["files"]:
            (partial / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(last[0] / name, partial / name)
        partial.rename(runs / saved.name)
        say(f"restored {saved.name}")


# ---------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, a):
        self.a, self.store, self.local = a, a.store.resolve(), a.local.resolve()
        self.runs, self.corpus = self.local / "runs", self.local / "asvspoof5"
        self.summary = self.store / "results" / ("summary.csv" if a.name == "f3-pilot" else f"summary-{a.name}.csv")
        self.report = json.loads(a.splits_report.read_text(encoding="utf-8"))
        for d in (self.store / "pairs", self.store / "runs", self.store / "results", self.runs, self.local / "pairs"):
            d.mkdir(parents=True, exist_ok=True)
        self.config = self.local / "local.yaml"
        self.configs = ["-c", str(ROOT / "configs/pilot_f3.yaml"), "-c", str(self.config)]
        for item in [*a.set, f"run.name={a.name}"]:
            self.configs += ["--set", item]

    def python(self, *args, env=None, **kw):
        return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True, env={**os.environ, **(env or {})}, **kw)

    def splitlib(self, *args, **kw):
        return self.python("-m", "splitlib", *args, **kw)

    def write_config(self) -> None:
        cfg = yaml.safe_load((ROOT / "configs/local.example.yaml").read_text(encoding="utf-8"))
        corpus = cfg["data"]["corpus"]
        corpus["protocols"] = {"train": f"{self.corpus}/ASVspoof5.train.tsv", "dev": f"{self.corpus}/ASVspoof5.dev.track_1.tsv"}
        corpus["audio_roots"] = {"train": f"{self.corpus}/flac_T", "dev": f"{self.corpus}/flac_D"}
        for op in cfg["processing"]["operators"]:
            if op.get("source") == "precomputed":
                op["pairs"] = f"{self.local}/pairs/{op['id']}/{op['id']}.csv"
        cfg["run"]["out_dir"] = str(self.runs)
        self.config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # ---- 1
    def check(self) -> None:
        out = self.local / "gpu_check.json"
        if not out.exists():
            self.python("scripts/gpu_check.py", *self.configs, "--set", "objective.preset=E", "--out", out)
        self.gpu = json.loads(out.read_text(encoding="utf-8"))
        train = self.resolved()["train"]
        n = {k: v["utterances"] for k, v in self.report["partitions"].items()}
        scored = train["max_updates"] / train["eval_every"] * n["dev_select"] + n["dev_cal"] + 6 * n["dev_probe"]
        hours = (train["max_updates"] * self.gpu["seconds_per_update"] + scored / self.gpu["scored_files_per_second"]) / 3600
        runs = len(self.a.presets) * len(self.a.seeds)
        say(f"GPU check passed on {self.gpu['device']}: {self.gpu['seconds_per_update']:.2f} s per update, "
            f"gradient checkpointing {'on' if self.gpu['gradient_checkpointing'] else 'off'}")
        say(f"at least {hours:.1f} h per run, {runs} run(s): {runs * hours:.1f} h, about ${runs * hours * self.a.price:.2f} "
            f"at ${self.a.price}/h. GPU time only: data preparation and audio decoding come on top")

    def resolved(self) -> dict:
        return json.loads(self.splitlib("config", *self.configs, stdout=subprocess.PIPE, text=True).stdout)

    # ---- 2
    def data(self) -> None:
        done = self.corpus / ".complete"
        if not done.exists():
            self.python("scripts/get_asvspoof5.py", "--out", self.corpus, "--jobs", 3,
                        "--cache", self.store / "corpus")
            done.touch()
        check = self.local / "splits"
        shutil.rmtree(check, ignore_errors=True)
        self.splitlib("split", *self.configs, "--out", check, stdout=subprocess.DEVNULL)
        got = json.loads((check / "report.json").read_text(encoding="utf-8"))["splits_sha256"]
        if got != self.report["splits_sha256"]:
            raise RuntimeError(f"the partitions differ from {self.a.splits_report}: {got}")
        say("corpus complete, partitions identical to data_splits/")

    # ---- 3
    def pairs(self) -> None:
        for operator, splits, params, parts, jobs in PAIRS:
            folder = self.local / "pairs" / operator

            def part(k: int) -> Path:
                here, archive = folder / f"part{k}", self.store / "pairs" / f"{operator}-{k}of{parts}.tar"
                if not (folder / f"part{k}.done").exists():
                    if packed(archive):
                        shutil.rmtree(here, ignore_errors=True)
                        here.mkdir(parents=True)
                        unpack(archive, here)
                        say(f"{operator}: part {k + 1} of {parts} read from the volume")
                    else:
                        self.splitlib("make-pairs", *self.configs, "--operator", operator, "--shard", f"{k}/{parts}",
                                      *(x for s in splits for x in ("--split", s)), *params, "--out", here,
                                      "--device", self.a.device, env={"OMP_NUM_THREADS": "1"}, stdout=subprocess.DEVNULL)
                        pack(here, archive)
                        say(f"{operator}: part {k + 1} of {parts} built and saved")
                    (folder / f"part{k}.done").touch()
                return here / f"{operator}.csv"

            folder.mkdir(parents=True, exist_ok=True)
            say(f"{operator}: {parts} parts")
            with ThreadPoolExecutor(jobs) as pool:
                manifests = list(pool.map(part, range(parts)))
            from splitlib.pairs import merge_pairs
            say(f"{operator}: {merge_pairs(manifests, folder / f'{operator}.csv')} files ready")
        self.splitlib("audit", *self.configs, "--pairs", stdout=subprocess.DEVNULL)

    # ---- 4
    def find_run(self, preset: str, seed: int) -> Path | None:
        found = []
        for f in self.runs.glob(f"{self.a.name}-{preset}-*/run.json"):
            run = json.loads(f.read_text(encoding="utf-8"))
            if (run["preset"], run["seed"]) == (preset, seed) and (f.parent / "last.pt").exists():
                found.append(f.parent)
        if len(found) > 1:
            raise RuntimeError(f"several runs for preset {preset}, seed {seed}: {[p.name for p in found]}; keep one")
        return found[0] if found else None

    def train(self, preset: str, seed: int) -> None:
        run, name = self.find_run(preset, seed), f"preset {preset}, seed {seed}"
        if run and (run / "calibration.json").exists():
            say(f"{name}: already trained")
            return
        args = ["--resume", run] if run else [
            *self.configs, "--set", f"objective.preset={preset}", "--set", f"run.seed={seed}", "--set",
            f"model.frontend.gradient_checkpointing={str(self.gpu['gradient_checkpointing']).lower()}"]
        say(f"{name}: {'continuing ' + run.name if run else 'training from the start'}")
        process = subprocess.Popen([sys.executable, "-m", "splitlib", "train", *map(str, args)], cwd=ROOT)
        saved, told = run and (run / "last.pt").stat().st_mtime, False
        try:
            while process.poll() is None:
                time.sleep(self.a.poll)
                run = run or self.find_run(preset, seed)
                if run and (run / "last.pt").stat().st_mtime != saved:
                    saved = (run / "last.pt").stat().st_mtime
                    save_run(run, self.store / "runs" / run.name)
                    say(f"{name}: checkpoint saved to the volume")
                    if not told and (rate := speed(run)):
                        told = True
                        say(f"{name}: {rate:.2f} s per update measured, including audio loading")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
        if process.returncode:
            raise RuntimeError(f"{name}: training stopped with code {process.returncode}; see the lines above")
        run = run or self.find_run(preset, seed)
        save_run(run, self.store / "runs" / run.name)
        say(f"{name}: trained and calibrated")

    # ---- 5
    def evaluate(self) -> None:
        plan = self.local / "plans" / "f3_dev_probe.jsonl"
        if not plan.with_suffix(".meta.json").exists():
            plan.unlink(missing_ok=True)
            self.splitlib("plan-eval", *self.configs, "--partition", "dev_probe", "--conditions", CONDITIONS, "--out", plan,
                          stdout=subprocess.DEVNULL)
        rows = []
        for seed in self.a.seeds:
            for preset in self.a.presets:
                run = self.find_run(preset, seed)
                folder = self.evaluated(run, plan)
                if folder is None:
                    for unfinished in (run / "eval").glob(f"{plan.stem}-*"):
                        shutil.rmtree(unfinished)
                    self.splitlib("evaluate", "--run", run, "--plan", plan, "--embeddings", stdout=subprocess.DEVNULL)
                    folder = self.evaluated(run, plan)
                    self.splitlib("diagnose", "--eval-dir", folder, stdout=subprocess.DEVNULL)
                    save_run(run, self.store / "runs" / run.name)
                results = self.store / "results" / run.name
                results.mkdir(parents=True, exist_ok=True)
                for f in [run / "run.json", run / "metrics.jsonl", *folder.glob("*.json"), folder / "scores.csv"]:
                    shutil.copyfile(f, results / f.name)
                report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                for condition, r in report["conditions"].items():
                    rows.append({"preset": preset, "seed": seed, "condition": condition, "eer_percent": 100 * r["eer"],
                                 "frr_change_pp": r.get("frr_change_pp")})
        with open(self.summary, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        say(f"EER in % on dev_probe ({self.store / 'results' / 'summary.csv'})")
        for r in rows:
            print(f"  {r['preset']} seed {r['seed']} {r['condition']:<10}{r['eer_percent']:7.2f}", flush=True)

    @staticmethod
    def evaluated(run: Path, plan: Path) -> Path | None:
        sha = json.loads(plan.with_suffix(".meta.json").read_text(encoding="utf-8"))["plan_sha256"][:8]
        folder = run / "eval" / f"{plan.stem}-{sha}"
        return folder if (folder / "report.json").exists() else None

    def __call__(self) -> None:
        self.write_config()
        restore_runs(self.store, self.runs)
        self.check()
        self.data()
        self.pairs()
        if self.a.prepare_only:
            say("preparation finished: everything training needs is on the volume")
            return
        for seed in self.a.seeds:
            for preset in self.a.presets:
                self.train(preset, seed)
        self.evaluate()


def speed(run: Path) -> float | None:
    """Seconds per update between the last two log lines that have no checkpoint evaluation between them."""
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    for a, b in zip(rows[-2::-1], rows[:0:-1]):
        if a["type"] == b["type"] == "train" and b["seconds"] > a["seconds"]:
            return (b["seconds"] - a["seconds"]) / (b["update"] - a["update"])
    return None


def stop_pod(local: Path, minutes: float) -> None:
    if not os.environ.get("RUNPOD_POD_ID"):
        # A shell opened over SSH does not have the pod's variables; the container's first process does.
        try:
            first = Path("/proc/1/environ").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            first = []
        os.environ.update(x.split("=", 1) for x in first if x.startswith("RUNPOD_"))
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        say("RUNPOD_POD_ID is unknown: nothing stops this machine. On RunPod, stop the pod on its page")
        return
    say(f"the pod stops in {minutes:g} minutes to save money. To keep it on: touch {local / 'KEEP'}")
    time.sleep(60 * minutes)
    if (local / "KEEP").exists():
        say("KEEP found: the pod stays on and keeps costing money")
        return
    for command in (["runpodctl", "pod", "stop", pod], ["runpodctl", "stop", "pod", pod]):      # new and old syntax
        try:
            if subprocess.run(command).returncode == 0:
                return
        except FileNotFoundError:
            break
    say("COULD NOT STOP THE POD. Stop it on the RunPod page, it is still costing money")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=Path("/workspace/split"))
    ap.add_argument("--local", type=Path, default=Path("/root/split_work"))
    ap.add_argument("--prepare-only", action="store_true", help="stop after the pairs: for a cheaper pod")
    ap.add_argument("--presets", default="B,E", type=lambda s: s.split(","))
    ap.add_argument("--seeds", default="0", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--name", default="f3-pilot", help="use another name for runs with other settings (--set)")
    ap.add_argument("--price", type=float, default=0.60, help="$ per hour, for the printed estimate only")
    ap.add_argument("--keep-on", action="store_true", help="do not stop the pod at the end")
    ap.add_argument("--set", action="append", default=[], metavar="a.b=value", help="configuration override for every run")
    ap.add_argument("--device", default="cuda", help="device for building the pairs")
    ap.add_argument("--poll", type=float, default=20, help=argparse.SUPPRESS)
    ap.add_argument("--splits-report", type=Path, default=ROOT / "data_splits/report.json", help=argparse.SUPPRESS)
    a = ap.parse_args()
    code = 0
    try:
        Pipeline(a)()
        say("ALL DONE")
    except (Exception, KeyboardInterrupt) as e:
        code = 1
        say(f"STOPPED: {type(e).__name__}: {e}")
        say("finished parts are saved; the same command continues")
    log = a.local / "pod.log"
    if log.exists():
        shutil.copyfile(log, a.store / f"pod-{time.strftime('%Y%m%d-%H%M%S')}.log")
    if not a.keep_on:
        stop_pod(a.local, 15 if code else 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
