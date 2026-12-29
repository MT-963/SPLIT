"""Why does preset E generalise worse than B? Short runs that change one thing at a time, compared on dev_select.

Start it on the pod where scripts/pod.py ran (or still runs: this waits for it and keeps the pod on):
  tmux new-session -d -s screen "python -u scripts/screen.py 2>&1 | tee -a /root/split_work/screen.log"
Every run has the data order, seed and settings of the full pilot and pauses after --updates, so its numbers compare
with the first evaluations of the full B and E runs. dev_select is used only; the held-out family is never opened.
Other runs:  --run "E-gamma0.1: objective.preset=E objective.gamma=0.1"   (repeatable; replaces the default list)
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pod import say, stop_pod                                                                       # noqa: E402

VARIANTS = {
    "C": ["objective.preset=C"],                                       # cls + inv + var
    "D": ["objective.preset=D"],                                       # C + proc
    "E-all0.1": ["objective.preset=E", *(f"objective.lambda_{t}=0.1" for t in ("inv", "var", "proc", "orth"))],
    "E-var0.1": ["objective.preset=E", "objective.lambda_var=0.1"],
}


def selection(folder: Path) -> dict[int, float]:
    """update -> dev_select EER in %, the mean over train.select_on"""
    rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["update"]: 100 * r.get("dev_select_mean_eer", r["dev_select_eer"]) for r in rows if r["type"] == "select"}


def run_variant(name: str, changes: list[str], updates: int, local: Path, store: Path) -> None:
    saved = store / "screen" / name
    if (saved / "metrics.jsonl").exists():
        old = json.loads((saved / "changes.json").read_text(encoding="utf-8"))
        if old != changes or updates not in selection(saved):
            raise RuntimeError(f"{saved} holds another experiment ({old}); choose a new name")
        say(f"{name}: already done")
        return
    out = local / "screen" / name
    shutil.rmtree(out, ignore_errors=True)
    settings = [x for s in [*changes, f"run.out_dir={out}"] for x in ("--set", s)]
    say(f"{name}: {updates} updates")
    subprocess.run([sys.executable, "-m", "splitlib", "train", "-c", "configs/pilot_f3.yaml", "-c", str(local / "local.yaml"),
                    *settings, "--stop-after", str(updates)], cwd=ROOT, check=True)
    run, = out.iterdir()
    saved.mkdir(parents=True, exist_ok=True)
    (saved / "changes.json").write_text(json.dumps(changes), encoding="utf-8")
    for f in ("config.json", "run.json", "best.pt", "metrics.jsonl"):             # metrics last: it marks the copy as done
        shutil.copyfile(run / f, saved / f)
    shutil.rmtree(out)


def summary(store: Path) -> str:
    """Every screening run on the volume next to the full runs, at every update they share."""
    found = {f"{r['preset']} full run": f.parent for f in sorted((store / "results").glob("*/run.json"))
             for r in [json.loads(f.read_text(encoding="utf-8"))]}
    screened = {f.parent.name: f.parent for f in sorted((store / "screen").glob("*/metrics.jsonl"))}
    updates = sorted({u for folder in screened.values() for u in selection(folder)})
    lines = ["dev_select EER in %, mean over the run's train.select_on (compare only runs with the same setting)", f"  {'update':<20}" + "".join(f"{u:>8}" for u in updates)]
    for name, folder in {**found, **screened}.items():
        values = selection(folder)
        lines.append(f"  {name:<20}" + "".join(f"{values[u]:8.2f}" if u in values else f"{'-':>8}" for u in updates))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=Path("/workspace/split"))
    ap.add_argument("--local", type=Path, default=Path("/root/split_work"))
    ap.add_argument("--updates", type=int, default=500, help="a multiple of train.eval_every")
    ap.add_argument("--run", action="append", metavar="'NAME: a.b=value ...'", help="a run of your own")
    ap.add_argument("--keep-on", action="store_true", help="do not stop the pod at the end")
    a = ap.parse_args()
    variants = {n.strip(): c.split() for n, c in (r.split(":", 1) for r in a.run)} if a.run else VARIANTS
    keep, code = a.local / "KEEP", 0
    keep.touch()                                              # scripts/pod.py must not stop the pod under these runs
    try:
        # only the Python process: the tmux server keeps "scripts/pod.py" in its own command line
        while subprocess.run(["pgrep", "-f", r"^\S*python\S* -u scripts/pod[.]py"], stdout=subprocess.DEVNULL).returncode == 0:
            time.sleep(20)
        for name, changes in variants.items():
            run_variant(name, changes, a.updates, a.local, a.store)
    except (Exception, KeyboardInterrupt) as e:
        code = 1
        say(f"STOPPED: {type(e).__name__}: {e}")
    text = summary(a.store)
    say(text)
    (a.store / "screen").mkdir(parents=True, exist_ok=True)
    (a.store / "screen" / "summary.txt").write_text(text + "\n", encoding="utf-8")
    say("SCREEN FAILED" if code else "SCREEN DONE")
    if not a.keep_on:
        keep.unlink(missing_ok=True)
        stop_pod(a.local, 15 if code else 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
