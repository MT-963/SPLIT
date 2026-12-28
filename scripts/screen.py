"""Why does preset E generalise worse than B? Short runs that change one thing at a time, compared on dev_select.

Start it on the pod where scripts/pod.py ran (or still runs: this waits for it and keeps the pod on):
  tmux new-session -d -s screen "python -u scripts/screen.py 2>&1 | tee -a /root/split_work/screen.log"
Every run has the data order, seed and settings of the full pilot and pauses after --updates, so its numbers compare
with the first evaluations of the full B and E runs. dev_select is used only; the held-out family is never opened.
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
    """update -> dev_select EER in %"""
    rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["update"]: 100 * r["dev_select_eer"] for r in rows if r["type"] == "select"}


def run_variant(name: str, updates: int, local: Path, store: Path) -> None:
    saved = store / "screen" / name
    if (saved / "metrics.jsonl").exists() and updates in selection(saved):
        say(f"{name}: already done")
        return
    out = local / "screen" / name
    shutil.rmtree(out, ignore_errors=True)
    settings = [x for s in [*VARIANTS[name], f"run.out_dir={out}"] for x in ("--set", s)]
    say(f"{name}: {updates} updates")
    subprocess.run([sys.executable, "-m", "splitlib", "train", "-c", "configs/pilot_f3.yaml", "-c", str(local / "local.yaml"),
                    *settings, "--stop-after", str(updates)], cwd=ROOT, check=True)
    run, = out.iterdir()
    saved.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "run.json", "best.pt", "metrics.jsonl"):             # metrics last: it marks the copy as done
        shutil.copyfile(run / f, saved / f)
    shutil.rmtree(out)


def summary(updates: int, store: Path) -> str:
    found = {f"{r['preset']} full run": f.parent for f in sorted((store / "results").glob("*/run.json"))
             for r in [json.loads(f.read_text(encoding="utf-8"))]}
    found |= {n: store / "screen" / n for n in VARIANTS}
    lines = [f"dev_select EER in % after {updates} updates"]
    for name, folder in found.items():
        value = selection(folder).get(updates) if (folder / "metrics.jsonl").exists() else None
        lines.append(f"  {name:<12}" + ("     no result" if value is None else f"{value:7.2f}"))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, default=Path("/workspace/split"))
    ap.add_argument("--local", type=Path, default=Path("/root/split_work"))
    ap.add_argument("--updates", type=int, default=500, help="a multiple of train.eval_every")
    a = ap.parse_args()
    keep, code = a.local / "KEEP", 0
    keep.touch()                                              # scripts/pod.py must not stop the pod under these runs
    try:
        # only the Python process: the tmux server keeps "scripts/pod.py" in its own command line
        while subprocess.run(["pgrep", "-f", r"^\S*python\S* -u scripts/pod[.]py"], stdout=subprocess.DEVNULL).returncode == 0:
            time.sleep(20)
        for name in VARIANTS:
            run_variant(name, a.updates, a.local, a.store)
    except (Exception, KeyboardInterrupt) as e:
        code = 1
        say(f"STOPPED: {type(e).__name__}: {e}")
    text = summary(a.updates, a.store)
    say(text)
    (a.store / "screen").mkdir(parents=True, exist_ok=True)
    (a.store / "screen" / "summary.txt").write_text(text + "\n", encoding="utf-8")
    say("SCREEN FAILED" if code else "SCREEN DONE")
    keep.unlink(missing_ok=True)
    stop_pod(a.local, 15 if code else 5)
    return code


if __name__ == "__main__":
    sys.exit(main())
