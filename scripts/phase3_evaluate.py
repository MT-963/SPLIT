"""Phase 3 evaluation: every checkpoint at T0 and T1 on the frozen dev_probe plan, diagnostics, bootstrap and tables.

Called by scripts/phase3.py after the last training run. All checkpoints are scored in one pass over the audio, because
decoding is the slow part. One file per checkpoint and condition goes to <store>/phase3/embeddings, so an interrupted
evaluation continues. Archived runs are read from the volume and never written: what their folders already hold for best.pt
(embeddings of dev_probe, exact dev_cal scores) is reused, only last.pt is scored.

Two policies, never mixed: "best" (dev_select, historical rule) and "last" (averaged weights at update 6000).
"""
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from pod import newest_slot, say
from splitlib.config import Config, build
from splitlib.diagnostics import geometry, probe
from splitlib.evaluate import _corpus_for, read_plan
from splitlib.folds import FAMILIES, REFERENCE, Fold
from splitlib.metrics import DCF, rates, select_threshold
from splitlib.model import SplitModel
from splitlib.processing import OperatorSet
from splitlib.schedule import choose_view
from splitlib.trainer import autocast, code_state, load_checkpoint, resolve_device, spoof_scores
from splitlib.views import EvalView, ViewBuilder, eval_loader, reference_views

CAL = (REFERENCE, "F1", "F2")
PROBE = (REFERENCE, *FAMILIES)
FIVE, FOUR = (REFERENCE, "F1", "F2", "F3", "F4"), (REFERENCE, "F1", "F2", "F4")       # probe classes; F5 never enters a fit
POLICIES = ("best", "last")
HELD = "F5"


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ checkpoints
def find_controls(store: Path, design: Path) -> dict[str, Path]:
    """Folders of the archived runs on the volume, recognised by the config_sha256 of their run.json. Read only."""
    want = {r["config_sha256"]: c for c, r in load(design / "historical_controls.json").items()}
    found = {}
    for saved in sorted(p for p in (store / "runs").glob("*") if p.is_dir() and not p.name.startswith("p3-")):
        slot = newest_slot(saved)
        if slot and (slot[0] / "run.json").exists():
            c = want.get(load(slot[0] / "run.json")["config_sha256"])
            if c:
                found[c] = slot[0]
    return found


def averaged_weights(run: Path, policy: str) -> tuple[Config, dict, dict, int]:
    ckpt = load_checkpoint(run / f"{policy}.pt")
    cfg = build(Config, ckpt["config"])
    if policy == "last":
        if ckpt["update"] != cfg.train.max_updates:
            raise RuntimeError(f"{run}: training stopped at update {ckpt['update']}")
        return cfg, ckpt["architecture"], ckpt["average"], ckpt["update"]
    return cfg, ckpt["architecture"], ckpt["model"], ckpt["update"]


# ------------------------------------------------------------------ scoring
def calibration_views(corpus, operators) -> dict[str, list[EvalView]]:
    """dev_cal as in scripts/processed_threshold.py: reference, and one F1 and one F2 view of every file."""
    refs = [r for r in corpus.split("dev_cal") if r.view == REFERENCE]
    out = {REFERENCE: reference_views(refs)}
    for f in CAL[1:]:
        out[f] = []
        for r in refs:
            op, params, seed = choose_view(operators, r.key, f, "calibrate", 0)
            out[f].append(EvalView(r.key, r.parent_key, r.label, r.speaker, r.attack, r.provenance, f, f, op, params, seed))
    return out


@torch.no_grad()
def score_all(models: dict, views, builder, cfg, device) -> dict:
    """{checkpoint: {score, z_a, z_p?}} for one list of views, all models on the same decoded batches."""
    out = {m: {"score": np.full(len(views), np.nan)} for m in models}
    for idx, wave, lengths in eval_loader(builder, views, cfg.train.eval_batch, cfg.train.num_workers):
        wave, lengths, i = wave.to(device), lengths.to(device), idx.numpy()
        for m, model in models.items():
            with autocast(cfg.train.amp, device):
                y = model(wave, lengths, processing=model.head_p is not None)
            out[m]["score"][i] = spoof_scores(model, y.z_a).cpu().numpy()
            for k in ("z_a", "z_p"):
                if getattr(y, k) is not None:
                    v = getattr(y, k).float().cpu().numpy()
                    out[m].setdefault(k, np.zeros((len(views), v.shape[1]), np.float32))[i] = v
    for m, d in out.items():
        if not all(np.isfinite(v).all() for v in d.values()):
            raise RuntimeError(f"{m}: missing or non-finite scores")
    return out


def reuse_archived(run: Path, evaluation: str, plan: dict, cal: dict) -> dict | None:
    """Arrays of an archived best.pt from its own folder, or None if a file is missing or in another order."""
    emb = run / "eval" / evaluation / "embeddings.npz"
    # the T1 job of 2026-12-30 copied its files beside the slots a and b, not into them
    cal_scores = next((f for f in (run / "dev_cal_processed.csv", run.parent / "dev_cal_processed.csv") if f.exists()), None)
    if not emb.exists() or cal_scores is None:
        return None
    with open(cal_scores, encoding="utf-8", newline="") as fh:
        rows = {r["view_id"]: float(r["score"]) for r in csv.DictReader(fh)}
    ids = [v.view_id for c in PROBE for v in plan[c]]
    with np.load(emb) as z:
        where = {v: i for i, v in enumerate(z["view_id"].tolist())}
        if set(where) != set(ids) or set(rows) != {v.view_id for c in CAL for v in cal[c]}:
            return None
        arrays = {k: z[k] for k in ("z_a", "z_p") if k in z.files}
    model = restored(run, "best")[0]
    out = {}
    for c in PROBE:
        i = [where[v.view_id] for v in plan[c]]
        out[("probe", c)] = {k: v[i] for k, v in arrays.items()}
        out[("probe", c)]["score"] = spoof_scores(model, torch.from_numpy(arrays["z_a"][i])).detach().numpy()
    for c in CAL:
        out[("cal", c)] = {"score": np.array([rows[v.view_id] for v in cal[c]])}
    return out


def restored(run: Path, policy: str, device="cpu"):
    cfg, architecture, state, update = averaged_weights(run, policy)
    model = SplitModel(cfg, architecture=architecture)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg, update


# ------------------------------------------------------------------ analysis of one checkpoint
def dcf_of(cfg) -> DCF:
    return DCF(cfg.dcf.cost_reject_bonafide, cfg.dcf.cost_accept_spoof, cfg.dcf.prior_spoof)


def thresholds(data: dict, cal: dict, dcf: DCF) -> dict:
    labels = {c: [v.label for v in cal[c]] for c in CAL}
    t0 = select_threshold(data[("cal", REFERENCE)]["score"], labels[REFERENCE], dcf)
    t1 = select_threshold(np.concatenate([data[("cal", c)]["score"] for c in CAL]), sum((labels[c] for c in CAL), []), dcf)
    return {"T0": {**t0, "partition": "dev_cal, reference"}, "T1": {**t1, "partition": "dev_cal, " + ", ".join(CAL)}}


def operating_points(scores, labels, t: dict, dcf: DCF) -> dict:
    """EER, minDCF and, at each transferred threshold, FRR, SAR, DCF and the cost of not knowing the right threshold."""
    out = {"n_bonafide": int((labels == 0).sum()), "n_spoof": int((labels == 1).sum())}
    if min(out.values()) == 0:
        return out | {"note": "one class only"}
    out |= {"min_dcf": select_threshold(scores, labels, dcf)["dcf"]}
    for name, threshold in t.items():
        m = rates(scores, labels.tolist(), threshold["tau"], dcf)
        out["eer"] = m["eer"]
        out[name] = {"frr": m["frr"], "sar": m["sar"], "dcf": m["dcf_at_tau"], "dcf_minus_min": m["dcf_at_tau"] - out["min_dcf"]}
    return out


def shifts(processed, reference, labels) -> dict:
    d = processed - reference
    return {n: {"mean": float(d[labels == c].mean()), "median": float(np.median(d[labels == c]))}
            for c, n in ((0, "bonafide"), (1, "spoof")) if (labels == c).any()}


def decision_changes(processed, reference, labels, tau: float) -> dict:
    """The same file before and after processing: how often a right decision becomes wrong, and the reverse."""
    out = {}
    for c, n in ((0, "bonafide"), (1, "spoof")):
        i = labels == c
        before, after = (reference[i] >= tau) == c, (processed[i] >= tau) == c
        out[n] = {"n": int(i.sum()), "right_to_wrong": int((before & ~after).sum()), "wrong_to_right": int((~before & after).sum())}
    return out


class Views:
    """Aligned metadata of the plan, per condition."""

    def __init__(self, plan: dict):
        self.label = {c: np.array([v.label for v in plan[c]]) for c in PROBE}
        self.parent = {c: np.array([v.parent_key for v in plan[c]]) for c in PROBE}
        self.speaker = {c: np.array([v.speaker for v in plan[c]]) for c in PROBE}
        self.params = {c: [json.loads(v.params) for v in plan[c]] for c in PROBE}
        where = {k: i for i, k in enumerate(self.parent[REFERENCE])}
        self.reference_row = {c: np.array([where[k] for k in self.parent[c]]) for c in PROBE}


def analyse(data: dict, cal: dict, v: Views, dcf: DCF) -> tuple[dict, dict]:
    t = thresholds(data, cal, dcf)
    ref = data[("probe", REFERENCE)]["score"]
    conditions = {}
    for c in PROBE:
        s, base = data[("probe", c)]["score"], ref[v.reference_row[c]]
        conditions[c] = operating_points(s, v.label[c], t, dcf)
        if c != REFERENCE:
            conditions[c]["score_shift"] = shifts(s, base, v.label[c])
            conditions[c]["decision_changes"] = {n: decision_changes(s, base, v.label[c], x["tau"]) for n, x in t.items()}
    s, y, base = data[("probe", HELD)]["score"], v.label[HELD], ref[v.reference_row[HELD]]
    colour, snr = (np.array([p[k] for p in v.params[HELD]]) for k in ("colour", "snr_db"))
    noise = {}
    for col in (None, *sorted(set(colour.tolist()))):
        for db in (None, *sorted(set(snr.tolist()))):
            if col is None and db is None:
                continue
            i = (np.ones(len(s), bool) if col is None else colour == col) & (np.ones(len(s), bool) if db is None else snr == db)
            name = " ".join(x for x in (col, None if db is None else f"{db:g} dB") if x)
            noise[name] = operating_points(s[i], y[i], t, dcf) | {"score_shift": shifts(s[i], base[i], y[i])}
    return {"thresholds": t, "conditions": conditions}, noise


def diagnostics(data: dict, v: Views, classifier: dict | None, class_map: dict, device: str) -> dict:
    """splitlib.diagnostics, the same call for every model, plus norms, variances and the probes of z_p."""
    z = np.concatenate([data[("probe", c)]["z_a"] for c in PROBE])
    label, parent, speaker = (np.concatenate([getattr(v, k)[c] for c in PROBE]) for k in ("label", "parent", "speaker"))
    cond = np.concatenate([np.full(len(v.label[c]), c) for c in PROBE])
    out = {"geometry_z_a": geometry(z, parent, label, cond)}
    for c, n in ((0, "bonafide"), (1, "spoof")):
        here = z[(cond == REFERENCE) & (label == c)].astype(np.float64)
        var = here.var(0, ddof=1)
        out["geometry_z_a"][n] |= {"mean_norm": float(np.linalg.norm(here, axis=1).mean()),
                                   "variance_mean": float(var.mean()), "variance_per_dimension": var.tolist()}

    def probes(x, target, rows):
        return {k: probe(x[rows], target[rows], speaker[rows], k, device=device) for k in ("linear", "mlp")}
    five, four = np.isin(cond, FIVE), np.isin(cond, FOUR)
    out["probe_note"] = (f"fit and test speakers are disjoint; {HELD} never enters; five classes = {FIVE}, four classes = {FOUR} "
                         "(those of the training classifier)")
    out["processing_from_z_a"] = {"five": probes(z, cond, five), "four": probes(z, cond, four)}
    if "z_p" in data[("probe", REFERENCE)]:
        p = np.concatenate([data[("probe", c)]["z_p"] for c in PROBE])
        out["source_from_z_p"] = probes(p, label, five)
        out["processing_from_z_p"] = {"five": probes(p, cond, five), "four": probes(p, cond, four)}
        predicted = (p.astype(np.float64) @ classifier["weight"].T + classifier["bias"]).argmax(1)
        truth = np.array([class_map.get(c, -1) for c in cond.tolist()])
        recall = {c: float((predicted[cond == c] == truth[cond == c]).mean()) for c in FOUR}
        out["processing_classifier"] = {"recall": recall, "balanced_accuracy": float(np.mean(list(recall.values()))),
                                        "chance": 1 / len(FOUR)}
        ref = p[cond == REFERENCE].astype(np.float64)
        from splitlib.diagnostics import spectrum
        out["z_p"] = {"variance_mean": float(ref.var(0, ddof=1).mean()), "reference": spectrum(ref), "all_conditions": spectrum(p[five])}
    return out


# ------------------------------------------------------------------ paired speaker bootstrap
class Curve:
    """Error rates of one model under many speaker resamplings at once (weights = how often a speaker was drawn)."""

    def __init__(self, scores, labels, speaker_index):
        order = np.argsort(scores, kind="stable")
        s = scores[order]
        self.first = np.append(np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), len(s))      # each distinct threshold, then "above all"
        self.scores, self.labels, self.speakers = s, labels[order], speaker_index[order]

    def __call__(self, weight, tau: float, dcf: DCF) -> dict:
        w = weight[:, self.speakers].astype(np.float64)
        bona, spoof = w * (self.labels == 0), w * (self.labels == 1)
        nb, ns = bona.sum(1), spoof.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            zero = np.zeros((len(w), 1))
            frr = 1 - np.concatenate([zero, bona.cumsum(1)], 1)[:, self.first] / nb[:, None]
            sar = np.concatenate([zero, spoof.cumsum(1)], 1)[:, self.first] / ns[:, None]
            gap = np.abs(frr - sar)
            last = gap.shape[1] - 1 - np.argmax((gap <= gap.min(1, keepdims=True) + 1e-12)[:, ::-1], 1)
            rows = np.arange(len(w))
            k = int(np.searchsorted(self.scores, tau, side="left"))
            f, a = bona[:, k:].sum(1) / nb, spoof[:, :k].sum(1) / ns
            return {"eer": (frr[rows, last] + sar[rows, last]) / 2, "frr_T1": f, "dcf_T1": dcf(f, a), "valid": (nb > 0) & (ns > 0)}


def bootstrap(pairs, held: dict, v: Views, dcf: DCF, replicates: int = 2000, seed: int = 20261231, chunk: int = 50) -> list[dict]:
    """95 % percentile intervals of (first - second) on the held-out family; both models see the same speakers.
    They describe the choice of test speakers, not training seeds."""
    names, index = np.unique(v.speaker[HELD], return_inverse=True)
    rng = np.random.default_rng(seed)
    curves = {m: Curve(d["score"], v.label[HELD], index) for m, d in held.items()}
    draws = {m: [] for m in held}
    ones = {m: c(np.ones((1, len(names))), held[m]["tau1"], dcf) for m, c in curves.items()}
    for start in range(0, replicates, chunk):
        n = min(chunk, replicates - start)
        weight = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(n)])
        for m, c in curves.items():
            draws[m].append(c(weight, held[m]["tau1"], dcf))
    draws = {m: {k: np.concatenate([d[k] for d in x]) for k in x[0]} for m, x in draws.items()}
    rows = []
    for a, b in pairs:
        ok = draws[a]["valid"] & draws[b]["valid"]
        for metric in ("eer", "frr_T1", "dcf_T1"):
            d = (draws[a][metric] - draws[b][metric])[ok]
            low, high = np.percentile(d, [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
            rows.append({"model": a, "against": b, "metric": f"F5 {metric}", "difference": float(ones[a][metric][0] - ones[b][metric][0]),
                         "ci95_low": float(low), "ci95_high": float(high), "replicates": replicates, "invalid": int((~ok).sum()),
                         "speakers": len(names)})
    return rows


# ------------------------------------------------------------------ training efficiency
def efficiency(folder: Path) -> dict:
    rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train, select = ([r for r in rows if r["type"] == k] for k in ("train", "select"))
    clip = load(folder / "config.json")["optim"]["grad_clip"]
    checkpoints = {r["update"] for r in select}
    pace = [(b["seconds"] - a["seconds"]) / (b["update"] - a["update"]) for a, b in zip(train, train[1:])
            if a["update"] not in checkpoints and b["seconds"] > a["seconds"]]
    peak = [r["peak_memory_gb"] for r in select if "peak_memory_gb" in r]
    return {"trainable_parameters": load(folder / "run.json")["parameters"]["all"]["trainable"],
            "peak_memory_gb": max(peak) if peak else None,
            "training_hours": train[-1]["seconds"] / 3600 if all(a["seconds"] <= b["seconds"] for a, b in zip(train, train[1:])) else None,
            "seconds_per_update": float(np.median(pace)) if pace else None,
            "clip_share_logged_updates": float(np.mean([(r["grad_norm"] or np.inf) > clip for r in train])),
            "clip_share_all_updates": train[-1]["clipped_updates"] / train[-1]["update"] if "clipped_updates" in train[-1] else None}


# ------------------------------------------------------------------ everything
def main(store: Path, local: Path, plan_path: Path, runs: dict, design: Path, device: str, replicates: int) -> None:
    from phase3 import ARCHIVE, COMPARISONS, CONTROLS
    from phase3_tables import write_tables
    out, dev = store / "phase3", resolve_device(device)
    archived = load(design / "historical_controls.json")
    controls = find_controls(store, design)
    for c in set(CONTROLS) - set(controls):
        say(f"control {c}: its run folder is not on the volume; its new measurements will be N/A")
    folders = {**controls, **runs}

    views, meta = read_plan(plan_path)
    plan = {c: [x for x in views if x.condition == c] for c in PROBE}
    base = build(Config, load(next(iter(runs.values())) / "config.json"))
    corpus = _corpus_for(base, "dev_probe")
    probe_ops = OperatorSet(base.processing.operators, FAMILIES)
    if probe_ops.fingerprint() != meta["operators_sha256"]:
        raise RuntimeError("operators or pair files changed since the plan was frozen")
    cal_ops = OperatorSet(base.processing.operators, CAL[1:])
    cal = calibration_views(corpus, cal_ops)
    v = Views(plan)

    # What has to be scored. Averaged weights at 6000 that are also the selected ones are not scored twice.
    data, updates, same = {}, {}, {}
    todo: dict[str, Path] = {}
    for m, folder in folders.items():
        for policy in POLICIES:
            key = f"{m}.{policy}"
            try:
                _, _, state, updates[key] = averaged_weights(folder, policy)
            except FileNotFoundError:
                say(f"{key}: checkpoint missing, N/A")
                continue
            if policy == "last" and updates.get(f"{m}.best") == updates[key]:
                best = averaged_weights(folder, "best")[2]
                if all(torch.equal(x, best[k]) for k, x in state.items()):
                    same[key] = f"{m}.best"
                    continue
            todo[key] = folder
    chunks = [("cal", c) for c in CAL] + [("probe", c) for c in PROBE]

    def saved(key, chunk) -> Path:
        return out / "embeddings" / f"{chunk[0]}-{chunk[1]}" / f"{key}.npz"
    for key in [k for k in todo if k.endswith(".best") and k.split(".")[0] in controls]:
        m = key.split(".")[0]
        if got := reuse_archived(todo[key], archived[m]["evaluation"], plan, cal):
            data[key] = got
            todo.pop(key)
            say(f"{key}: archived embeddings and dev_cal scores reused")
    for chunk in chunks:
        lines = cal[chunk[1]] if chunk[0] == "cal" else plan[chunk[1]]
        missing = {}
        for key, folder in todo.items():
            try:
                with np.load(saved(key, chunk)) as z:
                    got = {k: z[k] for k in z.files}
                if len(got["score"]) != len(lines):
                    raise ValueError
                data.setdefault(key, {})[chunk] = got
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                missing[key] = folder
        if missing:
            say(f"scoring {chunk[0]} {chunk[1]}: {len(lines)} files, {len(missing)} checkpoints")
            models = {k: restored(f, k.rsplit(".", 1)[1], dev)[0] for k, f in missing.items()}
            builder = ViewBuilder(corpus, cal_ops if chunk[0] == "cal" else probe_ops, base.data.duration_s, base.data.short_clip)
            for key, arrays in score_all(models, lines, builder, base, dev).items():
                saved(key, chunk).parent.mkdir(parents=True, exist_ok=True)
                np.savez(local / "part.npz", **arrays)             # the volume takes whole files only
                shutil.copyfile(local / "part.npz", saved(key, chunk))
                data.setdefault(key, {})[chunk] = arrays
            del models

    # Analysis
    results, held = {}, {}
    code = code_state()
    for key in sorted(data):
        m, policy = key.rsplit(".", 1)
        model, cfg, update = restored(folders[m], policy)
        dcf = dcf_of(cfg)
        report, noise = analyse(data[key], cal, v, dcf)
        head = {"model": m, "policy": policy, "update": update, "seed": cfg.run.seed, "plan_sha256": meta["plan_sha256"], "code": code}
        classifier = None if model.proc_classifier is None else {
            k: x.double().numpy() for k, x in model.proc_classifier.state_dict().items()}
        diag = diagnostics(data[key], v, classifier, Fold(cfg.processing.held_out, tuple(cfg.processing.omit)).class_map, str(dev))
        diag["score_shift"] = {c: report["conditions"][c]["score_shift"] for c in FAMILIES}
        results[key] = {**head, **report, "noise": noise, "diagnostics": diag}
        dump(out / "evaluation" / f"{key}.json", {**head, **report})
        dump(out / "evaluation" / f"{key}.noise.json", {**head, "subgroups": noise})
        dump(out / "diagnostics" / f"{key}.json", {**head, **diag})
        held[key] = {"score": data[key][("probe", HELD)]["score"], "tau1": report["thresholds"]["T1"]["tau"]}
        say(f"{key}: analysed")
    for key, source in same.items():
        if source in results:
            results[key] = {**results[source], "policy": "last", "note": f"identical weights to {source}"}
            held[key] = held[source]
            for d in ("evaluation", "diagnostics"):
                dump(out / d / f"{key}.json", {k: x for k, x in results[key].items() if k not in ("noise", "diagnostics")}
                     if d == "evaluation" else {"note": f"identical weights to {source}", **results[source]["diagnostics"]})

    rows = []
    for policy in POLICIES:
        pairs = [(f"{a}.{policy}", f"{b}.{policy}") for a, others in COMPARISONS.items() for b in others]
        pairs = [p for p in pairs if set(p) <= set(held)]
        if pairs:
            rows += [{"policy": policy, **r, "model": r["model"].rsplit(".", 1)[0], "against": r["against"].rsplit(".", 1)[0]}
                     for r in bootstrap(pairs, {k: x for k, x in held.items() if k.endswith(policy)}, v, dcf, replicates)]
    speeds = {m: efficiency(ARCHIVE / CONTROLS[m] if m in CONTROLS else runs[m]) for m in (*CONTROLS, *runs)}
    dump(out / "results.json", {"results": results, "bootstrap": rows, "efficiency": speeds,
                                "archived": {c: {k: archived[c][k] for k in ("selected_eer_exact_scores", "last_eer", "leakage_probes")}
                                             for c in CONTROLS}})
    for m, folder in runs.items():
        for f in ("run.json", "config.json", "metrics.jsonl", "calibration.json", "data_audit.json"):
            (out / "training_logs" / m).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / f, out / "training_logs" / m / f)
    write_tables(out / "results.json", out)
    say(f"tables: {out / 'tables.md'}")


if __name__ == "__main__":
    sys.exit("started by scripts/phase3.py run")
