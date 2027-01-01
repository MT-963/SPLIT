"""Phase 4 evaluation: fifteen models, two checkpoint policies, one analysis.

Scores of the eight archived models come from what phase 3 stored (<store>/phase3/embeddings, or the archived run folder);
only what is missing is scored, without training, and saved under <store>/phase4. Archived folders are never written.
Scoring, thresholds, geometry and probes are the phase 3 functions. New here: decision stability at T0 and T1, displacement
along and across the classifier weight, FRR at a matched SAR, and a bootstrap with more endpoints.
"""
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
import phase3_evaluate as p3
from phase3_evaluate import CAL, HELD, POLICIES, PROBE, Curve, Views, dump, load
from pod import newest_slot, say
from splitlib.config import Config, build
from splitlib.evaluate import _corpus_for, read_plan
from splitlib.folds import FAMILIES, REFERENCE, Fold
from splitlib.metrics import DCF, error_curve
from splitlib.processing import OperatorSet
from splitlib.trainer import code_state, resolve_device, spoof_scores
from splitlib.views import ViewBuilder

CLASSES = ((0, "bonafide"), (1, "spoof"))
SAR_POINTS = (0.01, 0.05, 0.10)
SEED = 20270101
ROOT = Path(__file__).resolve().parents[1]


def historical_folders(store: Path, design: Path) -> dict[str, Path]:
    """Folders of the eight archived runs on the volume, recognised by the config_sha256 of their run.json. Read only."""
    want = {r["config_sha256"]: m for m, r in load(design / "historical_control_inventory.json").items()}
    found = {}
    for saved in sorted(p for p in (store / "runs").glob("*") if p.is_dir() and not p.name.startswith("p4-")):
        slot = newest_slot(saved)
        if slot and (slot[0] / "run.json").exists() and (m := want.get(load(slot[0] / "run.json")["config_sha256"])):
            found[m] = slot[0]
    return found


# ------------------------------------------------------------------ one pair of views per file
def ratio(a, b):
    return float(a) / float(b) if b else None


def stability(reference, processed, labels, tau: float, norm: float | None = None) -> dict:
    """Decisions and signed margins of the same files before and after processing, per class and together.
    margin = t (s - tau); a spoof decision is s >= tau, so a spoof score equal to tau is correct and a bona fide one is not."""
    t = 2.0 * labels - 1
    before, after = (reference >= tau) == labels, (processed >= tau) == labels
    d, d_proc = t * (reference - tau), t * (processed - tau)
    drop = d - d_proc
    out = {}
    for c, name in (*CLASSES, (None, "all")):
        i = np.ones(len(labels), bool) if c is None else labels == c
        n = int(i.sum())
        if not n:
            continue
        cc, ci, ic, ii = (int((i & x).sum()) for x in (before & after, before & ~after, ~before & after, ~before & ~after))
        out[name] = {"n": n, "correct_correct": cc, "correct_incorrect": ci, "incorrect_correct": ic, "incorrect_incorrect": ii,
                     "nfr": ratio(ci, cc + ci), "recovery": ratio(ic, ic + ii), "correct_to_incorrect_of_all": ci / n,
                     "flip_rate": (ci + ic) / n, "accuracy_original": (cc + ci) / n, "accuracy_processed": (cc + ic) / n,
                     "margin_original_median": float(np.median(d[i])), "margin_processed_median": float(np.median(d_proc[i])),
                     "margin_degradation_mean": float(drop[i].mean()), "margin_degradation_median": float(np.median(drop[i])),
                     "harmful_shift_mean": float(np.maximum(drop[i], 0).mean()), "beneficial_shift_mean": float(np.maximum(-drop[i], 0).mean())}
        if norm:
            out[name] |= {"geometric_margin_original_mean": float(d[i].mean() / norm), "geometric_margin_processed_mean": float(d_proc[i].mean() / norm),
                          "geometric_margin_original_median": float(np.median(d[i]) / norm), "geometric_margin_processed_median": float(np.median(d_proc[i]) / norm)}
    return out


def displacement(z, z_proc, s, s_proc, labels, w, b) -> dict:
    """delta z = z' - z split into the part along the classifier weight, which alone moves the score, and the rest."""
    norm = float(np.linalg.norm(w))
    z, z_proc = z.astype(np.float64), z_proc.astype(np.float64)
    delta = z_proc - z
    along = delta @ w / norm if norm > 0 else np.full(len(z), np.nan)
    total = np.linalg.norm(delta, axis=1)
    across = np.sqrt(np.maximum(total**2 - along**2, 0))
    zn, pn = np.linalg.norm(z, axis=1), np.linalg.norm(z_proc, axis=1)
    cosine = 1 - (z * z_proc).sum(1) / np.maximum(zn * pn, 1e-12)
    out = {"largest_error_of_score_identity": float(np.abs((s_proc - s) - delta @ w).max())}
    if norm == 0:
        return out | {"note": "zero classifier weight: directions undefined"}
    for c, name in CLASSES:
        i = labels == c
        wrong = along[i] * (1 - 2 * c)                                 # positive: towards the wrong decision
        out[name] = {"total": float(total[i].mean()), "parallel": float(np.abs(along[i]).mean()), "orthogonal": float(across[i].mean()),
                     "signed_parallel": float(along[i].mean()), "harmful_parallel": float(np.maximum(wrong, 0).mean()),
                     "parallel_share_of_squared": float((along[i] ** 2).sum() / max((total[i] ** 2).sum(), 1e-30)),
                     "cosine_distance": float(cosine[i].mean()), "logit_displacement": float((s_proc - s)[i].mean()),
                     "abs_logit_displacement": float(np.abs(s_proc - s)[i].mean()), "embedding_norm": float(pn[i].mean()),
                     # how well each length predicts the score change that matters
                     "corr_parallel_with_margin_loss": corr(wrong, -(2 * c - 1) * (s_proc - s)[i]),
                     "corr_total_with_margin_loss": corr(total[i], -(2 * c - 1) * (s_proc - s)[i])}
    return out


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else None


def frr_at_sar(scores, labels) -> dict:
    """Lowest FRR among thresholds whose SAR does not exceed the limit. Uses the labels of the target data: a diagnosis, not a
    threshold anyone could have chosen."""
    thr, frr, sar = error_curve(scores, labels)
    out = {}
    for limit in SAR_POINTS:
        ok = np.flatnonzero(sar <= limit + 1e-12)
        i = ok[np.argmin(frr[ok])] if len(ok) else None
        out[f"{limit:g}"] = None if i is None else {"frr": float(frr[i]), "sar": float(sar[i])}
    return out


def noise_groups(params) -> dict[str, np.ndarray]:
    colour, snr = (np.array([p[k] for p in params]) for k in ("colour", "snr_db"))
    out = {}
    for col in (None, *sorted(set(colour.tolist()))):
        for db in (None, *sorted(set(snr.tolist()))):
            if col is not None or db is not None:
                out[" ".join(x for x in (col, None if db is None else f"{db:g} dB") if x)] = (
                    (np.ones(len(snr), bool) if col is None else colour == col) & (np.ones(len(snr), bool) if db is None else snr == db))
    return out


# ------------------------------------------------------------------ bootstrap
class Endpoints:
    """All endpoints of one model under many speaker resamplings. `held` and `reference` are aligned file by file. Thresholds
    stay fixed; minDCF is found again in each draw."""
    NAMES = ("F5 eer", "F5 dcf_T1", "F5 frr_T1", "F5 sar_T1", "F5 transfer_gap", "F5 nfr_T1_bonafide", "F5 nfr_T1_spoof", "reference eer")

    def __init__(self, held, reference, labels, speaker_index, n_speakers: int, tau: float, dcf: DCF):
        self.held, self.ref = Curve(held, labels, speaker_index), Curve(reference, labels, speaker_index)
        self.tau, self.dcf = tau, dcf
        before, after = (reference >= tau) == labels, (held >= tau) == labels
        self.flips = {name: [np.bincount(speaker_index, x & (labels == c), minlength=n_speakers) for x in (before & ~after, before)]
                      for c, name in CLASSES}

    def __call__(self, weight) -> dict:
        h, r = curve(self.held, weight, self.tau, self.dcf), curve(self.ref, weight, self.tau, self.dcf)
        out = {"F5 eer": h["eer"], "F5 dcf_T1": h["dcf"], "F5 frr_T1": h["frr"], "F5 sar_T1": h["sar"],
               "F5 transfer_gap": h["dcf"] - h["min_dcf"], "reference eer": r["eer"]}
        with np.errstate(invalid="ignore", divide="ignore"):
            out |= {f"F5 nfr_T1_{name}": (weight @ a) / (weight @ b) for name, (a, b) in self.flips.items()}
        return out


def curve(c: Curve, weight, tau, dcf) -> dict:
    """Curve.__call__ with SAR and minDCF. NaN where a draw holds one class only."""
    w = weight[:, c.speakers].astype(np.float64)
    bona, spoof = w * (c.labels == 0), w * (c.labels == 1)
    nb, ns = bona.sum(1), spoof.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        zero = np.zeros((len(w), 1))
        frr = 1 - np.concatenate([zero, bona.cumsum(1)], 1)[:, c.first] / nb[:, None]
        sar = np.concatenate([zero, spoof.cumsum(1)], 1)[:, c.first] / ns[:, None]
        k = int(np.searchsorted(c.scores, tau, side="left"))
        f, a = bona[:, k:].sum(1) / nb, spoof[:, :k].sum(1) / ns
        gap = np.abs(frr - sar)
        last = gap.shape[1] - 1 - np.argmax((gap <= gap.min(1, keepdims=True) + 1e-12)[:, ::-1], 1)
        rows = np.arange(len(w))
        out = {"eer": (frr[rows, last] + sar[rows, last]) / 2, "frr": f, "sar": a, "dcf": dcf(f, a), "min_dcf": dcf(frr, sar).min(1)}
    bad = (nb == 0) | (ns == 0)
    return {n: np.where(bad, np.nan, x) for n, x in out.items()}


def bootstrap(pairs, held: dict, labels, speakers, dcf: DCF, replicates: int, seed: int = SEED, chunk: int = 25) -> list[dict]:
    """Percentile intervals of (first - second), both models on the same resampled speakers. The intervals describe the choice
    of test speakers and nothing else."""
    names, index = np.unique(speakers, return_inverse=True)
    used = sorted({m for p in pairs for m in p})
    models = {m: Endpoints(held[m]["F5"], held[m]["reference"], labels, index, len(names), held[m]["tau1"], dcf) for m in used}
    points, draws = {m: x(np.ones((1, len(names)))) for m, x in models.items()}, {m: [] for m in used}
    rng = np.random.default_rng(seed)
    for start in range(0, replicates, chunk):
        weight = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
                           for _ in range(min(chunk, replicates - start))]).astype(np.float64)
        for m in used:
            draws[m].append(models[m](weight))
    draws = {m: {k: np.concatenate([d[k] for d in x]) for k in Endpoints.NAMES} for m, x in draws.items()}
    rows = []
    for a, b in pairs:
        for k in Endpoints.NAMES:
            d = draws[a][k] - draws[b][k]
            ok = np.isfinite(d)
            low, high = np.percentile(d[ok], [2.5, 97.5]) if ok.any() else (None, None)
            x, y = float(points[a][k][0]), float(points[b][k][0])
            rows.append({"model": a, "against": b, "metric": k, "difference": x - y if np.isfinite(x - y) else None,
                         "ci95_low": None if low is None else float(low), "ci95_high": None if high is None else float(high),
                         "replicates": replicates, "invalid": int((~ok).sum()), "speakers": len(names)})
    return rows


# ------------------------------------------------------------------ analysis of one checkpoint
def analyse(data: dict, cal: dict, v: Views, dcf: DCF, classifier) -> dict:
    report, noise = p3.analyse(data, cal, v, dcf)
    w, b = classifier
    norm, ref = float(np.linalg.norm(w)), data[("probe", REFERENCE)]
    taus = {n: t["tau"] for n, t in report["thresholds"].items()}
    stable, moved = {}, {}
    for c in FAMILIES:
        rows = v.reference_row[c]
        s, base, y = data[("probe", c)]["score"], ref["score"][rows], v.label[c]
        stable[c] = {n: stability(base, s, y, tau, norm) for n, tau in taus.items()}
        moved[c] = displacement(ref["z_a"][rows], data[("probe", c)]["z_a"], base, s, y, w, b)
    s, base, y = data[("probe", HELD)]["score"], ref["score"][v.reference_row[HELD]], v.label[HELD]
    for name, i in noise_groups(v.params[HELD]).items():
        noise[name]["stability"] = {n: stability(base[i], s[i], y[i], tau) for n, tau in taus.items()}
    return {**report, "noise": noise, "stability": stable, "displacement": moved,
            "frr_at_sar": {c: frr_at_sar(data[("probe", c)]["score"], v.label[c]) for c in PROBE},
            "classifier": {"norm": norm, "bias": float(b)}}


def figure_arrays(data: dict, v: Views) -> dict:
    """What the bootstrap and the figures need of one checkpoint: reference and F5 scores, aligned file by file."""
    return {"F5": data[("probe", HELD)]["score"], "reference": data[("probe", REFERENCE)]["score"][v.reference_row[HELD]]}


# ------------------------------------------------------------------ everything
def collect(store, local, plan, cal, folders, historical, design, base, corpus, probe_ops, cal_ops, dev, out):
    """{model.policy: {(part, condition): arrays}}, the update of each checkpoint, and which are the same weights."""
    archived = load(design / "historical_control_inventory.json")
    chunks = [("cal", c) for c in CAL] + [("probe", c) for c in PROBE]
    data, updates, same, todo = {}, {}, {}, {}
    for m, folder in folders.items():
        for policy in POLICIES:
            key = f"{m}.{policy}"
            try:
                _, _, state, updates[key] = p3.averaged_weights(folder, policy)
            except FileNotFoundError:
                say(f"{key}: checkpoint missing, N/A")
                continue
            if policy == "last" and updates.get(f"{m}.best") == updates[key]:
                best = p3.averaged_weights(folder, "best")[2]
                if all(torch.equal(x, best[k]) for k, x in state.items()):
                    same[key] = f"{m}.best"
                    continue
            todo[key] = folder

    def places(key, chunk):
        name = Path("embeddings") / f"{chunk[0]}-{chunk[1]}" / f"{key}.npz"
        return [out / name, store / "phase4" / name, *([store / "phase3" / name] if key.split(".")[0] in historical else [])]

    def stored(key, chunk, n):
        for path in places(key, chunk):
            try:
                with np.load(path) as z:
                    got = {k: z[k] for k in z.files}
                if len(got["score"]) == n:
                    return got
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                pass
        return None
    sizes = {c: len(cal[c[1]] if c[0] == "cal" else plan[c[1]]) for c in chunks}
    for key in list(todo):
        m = key.split(".")[0]
        got = {c: stored(key, c, sizes[c]) for c in chunks}
        if all(x is not None for x in got.values()):
            data[key] = got
            say(f"{key}: stored scores and embeddings read")
        elif key.endswith(".best") and archived.get(m, {}).get("archived_evaluation") and (
                again := p3.reuse_archived(todo[key], archived[m]["archived_evaluation"], plan, cal)):
            data[key] = again
            say(f"{key}: read from its archived run")
        else:
            data[key] = {c: x for c, x in got.items() if x is not None}
            continue
        todo.pop(key)
    for chunk in chunks:
        missing = {k: f for k, f in todo.items() if chunk not in data[k]}
        if not missing:
            continue
        lines = cal[chunk[1]] if chunk[0] == "cal" else plan[chunk[1]]
        say(f"scoring {chunk[0]} {chunk[1]}: {len(lines)} files, {len(missing)} checkpoints")
        models = {k: p3.restored(f, k.rsplit(".", 1)[1], dev)[0] for k, f in missing.items()}
        builder = ViewBuilder(corpus, cal_ops if chunk[0] == "cal" else probe_ops, base.data.duration_s, base.data.short_clip)
        for key, arrays in p3.score_all(models, lines, builder, base, dev).items():
            target = places(key, chunk)[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(local / "part.npz", **arrays)                     # the volume takes whole files only
            shutil.copyfile(local / "part.npz", target)
            data[key][chunk] = arrays
        del models
    return data, updates, same


def main(store: Path, local: Path, plan_path: Path, runs: dict, design: Path, device: str, replicates: int, out: Path) -> None:
    from phase4 import HISTORICAL
    dev = resolve_device(device)
    historical = historical_folders(store, design)
    for m in set(HISTORICAL) - set(historical):
        say(f"{m}: its run folder is not on the volume; its measurements will be N/A")
    folders = {**historical, **runs}
    views, meta = read_plan(plan_path)
    plan = {c: [x for x in views if x.condition == c] for c in PROBE}
    base = build(Config, load(next(iter((runs or historical).values())) / "config.json"))
    corpus = _corpus_for(base, "dev_probe")
    probe_ops, cal_ops = OperatorSet(base.processing.operators, FAMILIES), OperatorSet(base.processing.operators, CAL[1:])
    if probe_ops.fingerprint() != meta["operators_sha256"]:
        raise RuntimeError("operators or pair files changed since the plan was frozen")
    cal, v = p3.calibration_views(corpus, cal_ops), Views(plan)
    data, updates, same = collect(store, local, plan, cal, folders, historical, design, base, corpus, probe_ops, cal_ops, dev, out)

    code, results, arrays = code_state(), {}, {}
    for key in data:
        m, policy = key.rsplit(".", 1)
        model, cfg, update = p3.restored(folders[m], policy)
        dcf = p3.dcf_of(cfg)
        c = model.spoof_classifier
        w, b = c.weight.detach().double().numpy()[0], c.bias.detach().double().numpy()[0]
        z = torch.from_numpy(data[key][("probe", REFERENCE)]["z_a"][:64])
        if np.abs(spoof_scores(model, z).detach().numpy() - data[key][("probe", REFERENCE)]["score"][:64]).max() > 1e-9:
            raise RuntimeError(f"{key}: stored scores do not belong to this checkpoint")
        proc = None if model.proc_classifier is None else {k: x.double().numpy() for k, x in model.proc_classifier.state_dict().items()}
        report = analyse(data[key], cal, v, dcf, (w, b))
        diag = p3.diagnostics(data[key], v, proc, Fold(cfg.processing.held_out, tuple(cfg.processing.omit)).class_map, str(dev))
        head = {"model": m, "policy": policy, "update": update, "seed": cfg.run.seed, "plan_sha256": meta["plan_sha256"], "code": code}
        results[key] = {**head, **report, "diagnostics": diag}
        arrays |= {f"{key}.{k}": x for k, x in figure_arrays(data[key], v).items()}
        say(f"{key}: analysed")
    for key, source in same.items():
        if source in results:
            results[key] = {**results[source], "policy": "last", "note": f"identical weights to {source}"}
            arrays |= {f"{key}.{k}": arrays[f"{source}.{k}"] for k in ("F5", "reference")}
    for key, r in results.items():
        dump(out / "evaluation" / f"{key}.json", {k: x for k, x in r.items() if k != "diagnostics"})
        dump(out / "diagnostics" / f"{key}.json", {k: r[k] for k in ("model", "policy", "update", "seed", "code", "diagnostics")})
    inventory = load(design / "historical_control_inventory.json")
    dump(out / "efficiency.json", {m: p3.efficiency(ROOT / inventory[m]["logs"] if m in inventory else runs[m]) for m in (*HISTORICAL, *runs)})
    noise = v.params[HELD]
    np.savez_compressed(local / "scores.npz", label=v.label[HELD], speaker=v.speaker[HELD], colour=np.array([p["colour"] for p in noise]),
                        snr_db=np.array([p["snr_db"] for p in noise]), **arrays)
    shutil.copyfile(local / "scores.npz", out / "scores.npz")
    for m, folder in runs.items():
        for f in ("run.json", "config.json", "metrics.jsonl", "calibration.json", "data_audit.json"):
            (out / "training_logs" / m).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / f, out / "training_logs" / m / f)
    again(out, design, replicates)


def again(out: Path, design: Path, replicates: int | None) -> None:
    """Bootstrap (if `replicates` is given), then tables and figures, from the files of a finished analysis."""
    from phase4_report import write_report
    if replicates:
        from phase4 import COMPARISONS
        with np.load(out / "scores.npz") as z:
            stored = {k: z[k] for k in z.files}
        results = {f.stem: load(f) for f in sorted((out / "evaluation").glob("*.json"))}
        dcf = p3.dcf_of(build(Config, load(ROOT / load(design / "historical_control_inventory.json")["INV-COS"]["logs"] / "config.json")))
        rows = []
        for policy in POLICIES:
            pairs = [(f"{a}.{policy}", f"{b}.{policy}") for a, others in COMPARISONS.items() for b in others]
            pairs = [p for p in pairs if set(p) <= set(results)]
            held = {k: {"F5": stored[f"{k}.F5"], "reference": stored[f"{k}.reference"], "tau1": results[k]["thresholds"]["T1"]["tau"]}
                    for p in pairs for k in p}
            rows += [{"policy": policy, **r, "model": r["model"].rsplit(".", 1)[0], "against": r["against"].rsplit(".", 1)[0]}
                     for r in bootstrap(pairs, held, stored["label"], stored["speaker"], dcf, replicates)]
        dump(out / "bootstrap.json", rows)
        say(f"bootstrap: {len(rows)} differences, {replicates} replicates")
    write_report(out, design)
    say(f"tables: {out / 'tables.md'}")
