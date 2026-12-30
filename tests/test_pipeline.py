"""Training loop, resume, calibration, evaluation plans, scoring and inference on synthetic fixtures."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from splitlib.evaluate import evaluate, export_official, infer, make_plan, read_plan
from splitlib.fixtures import fixture_config, tiny_ssl
from splitlib.metrics import eer
from splitlib.model import SplitModel
from splitlib.objective import SplitObjective
from splitlib.trainer import (ExperimentData, RunError, Trainer, calibrate, load_checkpoint, resume_run, restore_model,
                              save_atomic, score_views)
from splitlib.views import reference_views, train_loader

ALL = ["reference", "F1", "F2", "F3", "F4", "F5"]


def metrics(run):
    return [json.loads(line) for line in open(run / "metrics.jsonl", encoding="utf-8")]


@pytest.fixture(scope="module")
def trained(fx, tmp_path_factory):
    """One finished, calibrated E run and a frozen plan, shared by the read-only tests."""
    from splitlib.smoke import make_config
    root = tmp_path_factory.mktemp("trained")
    t = Trainer(make_config(fixture_config(fx, out_dir=root / "runs", max_updates=4, eval_every=2)))
    assert t.fit()
    cal = calibrate(t.run_dir)
    plan = root / "probe.jsonl"
    make_plan(t.cfg, "dev_probe", ALL, plan)
    return t, cal, plan


@pytest.mark.parametrize("preset", "ABCDE")
def test_every_preset_trains_with_matched_parents(make_cfg, preset):
    t = Trainer(make_cfg(preset=preset, max_updates=2, eval_every=2, backend={"name": "meanstd", "proj_dim": 16}))
    assert t.fit()
    rows = [r for r in metrics(t.run_dir) if r["type"] == "train"]
    assert rows[-1]["parents_total"] == 16 and rows[-1]["views_total"] == (16 if preset == "A" else 32)
    active = {"A": {"cls"}, "B": {"cls"}, "C": {"cls", "inv", "var"}, "D": {"cls", "inv", "var", "proc"},
              "E": {"cls", "inv", "var", "proc", "orth"}}[preset]
    assert set(rows[-1]["raw"]) == active and ("head_p" in rows[-1]["grad_norms"]) == (preset in "DE")
    run = json.loads((t.run_dir / "run.json").read_text())
    assert run["synthetic"] and t.run_dir.name.startswith("SYNTHETIC-")
    assert run["code"]["source_sha256"] and run["class_map"] == {"reference": 0, "F1": 1, "F2": 2, "F4": 3, "F5": 4}
    assert run["batch"]["group_size"] == 4 and "REDUCED" in run["batch"]["note"]


def test_overfits_a_tiny_fixed_batch(make_cfg):
    """Deterministic: one real E batch, no dropout, must be memorised."""
    cfg = make_cfg(preset="E")
    data = ExperimentData(cfg)
    batch = next(iter(train_loader(data.builder, data.schedule, data.fold, True, 0, 1, 0)))
    finals = []
    for _ in range(2):
        model = SplitModel(cfg)
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        objective, opt = SplitObjective(cfg.objective), torch.optim.AdamW(model.parameters(), lr=2e-3)
        for _ in range(40):
            opt.zero_grad()
            res = objective(model(batch.wave, batch.lengths, processing=True), batch)
            res.total.backward()
            opt.step()
        finals.append({k: v.item() for k, v in res.raw.items()})
    assert finals[0] == finals[1]
    assert finals[0]["cls"] < 0.05 and finals[0]["proc"] < 0.7 and finals[0]["var"] < 0.5


@pytest.mark.parametrize("accumulate,ema", [(1, None), (2, None), (1, 0.5)])
def test_resume_equals_uninterrupted_training(make_cfg, accumulate, ema):
    def cfg():
        c = make_cfg(max_updates=4, eval_every=2, frontend=tiny_ssl())
        c.batch.accumulate = accumulate
        if ema:
            c.train.ema, c.optim.schedule, c.optim.warmup = ema, "cosine", 2
        return c
    whole = Trainer(cfg())
    whole.fit()
    part = Trainer(cfg())
    assert not part.fit(stop_after=2)
    with pytest.raises(RunError, match="finish it first"):
        calibrate(part.run_dir)
    torch.manual_seed(999)                                    # the global RNG must be restored, not inherited
    again = resume_run(part.run_dir)
    assert again.update == 2 and again.fit()
    for (k, a), b in zip(whole.model.state_dict().items(), again.model.state_dict().values()):
        assert torch.equal(a, b), k
    if ema:
        for a, b, m in zip(whole.average.parameters(), again.average.parameters(), whole.model.parameters()):
            assert torch.equal(a, b) and (torch.equal(a, m) == (not m.requires_grad))
        best = load_checkpoint(whole.run_dir / "best.pt")
        if best["update"] == 4:
            assert all(torch.equal(a, best["model"][k]) for k, a in whole.average.state_dict().items())
    assert [r["loss"] for r in metrics(whole.run_dir) if r["type"] == "train"] == \
        [r["loss"] for r in metrics(part.run_dir) if r["type"] == "train"]
    assert whole.run_dir != part.run_dir


def test_incompatible_resume_is_rejected(make_cfg):
    t = Trainer(make_cfg(max_updates=4, eval_every=2, backend={"name": "meanstd", "proj_dim": 16}))
    t.fit(stop_after=2)
    path = t.run_dir / "config.json"
    raw = json.loads(path.read_text())
    raw["optim"]["lr_other"] = 0.5
    path.write_text(json.dumps(raw))
    with pytest.raises(RunError, match="config_sha256"):
        resume_run(t.run_dir)


def test_calibration_is_frozen_and_uses_only_dev_cal(trained):
    t, cal, _ = trained
    ckpt = load_checkpoint(t.run_dir / "best.pt")
    assert ckpt["calibration"]["tau"] == cal["tau"] and cal["dcf_settings"]["cost_accept_spoof"] == 10
    with pytest.raises(RunError, match="already calibrated"):
        calibrate(t.run_dir)
    model, cfg, _, dev = restore_model(t.run_dir / "best.pt", "cpu")
    views = reference_views(t.data.corpus.split("dev_cal"))
    s, y = score_views(model, t.data.builder, views, cfg, dev), np.array([v.label for v in views])
    assert np.mean(s[y == 0] >= cal["tau"]) == cal["frr"] and np.mean(s[y == 1] < cal["tau"]) == cal["sar"]


def test_evaluation_reuses_tau_and_is_keyed(trained, tmp_path):
    t, cal, plan = trained
    folder, report = evaluate(t.run_dir, plan, embeddings=True, device="cpu")
    assert report["tau"] == cal["tau"] and list(report["conditions"]) == ALL and report["synthetic"]
    with open(folder / "scores.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len({r["view_id"] for r in rows}) == 6 * 24
    assert all((r["predicted"] == "spoof") == (float(r["score"]) >= cal["tau"]) for r in rows)
    f3 = [r for r in rows if r["condition"] == "F3"]
    assert {r["provenance"] for r in f3 if r["label"] == "bonafide"} == {"cors"}
    assert {r["provenance"] for r in f3 if r["label"] == "spoof"} == {"synthetic"}
    s, y = [float(r["score"]) for r in f3], [int(r["label"] == "spoof") for r in f3]
    assert report["conditions"]["F3"]["eer"] == eer(s, y)
    with pytest.raises(FileExistsError):
        evaluate(t.run_dir, plan, device="cpu")
    # official export: one score per utterance, opposite sign
    export_official(folder / "scores.csv", tmp_path / "o.tsv", "reference")
    lines = (tmp_path / "o.tsv").read_text().splitlines()
    ref = [r for r in rows if r["condition"] == "reference"]
    assert lines[0] == "filename\tcm-score" and len(lines) == 25
    assert float(lines[1].split("\t")[1]) == -float(ref[0]["score"])
    with pytest.raises(RunError, match="one score per utterance"):
        export_official(folder / "scores.csv", tmp_path / "o2.tsv")
    # inference on the bare file, without pairs or processing labels
    utt = ref[0]["key"].rsplit("/", 1)[1]
    r = infer(t.run_dir / "best.pt", Path(t.cfg.data.corpus["audio_roots"]["dev"]) / f"{utt}.flac", "cpu")
    assert r["score"] == pytest.approx(float(ref[0]["score"]), abs=1e-5) and r["prediction"] == ref[0]["predicted"]


def test_scores_do_not_depend_on_view_order(trained):
    t, _, plan = trained
    views, _ = read_plan(plan)
    views = [v for v in views if v.condition == "reference"]
    model, cfg, _, dev = restore_model(t.run_dir / "best.pt", "cpu")
    a = dict(zip([v.view_id for v in views], score_views(model, t.data.builder, views, cfg, dev)))
    b = dict(zip([v.view_id for v in views[::-1]], score_views(model, t.data.builder, views[::-1], cfg, dev)))
    assert all(a[k] == pytest.approx(b[k], abs=1e-5) for k in a)


def test_plans_are_immutable_and_guarded(trained, tmp_path):
    t, _, plan = trained
    with pytest.raises(RunError, match="never overwritten"):
        make_plan(t.cfg, "dev_probe", ALL, plan)
    for part in ("dev_cal", "dev_select"):
        with pytest.raises(RunError, match="reserved"):
            make_plan(t.cfg, part, ALL, tmp_path / "x.jsonl")
    copy = tmp_path / "p.jsonl"
    copy.write_text(plan.read_text().replace('"label": 1', '"label": 0', 1))
    copy.with_suffix(".meta.json").write_text(plan.with_suffix(".meta.json").read_text())
    with pytest.raises(RunError, match="modified"):
        read_plan(copy)


def test_evaluation_partition_is_sealed_for_research_tracks(make_cfg, tmp_path):
    cfg = make_cfg()
    cfg.track = "C1-C"
    with pytest.raises(RunError, match="sealed"):
        make_plan(cfg, "eval", ["native"], tmp_path / "e.jsonl", splits_dir=str(tmp_path))
    cfg.track = "SYNTHETIC"
    make_plan(cfg, "eval", ["native"], tmp_path / "e.jsonl")
    views, _ = read_plan(tmp_path / "e.jsonl")
    assert {v.condition for v in views} == {"reference", "C04"} and all(not v.operator for v in views)


def test_native_eval_conditions_score_distributed_files(trained, tmp_path):
    t, _, _ = trained
    make_plan(t.cfg, "eval", ["native"], tmp_path / "e.jsonl")
    _, report = evaluate(t.run_dir, tmp_path / "e.jsonl", device="cpu")
    assert report["conditions"]["C04"]["n_matched_bonafide_parents"] == 4


def test_uncalibrated_checkpoint_cannot_be_evaluated(trained, make_cfg):
    t, _, plan = trained
    fresh = Trainer(make_cfg(max_updates=2, eval_every=2))
    fresh.fit()
    with pytest.raises(RunError, match="not calibrated"):
        evaluate(fresh.run_dir, plan, device="cpu")


def test_nonfinite_scores_raise(trained):
    t, _, _ = trained
    model, cfg, _, dev = restore_model(t.run_dir / "best.pt", "cpu")
    with torch.no_grad():
        model.spoof_classifier.bias.fill_(float("nan"))
    with pytest.raises(RunError, match="non-finite"):
        score_views(model, t.data.builder, reference_views(t.data.corpus.split("dev_cal")), cfg, dev)


def test_zero_pad_policy_trains_with_a_masking_backend(make_cfg):
    from splitlib.config import validate
    cfg = make_cfg(backend={"name": "meanstd", "proj_dim": 16}, max_updates=1, eval_every=1)
    cfg.data.duration_s, cfg.data.short_clip = 1.5, "zero_pad"             # fixtures last 1.2 s
    validate(cfg)
    t = Trainer(cfg)
    batch = next(iter(train_loader(t.data.builder, t.data.schedule, t.data.fold, True, 0, 1, 0)))
    assert set(batch.lengths.tolist()) == {19200} and (batch.wave[:, 19200:] == 0).all()
    assert t.fit()


def test_atomic_checkpoint_survives_failed_write(tmp_path):
    path = tmp_path / "a.pt"
    save_atomic({"x": 1}, path)
    with pytest.raises(Exception):
        save_atomic({"x": lambda: 0}, path)
    assert torch.load(path, weights_only=True) == {"x": 1}


def test_bf16_autocast_step(make_cfg):
    t = Trainer(make_cfg(max_updates=1, eval_every=1, amp="bf16", frontend=tiny_ssl()))
    assert t.fit()
    with pytest.raises(RunError, match="CUDA"):
        Trainer(make_cfg(amp="fp16"))


def test_scores_are_not_rounded_by_autocast(make_cfg):
    from splitlib.trainer import spoof_scores
    t = Trainer(make_cfg(max_updates=1, eval_every=1, amp="bf16", frontend=tiny_ssl()))
    torch.nn.init.constant_(t.model.spoof_classifier.bias, -9.0)               # bf16 has steps of 0.0625 here
    views = reference_views(t.data.corpus.split("dev_cal"))
    s, emb = score_views(t.model, t.data.builder, views, t.cfg, t.device, embeddings=True)
    assert np.array_equal(s, spoof_scores(t.model, torch.from_numpy(emb["z_a"]).to(t.device)).detach().cpu().numpy())
    assert np.any(s * 16 != np.round(s * 16))


def test_learning_rate_schedule_and_weight_average():
    from splitlib.config import OptimConfig
    from splitlib.trainer import lr_factor, update_average
    assert [lr_factor(u, OptimConfig(), 100) for u in (0, 50, 99)] == [1.0, 1.0, 1.0]
    cosine = OptimConfig(schedule="cosine", warmup=10)
    assert lr_factor(0, cosine, 100) == pytest.approx(0.1) and lr_factor(50, cosine, 100) == pytest.approx(0.5)
    assert lr_factor(99, cosine, 100) < 0.001
    average, model = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        average.weight.fill_(0.0), model.weight.fill_(1.0)
    update_average(average, model, 0.9, update=1000)
    assert torch.allclose(average.weight, torch.full((2, 2), 0.1))


def test_selection_on_processed_seen_families(make_cfg, tmp_path):
    """Fold with noise held out: best.pt is chosen on the mean over seen families, then evaluated on every family."""
    from splitlib.config import ConfigError, validate_for_training
    cfg = make_cfg(max_updates=4, eval_every=2)
    cfg.processing.held_out, cfg.processing.omit = "F5", ["F3"]
    cfg.train.select_on, cfg.train.select_parents = ["reference", "F1", "F2"], 5
    t = Trainer(cfg)
    n = {c: sorted(v.label for v in t.selection if v.condition == c) for c in cfg.train.select_on}
    assert n["F1"] == n["F2"] and 0 < sum(n["F1"]) <= 5 and len(n["reference"]) >= len(n["F1"])
    assert {v.parent_key for v in t.selection if v.condition == "F1"} == {v.parent_key for v in t.selection if v.condition == "F2"}
    assert len(t.selection) == sum(map(len, n.values()))
    assert t.fit()
    rows = [r for r in metrics(t.run_dir) if r["type"] == "select"]
    for r in rows:
        assert set(r["by_condition"]) == set(cfg.train.select_on) and r["by_condition"]["reference"] == r["dev_select_eer"]
        assert r["dev_select_mean_eer"] == pytest.approx(sum(r["by_condition"].values()) / 3)
    best = load_checkpoint(t.run_dir / "best.pt")
    assert best["best"]["dev_select_mean_eer"] == min(r["dev_select_mean_eer"] for r in rows)
    calibrate(t.run_dir)
    make_plan(cfg, "dev_probe", ALL, tmp_path / "p.jsonl")
    _, report = evaluate(t.run_dir, tmp_path / "p.jsonl", device="cpu")
    assert report["held_out"] == "F5" and set(report["conditions"]) == set(ALL)
    for bad in (["reference", "F5"], ["reference", "F3"], ["F1"], ["reference", "F1", "F1"]):
        cfg.train.select_on = bad
        with pytest.raises(ConfigError, match="select_on"):
            validate_for_training(cfg)


def test_processed_threshold_uses_seen_families_and_leaves_the_run_unchanged(trained, tmp_path, monkeypatch):
    import shutil
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from processed_threshold import processed_threshold
    t, cal, plan = trained
    run = tmp_path / "run"
    shutil.copytree(t.run_dir, run, ignore=shutil.ignore_patterns("eval"))
    before = (run / "best.pt").read_bytes()
    folder, report = evaluate(run, plan, embeddings=True, device="cpu")
    with pytest.raises(RunError, match="not seen"):
        processed_threshold(run, (t.data.fold.held_out,), "cpu")
    out = processed_threshold(run, ("F1", "F2"), "cpu")
    assert (run / "best.pt").read_bytes() == before and out["T0"]["tau"] == pytest.approx(cal["tau"], abs=1e-9)
    assert out["largest_score_change"][folder.name] < 1e-4
    with open(run / "dev_cal_processed.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    parents = {c: {r["parent_key"] for r in rows if r["condition"] == c} for c in ("reference", "F1", "F2")}
    assert parents["reference"] == parents["F1"] == parents["F2"] and len(rows) == 3 * len(parents["F1"])
    for c, m in out["evaluations"][folder.name].items():
        assert m["T0"]["eer"] == report["conditions"][c]["eer"] and m["T0"]["dcf_at_tau"] == report["conditions"][c]["dcf_at_tau"]
    with pytest.raises(RunError, match="chosen once"):
        processed_threshold(run, ("F1", "F2"), "cpu")


@pytest.mark.parametrize("ema", [None, 0.9])
def test_score_last_uses_the_final_averaged_weights(make_cfg, tmp_path, monkeypatch, ema):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_last import score_last
    cfg = make_cfg(max_updates=2, eval_every=1)
    cfg.train.ema = ema
    t = Trainer(cfg)
    assert t.fit()
    plan = tmp_path / "p.jsonl"
    make_plan(t.cfg, "dev_probe", ["reference", "F1"], plan)
    out = score_last(t.run_dir, plan, ["reference"], "cpu")
    views = [v for v in reference_views(t.data.corpus.split("dev_probe"))]
    s = score_views(t.model if ema is None else t.average, t.data.builder, views, t.cfg, t.device)
    assert out["update"] == 2 and out["averaged_weights"] == (ema is not None)
    assert out["eer"]["reference"] == eer(s, [v.label for v in views])
