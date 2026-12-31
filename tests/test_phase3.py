"""Phase 3 mechanisms: consistency without variance, cosine and class-conditional consistency, the source adversary, and
proof that presets A-E, their identities and their checkpoints are unchanged."""
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_objective import batch

from splitlib.config import Config, ConfigError, ObjectiveConfig, build, digest, identity_dict, to_dict, validate
from splitlib.diagnostics import probe
from splitlib.fixtures import tiny_ssl
from splitlib.heads import GradientReversal, SourceAdversary
from splitlib.model import SplitModel
from splitlib.objective import (ObjectiveError, SplitObjective, grl_alpha, group_masks, invariance_loss,
                                orthogonality_loss, pair_distances, pair_rows)
from splitlib.trainer import Trainer, calibrate, load_checkpoint, parameter_groups, restore_model, resume_run

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/2026-12-28_f3_pilot_seed0/full"
CONTROLS = ("n5-p2-B-seed0", "n5-p2-inv0.1-C-seed0", "n5-p2-tap3nv0.1-E-seed0")
OLD = "7811f051ddf7c74bfd5aa4be46fa7bb0f74a3b44"
MEANSTD = {"name": "meanstd", "proj_dim": 16}
GRL = {"grl_alpha_max": 0.1, "grl_steepness": 10.0}


def variant(make_cfg, name, **kw):
    """The five variants on the synthetic fixtures."""
    cfg = make_cfg(preset="E", frontend=tiny_ssl(), backend=MEANSTD, **kw)
    o, h = cfg.objective, cfg.model.heads
    o.lambda_inv, o.preset = 0.1, "E-ADV" if name == "SPLIT-GRL" else "INV"
    if name == "SPLIT-GRL":
        o.lambda_var, o.grl_alpha_max, o.grl_steepness = 0.001, 0.1, 10.0
        h.proc_layer, h.proc_depth, h.proc_stop_gradient, h.adv_hidden = 1, 2, True, 64
    o.inv_distance = "cosine" if name == "INV-COS" else None
    if name in ("INV-REAL", "INV-FAKE"):
        o.inv_weight_bonafide, o.inv_weight_spoof = (0.75, 0.25) if name == "INV-REAL" else (0.25, 0.75)
    validate(cfg)
    return cfg


VARIANTS = ("INV-MSE", "INV-COS", "INV-REAL", "INV-FAKE", "SPLIT-GRL")


# ------------------------------------------------------------------ backward compatibility
@pytest.fixture(scope="module")
def old_objective():
    """splitlib/objective.py as it was at the reviewed commit."""
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD}:splitlib/objective.py"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("the reviewed commit is not in this clone")
    module = types.ModuleType("splitlib.objective_old")
    module.__package__ = "splitlib"
    sys.modules[module.__name__] = module
    exec(compile(r.stdout, "objective_old.py", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("options", [{"preset": p} for p in "ABCDE"] + [
    {"preset": "C", "lambda_inv": 0.1, "lambda_var": 0.001}, {"preset": "E", "lambda_inv": 0.1, "lambda_var": 0.001},
    {"preset": "E", "lambda_cov": 0.04, "gamma": 0.1}])
def test_historical_presets_are_bit_identical(old_objective, options):
    results = []
    for cls in (old_objective.SplitObjective, SplitObjective):
        out, b = batch(n_parents=16)
        for name in ("z_a", "z_p", "spoof_logit", "proc_logits"):
            getattr(out, name).requires_grad_(True)
        r = cls(ObjectiveConfig(**options))(out, b)
        r.total.backward()
        results.append((r, [getattr(out, n).grad for n in ("z_a", "z_p", "spoof_logit", "proc_logits")]))
    (a, ga), (c, gc) = results
    assert torch.equal(a.total, c.total) and list(a.raw) == list(c.raw) and a.counts == c.counts and not c.monitors
    assert all(torch.equal(a.raw[k], c.raw[k]) for k in a.raw)
    assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(ga, gc))


@pytest.mark.parametrize("run", CONTROLS)
def test_archived_configs_keep_their_identity(run):
    """An archived configuration builds under the new schema and hashes to the value in its run.json."""
    cfg = build(Config, json.loads((ARCHIVE / run / "config.json").read_text()))
    recorded = json.loads((ARCHIVE / run / "run.json").read_text())
    assert digest(identity_dict(cfg)) == recorded["config_sha256"] != digest(to_dict(cfg))
    assert SplitObjective(cfg.objective).weights == recorded["active_weights"]


def test_checkpoint_of_the_old_schema_loads(make_cfg):
    t = Trainer(make_cfg(preset="E", frontend=tiny_ssl(), backend=MEANSTD, ema=0.5))
    assert not t.fit(stop_after=2)
    for name in ("best.pt", "last.pt"):                           # as written before phase 3: no new keys
        ckpt = load_checkpoint(t.run_dir / name)
        ckpt["config"] = identity_dict(t.cfg)
        ckpt.pop("clipped", None)
        torch.save(ckpt, t.run_dir / name)
    assert restore_model(t.run_dir / "best.pt", "cpu")[2]["update"] == 2
    again = resume_run(t.run_dir)
    assert again.fit() and again.update == 4


# ------------------------------------------------------------------ consistency terms
def test_invariance_without_variance():
    out, b = batch()
    r = SplitObjective(ObjectiveConfig(preset="INV", lambda_inv=0.1))(out, b)
    assert set(r.raw) == set(r.weighted) == {"cls", "inv"}        # the variance term is not computed at all
    assert torch.allclose(r.raw["inv"], invariance_loss(out.z_a, b.parent_id, b.view))
    assert torch.allclose(r.total, r.raw["cls"] + 0.1 * r.raw["inv"])
    small, sb = batch(n_parents=2)                                # needs no group of two, which the variance does
    SplitObjective(ObjectiveConfig(preset="INV"))(small, sb)


@pytest.mark.parametrize("options", [{}, {"inv_distance": "cosine"},
                                     {"inv_weight_bonafide": 0.75, "inv_weight_spoof": 0.25}])
def test_pairs_are_matched_by_parent_not_by_position(options):
    out, b = batch(n_parents=12)
    objective = SplitObjective(ObjectiveConfig(preset="INV", **options))
    want = objective(out, b).raw["inv"]
    perm = torch.randperm(24, generator=torch.Generator().manual_seed(5))
    out.z_a, out.spoof_logit = out.z_a[perm], out.spoof_logit[perm]
    b.parent_id, b.view, b.label = b.parent_id[perm], b.view[perm], b.label[perm]
    assert torch.allclose(objective(out, b).raw["inv"], want)
    b.label = b.label.clone()
    b.label[0] = 1 - b.label[0]
    with pytest.raises(ObjectiveError, match="different source labels"):
        objective(out, b)


def test_cosine_values_and_zero_vectors():
    out, b = batch()
    ref, proc = pair_rows(b.parent_id, b.view)
    z = out.z_a.double().numpy()
    a, c = z[ref], z[proc]
    want = 1 - (a * c).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(c, axis=1)
    got = pair_distances(out.z_a, ref, proc, "cosine")
    assert np.allclose(got.numpy(), want, atol=1e-6)
    assert torch.allclose(pair_distances(7 * out.z_a, ref, proc, "cosine"), got, atol=1e-6)
    zero = out.z_a.clone()
    zero[ref[0]] = 0.0                                            # one zero view
    zero[ref[1]] = zero[proc[1]] = 0.0                            # both views zero
    zero.requires_grad_(True)
    d = pair_distances(zero, ref, proc, "cosine")
    d.mean().backward()
    assert d[0] == 1 and d[1] == 1 and torch.isfinite(zero.grad).all()
    for scale in (1e-6, 1e6):
        x = (scale * out.z_a).requires_grad_(True)
        v = pair_distances(x, ref, proc, "cosine")
        v.mean().backward()
        assert torch.isfinite(x.grad).all() and v.min() >= -1e-6 and v.max() <= 2 + 1e-6


def test_cosine_does_not_change_the_classifier_input(make_cfg):
    x, n = 0.1 * torch.randn(4, 16000), torch.full((4,), 16000)
    a, b = (SplitModel(variant(make_cfg, v)).eval()(x, n) for v in ("INV-MSE", "INV-COS"))
    assert torch.equal(a.z_a, b.z_a) and torch.equal(a.spoof_logit, b.spoof_logit)
    assert not torch.allclose(a.z_a.norm(dim=1), torch.ones(4))


def test_class_conditional_mse():
    out, b = batch(n_parents=12)
    d = ((out.z_a[:12] - out.z_a[12:]) ** 2).mean(1)
    real, fake = d[b.label[:12] == 0].mean(), d[b.label[:12] == 1].mean()

    def run(w):
        return SplitObjective(ObjectiveConfig(preset="INV", lambda_inv=0.1, inv_weight_bonafide=w, inv_weight_spoof=1 - w))(out, b)
    for w in (0.75, 0.25):
        r = run(w)
        assert torch.allclose(r.raw["inv"], w * real + (1 - w) * fake)
        assert torch.allclose(r.monitors["inv_bonafide"], real) and torch.allclose(r.monitors["inv_spoof"], fake)
    plain = SplitObjective(ObjectiveConfig(preset="INV", lambda_inv=0.1))(out, b)
    assert torch.allclose(run(0.5).total, plain.total)            # balanced batch: equal weights are the ordinary mean
    b.label = torch.zeros_like(b.label)
    with pytest.raises(ObjectiveError, match="missing source label \\[1\\]"):
        run(0.75)


@pytest.mark.parametrize("bad", [
    {"preset": "INV", "lambda_var": 0.001}, {"preset": "INV", "lambda_inv": 0.0}, {"preset": "INV", "lambda_cov": 1.0},
    {"preset": "INV", "inv_weight_bonafide": 0.75}, {"preset": "INV", "inv_weight_bonafide": 0.75, "inv_weight_spoof": 0.75},
    {"preset": "C", "inv_distance": "cosine"}, {"preset": "E", "inv_weight_bonafide": 0.5, "inv_weight_spoof": 0.5},
    {"preset": "E-ADV"}, {"preset": "E", **GRL}, {"preset": "INV", "lambda_adv": 1.0},
    {"preset": "E-ADV", "grl_alpha_max": 0.0, "grl_steepness": 10.0}])
def test_invalid_combinations_are_rejected(bad):
    with pytest.raises(ConfigError):
        SplitObjective(ObjectiveConfig(**bad))


def test_adversary_needs_its_size_and_the_stop_gradient(make_cfg):
    cfg = variant(make_cfg, "SPLIT-GRL")
    cfg.model.heads.proc_stop_gradient = False
    with pytest.raises(ConfigError, match="stop_gradient"):
        validate(cfg)
    cfg = variant(make_cfg, "SPLIT-GRL")
    cfg.model.heads.adv_hidden = None
    with pytest.raises(ConfigError, match="adv_hidden"):
        validate(cfg)
    cfg = make_cfg(preset="E")
    cfg.model.heads.adv_hidden = 64
    with pytest.raises(ConfigError, match="no source adversary"):
        validate(cfg)


# ------------------------------------------------------------------ gradient reversal
def test_reversal_is_identity_forward_and_minus_alpha_backward():
    x = torch.randn(5, 3, requires_grad=True)
    y = GradientReversal.apply(x, 0.1)
    assert torch.equal(x, y)
    g = torch.randn(5, 3)
    y.backward(g)
    assert torch.allclose(x.grad, -0.1 * g)


def test_alpha_schedule():
    cfg = ObjectiveConfig(preset="E-ADV", **GRL)
    assert grl_alpha(cfg, 0, 6000) == 0
    for u in (1, 600, 3000, 5999, 6000):
        assert grl_alpha(cfg, u, 6000) == pytest.approx(0.1 * (2 / (1 + math.exp(-10 * u / 6000)) - 1), rel=1e-12)
    values = [grl_alpha(cfg, u, 6000) for u in range(0, 6001, 100)]
    assert values == sorted(values) and 0.0999 < values[-1] < 0.1


def test_adversary_learns_and_only_z_p_gets_the_reversed_gradient():
    """The classifier's own gradient is that of plain cross-entropy; z_p gets it once, times -alpha."""
    torch.manual_seed(0)
    adv, z = SourceAdversary(32, 64), torch.randn(16, 32)
    assert [tuple(p.shape) for p in adv.parameters()] == [(64, 32), (64,), (1, 64), (1,)]
    y = (torch.arange(16) % 2).float()
    grads = []
    for reverse in (True, False):
        adv.zero_grad()
        x = z.clone().requires_grad_(True)
        logit = adv(x, 0.05) if reverse else torch.nn.Sequential.forward(adv, x).squeeze(-1)
        F.binary_cross_entropy_with_logits(logit, y).backward()
        grads.append(([p.grad.clone() for p in adv.parameters()], x.grad))
    assert all(torch.equal(a, b) for a, b in zip(grads[0][0], grads[1][0]))
    assert torch.allclose(grads[0][1], -0.05 * grads[1][1]) and grads[1][1].abs().sum() > 0


def test_adversarial_gradient_routing(make_cfg):
    cfg = variant(make_cfg, "SPLIT-GRL")
    m, (_, b) = SplitModel(cfg), batch(n_parents=4)
    x, n = 0.1 * torch.randn(8, 16000), torch.full((8,), 16000)
    for term, want in (("adv", {"head_p", "source_adversary"}), ("proc", {"head_p", "proc_classifier"}),
                       ("orth", {"frontend", "backend", "head_a", "head_p"})):
        m.zero_grad(set_to_none=True)
        SplitObjective(cfg.objective)(m(x, n, processing=True, grl_alpha=0.1), b).raw[term].backward()
        assert {k for k, c in m.named_children() if any(p.grad is not None and p.grad.abs().sum() > 0
                                                       for p in c.parameters())} == want, term
    assert m.eval()(x, n, processing=True).adv_logit is None      # never part of scoring or export


def test_orthogonality_can_be_zero_while_z_p_encodes_the_source():
    """Limit of the historical objective: covariances are taken within source x view groups, so a constant per group is
    invisible. z_p below is the label itself plus noise that is independent of z_a."""
    n = 64
    label, view = torch.arange(4 * n) % 2, torch.arange(4 * n) // (2 * n)
    g = torch.Generator().manual_seed(0)
    z_a, z_p = torch.randn(4 * n, 8, generator=g), torch.randn(4 * n, 4, generator=g) * 0.01
    masks = group_masks(label, view)
    for m in masks:                                               # remove every within-group covariance exactly
        a, p = z_a[m].double() - z_a[m].double().mean(0), z_p[m].double()
        p = p - p.mean(0)
        z_p[m] = (p - a @ torch.linalg.lstsq(a, p).solution).float()
    z_p[:, 0] += 10.0 * label
    assert orthogonality_loss(z_a, z_p, masks) < 1e-12
    groups = [f"s{i // 4}" for i in range(4 * n)]
    assert probe(z_p.numpy(), label.numpy(), groups, "linear")["balanced_accuracy"] == 1.0


# ------------------------------------------------------------------ initialisation, optimiser, training
def test_shared_components_start_from_the_same_weights(make_cfg):
    control = SplitModel(make_cfg(preset="C", frontend=tiny_ssl(), backend=MEANSTD)).state_dict()
    e = variant(make_cfg, "SPLIT-GRL")
    e.objective.preset, e.model.heads.adv_hidden = "E", None
    e.objective.grl_alpha_max = e.objective.grl_steepness = None
    old_e = SplitModel(e).state_dict()
    for name in VARIANTS:
        state = SplitModel(variant(make_cfg, name)).state_dict()
        assert all(torch.equal(state[k], v) for k, v in control.items())
        extra = {k.split(".")[0] for k in set(state) - set(control)}
        assert extra == ({"head_p", "proc_classifier", "source_adversary"} if name == "SPLIT-GRL" else set())
        if name == "SPLIT-GRL":
            assert all(torch.equal(state[k], v) for k, v in old_e.items())
            again = SplitModel(variant(make_cfg, name)).state_dict()
            assert all(torch.equal(state[k], v) for k, v in again.items())


def test_adversary_is_optimised_only_where_it_exists(make_cfg):
    cfg = variant(make_cfg, "SPLIT-GRL")
    m = SplitModel(cfg)
    other = {id(p) for g in parameter_groups(m, cfg.optim) if g["name"] == "other" for p in g["params"]}
    assert all(id(p) in other for p in m.source_adversary.parameters())
    assert SplitModel(variant(make_cfg, "INV-MSE")).source_adversary is None


@pytest.mark.parametrize("name", VARIANTS)
def test_every_variant_trains_resumes_calibrates(make_cfg, name):
    def cfg():
        c = variant(make_cfg, name, max_updates=4, eval_every=2, ema=0.5, select_scores="autocast", amp="bf16")
        c.optim.schedule, c.optim.warmup = "cosine", 2
        return c
    whole = Trainer(cfg())                                        # a new trainer seeds the global RNG: one at a time
    assert whole.fit()
    part = Trainer(cfg())
    assert not part.fit(stop_after=2)
    again = resume_run(part.run_dir)
    assert again.fit() and again.clipped == whole.clipped
    for model in ("model", "average"):
        a, b = getattr(whole, model).state_dict(), getattr(again, model).state_dict()
        assert all(torch.equal(v, b[k]) for k, v in a.items())
    rows = [json.loads(x) for x in (whole.run_dir / "metrics.jsonl").read_text().splitlines()]
    train, select = ([r for r in rows if r["type"] == k] for k in ("train", "select"))
    assert set(train[-1]["raw"]) == ({"cls", "inv", "var", "proc", "orth", "adv"} if name == "SPLIT-GRL" else {"cls", "inv"})
    assert all(np.isfinite(v) for r in train for v in (*r["raw"].values(), *r["grad_norms"].values(), r["grad_norm"]))
    assert "exact_by_condition" in select[0] and {"cls", "inv"} <= set(train[0]["monitors"]["grad_norm_z_a"])
    if name == "SPLIT-GRL":
        assert [r["grl_alpha"] for r in train] == [grl_alpha(whole.cfg.objective, u, 4) for u in range(4)]
        assert {"adv_accuracy", "proc_accuracy", "z_p_effective_rank", "z_p_variance"} <= set(train[0]["monitors"])
        assert "source_adversary" in train[0]["grad_norms"]
        a, m = whole.average.source_adversary, whole.model.source_adversary
        assert any(not torch.equal(x, y) for x, y in zip(a.parameters(), m.parameters()))        # it is averaged too
    else:
        assert {"inv_bonafide", "inv_spoof"} <= set(train[0]["monitors"])
    calibrate(whole.run_dir)
    model, *_ = restore_model(whole.run_dir / "best.pt", "cpu")
    assert (model.source_adversary is not None) == (name == "SPLIT-GRL")


def test_logging_does_not_change_training(make_cfg):
    """The monitors read the graph; the weights after training must not depend on how often they run."""
    runs = []
    for every in (1, 4):
        t = Trainer(variant(make_cfg, "SPLIT-GRL", max_updates=4, eval_every=4, log_every=every))
        t.fit()
        runs.append(t.model.state_dict())
    assert all(torch.equal(v, runs[1][k]) for k, v in runs[0].items())


def test_autocast_selection_uses_the_rounded_scores(make_cfg):
    """select_scores=autocast ranks checkpoints by the last layer's own bf16 output, as the historical runs did."""
    t = Trainer(variant(make_cfg, "INV-MSE", max_updates=2, eval_every=2, select_scores="autocast", amp="bf16"))
    from splitlib.metrics import eer
    from splitlib.trainer import score_views
    rounded = np.full(len(t.selection), np.nan)
    exact = score_views(t.model, t.data.builder, t.selection, t.cfg, t.device, autocast_scores=rounded)
    labels = [v.label for v in t.selection]
    assert np.isfinite(rounded).all() and not np.array_equal(rounded, exact)
    assert np.array_equal(rounded, torch.tensor(rounded).to(torch.bfloat16).double().numpy())
    row = t._select()
    assert row["by_condition"]["reference"] == eer(rounded, labels) and row["exact_by_condition"]["reference"] == eer(exact, labels)
