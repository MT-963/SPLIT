"""Phase 4 (preset DACL): the seven variants against hand-computed values, their gradients, the shuffled control, and proof
that every earlier preset is unchanged."""
import json
import math
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_objective import batch

from splitlib.config import Config, ConfigError, ObjectiveConfig, build, digest, identity_dict, validate
from splitlib.fixtures import tiny_ssl
from splitlib.model import ModelOutput, SplitModel
from splitlib.objective import (ObjectiveError, SplitObjective, directional_penalty, margin_penalty, normalized_distance,
                                reference_margins, shuffled_targets, symmetric_kl)
from splitlib.trainer import Trainer, calibrate, parameter_groups, restore_model, resume_run

ROOT = Path(__file__).resolve().parents[1]
PHASE3 = ROOT / "experiments/phase3_seed0"
OLD = "9511f14"                                                    # last commit of phase 3
MEANSTD = {"name": "meanstd", "proj_dim": 16}
DAC = {"lambda_dac": 0.1, "dac_margin": 2.0, "dac_threshold": 0.0}
VARIANTS = {
    "H1-PRED-KL": {"lambda_skl": 0.5},
    "H2-HAN-ADAPTED": {"lambda_skl": 0.5, "lambda_feat": 0.1, "pair_weight_bonafide": 0.4, "pair_weight_spoof": 1.0},
    "D1-DIRECTIONAL": {"lambda_dir": 0.1, "dir_delta": 0.0},
    "D2-FIXED-MARGIN": {**DAC, "dac_target": "fixed"},
    "D3-ADAPTIVE-DAC": {**DAC, "dac_target": "adaptive"},
    "D4-COS-DAC": {**DAC, "dac_target": "adaptive", "lambda_inv": 0.1, "inv_distance": "cosine"},
    "D5-SHUFFLED-DAC": {**DAC, "dac_target": "shuffled"},
}
STEP = (3, 0)


def objective(name, **changes):
    return SplitObjective(ObjectiveConfig(preset="DACL", **{**VARIANTS[name], **changes}), seed=0)


def variant(make_cfg, name, **kw):
    cfg = make_cfg(preset="B", frontend=tiny_ssl(), backend=MEANSTD, **kw)
    cfg.objective = ObjectiveConfig(preset="DACL", **VARIANTS[name])
    validate(cfg)
    return cfg


def pairs(rows):
    """A batch with the given (label, original logit, processed logit) rows; views are interleaved on purpose."""
    from types import SimpleNamespace
    label, s, s_proc = zip(*rows)
    n = len(rows)
    pid, view = torch.arange(n).repeat_interleave(2), torch.arange(2).repeat(n)
    logit = torch.tensor([v for a, b in zip(s, s_proc) for v in (a, b)], dtype=torch.float32, requires_grad=True)
    z = torch.randn(2 * n, 5, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
    return (ModelOutput(h=z, z_a=z, spoof_logit=logit),
            SimpleNamespace(parent_id=pid, view=view, label=torch.tensor(label).repeat_interleave(2), family_index=view))


TABLE = [(0, -5, -8, 0), (0, -5, -3, 0), (0, -5, -2, 0), (0, -5, -1, 1), (0, -5, 1, 9), (0, -5, 3, 25), (1, 5, 8, 0), (1, 5, 1, 1),
         (1, 5, -2, 16), (0, -1, -0.5, 0.25), (1, 1, 0.5, 0.25), (0, 3, 2, 0), (1, -3, -2, 0)]


def reference_implementation(original_logits, processed_logits, labels, margin=2.0, threshold=0.0):
    """The function in the brief, copied."""
    direction = 2.0 * labels.float() - 1.0
    with torch.no_grad():
        original_margin = direction * (original_logits - threshold)
        eligible = original_margin > 0.0
        target_margin = original_margin.clamp(min=0.0, max=margin)
    processed_margin = direction * (processed_logits - threshold)
    penalty = torch.relu(target_margin - processed_margin).square()
    return (eligible.to(penalty.dtype) * penalty).mean()


# ------------------------------------------------------------------ A. earlier presets
@pytest.fixture(scope="module")
def phase3_objective():
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD}:splitlib/objective.py"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("the last phase 3 commit is not in this clone")
    module = types.ModuleType("splitlib.objective_phase3")
    module.__package__ = "splitlib"
    sys.modules[module.__name__] = module
    exec(compile(r.stdout, "objective_phase3.py", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("options", [{"preset": p} for p in "ABCDE"] + [
    {"preset": "INV", "lambda_inv": 0.1, "inv_distance": "mse"}, {"preset": "INV", "lambda_inv": 0.1, "inv_distance": "cosine"},
    {"preset": "INV", "lambda_inv": 0.1, "inv_weight_bonafide": 0.75, "inv_weight_spoof": 0.25},
    {"preset": "E-ADV", "grl_alpha_max": 0.1, "grl_steepness": 10.0}])
def test_earlier_presets_are_bit_identical(phase3_objective, options):
    results = []
    for cls in (phase3_objective.SplitObjective, SplitObjective):
        out, b = batch(n_parents=16)
        out.adv_logit = out.spoof_logit.clone() if options["preset"] == "E-ADV" else None
        names = [n for n in ("z_a", "z_p", "spoof_logit", "proc_logits", "adv_logit") if getattr(out, n) is not None]
        for n in names:
            getattr(out, n).requires_grad_(True)
        r = cls(ObjectiveConfig(**options))(out, b)
        r.total.backward()
        results.append((r, [getattr(out, n).grad for n in names]))
    (a, ga), (c, gc) = results
    assert torch.equal(a.total, c.total) and list(a.raw) == list(c.raw) and a.counts == c.counts
    assert all(torch.equal(a.raw[k], c.raw[k]) for k in a.raw) and all(torch.equal(a.monitors[k], c.monitors[k]) for k in a.monitors)
    assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(ga, gc))


def test_phase3_configs_keep_their_identity():
    logs = sorted((PHASE3 / "training_logs").glob("*/config.json"))
    assert len(logs) == 5
    for path in logs:
        cfg = build(Config, json.loads(path.read_text()))
        recorded = json.loads((path.parent / "run.json").read_text())
        assert digest(identity_dict(cfg)) == recorded["config_sha256"]
        assert SplitObjective(cfg.objective).weights == recorded["active_weights"]


@pytest.mark.parametrize("bad, message", [
    ({}, "at least one"), ({"lambda_dac": 0.1}, "needs dac_target"), ({**DAC, "dac_target": "fixed", "dac_margin": 0.0}, "dac_margin > 0"),
    ({"lambda_skl": 0.5, "dac_margin": 2.0}, "lambda_dac is not"), ({"lambda_dir": 0.1}, "dir_delta"),
    ({"lambda_skl": 0.5, "dir_delta": 0.0}, "lambda_dir is not"), ({"lambda_skl": 0.5, "pair_weight_spoof": 1.0}, "set together"),
    ({"lambda_dir": 0.1, "dir_delta": 0.0, "pair_weight_bonafide": 0.4, "pair_weight_spoof": 1.0}, "neither is on"),
    ({"lambda_skl": 0.0}, "must be > 0"), ({"lambda_skl": 0.5, "inv_distance": "cosine"}, "with lambda_inv"),
    ({"lambda_skl": 0.5, "lambda_var": 1.0}, "does not use it")])
def test_validation_of_the_new_options_is_strict(bad, message):
    with pytest.raises(ConfigError, match=message):
        SplitObjective(ObjectiveConfig(preset="DACL", **bad))


@pytest.mark.parametrize("name", VARIANTS)
def test_other_presets_reject_the_new_options(name):
    for preset in ("B", "INV"):
        with pytest.raises(ConfigError):
            SplitObjective(ObjectiveConfig(preset=preset, **VARIANTS[name]))


# ------------------------------------------------------------------ B. pairing
@pytest.mark.parametrize("name", VARIANTS)
def test_rows_may_come_in_any_order(name):
    out, b = batch(n_parents=12)
    out.spoof_logit = 3 * out.spoof_logit
    want = objective(name)(out, b, STEP)
    perm = torch.randperm(24, generator=torch.Generator().manual_seed(5))
    out.z_a, out.spoof_logit = out.z_a[perm], out.spoof_logit[perm]
    b.parent_id, b.view, b.label = b.parent_id[perm], b.view[perm], b.label[perm]
    got = objective(name)(out, b, STEP)
    assert all(torch.allclose(got.raw[k], want.raw[k], atol=1e-6) for k in want.raw)


@pytest.mark.parametrize("name", VARIANTS)
def test_broken_pairs_raise(name):
    for change in ("duplicate", "missing", "label"):
        out, b = batch()
        if change == "duplicate":
            b.parent_id = torch.where(b.parent_id == 1, 0, b.parent_id)
        elif change == "missing":
            b.view = b.view.clone()
            b.view[0] = 1
        else:
            b.label = b.label.clone()
            b.label[0] = 1 - b.label[0]
        with pytest.raises(ObjectiveError):
            objective(name)(out, b, STEP)


@pytest.mark.parametrize("name", VARIANTS)
def test_classification_term_is_the_paired_b_objective(name):
    out, b = batch()
    r, base = objective(name)(out, b, STEP), SplitObjective(ObjectiveConfig(preset="B"))(out, b)
    y = b.label[:8].float()
    want = 0.5 * (F.binary_cross_entropy_with_logits(out.spoof_logit[:8], y) + F.binary_cross_entropy_with_logits(out.spoof_logit[8:], y))
    assert torch.equal(r.raw["cls"], base.raw["cls"]) and torch.allclose(r.raw["cls"], want)
    weights = {"skl": 0.5, "feat": 0.1, "dir": 0.1, "dac": 0.1, "inv": 0.1}
    assert torch.allclose(r.total, r.raw["cls"] + sum(weights[k] * v for k, v in r.raw.items() if k != "cls"))


# ------------------------------------------------------------------ C. symmetric KL, and the feature term of H2
def test_symmetric_kl():
    g = torch.Generator().manual_seed(0)
    a, b = 6 * torch.randn(200, generator=g), 6 * torch.randn(200, generator=g)
    p, q = torch.sigmoid(a.double()), torch.sigmoid(b.double())

    def kl(x, y):
        return x * (x / y).log() + (1 - x) * ((1 - x) / (1 - y)).log()
    assert torch.allclose(symmetric_kl(a, b).double(), 0.5 * (kl(p, q) + kl(q, p)), atol=1e-5, rtol=1e-4)
    assert torch.equal(symmetric_kl(a, a), torch.zeros(200)) and torch.allclose(symmetric_kl(a, b), symmetric_kl(b, a))
    assert symmetric_kl(a, b).min() >= 0
    big = torch.tensor([100.0, -100.0, 1e4, 0.0], requires_grad=True)
    other = torch.tensor([-100.0, 100.0, 1e4, -1e4], requires_grad=True)
    loss = symmetric_kl(big, other)
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(big.grad).all() and torch.isfinite(other.grad).all()
    assert big.grad[:2].abs().min() > 0 and other.grad[:2].abs().min() > 0                # both views are trained


def test_h2_terms_by_hand():
    out, b = batch()
    r = objective("H2-HAN-ADAPTED")(out, b)
    z, s, y = out.z_a.double().numpy(), out.spoof_logit, b.label[:8].numpy()
    alpha = np.where(y == 0, 0.4, 1.0)
    u, v = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (z[:8], z[8:]))
    assert float(r.raw["feat"]) == pytest.approx((alpha * ((u - v) ** 2).sum(1)).mean(), abs=1e-6)      # not renormalised
    assert float(r.raw["skl"]) == pytest.approx((alpha * symmetric_kl(s[:8], s[8:]).numpy()).mean(), abs=1e-6)
    a, c = out.z_a[:8], out.z_a[8:]
    assert torch.allclose(normalized_distance(a, c), 2 * (1 - F.cosine_similarity(a, c, dim=-1, eps=1e-8)), atol=1e-6)
    zero = torch.zeros(1, 4, requires_grad=True)
    d = normalized_distance(zero, torch.ones(1, 4))
    d.sum().backward()
    assert d.item() == pytest.approx(1.0) and torch.isfinite(zero.grad).all()              # cosine distance x 2 would give 2


# ------------------------------------------------------------------ D. directional
def test_directional_penalty_and_its_gradient():
    rows = [(0, -5, -8), (1, 5, 8), (0, -5, -3), (1, 5, 1), (0, 3, 2), (1, -3, -4)]
    out, b = pairs(rows)
    r = objective("D1-DIRECTIONAL")(out, b)
    assert r.raw["dir"].item() == pytest.approx((0 + 0 + 2 + 4 + 0 + 1) / 6)
    g = torch.autograd.grad(r.raw["dir"], out.spoof_logit)[0].reshape(-1, 2)
    assert torch.equal(g[:, 0], torch.zeros(6))                                             # never through the original
    assert torch.allclose(g[:, 1] * 6, torch.tensor([0.0, 0, 1, -1, 0, -1]))
    s, s_proc = torch.tensor([-5.0]), torch.tensor([-4.0])
    assert directional_penalty(s, s_proc, torch.tensor([0]), 0.4).item() == pytest.approx(0.6)


# ------------------------------------------------------------------ E. decision-aware margins
def test_table_of_the_brief():
    label, s, s_proc, want = (torch.tensor(x, dtype=torch.float32) for x in zip(*TABLE))
    eligible, target = reference_margins(s, label, 2.0)
    assert torch.equal(margin_penalty(s_proc, label, eligible, target), want)
    out, b = pairs([r[:3] for r in TABLE])
    r = objective("D3-ADAPTIVE-DAC")(out, b)
    assert r.raw["dac"].item() == pytest.approx(want.mean().item())                         # mean over all parents
    assert r.raw["dac"].item() == pytest.approx(reference_implementation(s, s_proc, label).item())


def test_fixed_margin_differs_only_below_the_cap():
    rows = [(0, -5, -1), (1, 5, 1), (0, -1, -0.5), (1, 1, 0.5), (0, 3, 2), (1, -3, 5)]
    out, b = pairs(rows)
    fixed, adaptive = (objective(n)(out, b).raw["dac"].item() * 6 for n in ("D2-FIXED-MARGIN", "D3-ADAPTIVE-DAC"))
    assert adaptive == pytest.approx(1 + 1 + 0.25 + 0.25) and fixed == pytest.approx(1 + 1 + 2.25 + 2.25)
    saturated, sb = pairs([r for r in rows if abs(r[1]) >= 2])
    assert torch.equal(*(objective(n)(saturated, sb).raw["dac"] for n in ("D2-FIXED-MARGIN", "D3-ADAPTIVE-DAC")))


def test_degenerate_batches():
    for rows in ([(0, 0.0, 3.0), (1, 0.0, -3.0)], [(0, 2.0, 9.0), (1, -2.0, -9.0)]):        # zero margin; all wrong
        out, b = pairs(rows)
        for n in ("D2-FIXED-MARGIN", "D3-ADAPTIVE-DAC", "D5-SHUFFLED-DAC"):
            r = objective(n)(out, b, STEP)
            assert r.raw["dac"].item() == 0
            r.total.backward(retain_graph=True)
        assert (out.spoof_logit.grad.abs() > 0).all()                                       # BCE still trains every view


def test_dac_gradients():
    out, b = pairs([(0, -5, 1), (1, 5, -1), (0, -5, -9), (1, -1, -4)])
    for n in ("D2-FIXED-MARGIN", "D3-ADAPTIVE-DAC"):
        r = objective(n)(out, b)
        g = torch.autograd.grad(r.raw["dac"], out.spoof_logit, retain_graph=True)[0].reshape(-1, 2)
        assert torch.equal(g[:, 0], torch.zeros(4))                                         # the target is a constant
        assert torch.allclose(g[:, 1], torch.tensor([2 * 3 / 4, -2 * 3 / 4, 0, 0]))         # down for bona fide, up for spoof
        c = torch.autograd.grad(r.raw["cls"], out.spoof_logit, retain_graph=True)[0]
        assert (c.abs() > 0).all()
    out.spoof_logit = (out.z_a.sum(1) * 2)
    assert torch.autograd.grad(objective("D4-COS-DAC")(out, b).raw["inv"], out.z_a)[0].abs().sum(1).min() > 0


def test_shapes_are_checked():
    n, one, y = torch.zeros(4), torch.zeros(4, 1), torch.zeros(4)
    for f in (lambda: symmetric_kl(n, one), lambda: directional_penalty(n, one, y), lambda: reference_margins(one, y, 2.0),
              lambda: margin_penalty(n, y, n > 0, one), lambda: directional_penalty(n, n, one), lambda: normalized_distance(one, n)):
        with pytest.raises(ObjectiveError):
            f()


def test_d4_uses_the_phase_3_cosine_and_the_d3_margin_term():
    out, b = batch()
    r = objective("D4-COS-DAC")(out, b)
    cos = SplitObjective(ObjectiveConfig(preset="INV", lambda_inv=0.1, inv_distance="cosine"))(out, b)
    assert torch.equal(r.raw["inv"], cos.raw["inv"]) and torch.equal(r.raw["dac"], objective("D3-ADAPTIVE-DAC")(out, b).raw["dac"])
    assert torch.equal(r.monitors["inv_spoof"], cos.monitors["inv_spoof"])


def test_losses_run_in_float32_under_autocast():
    out, b = batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for n in VARIANTS:
            r = objective(n)(out, b, STEP)
            assert all(v.dtype == torch.float32 for v in (*r.raw.values(), r.total))


# ------------------------------------------------------------------ F. the shuffled control
def test_shuffle_is_a_derangement_within_class():
    g = torch.Generator().manual_seed(0)
    label, parent = torch.arange(64) % 2, torch.randperm(64, generator=g)
    s = 3 * torch.randn(64, generator=g)
    eligible, target = reference_margins(s, label, 2.0)
    new, kept, source = shuffled_targets(target, eligible, label, parent, (0, 10, 0))
    moved = source != torch.arange(64)
    assert kept == 0 and torch.equal(moved, eligible) and torch.equal(label[source], label)
    assert torch.equal(new, target[source]) and eligible[source[eligible]].all()
    for c in (0, 1):
        m = eligible & (label == c)
        assert torch.equal(new[m].sort().values, target[m].sort().values)
    again = shuffled_targets(target, eligible, label, parent, (0, 10, 0))[2]
    assert torch.equal(again, source)
    assert not any(torch.equal(shuffled_targets(target, eligible, label, parent, k)[2], source) for k in ((0, 11, 0), (0, 10, 1), (1, 10, 0)))


def test_shuffle_keeps_a_lone_eligible_parent_and_global_rng():
    rows = [(0, -1.5, 0.0), (0, 2.0, 0.0), (1, 1.0, 0.0), (1, 0.5, 0.0)]
    out, b = pairs(rows)
    states = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    o = objective("D5-SHUFFLED-DAC")
    r, log = o(out, b, STEP), o.describe(out, b, STEP)
    assert random.getstate() == states[0] and np.array_equal(np.random.get_state()[1], states[1]) and torch.equal(torch.get_rng_state(), states[2])
    assert r.raw["dac"].item() == pytest.approx((1.5**2 + 0.5**2 + 1.0**2) / 4)
    assert (log["eligible"], log["shuffled"], log["self_matches"], log["shuffle_uninformative"]) == (3, 2, 1, False)
    assert log["spoof"]["target_change"] == pytest.approx(0.5) and log["spoof"]["target_differs_from_own"] == 1.0
    with pytest.raises(ObjectiveError, match="update"):
        o(out, b)


def test_saturated_shuffle_is_flagged():
    out, b = pairs([(0, -5, 1), (0, -7, -1), (1, 4, 1), (1, 9, 0)])
    r, log = objective("D5-SHUFFLED-DAC")(out, b, STEP), objective("D5-SHUFFLED-DAC").describe(out, b, STEP)
    assert torch.equal(r.raw["dac"], objective("D3-ADAPTIVE-DAC")(out, b).raw["dac"])
    assert log["shuffle_uninformative"] and log["bonafide"]["capped"] == 1.0 and log["shuffled"] == 4


def test_described_batch():
    out, b = pairs([(0, -5, 1), (0, 1, -1), (1, 1, 3), (1, 4, 1)])
    d = objective("D3-ADAPTIVE-DAC").describe(out, b)
    real, fake = d["bonafide"], d["spoof"]
    assert (real["correct_to_incorrect"], real["incorrect_to_correct"], real["active"], real["capped"]) == (0.5, 0.5, 0.5, 0.5)
    assert (fake["between_0_and_cap"], fake["beneficial_shift"], fake["harmful_shift"], fake["target"]) == (0.5, 1.0, 1.5, 1.5)
    assert fake["penalty"] == pytest.approx(0.5) and real["margin_original_median"] == -1.0 and fake["logit_original"] == 2.5
    total = objective("D3-ADAPTIVE-DAC")(out, b)
    assert total.raw["cls"].item() == pytest.approx(np.mean([real["bce_original"], real["bce_processed"], fake["bce_original"], fake["bce_processed"]]))
    json.dumps(d, allow_nan=False)


# ------------------------------------------------------------------ G. integration
def test_all_variants_have_the_parameters_and_start_of_b(make_cfg):
    base = SplitModel(make_cfg(preset="B", frontend=tiny_ssl(), backend=MEANSTD))
    for name in VARIANTS:
        cfg = variant(make_cfg, name)
        m = SplitModel(cfg)
        assert m.parameter_counts() == base.parameter_counts() and m.head_p is None and m.source_adversary is None
        assert all(torch.equal(v, base.state_dict()[k]) for k, v in m.state_dict().items())
        assert [(g["name"], len(g["params"]), g["lr"]) for g in parameter_groups(m, cfg.optim)] == \
               [(g["name"], len(g["params"]), g["lr"]) for g in parameter_groups(base, cfg.optim)]


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_trains_resumes_and_calibrates(make_cfg, name):
    def cfg():
        c = variant(make_cfg, name, max_updates=4, eval_every=2, ema=0.5, select_scores="autocast", amp="bf16")
        c.optim.schedule, c.optim.warmup = "cosine", 2
        return c
    whole = Trainer(cfg())
    assert whole.fit()
    part = Trainer(cfg())
    assert not part.fit(stop_after=2)
    again = resume_run(part.run_dir)
    assert again.fit() and again.data.schedule_sha256 == whole.data.schedule_sha256
    for model in ("model", "average"):
        a, b = getattr(whole, model).state_dict(), getattr(again, model).state_dict()
        assert all(torch.equal(v, b[k]) for k, v in a.items())
    rows = [json.loads(x) for x in (whole.run_dir / "metrics.jsonl").read_text().splitlines() if '"train"' in x]
    terms = {"cls"} | {k.removeprefix("lambda_") for k in VARIANTS[name] if k.startswith("lambda_")}
    assert set(rows[-1]["raw"]) == set(rows[-1]["weighted"]) == terms
    m = rows[0]["monitors"]
    assert set(m["grad_norm_logit"]) == set(m["grad_norm_z_a"]) == terms and set(m["grad_cosine_with_cls"]) == terms - {"cls"}
    assert {"bonafide", "spoof"} <= set(m["pairs"]) and m["classifier_norm"] > 0
    assert set(rows[0]["learning_rates"]) == {"ssl", "other"} and isinstance(rows[0]["clipped"], bool)
    assert all(math.isfinite(v) for r in rows for v in (*r["raw"].values(), *r["grad_norms"].values(), r["grad_norm"]))
    calibrate(whole.run_dir)
    model, *_ = restore_model(whole.run_dir / "best.pt", "cpu")
    wave = torch.randn(2, 64000)
    assert model(wave, torch.tensor([64000, 64000])).spoof_logit.shape == (2,)               # one view at inference


@pytest.mark.parametrize("name", ["H2-HAN-ADAPTED", "D4-COS-DAC", "D5-SHUFFLED-DAC"])
def test_logging_does_not_change_training(make_cfg, name):
    runs = []
    for every in (1, 4):
        t = Trainer(variant(make_cfg, name, max_updates=4, eval_every=4, log_every=every))
        t.fit()
        runs.append(t.model.state_dict())
    assert all(torch.equal(v, runs[1][k]) for k, v in runs[0].items())


def test_all_variants_and_b_see_the_same_schedule(make_cfg):
    from splitlib.trainer import ExperimentData
    want = ExperimentData(make_cfg(preset="B", frontend=tiny_ssl(), backend=MEANSTD)).schedule_sha256
    assert {ExperimentData(variant(make_cfg, n)).schedule_sha256 for n in VARIANTS} == {want}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", VARIANTS)
def test_gpu_mixed_precision(make_cfg, name):
    c = variant(make_cfg, name, max_updates=2, eval_every=2, ema=0.5, amp="bf16")
    c.run.device = "cuda"
    t = Trainer(c)
    assert t.device.type == "cuda"
    assert t.fit()
