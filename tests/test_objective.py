"""Losses against hand-computed and NumPy values, failure modes and gradient routing."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splitlib.config import ConfigError, ObjectiveConfig
from splitlib.dist_stats import group_losses
from splitlib.model import ModelOutput
from splitlib.objective import (PRESETS, ObjectiveError, SplitObjective, group_masks, invariance_loss,
                                orthogonality_loss, variance_loss)


def batch(n_parents=8, seed=0, d_a=6, d_p=3, k=5):
    """Views ordered [reference..., processed...]; labels alternate."""
    g = torch.Generator().manual_seed(seed)
    pid = torch.arange(n_parents).repeat(2)
    view = torch.arange(2).repeat_interleave(n_parents)
    label = pid % 2
    family = torch.where(view == 0, 0, 1 + pid % (k - 1))
    b = SimpleNamespace(parent_id=pid, view=view, label=label, family_index=family)
    n = 2 * n_parents
    out = ModelOutput(h=torch.randn(n, 4, generator=g), z_a=torch.randn(n, d_a, generator=g),
                      spoof_logit=torch.randn(n, generator=g), z_p=torch.randn(n, d_p, generator=g),
                      proc_logits=torch.randn(n, k, generator=g))
    return out, b


def test_invariance_hand_value():
    z = torch.tensor([[1.0, 0.5], [0.4, 0.3]])
    assert invariance_loss(z, torch.tensor([7, 7]), torch.tensor([0, 1])).item() == pytest.approx(0.20, abs=1e-7)


def test_invariance_identical_and_shuffled_pairs():
    out, b = batch()
    z = out.z_a.clone()
    z[8:] = z[:8]
    assert invariance_loss(z, b.parent_id, b.view).item() == 0
    ref = invariance_loss(out.z_a, b.parent_id, b.view)
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(invariance_loss(out.z_a[perm], b.parent_id[perm], b.view[perm]), ref)


@pytest.mark.parametrize("pid,view", [([0, 1, 0, 2], [0, 0, 1, 1]), ([0, 0, 0, 0], [0, 0, 1, 1]), ([0, 1], [0, 0])])
def test_unpaired_rows_raise(pid, view):
    with pytest.raises(ObjectiveError):
        invariance_loss(torch.randn(len(pid), 2), torch.tensor(pid), torch.tensor(view))


def test_all_terms_match_numpy():
    out, b = batch(n_parents=12)
    res = SplitObjective(ObjectiveConfig(preset="E"))(out, b)
    za, zp, s, y, v = (t.numpy().astype(np.float64) for t in (out.z_a, out.z_p, out.spoof_logit, b.label, b.view))
    cls = np.mean(np.logaddexp(0, s) - y * s)
    inv = np.mean((za[:12] - za[12:]) ** 2)
    var, orth = [], []
    for c in (0, 1):
        for w in (0, 1):
            a, p = za[(y == c) & (v == w)], zp[(y == c) & (v == w)]
            var.append(np.mean(np.maximum(0, 1 - np.sqrt(a.var(0, ddof=1) + 1e-4))))
            cov = np.cov(a.T, p.T, ddof=1)[:a.shape[1], a.shape[1]:]
            orth.append((cov ** 2).sum() / (a.shape[1] * p.shape[1]))
    logits = out.proc_logits.numpy().astype(np.float64)
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    proc = -logp[np.arange(24), b.family_index.numpy()].mean()
    want = {"cls": cls, "inv": inv, "var": np.mean(var), "proc": proc, "orth": np.mean(orth)}
    assert {k: x.item() for k, x in res.raw.items()} == pytest.approx(want, rel=1e-5)
    assert res.total.item() == pytest.approx(sum(want.values()), rel=1e-5)
    assert res.counts == {"views": 24, "parents": 12, "n_source0_view0": 6, "n_source0_view1": 6,
                          "n_source1_view0": 6, "n_source1_view1": 6}


def test_agrees_with_s0_distributed_statistics():
    """Independent S0 implementation (tested there against multi-process gathering)."""
    out, b = batch(n_parents=16)
    r = SplitObjective(ObjectiveConfig(preset="E"))(out, b).raw
    s0 = group_losses(out.z_a[:16], out.z_a[16:], out.z_p[:16], out.z_p[16:], b.label[:16],
                      torch.ones(16, dtype=torch.bool), n_min=2)
    for a, c in ((r["inv"], s0.inv), (r["var"], s0.var), (r["orth"], s0.orth)):
        assert torch.allclose(a, c, rtol=1e-5)


def test_collapsed_group_is_penalised():
    out, b = batch()
    z = 5 * out.z_a.clone()
    masks = group_masks(b.label, b.view)
    healthy = variance_loss(z, masks)
    z[masks[1]] = 3.0                                     # processed bona fide group collapses to a point
    assert (variance_loss(z, masks) - healthy).item() == pytest.approx((1 - 1e-2) / 4, abs=0.05)
    assert variance_loss(torch.zeros_like(z), masks).item() == pytest.approx(1 - 1e-2, abs=1e-6)


def test_covariance_scaling_and_group_centering():
    out, b = batch()
    masks = group_masks(b.label, b.view)
    base = orthogonality_loss(out.z_a, out.z_p, masks)
    assert torch.allclose(orthogonality_loss(3 * out.z_a, out.z_p, masks), 9 * base)
    shifted = out.z_a.clone()
    for i, m in enumerate(masks):
        shifted[m] += 10.0 * i
    assert torch.allclose(orthogonality_loss(shifted, out.z_p, masks), base, rtol=1e-3)


def test_small_or_missing_group_and_nonfinite_raise():
    out, b = batch(n_parents=2)
    with pytest.raises(ObjectiveError, match="n >= 2"):
        SplitObjective(ObjectiveConfig(preset="C"))(out, b)
    out, b = batch()
    b.label = torch.zeros_like(b.label)
    with pytest.raises(ObjectiveError):
        SplitObjective(ObjectiveConfig(preset="E"))(out, b)
    out, b = batch()
    out.spoof_logit[0] = float("nan")
    with pytest.raises(ObjectiveError, match="non-finite"):
        SplitObjective(ObjectiveConfig(preset="B"))(out, b)
    out, b = batch()
    b.family_index[3] = -1
    with pytest.raises(ObjectiveError, match="unknown processing family"):
        SplitObjective(ObjectiveConfig(preset="D"))(out, b)


def test_preset_activation():
    out, b = batch()
    for preset, active in PRESETS.items():
        assert set(SplitObjective(ObjectiveConfig(preset=preset))(out, b).raw) == set(active)
    with pytest.raises(ConfigError, match="does not use it"):
        SplitObjective(ObjectiveConfig(preset="C", lambda_orth=1.0))
    with pytest.raises(ConfigError, match="must be > 0"):
        SplitObjective(ObjectiveConfig(preset="E", lambda_inv=0.0))


def test_weights_are_applied():
    out, b = batch()
    r = SplitObjective(ObjectiveConfig(preset="E", lambda_inv=0.5, lambda_orth=2.0))(out, b)
    want = r.raw["cls"] + 0.5 * r.raw["inv"] + r.raw["var"] + r.raw["proc"] + 2 * r.raw["orth"]
    assert torch.allclose(r.total, want)


def test_statistics_stay_float32_under_autocast():
    out, b = batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = SplitObjective(ObjectiveConfig(preset="E"))(out, b)
    assert all(v.dtype == torch.float32 for v in r.raw.values())
    plain = SplitObjective(ObjectiveConfig(preset="E"))(out, b)
    assert torch.equal(r.total, plain.total)


def test_covariance_term_sees_the_rank_one_solution_of_the_variance_hinge():
    from splitlib.dist_stats import group_losses
    from splitlib.objective import covariance_loss, variance_loss
    out, b = batch()
    masks = group_masks(b.label, b.view)
    line = torch.zeros(b.label.numel(), 1)
    for m in masks:
        line[m] = torch.linspace(-3, 3, int(m.sum()))[:, None]           # spread above gamma in every group
    copies = line.expand(-1, 16)                                         # 16 copies of one direction
    assert variance_loss(copies, masks) == 0 and covariance_loss(copies, masks) > 1
    r, p = b.view == 0, b.view == 1
    other = group_losses(out.z_a[r], out.z_a[p], out.z_p[r], out.z_p[p], b.label[r], torch.ones(int(r.sum()), dtype=bool),
                         n_min=2, use_cov=True)
    assert torch.allclose(covariance_loss(out.z_a, masks), other.cov, rtol=1e-4)
    on = SplitObjective(ObjectiveConfig(preset="E", lambda_cov=0.5))(out, b)
    off = SplitObjective(ObjectiveConfig(preset="E"))(out, b)
    assert "cov" not in off.raw and torch.allclose(on.total, off.total + 0.5 * on.raw["cov"])
    for bad in ({"preset": "B", "lambda_cov": 1.0}, {"preset": "E", "lambda_cov": 0.0}):
        with pytest.raises(ConfigError, match="lambda_cov"):
            SplitObjective(ObjectiveConfig(**bad))
