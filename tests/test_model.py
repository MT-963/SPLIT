"""Frontends, graph backend, heads: shapes, padding, trainable parts, branch independence, gradient routing."""
import pytest
import torch

from splitlib.backends import AASISTBackend, AASISTConfig, BackendError, MeanStdBackend, MeanStdConfig
from splitlib.config import ConfigError
from splitlib.fixtures import tiny_ssl
from splitlib.frontends import FrameFeatures, FrontendError, LogMelConfig, LogMelFrontend, SSLConfig, SSLFrontend
from splitlib.model import SplitModel, pooled_statistics
from splitlib.objective import SplitObjective
from splitlib.trainer import parameter_groups


def ssl(**kw):
    d = tiny_ssl(**kw)
    return SSLFrontend(SSLConfig(**d))


def full(n, t):
    return torch.full((n,), t)


# ---------------------------------------------------------------- backends
def test_aasist_base_trace_on_synthetic_frames():
    trace = {}
    b = AASISTBackend(AASISTConfig("aasist"), 768).eval()
    h = b(FrameFeatures(torch.randn(2, 199, 768), full(2, 199)), trace)
    assert trace["projection [N,T,P]"] == [2, 199, 128]
    assert trace["map [N,1,P,T]"] == [2, 1, 128, 199]
    assert trace["pooled map [N,1,F,T']"] == [2, 1, 42, 66]
    widths = [trace[f"residual block {i}"] for i in range(1, 7)]
    assert widths == [[2, c, 42, 66] for c in (32, 32, 64, 64, 64, 64)]
    assert (trace["spectral nodes"], trace["temporal nodes"]) == ([2, 42, 64], [2, 66, 64])
    assert (trace["pooled spectral nodes"], trace["pooled temporal nodes"]) == ([2, 21, 64], [2, 33, 64])
    assert (trace["path output spectral"], trace["path output temporal"]) == ([2, 10, 32], [2, 16, 32])
    assert h.shape == (2, 160) and b.output_dim == 160


def test_aasist_gradients_reach_every_parameter_and_no_batchnorm():
    b = AASISTBackend(AASISTConfig("aasist"), 32)
    b(FrameFeatures(torch.randn(4, 60, 32), full(4, 60))).square().sum().backward()
    dead = [n for n, p in b.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert dead == []
    assert not any("BatchNorm" in type(m).__name__ for m in b.modules())


def test_aasist_embedding_does_not_depend_on_batch_mates():
    b = AASISTBackend(AASISTConfig("aasist"), 32).eval()
    x = torch.randn(4, 60, 32)
    assert torch.allclose(b(FrameFeatures(x, full(4, 60)))[:1], b(FrameFeatures(x[:1], full(1, 60))), atol=1e-5)


def test_aasist_rejects_padding():
    b = AASISTBackend(AASISTConfig("aasist"), 32)
    with pytest.raises(BackendError):
        b(FrameFeatures(torch.randn(2, 60, 32), torch.tensor([60, 40])))


def test_meanstd_ignores_padding():
    b = MeanStdBackend(MeanStdConfig("meanstd", 16), 8)
    x = torch.randn(1, 50, 8)
    padded = torch.cat([x[:, :30], 99 * torch.ones(1, 20, 8)], 1)
    assert torch.allclose(b(FrameFeatures(padded, full(1, 30))), b(FrameFeatures(x[:, :30], full(1, 30))), atol=1e-6)


# ---------------------------------------------------------------- frontends
def test_logmel_lengths_and_padding():
    f = LogMelFrontend(LogMelConfig("logmel"))
    x = torch.randn(1, 16000)
    short = f(x[:, :9000], full(1, 9000))
    padded = f(torch.cat([x[:, :9000], torch.zeros(1, 7000)], 1), full(1, 9000))
    n = int(short.lengths[0])
    assert short.x.shape[1] == n == int(padded.lengths[0]) == int(padded.mask().sum())
    assert torch.allclose(padded.x[:, :n], short.x, atol=1e-5)


@pytest.mark.parametrize("backbone", ["w2v2_base_ls960_hf", "wavlm_base", "hubert_base_ls960"])
def test_ssl_architectures_full_finetuning(backbone):
    f = ssl(backbone=backbone)
    out = f(torch.randn(2, 16000), full(2, 16000))
    assert out.x.shape == (2, 49, 32) and out.lengths.tolist() == [49, 49]
    out.x.square().sum().backward()
    dead = [n for n, p in f.named_parameters() if p.requires_grad and p.grad is None]
    assert dead == [] and all(p.requires_grad for n, p in f.named_parameters() if "masked_spec_embed" not in n)


def test_data2vec_architecture_needs_explicit_normalisation():
    with pytest.raises(FrontendError, match="input_normalize"):
        ssl(backbone="data2vec_base_ls_fairseq")
    f = ssl(backbone="data2vec_base_ls_fairseq", input_normalize=True)
    assert f(torch.randn(1, 16000), full(1, 16000)).x.shape == (1, 49, 32)


def test_layer_normalised_ssl_ignores_padding_but_group_norm_refuses():
    x = torch.randn(1, 9000)
    padded = torch.cat([x, torch.zeros(1, 7000)], 1)
    cfg = tiny_ssl()
    cfg["random_init"] |= {"feat_extract_norm": "layer", "do_stable_layer_norm": True}
    f = SSLFrontend(SSLConfig(**cfg)).eval()
    a, b = f(x, full(1, 9000)), f(padded, full(1, 9000))
    n = int(a.lengths[0])
    assert int(b.lengths[0]) == n
    assert torch.allclose(a.x, b.x[:, :n], atol=1e-4)
    for refusing in (ssl(), ssl(backbone="data2vec_base_ls_fairseq", input_normalize=True)):
        with pytest.raises(FrontendError, match="padding"):
            refusing(padded, full(1, 9000))


def test_frozen_encoder_stays_in_eval_and_only_mixture_trains():
    f = ssl(mode="frozen", layer="mixture").train()
    assert not any(m.training for m in f.encoder.modules())
    x = torch.randn(2, 16000)
    assert torch.equal(f(x, full(2, 16000)).x, f(x, full(2, 16000)).x)
    f(x, full(2, 16000)).x.square().sum().backward()
    assert [n for n, p in f.named_parameters() if p.requires_grad] == ["mix"]
    assert f.mix.grad.abs().sum() > 0 and all(p.grad is None for p in f.encoder.parameters())
    assert f.mix.numel() == 3                                   # block-1 input + two block outputs


def test_last_k_and_selected_layer():
    f = ssl(mode="last_k", last_k=1).train()
    names = {n.split("layers.")[1][0] for n, p in f.named_parameters() if p.requires_grad}
    assert names == {"1"}
    assert f.encoder.encoder.layers[1].training and not f.encoder.encoder.layers[0].training
    x = torch.randn(1, 16000)
    g = ssl(layer=1).eval()
    states = g.encoder((x - x.mean()) / torch.sqrt(x.var(correction=0) + 1e-7), output_hidden_states=True).hidden_states
    assert torch.allclose(g(x, full(1, 16000)).x, states[1], atol=1e-5)
    assert not any(p.requires_grad for p in g.encoder.encoder.layers[1].parameters())    # unused block
    for bad in ({"layer": 3}, {"mode": "last_k", "last_k": 3}, {"last_k": 1}):
        with pytest.raises(FrontendError):
            ssl(**bad)


# ---------------------------------------------------------------- whole model
def wave(n=4):
    return 0.1 * torch.randn(n, 16000, generator=torch.Generator().manual_seed(1)), full(n, 16000)


def test_processing_branch_never_touches_spoof_scores(make_cfg):
    m = SplitModel(make_cfg(preset="E")).eval()
    x, n = wave()
    base = m(x, n)
    assert base.z_p is None and base.proc_logits is None
    assert torch.equal(m(x, n, processing=True).spoof_logit, base.spoof_logit)
    with torch.no_grad():
        for p in [*m.head_p.parameters(), *m.proc_classifier.parameters()]:
            p.fill_(float("nan"))                                # would surface if inference ran the branch
    assert torch.equal(m(x, n).spoof_logit, base.spoof_logit)
    m.head_p = m.proc_classifier = None
    assert torch.equal(m(x, n).spoof_logit, base.spoof_logit)


def test_common_weights_identical_across_presets(make_cfg):
    states = {p: SplitModel(make_cfg(preset=p)).state_dict() for p in "ABCDE"}
    for p in "BCDE":
        assert all(torch.equal(states[p][k], v) for k, v in states["A"].items())
    assert not any("head_p" in k for k in states["C"]) and any("head_p" in k for k in states["D"])


def _component_grads(cfg, only):
    from test_objective import batch
    m = SplitModel(cfg)
    _, b = batch(n_parents=4)
    x, n = wave(8)
    res = SplitObjective(cfg.objective)(m(x, n, processing=True), b)
    res.raw[only].backward()
    return {name: sum(float(p.grad.abs().sum()) for p in c.parameters() if p.grad is not None)
            for name, c in m.named_children()}, m


@pytest.mark.parametrize("term,zero", [("proc", {"head_a", "spoof_classifier"}), ("cls", {"head_p", "proc_classifier"}),
                                       ("inv", {"head_p", "proc_classifier", "spoof_classifier"}),
                                       ("orth", {"spoof_classifier", "proc_classifier"})])
def test_gradient_routing(make_cfg, term, zero):
    grads, m = _component_grads(make_cfg(preset="E", frontend=tiny_ssl()), term)
    assert {k for k, g in grads.items() if g == 0} == zero
    if term == "proc":
        assert all(p.grad is None for p in m.head_a.parameters())


def test_stopped_processing_gradient_leaves_the_shared_layers_alone(make_cfg):
    cfg = make_cfg(preset="E", frontend=tiny_ssl())
    cfg.model.heads.proc_stop_gradient = True
    shared = {"frontend", "backend"}
    grads, _ = _component_grads(cfg, "proc")
    assert {k for k, g in grads.items() if g > 0} == {"head_p", "proc_classifier"}
    grads, _ = _component_grads(cfg, "orth")                     # still reaches them, through z_a only
    assert {k for k, g in grads.items() if g > 0} == shared | {"head_a", "head_p"}


def test_processing_branch_on_a_lower_layer(make_cfg):
    plain, cfg = make_cfg(preset="E", frontend=tiny_ssl()), make_cfg(preset="E", frontend=tiny_ssl())
    cfg.model.heads.proc_layer, cfg.model.heads.proc_depth, cfg.model.heads.proc_stop_gradient = 1, 2, True
    x, n = wave()
    a, b = SplitModel(plain).eval(), SplitModel(cfg).eval()
    out_a, out_b = a(x, n, processing=True), b(x, n, processing=True)
    assert torch.equal(out_a.spoof_logit, out_b.spoof_logit) and torch.equal(out_a.z_a, out_b.z_a)
    assert out_b.z_p.shape == out_a.z_p.shape and not torch.allclose(out_a.z_p, out_b.z_p)
    feats = b.frontend(x, n, tap=1)
    assert torch.allclose(pooled_statistics(feats)[:, :feats.x.shape[2]], feats.tap.mean(1), atol=1e-5)
    grads, _ = _component_grads(cfg, "proc")
    assert {k for k, g in grads.items() if g > 0} == {"head_p", "proc_classifier"}
    cfg.model.heads.proc_stop_gradient = False
    grads, _ = _component_grads(cfg, "proc")                     # trains the lower part of the frontend, not the backend
    assert {k for k, g in grads.items() if g > 0} == {"frontend", "head_p", "proc_classifier"}
    cfg.model.heads.proc_layer = 99
    with pytest.raises(ConfigError, match="proc_layer"):
        SplitModel(cfg)


def test_parameter_groups_disjoint_and_exhaustive(make_cfg):
    cfg = make_cfg(frontend=tiny_ssl(mode="full", layer="mixture"))
    m = SplitModel(cfg)
    groups = {g["name"]: g for g in parameter_groups(m, cfg.optim)}
    assert {id(p) for p in groups["ssl"]["params"]} == {id(p) for p in m.frontend.encoder.parameters() if p.requires_grad}
    assert any(p is m.frontend.mix for p in groups["other"]["params"])
    frozen = SplitModel(make_cfg(frontend=tiny_ssl(mode="frozen")))
    assert [g["name"] for g in parameter_groups(frozen, cfg.optim)] == ["other"]
