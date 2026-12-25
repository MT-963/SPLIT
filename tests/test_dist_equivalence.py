"""Single-process vs multi-process (gloo, CPU) equivalence of the batch-statistics losses.

Each rank holds a contiguous slice of one global batch, runs the same model, computes
L_total = L_local_mean_term + L_group(global, via autograd all_gather), backpropagates, and
averages parameter gradients over ranks exactly as DDP does. The result must equal the
single-process loss and gradient on the full batch.

Also shows that gradient accumulation over micro-batches is NOT equivalent for these losses.
"""
import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from splitlib.dist_stats import group_losses, aggregate_var_hinge

D_IN, D_A, D_P, N = 12, 6, 3, 48  # N global pairs
LAMBDA = dict(inv=1.0, var=1.0, orth=1.0, cov=1.0)


def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x_ref = torch.randn(N, D_IN, generator=g, dtype=torch.float64)
    x_proc = x_ref + 0.3 * torch.randn(N, D_IN, generator=g, dtype=torch.float64)
    y = torch.arange(N) % 2
    valid = torch.ones(N, dtype=torch.bool)
    valid[::7] = False
    return x_ref, x_proc, y, valid


def make_model(seed=1):
    torch.manual_seed(seed)
    enc = torch.nn.Linear(D_IN, 16).double()
    head_a = torch.nn.Linear(16, D_A).double()
    head_p = torch.nn.Linear(16, D_P).double()
    clf = torch.nn.Linear(D_A, 1).double()
    return torch.nn.ModuleDict(dict(enc=enc, head_a=head_a, head_p=head_p, clf=clf))


def total_loss(model, x_ref, x_proc, y, valid, use_cov=True):
    h_r, h_p = torch.tanh(model["enc"](x_ref)), torch.tanh(model["enc"](x_proc))
    za_r, za_p = model["head_a"](h_r), model["head_a"](h_p)
    zp_r, zp_p = model["head_p"](h_r), model["head_p"](h_p)
    logits = model["clf"](torch.cat([za_r, za_p])).squeeze(1)
    local = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.cat([y, y]).double())                       # local mean, DDP averages it
    out = group_losses(za_r, za_p, zp_r, zp_p, y, valid, gamma=1.0, eps=1e-4, n_min=2, use_cov=use_cov)
    group = (LAMBDA["inv"] * out.inv + LAMBDA["var"] * out.var
             + LAMBDA["orth"] * out.orth + LAMBDA["cov"] * out.cov)
    return local + group, out


def reference():
    model = make_model()
    loss, out = total_loss(model, *make_batch())
    loss.backward()
    return float(loss.detach()), {k: p.grad.clone() for k, p in model.named_parameters()}


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _worker(rank, world, port, result_dir):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        x_ref, x_proc, y, valid = make_batch()
        n = N // world
        sl = slice(rank * n, (rank + 1) * n)
        model = make_model()
        loss, _ = total_loss(model, x_ref[sl], x_proc[sl], y[sl], valid[sl])
        loss.backward()
        # emulate DDP: average gradients over ranks
        for p in model.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
        # the reported loss: local term averaged over ranks + group term (identical on every rank)
        lt = loss.detach().clone()
        dist.all_reduce(lt, op=dist.ReduceOp.SUM)
        if rank == 0:
            torch.save({"loss": float(lt) / world,
                        "grads": {k: p.grad.clone() for k, p in model.named_parameters()}},
                       os.path.join(result_dir, f"w{world}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_multi_process_matches_single(world):
    ref_loss, ref_grads = reference()
    with tempfile.TemporaryDirectory() as td:
        mp.spawn(_worker, args=(world, _free_port(), td), nprocs=world, join=True)
        res = torch.load(os.path.join(td, f"w{world}.pt"))
    assert abs(res["loss"] - ref_loss) < 1e-10
    for k, g in ref_grads.items():
        assert torch.allclose(res["grads"][k], g, atol=1e-10, rtol=1e-8), k


def test_grad_accumulation_is_not_equivalent():
    """Two half-size micro-batches give a different gradient from the full statistical batch."""
    ref_loss, ref_grads = reference()
    model = make_model()
    x_ref, x_proc, y, valid = make_batch()
    h = N // 2
    for sl in (slice(0, h), slice(h, N)):
        loss, _ = total_loss(model, x_ref[sl], x_proc[sl], y[sl], valid[sl])
        (loss / 2).backward()
    params = dict(model.named_parameters())
    diff = max(float((params[k].grad - g).abs().max()) for k, g in ref_grads.items())
    assert diff > 1e-6


def test_aggregate_hinge_misses_collapsed_subgroup():
    """Derivation check (patch v3 s.4): processed views collapsed to a point, reference views
    spread out. The pooled hinge is zero; the per-(class, view) hinge is not."""
    torch.manual_seed(0)
    z_ref = 3.0 * torch.randn(64, 8, dtype=torch.float64)
    z_proc = torch.full((64, 8), 5.0, dtype=torch.float64)       # collapsed, offset mean
    y = torch.zeros(64, dtype=torch.long)
    p = torch.randn(64, 2, dtype=torch.float64)
    assert float(aggregate_var_hinge(z_ref, z_proc)) == 0.0
    out = group_losses(z_ref, z_proc, p, p, y, torch.ones(64, dtype=torch.bool), n_min=8)
    assert float(out.var) > 0.4
    assert out.info["groups_used"] == ["class0_ref", "class0_proc"]


def test_small_groups_skipped_and_counted():
    z = torch.randn(10, 4, dtype=torch.float64)
    y = torch.tensor([0] * 9 + [1])
    out = group_losses(z, z + 0.1, z[:, :2], z[:, :2], y, torch.ones(10, dtype=torch.bool), n_min=8)
    assert set(out.info["groups_skipped"]) == {"class1_ref", "class1_proc"}
