"""Batch-statistics losses with autograd-compatible distributed gathering.

All group statistics are computed on the GLOBAL batch (all ranks). Each rank gathers the
embeddings of every rank with `torch.distributed.nn.functional.all_gather`, whose backward
sums the incoming gradients over ranks. Every rank therefore computes the same global loss
L_group; the gradient reaching rank r's local embeddings is W * dL_group/dz_r, and DDP's
gradient averaging (divide by W) gives exactly the single-process full-batch gradient.
tests/test_dist_equivalence.py checks this numerically.

Losses (patch v3 section 4, v3.2):
  L_inv : mean over label-preserving pairs of ||z_ref - z_proc||^2 / d (raw space, no batch standardisation)
  L_var : one hinge per (class, view) group: mean_d relu(gamma - sqrt(Var_g(z_d) + eps)), unbiased Var
  L_cov : (ablation only) per (class, view) group, sum of squared off-diagonal covariances / d
  L_orth: per (class, view) group, ||Cov_g(z_a, z_p)||_F^2 / (d_a * d_p)

Groups with fewer than n_min samples (global) are skipped and counted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist

try:
    from torch.distributed.nn.functional import all_gather as _all_gather_with_grad
except ImportError:  # pragma: no cover
    _all_gather_with_grad = None

REF, PROC = 0, 1
CLASSES = (0, 1)  # 0 = bona fide, 1 = spoof


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _check_equal_local_sizes(x: torch.Tensor) -> None:
    n = torch.tensor([x.shape[0]], device=x.device)
    sizes = [torch.zeros_like(n) for _ in range(world_size())]
    dist.all_gather(sizes, n)
    if len({int(s) for s in sizes}) != 1:
        raise RuntimeError(f"unequal local batch sizes across ranks: {[int(s) for s in sizes]}; "
                           "the stratified sampler must give every rank the same local size")


def gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if world_size() == 1:
        return x
    if _all_gather_with_grad is None:
        raise RuntimeError("torch.distributed.nn.functional.all_gather is unavailable")
    _check_equal_local_sizes(x)
    return torch.cat(_all_gather_with_grad(x), dim=0)


def gather_nograd(x: torch.Tensor) -> torch.Tensor:
    if world_size() == 1:
        return x
    _check_equal_local_sizes(x)
    out = [torch.empty_like(x) for _ in range(world_size())]
    dist.all_gather(out, x.contiguous())
    return torch.cat(out, dim=0)


def _unbiased_cov(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.shape[0]
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    return a.T @ b / (n - 1)


@dataclass
class GroupLossOutput:
    inv: torch.Tensor
    var: torch.Tensor
    orth: torch.Tensor
    cov: torch.Tensor
    info: dict = field(default_factory=dict)


def group_losses(z_ref: torch.Tensor, z_proc: torch.Tensor,
                 p_ref: torch.Tensor, p_proc: torch.Tensor,
                 y: torch.Tensor, pair_valid: torch.Tensor,
                 gamma: float = 1.0, eps: float = 1e-4, n_min: int = 8,
                 use_cov: bool = False) -> GroupLossOutput:
    """Compute L_inv, L_var, L_orth (and L_cov if use_cov) on the global batch.

    z_ref, z_proc : (n_local, d_a) authenticity embeddings of the reference / processed views
    p_ref, p_proc : (n_local, d_p) processing embeddings
    y             : (n_local,) class of the source utterance (0 bona fide, 1 spoof)
    pair_valid    : (n_local,) bool, label preserved under the active labelling policy
    """
    Z_ref, Z_proc = gather_with_grad(z_ref), gather_with_grad(z_proc)
    P_ref, P_proc = gather_with_grad(p_ref), gather_with_grad(p_proc)
    Y = gather_nograd(y)
    V = gather_nograd(pair_valid.to(torch.uint8)).bool()
    d_a, d_p = Z_ref.shape[1], P_ref.shape[1]
    zero = Z_ref.sum() * 0.0

    # L_inv: raw squared distance over label-preserving pairs
    if V.any():
        inv = ((Z_ref[V] - Z_proc[V]) ** 2).sum(1).mean() / d_a
    else:
        inv = zero

    var_terms, cov_terms, orth_terms = [], [], []
    used, skipped = [], []
    for c in CLASSES:
        m = Y == c
        for view, Z, P in ((REF, Z_ref, P_ref), (PROC, Z_proc, P_proc)):
            zg, pg = Z[m], P[m]
            name = f"class{c}_{'ref' if view == REF else 'proc'}"
            if zg.shape[0] < max(n_min, 2):
                skipped.append(name)
                continue
            used.append(name)
            var = zg.var(dim=0, unbiased=True)
            var_terms.append(torch.relu(gamma - torch.sqrt(var + eps)).mean())
            if use_cov:
                C = _unbiased_cov(zg, zg)
                off = C - torch.diag(torch.diag(C))
                cov_terms.append((off ** 2).sum() / d_a)
            Cap = _unbiased_cov(zg, pg)
            orth_terms.append((Cap ** 2).sum() / (d_a * d_p))

    var_l = torch.stack(var_terms).mean() if var_terms else zero
    orth_l = torch.stack(orth_terms).mean() if orth_terms else zero
    cov_l = torch.stack(cov_terms).mean() if cov_terms else zero
    return GroupLossOutput(inv=inv, var=var_l, orth=orth_l, cov=cov_l,
                           info={"groups_used": used, "groups_skipped": skipped,
                                 "n_global": int(Y.shape[0]), "n_valid_pairs": int(V.sum())})


def aggregate_var_hinge(z_ref: torch.Tensor, z_proc: torch.Tensor, gamma: float = 1.0,
                        eps: float = 1e-4) -> torch.Tensor:
    """The OLD aggregate hinge (reference + processed pooled). Kept only for tests that show
    it can miss a collapsed subgroup; not used in training."""
    z = torch.cat([z_ref, z_proc], 0)
    return torch.relu(gamma - torch.sqrt(z.var(0, unbiased=True) + eps)).mean()
