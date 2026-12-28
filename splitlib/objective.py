"""The SPLIT objective and its A-E ablation presets.

All terms are computed in float32 with autocast disabled. Group statistics use the sample variance /
covariance (correction = 1). Groups are source class x view (reference / processed). A missing group,
a group with fewer than two samples or a non-finite value raises; nothing is silently zeroed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

PRESETS: dict[str, tuple[str, ...]] = {
    "A": ("cls",),
    "B": ("cls",),
    "C": ("cls", "inv", "var"),
    "D": ("cls", "inv", "var", "proc"),
    "E": ("cls", "inv", "var", "proc", "orth"),
}
GROUPS = tuple((c, v) for c in (0, 1) for v in (0, 1))        # (source label, view)


class ObjectiveError(RuntimeError):
    pass


def uses_processed_views(preset: str) -> bool:
    return preset != "A"


def uses_processing_branch(preset: str) -> bool:
    return "proc" in PRESETS[preset]


def resolve_weights(cfg) -> dict[str, float]:
    """Active component -> weight. Weights on inactive components are rejected, not ignored."""
    from .config import ConfigError
    active = PRESETS[cfg.preset]
    weights = {"cls": 1.0}
    for name in ("inv", "var", "proc", "orth"):
        value = getattr(cfg, f"lambda_{name}")
        if name in active:
            weights[name] = 1.0 if value is None else value
            if weights[name] <= 0:
                raise ConfigError(f"objective.lambda_{name} must be > 0; use another preset to disable it")
        elif value is not None:
            raise ConfigError(f"objective.lambda_{name} is set but preset {cfg.preset} does not use it")
    if cfg.lambda_cov is not None:
        if "var" not in active or cfg.lambda_cov <= 0:
            raise ConfigError("objective.lambda_cov must be > 0 and needs a preset with the variance term (C, D, E)")
        weights["cov"] = cfg.lambda_cov
    if cfg.gamma <= 0 or cfg.eps <= 0:
        raise ConfigError("objective.gamma and objective.eps must be positive")
    return weights


@dataclass
class ObjectiveResult:
    total: torch.Tensor
    raw: dict[str, torch.Tensor]
    weighted: dict[str, torch.Tensor]
    counts: dict[str, int]


# ------------------------------------------------------------------ individual terms
def pair_rows(parent_id: torch.Tensor, view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row indices of (reference, processed) views matched by parent identity, not by row order."""
    ref, proc = torch.nonzero(view == 0).flatten(), torch.nonzero(view == 1).flatten()
    ref = ref[torch.argsort(parent_id[ref])]
    proc = proc[torch.argsort(parent_id[proc])]
    a, b = parent_id[ref], parent_id[proc]
    if a.numel() != b.numel() or not torch.equal(a, b) or torch.unique(a).numel() != a.numel():
        raise ObjectiveError("every parent needs exactly one reference and one processed view")
    if a.numel() == 0:
        raise ObjectiveError("no valid pairs in the batch")
    return ref, proc


def invariance_loss(z_a, parent_id, view):
    ref, proc = pair_rows(parent_id, view)
    return (z_a[ref] - z_a[proc]).square().mean()


def group_masks(label, view) -> list[torch.Tensor]:
    masks = [(label == c) & (view == v) for c, v in GROUPS]
    sizes = [int(m.sum()) for m in masks]
    if min(sizes) < 2:
        raise ObjectiveError(f"each (source, view) group needs n >= 2; sizes for {GROUPS} are {sizes}")
    return masks


def variance_loss(z_a, masks, gamma: float = 1.0, eps: float = 1e-4):
    terms = [F.relu(gamma - torch.sqrt(z_a[m].var(dim=0, correction=1) + eps)).mean() for m in masks]
    return torch.stack(terms).mean()


def covariance_loss(z_a, masks):
    """Squared off-diagonal covariances of z_a within each group / d_a (the third VICReg term). Without it the
    variance hinge can be met by d_a copies of one direction."""
    terms = []
    for m in masks:
        c = cross_covariance(z_a[m], z_a[m])
        terms.append((c - torch.diag(torch.diagonal(c))).square().sum() / z_a.shape[1])
    return torch.stack(terms).mean()


def cross_covariance(a, b):
    a, b = a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True)
    return a.T @ b / (a.shape[0] - 1)


def orthogonality_loss(z_a, z_p, masks):
    scale = z_a.shape[1] * z_p.shape[1]
    return torch.stack([cross_covariance(z_a[m], z_p[m]).square().sum() / scale for m in masks]).mean()


# ------------------------------------------------------------------ objective
class SplitObjective:
    def __init__(self, cfg):
        self.preset = cfg.preset
        self.weights = resolve_weights(cfg)
        self.gamma, self.eps = cfg.gamma, cfg.eps

    def __call__(self, out, batch) -> ObjectiveResult:
        """`out` is a ModelOutput; `batch` provides label, view, parent_id and family_index."""
        with torch.autocast(device_type=out.z_a.device.type, enabled=False):
            z_a = out.z_a.float()
            raw = {"cls": F.binary_cross_entropy_with_logits(out.spoof_logit.float(), batch.label.float())}
            counts = {"views": int(z_a.shape[0]), "parents": int(torch.unique(batch.parent_id).numel())}
            if "var" in self.weights:
                masks = group_masks(batch.label, batch.view)
                counts |= {f"n_source{c}_view{v}": int(m.sum()) for (c, v), m in zip(GROUPS, masks)}
                raw["inv"] = invariance_loss(z_a, batch.parent_id, batch.view)
                raw["var"] = variance_loss(z_a, masks, self.gamma, self.eps)
            if "cov" in self.weights:
                raw["cov"] = covariance_loss(z_a, masks)
            if "proc" in self.weights:
                k = out.proc_logits.shape[1]
                if int(batch.family_index.min()) < 0 or int(batch.family_index.max()) >= k:
                    raise ObjectiveError("a view carries an unknown processing family in training")
                raw["proc"] = F.cross_entropy(out.proc_logits.float(), batch.family_index)
            if "orth" in self.weights:
                raw["orth"] = orthogonality_loss(z_a, out.z_p.float(), masks)
            bad = [k for k, v in raw.items() if not bool(torch.isfinite(v))]
            if bad:
                raise ObjectiveError(f"non-finite loss component(s): {bad}")
            weighted = {k: self.weights[k] * v for k, v in raw.items()}
            total = torch.stack(list(weighted.values())).sum()
        return ObjectiveResult(total, raw, weighted, counts)
