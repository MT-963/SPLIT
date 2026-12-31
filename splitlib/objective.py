"""The SPLIT objective, its A-E ablation presets and the phase 3 mechanism presets (INV, E-ADV).

All terms are computed in float32 with autocast disabled. Group statistics use the sample variance /
covariance (correction = 1). Groups are source class x view (reference / processed). A missing group,
a group with fewer than two samples or a non-finite value raises; nothing is silently zeroed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

PRESETS: dict[str, tuple[str, ...]] = {
    "A": ("cls",),
    "B": ("cls",),
    "C": ("cls", "inv", "var"),
    "D": ("cls", "inv", "var", "proc"),
    "E": ("cls", "inv", "var", "proc", "orth"),
}
# Phase 3 (2026-12-31). Kept apart so that PRESETS stays the historical A-E matrix.
#   INV    pair consistency alone. objective.inv_distance and inv_weight_* choose its form
#   E-ADV  E plus a source adversary on z_p behind a gradient reversal layer
MECHANISM_PRESETS: dict[str, tuple[str, ...]] = {
    "INV": ("cls", "inv"),
    "E-ADV": (*PRESETS["E"], "adv"),
}
TERMS = PRESETS | MECHANISM_PRESETS
GROUPS = tuple((c, v) for c in (0, 1) for v in (0, 1))        # (source label, view)


class ObjectiveError(RuntimeError):
    pass


def uses_processed_views(preset: str) -> bool:
    return preset != "A"


def uses_processing_branch(preset: str) -> bool:
    return "proc" in TERMS[preset]


def uses_source_adversary(preset: str) -> bool:
    return "adv" in TERMS[preset]


def grl_alpha(cfg, update: int, max_updates: int) -> float:
    """Gradient reversal coefficient for the update with this 0-based index (p = completed updates / max_updates)."""
    return cfg.grl_alpha_max * (2 / (1 + math.exp(-cfg.grl_steepness * update / max_updates)) - 1)


def resolve_weights(cfg) -> dict[str, float]:
    """Active component -> weight. Weights on inactive components are rejected, not ignored."""
    from .config import ConfigError
    active = TERMS[cfg.preset]
    weights = {"cls": 1.0}
    for name in ("inv", "var", "proc", "orth", "adv"):
        value = getattr(cfg, f"lambda_{name}")
        if name in active:
            weights[name] = 1.0 if value is None else value
            if weights[name] <= 0:
                raise ConfigError(f"objective.lambda_{name} must be > 0; use another preset to disable it")
        elif value is not None:
            raise ConfigError(f"objective.lambda_{name} is set but preset {cfg.preset} does not use it")
    if cfg.lambda_cov is not None:
        if "var" not in active or cfg.lambda_cov <= 0:
            raise ConfigError("objective.lambda_cov must be > 0 and needs a preset with the variance term (C, D, E, E-ADV)")
        weights["cov"] = cfg.lambda_cov
    if cfg.gamma <= 0 or cfg.eps <= 0:
        raise ConfigError("objective.gamma and objective.eps must be positive")
    split = (cfg.inv_weight_bonafide, cfg.inv_weight_spoof)
    if cfg.preset != "INV" and (cfg.inv_distance is not None or split != (None, None)):
        raise ConfigError("objective.inv_distance and inv_weight_* belong to preset INV")
    if split != (None, None) and (None in split or min(split) <= 0 or abs(sum(split) - 1) > 1e-9):
        raise ConfigError("objective.inv_weight_bonafide and inv_weight_spoof must be set together, positive and sum to 1")
    grl = (cfg.grl_alpha_max, cfg.grl_steepness)
    if "adv" in active:
        if None in grl or min(grl) <= 0:
            raise ConfigError(f"preset {cfg.preset} needs objective.grl_alpha_max and grl_steepness, both > 0")
    elif grl != (None, None):
        raise ConfigError(f"objective.grl_* is set but preset {cfg.preset} has no source adversary")
    return weights


@dataclass
class ObjectiveResult:
    total: torch.Tensor
    raw: dict[str, torch.Tensor]
    weighted: dict[str, torch.Tensor]
    counts: dict[str, int]
    monitors: dict[str, torch.Tensor] = field(default_factory=dict)     # logged, never part of the total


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


def pair_distances(z_a, ref, proc, distance: str = "mse"):
    """One value per pair: mean squared difference, or 1 - cosine similarity (0 vectors give 1, with finite gradients)."""
    if distance == "mse":
        return (z_a[ref] - z_a[proc]).square().mean(1)
    if distance == "cosine":
        return 1 - F.cosine_similarity(z_a[ref], z_a[proc], dim=-1, eps=1e-8)
    raise ObjectiveError(f"unknown pair distance {distance!r}")


def class_means(values, pair_label):
    """Mean over the bona fide pairs and over the spoof pairs. A class without pairs raises."""
    if missing := [c for c in (0, 1) if not bool((pair_label == c).any())]:
        raise ObjectiveError(f"class-conditional consistency needs pairs of both classes; missing source label {missing}")
    return values[pair_label == 0].mean(), values[pair_label == 1].mean()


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
        self.distance = cfg.inv_distance or "mse"
        self.class_weights = None if cfg.inv_weight_bonafide is None else (cfg.inv_weight_bonafide, cfg.inv_weight_spoof)

    def _consistency(self, z_a, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The consistency term of preset INV and its value per source class."""
        ref, proc = pair_rows(batch.parent_id, batch.view)
        if not torch.equal(batch.label[ref], batch.label[proc]):
            raise ObjectiveError("the two views of a parent carry different source labels")
        values, label = pair_distances(z_a, ref, proc, self.distance), batch.label[ref]
        if self.class_weights is None:
            monitors = {f"inv_{n}": values[label == c].mean().detach() for c, n in ((0, "bonafide"), (1, "spoof"))
                        if bool((label == c).any())}
            return values.mean(), monitors
        real, fake = class_means(values, label)
        w = self.class_weights
        return w[0] * real + w[1] * fake, {"inv_bonafide": real.detach(), "inv_spoof": fake.detach()}

    def __call__(self, out, batch) -> ObjectiveResult:
        """`out` is a ModelOutput; `batch` provides label, view, parent_id and family_index."""
        with torch.autocast(device_type=out.z_a.device.type, enabled=False):
            z_a = out.z_a.float()
            raw = {"cls": F.binary_cross_entropy_with_logits(out.spoof_logit.float(), batch.label.float())}
            counts = {"views": int(z_a.shape[0]), "parents": int(torch.unique(batch.parent_id).numel())}
            monitors = {}
            if {"var", "cov", "orth"} & set(self.weights):
                masks = group_masks(batch.label, batch.view)
                counts |= {f"n_source{c}_view{v}": int(m.sum()) for (c, v), m in zip(GROUPS, masks)}
            if "inv" in self.weights:
                if self.preset == "INV":
                    raw["inv"], monitors = self._consistency(z_a, batch)
                else:
                    raw["inv"] = invariance_loss(z_a, batch.parent_id, batch.view)
            if "var" in self.weights:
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
            if "adv" in self.weights:
                # Plain classification loss. The reversal happens once, inside the model, on the way back into z_p.
                raw["adv"] = F.binary_cross_entropy_with_logits(out.adv_logit.float(), batch.label.float())
            bad = [k for k, v in raw.items() if not bool(torch.isfinite(v))]
            if bad:
                raise ObjectiveError(f"non-finite loss component(s): {bad}")
            weighted = {k: self.weights[k] * v for k, v in raw.items()}
            total = torch.stack(list(weighted.values())).sum()
        return ObjectiveResult(total, raw, weighted, counts, monitors)
