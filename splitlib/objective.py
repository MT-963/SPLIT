"""The SPLIT objective, its A-E ablation presets and the mechanism presets of phase 3 (INV, E-ADV) and phase 4 (DACL).

All terms are computed in float32 with autocast disabled. Group statistics use the sample variance /
covariance (correction = 1). Groups are source class x view (reference / processed). A missing group,
a group with fewer than two samples or a non-finite value raises; nothing is silently zeroed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .schedule import stable_hash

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
# Phase 4 (2027-01-01):
#   DACL   B plus the paired terms whose weight is set: inv (as in INV), skl, feat, dir, dac. Same parameters as B
MECHANISM_PRESETS: dict[str, tuple[str, ...]] = {
    "INV": ("cls", "inv"),
    "E-ADV": (*PRESETS["E"], "adv"),
    "DACL": ("cls",),
}
PAIRED_TERMS = ("skl", "feat", "dir", "dac")                  # preset DACL only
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
    if cfg.preset == "DACL":                                  # no default weight: a term is on when its weight is set
        active = (*active, *(n for n in ("inv", *PAIRED_TERMS) if getattr(cfg, f"lambda_{n}") is not None))
        if len(active) == 1:
            raise ConfigError("preset DACL needs at least one of objective.lambda_inv, lambda_skl, lambda_feat, lambda_dir, lambda_dac")
    for name in ("inv", "var", "proc", "orth", "adv", *PAIRED_TERMS):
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
    if not (cfg.preset == "INV" or (cfg.preset == "DACL" and "inv" in active)) and (
            cfg.inv_distance is not None or split != (None, None)):
        raise ConfigError("objective.inv_distance and inv_weight_* belong to preset INV, or to DACL with lambda_inv")
    if split != (None, None) and (None in split or min(split) <= 0 or abs(sum(split) - 1) > 1e-9):
        raise ConfigError("objective.inv_weight_bonafide and inv_weight_spoof must be set together, positive and sum to 1")
    grl = (cfg.grl_alpha_max, cfg.grl_steepness)
    if "adv" in active:
        if None in grl or min(grl) <= 0:
            raise ConfigError(f"preset {cfg.preset} needs objective.grl_alpha_max and grl_steepness, both > 0")
    elif grl != (None, None):
        raise ConfigError(f"objective.grl_* is set but preset {cfg.preset} has no source adversary")
    _check_paired_options(cfg, active)
    return weights


def _check_paired_options(cfg, active) -> None:
    """Options of the phase 4 terms: required with their term, rejected without it."""
    from .config import ConfigError
    dac = (cfg.dac_target, cfg.dac_margin, cfg.dac_threshold)
    if "dac" in active:
        if None in dac or cfg.dac_margin <= 0 or not math.isfinite(cfg.dac_threshold):
            raise ConfigError("objective.lambda_dac needs dac_target, dac_margin > 0 and dac_threshold")
    elif dac != (None, None, None):
        raise ConfigError("objective.dac_* is set but lambda_dac is not")
    if "dir" in active:
        if cfg.dir_delta is None or cfg.dir_delta < 0:
            raise ConfigError("objective.lambda_dir needs dir_delta >= 0")
    elif cfg.dir_delta is not None:
        raise ConfigError("objective.dir_delta is set but lambda_dir is not")
    alpha = (cfg.pair_weight_bonafide, cfg.pair_weight_spoof)
    if alpha != (None, None):
        if not {"skl", "feat"} & set(active):
            raise ConfigError("objective.pair_weight_* weight the skl and feat terms, and neither is on")
        if None in alpha or min(alpha) <= 0:
            raise ConfigError("objective.pair_weight_bonafide and pair_weight_spoof must be set together and positive")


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


# ------------------------------------------------------------------ phase 4: terms on matched logits
def _matched(original, processed, label):
    if original.dim() != 1 or original.shape != processed.shape or original.shape != label.shape:
        raise ObjectiveError(f"expected three vectors of one length, got {tuple(original.shape)}, "
                             f"{tuple(processed.shape)} and {tuple(label.shape)}")
    return original.float(), processed.float(), 2.0 * label.float() - 1.0


def symmetric_kl(original, processed):
    """Per pair: half the sum of both Kullback-Leibler divergences between Bernoulli(sigmoid(s)) and Bernoulli(sigmoid(s'))."""
    a, b, _ = _matched(original, processed, original)
    return 0.5 * (torch.sigmoid(a) - torch.sigmoid(b)) * (a - b)


def normalized_distance(z, z_processed):
    """Per pair: squared Euclidean distance, summed over dimensions, of the L2-normalised embeddings. Equals 2 (1 - cos)."""
    if z.dim() != 2 or z.shape != z_processed.shape:
        raise ObjectiveError(f"expected two [N, D] matrices, got {tuple(z.shape)} and {tuple(z_processed.shape)}")
    return (F.normalize(z, p=2, dim=-1, eps=1e-8) - F.normalize(z_processed, p=2, dim=-1, eps=1e-8)).square().sum(-1)


def directional_penalty(original, processed, label, delta: float = 0.0):
    """Per pair: how far the processed logit moved towards the wrong class, beyond delta. The original is a constant."""
    a, b, t = _matched(original, processed, label)
    return F.relu(t * (a.detach() - b) - delta)


def reference_margins(original, label, margin: float, threshold: float = 0.0):
    """(eligible, target) from the original logits, detached: correct side of the threshold, and its margin capped at `margin`."""
    a, _, t = _matched(original, original, label)
    d = (t * (a.detach() - threshold))
    return d > 0, d.clamp(min=0.0, max=margin)


def margin_penalty(processed, label, eligible, target, threshold: float = 0.0):
    """Per pair: squared shortfall of the processed margin below `target`; 0 where the original was not correct."""
    _, b, t = _matched(processed, processed, label)
    _matched(b, target, label)
    return eligible.to(b.dtype) * F.relu(target - t * (b - threshold)).square()


def shuffled_targets(target, eligible, label, parent, key: tuple):
    """Give each eligible parent the target of another eligible parent of its class. Returns (targets, kept, source row).

    The eligible parents of a class are ordered by a hash of (key, class, parent) and shifted by one place, so nobody keeps
    their own target when there are two or more. No random generator is used: the result depends on the arguments alone."""
    source = torch.arange(target.numel(), device=target.device)
    kept = 0
    for c in (0, 1):
        rows = torch.nonzero(eligible & (label == c)).flatten().tolist()
        if len(rows) < 2:
            kept += len(rows)
            continue
        ids = parent[rows].tolist()
        order = [r for _, _, r in sorted((stable_hash("dac-shuffle", *key, c, i), i, r) for i, r in zip(ids, rows))]
        source[order] = torch.tensor(order[1:] + order[:1], device=source.device)
    return target[source], kept, source


# ------------------------------------------------------------------ objective
class SplitObjective:
    def __init__(self, cfg, seed: int = 0):
        self.preset, self.seed = cfg.preset, seed
        self.pair_weights = None if cfg.pair_weight_bonafide is None else (cfg.pair_weight_bonafide, cfg.pair_weight_spoof)
        self.delta = cfg.dir_delta
        self.dac_target, self.dac_margin, self.dac_threshold = cfg.dac_target, cfg.dac_margin, cfg.dac_threshold
        self.weights = resolve_weights(cfg)
        self.gamma, self.eps = cfg.gamma, cfg.eps
        self.distance = cfg.inv_distance or "mse"
        self.class_weights = None if cfg.inv_weight_bonafide is None else (cfg.inv_weight_bonafide, cfg.inv_weight_spoof)

    def _consistency(self, z_a, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The consistency term of presets INV and DACL and its value per source class."""
        ref, proc, label = self._pairs(batch)
        values = pair_distances(z_a, ref, proc, self.distance)
        if self.class_weights is None:
            monitors = {f"inv_{n}": values[label == c].mean().detach() for c, n in ((0, "bonafide"), (1, "spoof"))
                        if bool((label == c).any())}
            return values.mean(), monitors
        real, fake = class_means(values, label)
        w = self.class_weights
        return w[0] * real + w[1] * fake, {"inv_bonafide": real.detach(), "inv_spoof": fake.detach()}

    def _pairs(self, batch):
        ref, proc = pair_rows(batch.parent_id, batch.view)
        if not torch.equal(batch.label[ref], batch.label[proc]):
            raise ObjectiveError("the two views of a parent carry different source labels")
        return ref, proc, batch.label[ref]

    def targets(self, original, label, parent, step) -> dict:
        """What the margin term asks of the processed logits. `step` = (update, micro-batch) is needed by `shuffled` only."""
        eligible, own = reference_margins(original, label, self.dac_margin, self.dac_threshold)
        out = {"eligible": eligible, "own": own, "target": own, "kept": 0}
        if self.dac_target == "fixed":
            out["target"] = torch.full_like(own, self.dac_margin)
        elif self.dac_target == "shuffled":
            if step is None:
                raise ObjectiveError("shuffled reference margins need the update and micro-batch index")
            out["target"], out["kept"], _ = shuffled_targets(own, eligible, label, parent, (self.seed, *step))
        return out

    def _paired(self, out, batch, step) -> dict[str, torch.Tensor]:
        """The active phase 4 terms: means over all parents of the batch, also those that contribute zero."""
        ref, proc, label = self._pairs(batch)
        logit, raw = out.spoof_logit.float(), {}
        s, s_proc = logit[ref], logit[proc]
        weight = 1.0 if self.pair_weights is None else torch.where(label == 0, *(s.new_tensor(w) for w in self.pair_weights))
        if "skl" in self.weights:
            raw["skl"] = (weight * symmetric_kl(s, s_proc)).mean()
        if "feat" in self.weights:
            z_a = out.z_a.float()
            raw["feat"] = (weight * normalized_distance(z_a[ref], z_a[proc])).mean()
        if "dir" in self.weights:
            raw["dir"] = directional_penalty(s, s_proc, label, self.delta).mean()
        if "dac" in self.weights:
            t = self.targets(s, label, batch.parent_id[ref], step)
            raw["dac"] = margin_penalty(s_proc, label, t["eligible"], t["target"], self.dac_threshold).mean()
        return raw

    @torch.no_grad()
    def describe(self, out, batch, step=None) -> dict:
        """Preset DACL, for the log only: what the matched logits of a batch look like and what the terms do with them.
        "Correct" and "flip" refer to the training threshold, not to T0 or T1."""
        ref, proc, label = self._pairs(batch)
        logit, norm = out.spoof_logit.float(), torch.linalg.vector_norm(out.z_a.float(), dim=1)
        s, s_proc, tau = logit[ref], logit[proc], self.dac_threshold or 0.0
        t = 2.0 * label.float() - 1.0
        d, d_proc = t * (s - tau), t * (s_proc - tau)
        columns = {"bce_original": F.binary_cross_entropy_with_logits(s, label.float(), reduction="none"),
                   "bce_processed": F.binary_cross_entropy_with_logits(s_proc, label.float(), reduction="none"),
                   "logit_original": s, "logit_processed": s_proc, "margin_original": d, "margin_processed": d_proc,
                   "harmful_shift": F.relu(d - d_proc), "beneficial_shift": F.relu(d_proc - d),
                   "z_a_norm_original": norm[ref], "z_a_norm_processed": norm[proc]}
        ok, ok_proc = d > 0, d_proc > 0
        shares = {"correct_original": ok, "correct_processed": ok_proc, "negative_margin": d < 0,
                  "correct_to_incorrect": ok & ~ok_proc, "incorrect_to_correct": ~ok & ok_proc}
        if "dac" in self.weights:
            q = self.targets(s, label, batch.parent_id[ref], step)
            m, e = self.dac_margin, q["eligible"]
            penalty = margin_penalty(s_proc, label, e, q["target"], tau)
            paired = margin_penalty(s_proc, label, e, q["own"], tau)
            columns |= {"target": q["target"], "penalty": penalty, "target_change": (q["target"] - q["own"]).abs()}
            shares |= {"eligible": e, "active": penalty > 0, "capped": e & (d >= m), "between_0_and_cap": (d > 0) & (d < m),
                       "target_differs_from_own": e & (q["target"] != q["own"]), "loss_differs_from_own": penalty != paired}
        groups = {"bonafide": label == 0, "spoof": label == 1}
        row = {}
        for name, mask in groups.items():
            if not bool(mask.any()):
                continue
            row[name] = {"n": int(mask.sum()), **{k: float(v[mask].mean()) for k, v in columns.items()},
                         **{k: float(v[mask].float().mean()) for k, v in shares.items()},
                         "margin_original_median": float(d[mask].median()), "margin_processed_median": float(d_proc[mask].median()),
                         "logit_original_std": float(s[mask].std(correction=0)), "logit_processed_std": float(s_proc[mask].std(correction=0))}
        if "dac" in self.weights:
            row["eligible"] = int(e.sum())
            if self.dac_target == "shuffled":
                moved = int(e.sum()) - q["kept"]
                row |= {"shuffled": moved, "self_matches": q["kept"],
                        # every reference margin at the cap (or equal): shuffling changed nothing in this batch
                        "shuffle_uninformative": not bool((e & (q["target"] != q["own"])).any())}
        return row

    def __call__(self, out, batch, step: tuple[int, int] | None = None) -> ObjectiveResult:
        """`out` is a ModelOutput; `batch` provides label, view, parent_id and family_index. `step` = (0-based update,
        micro-batch) enters only the shuffled reference margins of preset DACL."""
        with torch.autocast(device_type=out.z_a.device.type, enabled=False):
            z_a = out.z_a.float()
            raw = {"cls": F.binary_cross_entropy_with_logits(out.spoof_logit.float(), batch.label.float())}
            counts = {"views": int(z_a.shape[0]), "parents": int(torch.unique(batch.parent_id).numel())}
            monitors = {}
            if {"var", "cov", "orth"} & set(self.weights):
                masks = group_masks(batch.label, batch.view)
                counts |= {f"n_source{c}_view{v}": int(m.sum()) for (c, v), m in zip(GROUPS, masks)}
            if "inv" in self.weights:
                if self.preset in ("INV", "DACL"):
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
            if self.preset == "DACL" and set(PAIRED_TERMS) & set(self.weights):
                raw |= self._paired(out, batch, step)
            bad = [k for k, v in raw.items() if not bool(torch.isfinite(v))]
            if bad:
                raise ObjectiveError(f"non-finite loss component(s): {bad}")
            weighted = {k: self.weights[k] * v for k, v in raw.items()}
            total = torch.stack(list(weighted.values())).sum()
        return ObjectiveResult(total, raw, weighted, counts, monitors)
