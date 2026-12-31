"""SPLIT model: shared frontend + backend, authenticity head + spoof classifier, optional processing branch."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .backends import BACKENDS
from .config import Config, ConfigError, component_config
from .folds import Fold
from .frontends import FRONTENDS, FrameFeatures
from .heads import ProjectionHead, SourceAdversary
from .objective import uses_processing_branch, uses_source_adversary
from .schedule import stable_hash


@dataclass
class ModelOutput:
    h: torch.Tensor                          # [N, H]
    z_a: torch.Tensor                        # [N, d_a]
    spoof_logit: torch.Tensor                # [N]; higher = more spoof-like
    z_p: torch.Tensor | None = None          # [N, d_p]
    proc_logits: torch.Tensor | None = None  # [N, K]
    adv_logit: torch.Tensor | None = None    # [N]; bona fide / spoof from z_p behind gradient reversal (training only)


def pooled_statistics(feats: FrameFeatures) -> torch.Tensor:
    """[N, 2D]: mean and standard deviation over the valid frames of the tapped hidden state."""
    x = feats.tap.float()                    # sums over ~200 frames lose too much in bfloat16
    m = feats.mask().unsqueeze(-1).to(x.dtype)
    n = m.sum(1)
    mean = (x * m).sum(1) / n
    var = ((x - mean.unsqueeze(1)).square() * m).sum(1) / n
    return torch.cat([mean, torch.sqrt(var + 1e-6)], 1)


class SplitModel(nn.Module):
    def __init__(self, cfg: Config, architecture: dict | None = None):
        super().__init__()
        m = cfg.model
        front_cfg = component_config(FRONTENDS, m.frontend, "model.frontend")
        back_cfg = component_config(BACKENDS, m.backend, "model.backend")

        def seeded(name, make):
            """Each component gets its own seed, so adding a branch never changes the others' init."""
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(stable_hash("init", cfg.run.seed, name) % 2**63)
                return make()

        self.frontend = seeded("frontend", lambda: FRONTENDS[front_cfg.name][1](front_cfg, architecture))
        self.backend = seeded("backend", lambda: BACKENDS[back_cfg.name][1](back_cfg, self.frontend.output_dim))
        h = self.backend.output_dim
        self.head_a = seeded("head_a", lambda: ProjectionHead(h, m.heads.dim_a, m.heads.depth))
        self.spoof_classifier = seeded("spoof_classifier", lambda: nn.Linear(m.heads.dim_a, 1))
        self.head_p = self.proc_classifier = self.source_adversary = None
        self.proc_stop_gradient, self.proc_layer = m.heads.proc_stop_gradient, m.heads.proc_layer
        if uses_processing_branch(cfg.objective.preset):
            n_classes = len(Fold(cfg.processing.held_out, tuple(cfg.processing.omit)).class_map)
            source = h
            if self.proc_layer is not None:
                if not self.frontend.is_ssl or not 0 <= self.proc_layer <= self.frontend.n_layers:
                    raise ConfigError("model.heads.proc_layer must be a hidden state of an ssl frontend (0 = first)")
                source = 2 * self.frontend.output_dim
            self.head_p = seeded("head_p", lambda: ProjectionHead(source, m.heads.dim_p, m.heads.proc_depth or m.heads.depth))
            self.proc_classifier = seeded("proc_classifier", lambda: nn.Linear(m.heads.dim_p, n_classes))
        if uses_source_adversary(cfg.objective.preset):
            self.source_adversary = seeded("source_adversary", lambda: SourceAdversary(m.heads.dim_p, m.heads.adv_hidden))

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor, processing: bool = False,
                trace: dict | None = None, grl_alpha: float | None = None) -> ModelOutput:
        """`processing=False` (inference) never executes the processing branch. The source adversary runs only when
        `grl_alpha` is given, that is in training."""
        tapped = processing and self.proc_layer is not None
        feats = self.frontend(wave, lengths, tap=self.proc_layer) if tapped else self.frontend(wave, lengths)
        if trace is not None:
            trace["waveform [N,L]"] = list(wave.shape)
            trace["frame features [N,T,D]"] = list(feats.x.shape)
        h = self.backend(feats, trace)
        z_a = self.head_a(h)
        out = ModelOutput(h=h, z_a=z_a, spoof_logit=self.spoof_classifier(z_a).squeeze(-1))
        if processing:
            if self.head_p is None:
                raise RuntimeError("this preset has no processing branch")
            source = pooled_statistics(feats) if tapped else h
            out.z_p = self.head_p(source.detach() if self.proc_stop_gradient else source)
            out.proc_logits = self.proc_classifier(out.z_p)
        if grl_alpha is not None:
            if self.source_adversary is None or out.z_p is None:
                raise RuntimeError("grl_alpha needs a source adversary and processing=True")
            out.adv_logit = self.source_adversary(out.z_p, grl_alpha)
        if trace is not None:
            for name in ("z_a", "spoof_logit", "z_p", "proc_logits"):
                if getattr(out, name) is not None:
                    trace[name] = list(getattr(out, name).shape)
        return out

    def parameter_counts(self) -> dict[str, dict[str, int]]:
        def count(ps):
            ps = list(ps)
            return {"total": sum(p.numel() for p in ps), "trainable": sum(p.numel() for p in ps if p.requires_grad)}
        out = {name: count(child.parameters()) for name, child in self.named_children()}
        out["all"] = count(self.parameters())
        return out
