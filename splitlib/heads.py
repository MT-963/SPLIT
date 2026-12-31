"""Projection heads, and the source adversary of preset E-ADV. Both heads read the whole utterance embedding h; h is
never sliced."""
from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Sequential):
    """LayerNorm(H) -> [Linear(H,H) -> GELU] x (depth-1) -> Linear(H, output_dim). No unit-length output."""

    def __init__(self, input_dim: int, output_dim: int, depth: int = 1):
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        for _ in range(depth - 1):
            layers += [nn.Linear(input_dim, input_dim), nn.GELU()]
        layers.append(nn.Linear(input_dim, output_dim))
        super().__init__(*layers)
        self.output_dim = output_dim


class GradientReversal(torch.autograd.Function):
    """Identity forward; the gradient is multiplied by -alpha on the way back."""

    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class SourceAdversary(nn.Sequential):
    """Linear(d_p, hidden) -> ReLU -> Linear(hidden, 1): bona fide / spoof from z_p, in float32."""

    def __init__(self, input_dim: int, hidden: int):
        super().__init__(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, z_p: torch.Tensor, alpha: float) -> torch.Tensor:
        with torch.autocast(device_type=z_p.device.type, enabled=False):
            return super().forward(GradientReversal.apply(z_p.float(), alpha)).squeeze(-1)
