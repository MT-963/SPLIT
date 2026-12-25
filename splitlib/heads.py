"""Projection heads. Both heads read the whole utterance embedding h; h is never sliced."""
from __future__ import annotations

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
