"""Planning-only residual adapters for pretrained scene and memory tokens."""

import torch
from torch import nn


class PlanningAdapter(nn.Module):
    """Adapt token features without changing their initial representation."""

    def __init__(self, dim: int, bottleneck_dim: int, scale: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, dim)
        self.scale = scale
        # Old world/joint checkpoints have no adapters. Identity initialization
        # preserves their forward values while the output projection learns.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.up(torch.nn.functional.gelu(self.down(self.norm(tokens))))
        return tokens + self.scale * residual
