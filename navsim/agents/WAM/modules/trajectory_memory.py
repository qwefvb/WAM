"""Recurrent planning tokens that read predicted scene tokens."""

import torch
from torch import nn

from ..config import WAMConfig


class TrajectoryMemory(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.initial = nn.Parameter(torch.randn(1, config.memory_registers, dim) * 0.02)
        self.query_norm = nn.LayerNorm(dim)
        self.scene_norm = nn.LayerNorm(dim)
        self.read_scene = nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
        self.output_norm = nn.LayerNorm(dim)

    def initialize(self, batch_size: int) -> torch.Tensor:
        return self.initial.expand(batch_size, -1, -1)

    def forward(self, memory: torch.Tensor, predicted_scene: torch.Tensor) -> torch.Tensor:
        scene = self.scene_norm(predicted_scene)
        update, _ = self.read_scene(self.query_norm(memory), scene, scene, need_weights=False)
        return self.output_norm(memory + update)
