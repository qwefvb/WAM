"""Fixed-size memory anchored to the observed current scene."""

from __future__ import annotations

import torch
from torch import nn

from ..config import WAMConfig


class MemoryRegister(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.initial = nn.Parameter(torch.randn(1, config.memory_registers, dim) * 0.02)
        self.type_embed = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.readers = nn.ModuleList(
            nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
            for _ in range(config.memory_layers)
        )
        self.query_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in self.readers)
        self.context_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in self.readers)
        self.gates = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in self.readers)
        self.output_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in self.readers)
        self.ffns = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
            for _ in self.readers
        )

    def initialize(self, scene: torch.Tensor,
                   history_scenes: torch.Tensor | None = None,
                   history_actions: torch.Tensor | None = None) -> torch.Tensor:
        memory = self.initial.expand(scene.shape[0], -1, -1)
        # Compress observed history here. Future updates keep ``previous`` at T.
        context_parts = [scene + self.type_embed[1]]
        if history_scenes is not None:
            context_parts.append(history_scenes.flatten(1, 2) + self.type_embed[2])
        if history_actions is not None:
            context_parts.append(history_actions + self.type_embed[3])
        context = torch.cat(context_parts, dim=1)
        update = self.readers[0](self.query_norms[0](memory),
                                 context, context, need_weights=False)[0]
        return self.output_norms[0](memory + update)

    def forward(self, memory: torch.Tensor, previous: torch.Tensor,
                successor: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        if action_token.ndim == 2:
            action_token = action_token[:, None]
        context = torch.cat((memory + self.type_embed[0],
                             previous + self.type_embed[1],
                             successor + self.type_embed[2],
                             action_token[:, :1] + self.type_embed[3]), dim=1)
        for reader, qnorm, kvnorm, gate_layer, onorm, ffn in zip(
            self.readers, self.query_norms, self.context_norms,
            self.gates, self.output_norms, self.ffns
        ):
            normalized = kvnorm(context)
            update = reader(qnorm(memory), normalized, normalized, need_weights=False)[0]
            gate = torch.sigmoid(gate_layer(torch.cat((memory, update), dim=-1)))
            memory = onorm(memory + gate * update)
            memory = memory + ffn(memory)
        return memory
