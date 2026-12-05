"""Candidate trajectory queries that read imagined memory."""

from __future__ import annotations

import torch
from torch import nn

from ..config import WAMConfig


class TrajectoryDecoder(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.num_steps = config.num_steps
        self.num_candidates = config.num_candidates
        self.ego_proj = nn.Linear(config.ego_dim, dim)
        self.waypoint_queries = nn.Parameter(
            torch.randn(1, 1, config.num_steps, dim) * 0.02
        )
        self.candidate_queries = nn.Parameter(
            torch.randn(1, config.num_candidates, 1, dim) * 0.02
        )
        self.init_attn = nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
        self.memory_attn = nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
        self.init_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim, config.num_heads, 4 * dim,
                batch_first=True, norm_first=True,
            )
            for _ in range(config.trajectory_layers)
        )
        self.initial_head = nn.Linear(dim, 3)
        self.refine_head = nn.Linear(dim, 3)
        if not config.pdms_score:
            self.score_head = nn.Sequential(
                nn.Linear(dim, config.score_ffn_dim), nn.ReLU(),
                nn.Linear(config.score_ffn_dim, 1),
            )
        nn.init.normal_(self.refine_head.weight, std=1e-3)
        nn.init.zeros_(self.refine_head.bias)

    def initialize(self, scene: torch.Tensor, ego_status: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce [B,N,K,3] plans and [B,N,K,D] candidate queries."""
        if ego_status.ndim != 2 or ego_status.shape[0] != scene.shape[0]:
            raise ValueError("ego_status must have shape [B,ego_dim]")
        batch, slots, dim = scene.shape
        n = self.num_candidates
        queries = (
            self.waypoint_queries + self.candidate_queries
            + self.ego_proj(ego_status)[:, None, None]
        ).expand(batch, -1, -1, -1).reshape(batch * n, self.num_steps, dim)
        expanded_scene = scene[:, None].expand(batch, n, slots, dim)
        expanded_scene = expanded_scene.reshape(batch * n, slots, dim)
        queries = queries + self.init_attn(
            self.init_norm(queries), expanded_scene, expanded_scene,
            need_weights=False,
        )[0]
        for block in self.blocks:
            queries = block(queries)
        return (
            self.initial_head(queries).reshape(batch, n, self.num_steps, 3),
            queries.reshape(batch, n, self.num_steps, dim),
        )

    def interact(self, queries: torch.Tensor, memory: torch.Tensor,
                 step: int) -> torch.Tensor:
        """Both tensors have their candidate axis folded into the batch."""
        if not 0 <= step < self.num_steps:
            raise ValueError("step outside configured trajectory horizon")
        update = self.memory_attn(
            self.memory_norm(queries), memory, memory, need_weights=False,
        )[0]
        queries = queries + update
        for block in self.blocks:
            queries = block(queries)
        return queries

    def refine(self, queries: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
        return initial + self.refine_head(queries)
