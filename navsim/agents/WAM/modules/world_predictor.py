"""Predict future scene registers from the observed scene and evolving memory."""

import torch
from torch import nn

from ..config import WAMConfig


class _PredictorBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_kv_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.self_norm(queries)
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]
        queries = queries + self.cross_attn(
            self.cross_norm(queries), self.cross_kv_norm(context),
            self.cross_kv_norm(context), need_weights=False
        )[0]
        return queries + self.ffn(self.ffn_norm(queries))


class WorldPredictor(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.num_tokens = config.num_scene_tokens
        self.slot_embed = nn.Parameter(torch.randn(1, self.num_tokens, dim) * 0.02)
        self.step_embed = nn.Embedding(config.num_steps, dim)
        self.action_affine = nn.Linear(dim, 2 * dim)
        self.blocks = nn.ModuleList(
            _PredictorBlock(dim, config.num_heads) for _ in range(config.predictor_layers)
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, observed_scene: torch.Tensor, memory: torch.Tensor,
                action_token: torch.Tensor, step: int) -> torch.Tensor:
        if not 0 <= step < self.step_embed.num_embeddings:
            raise ValueError("step outside configured rollout horizon")
        if observed_scene.ndim != 3 or observed_scene.shape[1] != self.num_tokens:
            raise ValueError("observed_scene must have shape [B, num_scene_tokens, D]")
        if action_token.ndim == 2:
            action_token = action_token[:, None]
        action = action_token[:, :1]
        step_token = self.step_embed.weight[step].view(1, 1, -1)
        scale, shift = self.action_affine(action).chunk(2, dim=-1)
        queries = observed_scene + self.slot_embed + step_token
        queries = queries * (1 + 0.1 * torch.tanh(scale)) + shift
        context = torch.cat((memory, action + step_token), dim=1)
        for block in self.blocks:
            queries = block(queries, context)
        return self.out_norm(queries)
