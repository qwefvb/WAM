"""DrivoR-style criterion heads over trajectories and observed scene registers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import WAMConfig


SCORE_KEYS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "driving_direction_compliance",
    "comfort",
)


class CandidateScorer(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        dim = config.hidden_dim
        self.num_scene_tokens = config.num_scene_tokens
        self.hidden_dim = dim
        self.weights = {
            "noc": config.noc, "dac": config.dac, "ddc": config.ddc,
            "ttc": config.ttc, "ep": config.ep, "comfort": config.comfort,
        }
        self.trajectory_proj = nn.Sequential(
            nn.Linear(config.num_steps * 4, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.scene_attention = nn.MultiheadAttention(
            dim, config.num_heads, batch_first=True
        )
        self.query_norm = nn.LayerNorm(dim)
        self.scene_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        # The six criterion heads and their aggregation mirror DrivoR.
        self.pred_score = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, config.score_ffn_dim),
                nn.ReLU(),
                nn.Linear(config.score_ffn_dim, 1),
            )
            for name in SCORE_KEYS
        })

    @staticmethod
    def aggregate(logits: dict[str, torch.Tensor],
                  weights: dict[str, float]) -> torch.Tensor:
        additive = (
            weights["ttc"] * logits["time_to_collision_within_bound"].sigmoid()
            + weights["ep"] * logits["ego_progress"].sigmoid()
            + weights["comfort"] * logits["comfort"].sigmoid()
        )
        return (
            weights["noc"] * F.logsigmoid(logits["no_at_fault_collisions"])
            + weights["dac"] * F.logsigmoid(logits["drivable_area_compliance"])
            + weights["ddc"] * F.logsigmoid(logits["driving_direction_compliance"])
            + additive.clamp_min(1e-6).log()
        )

    def forward(self, trajectory: torch.Tensor,
                scene: torch.Tensor
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return composite score [B,N] and six criterion logits [B,N]."""
        if trajectory.ndim != 4 or trajectory.shape[-1] != 3:
            raise ValueError("trajectory must be [B,N,K,3]")
        batch, candidates, steps, _ = trajectory.shape
        if scene.shape != (batch, self.num_scene_tokens, self.hidden_dim):
            raise ValueError("scene must be [B,num_scene_tokens,D]")
        trajectory = trajectory.detach()
        motion = torch.cat((
            trajectory[..., :2],
            trajectory[..., 2:3].sin(),
            trajectory[..., 2:3].cos(),
        ), dim=-1).reshape(batch * candidates, steps * 4)
        query = self.trajectory_proj(motion)[:, None]
        scene = scene[:, None].expand(batch, candidates, *scene.shape[1:])
        scene = scene.reshape(batch * candidates, *scene.shape[2:])
        scene = self.scene_norm(scene)
        attended = self.scene_attention(
            self.query_norm(query), scene, scene, need_weights=False
        )[0]
        feature = self.output_norm(query + attended).squeeze(1)
        logits = {
            name: head(feature).reshape(batch, candidates)
            for name, head in self.pred_score.items()
        }
        return self.aggregate(logits, self.weights), logits
