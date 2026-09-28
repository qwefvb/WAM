"""Convert trajectories in the current ego frame into local, causal actions."""

import torch
from torch import nn


class ActionEncoder(nn.Module):
    def __init__(self, hidden_dim: int, step_seconds: float) -> None:
        super().__init__()
        self.step_seconds = step_seconds
        self.net = nn.Sequential(nn.Linear(5, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

    @staticmethod
    def from_trajectory(trajectory: torch.Tensor, step_seconds: float) -> torch.Tensor:
        """[B,K,3] absolute (x,y,yaw) -> [B,K,5] local actions."""
        if trajectory.ndim != 3 or trajectory.shape[-1] != 3:
            raise ValueError("trajectory must have shape [B, K, 3]")
        origin = torch.zeros_like(trajectory[:, :1])
        previous = torch.cat((origin, trajectory[:, :-1]), dim=1)
        delta = trajectory[..., :2] - previous[..., :2]
        yaw = previous[..., 2]
        c, s = yaw.cos(), yaw.sin()
        dx = c * delta[..., 0] + s * delta[..., 1]
        dy = -s * delta[..., 0] + c * delta[..., 1]
        dyaw = trajectory[..., 2] - yaw
        dt = torch.ones_like(dx) * step_seconds
        return torch.stack((dx, dy, dyaw.sin(), dyaw.cos(), dt), dim=-1)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != 5:
            raise ValueError("actions must end in [dx,dy,sin(dyaw),cos(dyaw),dt]")
        return self.net(actions)
