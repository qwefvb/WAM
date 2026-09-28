"""Grid-query decoders for future front-camera depth and current-frame BEV."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import WAMConfig


class _UpsampleRefinement(nn.Module):
    """Progressively upsample compact spatial features with inexpensive filtering."""

    def __init__(self, channels: int, input_hw: tuple[int, int],
                 output_hw: tuple[int, int], output_channels: int) -> None:
        super().__init__()
        current_h, current_w = input_hw
        stages = []
        while current_h * 2 <= output_hw[0] and current_w * 2 <= output_hw[1]:
            stages.append(nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels,
                          bias=False),
                nn.GELU(),
                nn.Conv2d(channels, channels, 1),
                nn.GELU(),
            ))
            current_h *= 2
            current_w *= 2
        self.stages = nn.ModuleList(stages)
        self.output_hw = output_hw
        self.output = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels,
                      bias=False),
            nn.GELU(),
            nn.Conv2d(channels, output_channels, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            features = F.interpolate(features, scale_factor=2, mode="bilinear",
                                     align_corners=False)
            features = stage(features)
        if features.shape[-2:] != self.output_hw:
            features = F.interpolate(features, size=self.output_hw, mode="bilinear",
                                     align_corners=False)
        return self.output(features)


class _SpatialHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, heads: int,
                 query_hw: tuple[int, int], output_hw: tuple[int, int],
                 output_channels: int) -> None:
        super().__init__()
        self.query_hw = query_hw
        self.output_hw = output_hw
        self.coord_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.query_bias = nn.Parameter(torch.randn(1, query_hw[0] * query_hw[1], hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.token_norm = nn.LayerNorm(hidden_dim)
        upsample_dim = max(1, min(64, hidden_dim // 2))
        self.feature_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden_dim, upsample_dim, 3, padding=1), nn.GELU(),
        )
        self.upsample = _UpsampleRefinement(upsample_dim, query_hw, output_hw,
                                             output_channels)

    def forward(self, tokens: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, _, d = tokens.shape
        queries = self.coord_proj(coords) + self.query_bias
        queries = queries + self.attn(self.query_norm(queries),
                                     self.token_norm(tokens), self.token_norm(tokens),
                                     need_weights=False)[0]
        h, w = self.query_hw
        features = self.feature_conv(queries.transpose(1, 2).reshape(b, d, h, w))
        return self.upsample(features)


class DepthHead(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.decoder = _SpatialHead(4, config.hidden_dim, config.num_heads,
                                    config.depth_query_hw, config.depth_output_hw, 1)

    def forward(self, tokens: torch.Tensor,
                intrinsics: torch.Tensor | None = None) -> torch.Tensor:
        """Return positive depth [B,1,H,W]; intrinsics use output-pixel units."""
        b = tokens.shape[0]
        h, w = self.decoder.query_hw
        device, dtype = tokens.device, tokens.dtype
        yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                                torch.arange(w, device=device, dtype=dtype), indexing="ij")
        u = (xx + 0.5) * self.decoder.output_hw[1] / w
        v = (yy + 0.5) * self.decoder.output_hw[0] / h
        if intrinsics is None:
            rx = (u / self.decoder.output_hw[1] - 0.5) * 2
            ry = (v / self.decoder.output_hw[0] - 0.5) * 2
            rx, ry = rx.expand(b, -1, -1), ry.expand(b, -1, -1)
        else:
            if intrinsics.shape != (b, 3, 3):
                raise ValueError("intrinsics must have shape [B,3,3] in depth-output pixel units")
            k = intrinsics.to(dtype=dtype)
            rx = (u[None] - k[:, 0, 2, None, None]) / k[:, 0, 0, None, None].clamp_min(1e-6)
            ry = (v[None] - k[:, 1, 2, None, None]) / k[:, 1, 1, None, None].clamp_min(1e-6)
        coords = torch.stack((
            (u / self.decoder.output_hw[1] * 2 - 1).expand(b, -1, -1),
            (v / self.decoder.output_hw[0] * 2 - 1).expand(b, -1, -1),
            rx, ry,
        ), dim=-1).reshape(b, h * w, 4)
        return F.softplus(self.decoder(tokens, coords)) + 1e-3


class BEVHead(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.extent = config.bev_extent_m
        self.decoder = _SpatialHead(2, config.hidden_dim, config.num_heads,
                                    config.bev_query_hw, config.bev_output_hw,
                                    config.bev_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        h, w = self.decoder.query_hw
        xmin, xmax, ymin, ymax = self.extent
        x = xmin + (torch.arange(h, device=tokens.device, dtype=tokens.dtype) + 0.5) * (xmax - xmin) / h
        y = ymin + (torch.arange(w, device=tokens.device, dtype=tokens.dtype) + 0.5) * (ymax - ymin) / w
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        coords = torch.stack((xx, yy), dim=-1).reshape(1, h * w, 2).expand(b, -1, -1)
        return self.decoder(tokens, coords)
