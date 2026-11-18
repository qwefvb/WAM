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
    """DINO-feature-conditioned FPN decoder for front-camera depth.

    The scene tokens provide the action-conditioned future state. Front-camera
    DINO maps from early, middle and late transformer blocks are fused at the
    first three decoder resolutions, preserving local image structure without
    introducing a second visual backbone.
    """

    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.query_hw = config.depth_query_hw
        self.output_hw = config.depth_output_hw
        self.hidden_dim = config.hidden_dim
        self.fpn_dim = config.depth_fpn_dim
        self.feature_blocks = config.depth_feature_blocks
        self.coord_proj = nn.Sequential(
            nn.Linear(4, config.hidden_dim), nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.query_bias = nn.Parameter(torch.randn(
            1, self.query_hw[0] * self.query_hw[1], config.hidden_dim
        ) * 0.02)
        self.attn = nn.MultiheadAttention(config.hidden_dim, config.num_heads,
                                          batch_first=True)
        self.query_norm = nn.LayerNorm(config.hidden_dim)
        self.token_norm = nn.LayerNorm(config.hidden_dim)
        self.feature_conv = nn.Sequential(
            nn.Conv2d(config.hidden_dim, self.fpn_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1), nn.GELU(),
        )
        self.feature_projections = nn.ModuleList(
            nn.Conv2d(config.hidden_dim, self.fpn_dim, 1)
            for _ in self.feature_blocks
        )
        stage_hws = []
        current = self.query_hw
        while current[0] < self.output_hw[0] or current[1] < self.output_hw[1]:
            next_hw = (min(current[0] * 2, self.output_hw[0]),
                       min(current[1] * 2, self.output_hw[1]))
            if next_hw == current:
                raise ValueError("depth output must be larger than depth query grid")
            stage_hws.append(next_hw)
            current = next_hw
        self.stage_hws = tuple(stage_hws)
        self.refinement = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1,
                          groups=self.fpn_dim, bias=False),
                nn.GELU(),
                nn.Conv2d(self.fpn_dim, self.fpn_dim, 1),
                nn.GELU(),
            ) for _ in self.stage_hws
        )
        self.output = nn.Sequential(
            nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1,
                      groups=self.fpn_dim, bias=False),
            nn.GELU(),
            nn.Conv2d(self.fpn_dim, 1, 1),
        )

    def forward(self, tokens: torch.Tensor,
                intrinsics: torch.Tensor | None = None,
                depth_features: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        """Return positive depth [B,1,H,W]; intrinsics use output-pixel units."""
        b = tokens.shape[0]
        h, w = self.query_hw
        device, dtype = tokens.device, tokens.dtype
        yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                                torch.arange(w, device=device, dtype=dtype), indexing="ij")
        u = (xx + 0.5) * self.output_hw[1] / w
        v = (yy + 0.5) * self.output_hw[0] / h
        if intrinsics is None:
            rx = (u / self.output_hw[1] - 0.5) * 2
            ry = (v / self.output_hw[0] - 0.5) * 2
            rx, ry = rx.expand(b, -1, -1), ry.expand(b, -1, -1)
        else:
            if intrinsics.shape != (b, 3, 3):
                raise ValueError("intrinsics must have shape [B,3,3] in depth-output pixel units")
            k = intrinsics.to(dtype=dtype)
            rx = (u[None] - k[:, 0, 2, None, None]) / k[:, 0, 0, None, None].clamp_min(1e-6)
            ry = (v[None] - k[:, 1, 2, None, None]) / k[:, 1, 1, None, None].clamp_min(1e-6)
        coords = torch.stack((
            (u / self.output_hw[1] * 2 - 1).expand(b, -1, -1),
            (v / self.output_hw[0] * 2 - 1).expand(b, -1, -1),
            rx, ry,
        ), dim=-1).reshape(b, h * w, 4)
        queries = self.coord_proj(coords) + self.query_bias
        queries = queries + self.attn(
            self.query_norm(queries), self.token_norm(tokens), self.token_norm(tokens),
            need_weights=False,
        )[0]
        features = self.feature_conv(queries.transpose(1, 2).reshape(b, self.hidden_dim, h, w))

        if depth_features is not None:
            if len(depth_features) != len(self.feature_projections):
                raise ValueError("depth_features must match configured depth_feature_blocks")
            projected = []
            for feature, projection in zip(depth_features, self.feature_projections):
                if feature.ndim != 4 or feature.shape[:2] != (b, self.hidden_dim):
                    raise ValueError("each depth feature must be [B,hidden_dim,H,W]")
                projected.append(projection(feature.to(dtype=features.dtype)))
            # Blocks are supplied early-to-late; begin with the most semantic
            # map and inject increasingly local maps during upsampling.
            fpn_maps = list(reversed(projected))
            features = features + F.interpolate(
                fpn_maps[0], size=self.query_hw, mode="bilinear", align_corners=False
            )
        else:
            fpn_maps = []

        for index, (stage_hw, refinement) in enumerate(zip(self.stage_hws, self.refinement)):
            features = F.interpolate(features, size=stage_hw, mode="bilinear", align_corners=False)
            if index + 1 < len(fpn_maps):
                features = features + F.interpolate(
                    fpn_maps[index + 1], size=stage_hw,
                    mode="bilinear", align_corners=False,
                )
            features = refinement(features)
        if features.shape[-2:] != self.output_hw:
            features = F.interpolate(features, size=self.output_hw,
                                     mode="bilinear", align_corners=False)
        features = self.output[1](self.output[0](features))
        # Keep the expensive FPN in mixed precision, but do the final
        # single-channel readout and positive-depth transform in FP32.
        # Casting AFTER the convolution would not recover FP16 overflow.
        with torch.autocast(device_type=features.device.type, enabled=False):
            readout = self.output[-1]
            logits = F.conv2d(
                features.float(), readout.weight.float(),
                None if readout.bias is None else readout.bias.float(),
                stride=readout.stride, padding=readout.padding,
                dilation=readout.dilation, groups=readout.groups,
            )
            return F.softplus(logits) + 1e-3


class BEVHead(nn.Module):
    """BEV FPN with optional calibrated front-camera DINO feature fusion."""

    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.extent = config.bev_extent_m
        self.query_hw, self.output_hw = config.bev_query_hw, config.bev_output_hw
        self.hidden_dim, self.fpn_dim = config.hidden_dim, config.bev_fpn_dim
        self.image_hw = (config.image_size[1], config.image_size[0])
        self.heights = config.bev_projection_heights_m
        self.coord_proj = nn.Sequential(nn.Linear(2, self.hidden_dim), nn.GELU(),
                                        nn.Linear(self.hidden_dim, self.hidden_dim))
        self.query_bias = nn.Parameter(torch.randn(
            1, self.query_hw[0] * self.query_hw[1], self.hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(self.hidden_dim, config.num_heads, batch_first=True)
        self.query_norm, self.token_norm = nn.LayerNorm(self.hidden_dim), nn.LayerNorm(self.hidden_dim)
        self.feature_conv = nn.Sequential(nn.Conv2d(self.hidden_dim, self.fpn_dim, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1), nn.GELU())
        self.feature_projections = nn.ModuleList(
            nn.Conv2d(self.hidden_dim, self.fpn_dim, 1) for _ in config.bev_feature_blocks)
        stage_hws, current = [], self.query_hw
        while current[0] < self.output_hw[0] or current[1] < self.output_hw[1]:
            current = (min(current[0] * 2, self.output_hw[0]),
                       min(current[1] * 2, self.output_hw[1]))
            stage_hws.append(current)
        self.stage_hws = tuple(stage_hws)
        self.refinement = nn.ModuleList(nn.Sequential(
            nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1, groups=self.fpn_dim, bias=False), nn.GELU(),
            nn.Conv2d(self.fpn_dim, self.fpn_dim, 1), nn.GELU(),
        ) for _ in self.stage_hws)
        self.output = nn.Conv2d(self.fpn_dim, config.bev_classes, 1)

    def _coords(self, batch: int, hw: tuple[int, int], device: torch.device,
                dtype: torch.dtype) -> torch.Tensor:
        h, w = hw
        xmin, xmax, ymin, ymax = self.extent
        x = xmin + (torch.arange(h, device=device, dtype=dtype) + .5) * (xmax - xmin) / h
        y = ymin + (torch.arange(w, device=device, dtype=dtype) + .5) * (ymax - ymin) / w
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        return torch.stack((xx, yy), -1).reshape(1, h * w, 2).expand(batch, -1, -1)

    def _project_front(self, feature: torch.Tensor, intrinsics: torch.Tensor,
                       camera_to_ego: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """Sample a front-camera feature map at multi-height ego-BEV points."""
        b, _, _, _ = feature.shape
        # Keep camera geometry in FP32.  BEV cells behind the camera have a
        # non-positive projected depth; doing the division in FP16 can turn
        # their temporary pixel coordinates into +/-Inf before they are
        # masked out below.
        geometry_dtype = torch.float32
        coords = self._coords(b, hw, feature.device, geometry_dtype).reshape(b, *hw, 2)
        heights = torch.as_tensor(self.heights, device=feature.device, dtype=geometry_dtype)
        points = torch.cat((coords[..., None, :].expand(-1, -1, -1, len(heights), -1),
                            heights.view(1, 1, 1, -1, 1).expand(b, *hw, -1, -1),
                            torch.ones((b, *hw, len(heights), 1), device=feature.device, dtype=geometry_dtype)), -1)
        ego_to_camera = torch.linalg.inv(camera_to_ego.float())
        camera = torch.einsum("bij,bhwmj->bhwmi", ego_to_camera, points)
        pixels = torch.einsum("bij,bhwmj->bhwmi", intrinsics.float(), camera[..., :3])
        depth = pixels[..., 2]
        safe_depth = torch.where(depth > 1e-6, depth, torch.ones_like(depth))
        uv = pixels[..., :2] / safe_depth[..., None]
        image_h, image_w = self.image_hw
        valid = (torch.isfinite(depth) & torch.isfinite(uv).all(dim=-1) &
                 (depth > 1e-6) & (uv[..., 0] >= 0) & (uv[..., 0] < image_w) &
                 (uv[..., 1] >= 0) & (uv[..., 1] < image_h))
        grid = torch.stack(((uv[..., 0] + .5) / image_w * 2 - 1,
                            (uv[..., 1] + .5) / image_h * 2 - 1), -1)
        # grid_sample sees the grid before the validity mask is applied to its
        # output.  Give invalid points a finite, out-of-image coordinate so
        # they cannot feed Inf/NaN into a CUDA sampling kernel.
        grid = torch.where(valid[..., None], grid, torch.full_like(grid, 2.0))
        grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
        sampled = F.grid_sample(feature, grid.to(dtype=feature.dtype).reshape(b, hw[0], hw[1] * len(heights), 2),
                                mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled.reshape(b, self.fpn_dim, hw[0], hw[1], len(heights))
        valid = valid[:, None].to(sampled.dtype)
        return (sampled * valid).sum(-1) / valid.sum(-1).clamp_min(1)

    def forward(self, tokens: torch.Tensor, front_features: tuple[torch.Tensor, ...] | None = None,
                front_intrinsics: torch.Tensor | None = None,
                front_camera_to_ego: torch.Tensor | None = None) -> torch.Tensor:
        b = tokens.shape[0]
        coords = self._coords(b, self.query_hw, tokens.device, tokens.dtype)
        queries = self.coord_proj(coords) + self.query_bias
        queries = queries + self.attn(self.query_norm(queries), self.token_norm(tokens),
                                      self.token_norm(tokens), need_weights=False)[0]
        features = self.feature_conv(queries.transpose(1, 2).reshape(b, self.hidden_dim, *self.query_hw))
        if front_features is not None or front_intrinsics is not None or front_camera_to_ego is not None:
            if (front_features is None or front_intrinsics is None or front_camera_to_ego is None or
                    len(front_features) != len(self.feature_projections) or
                    front_intrinsics.shape != (b, 3, 3) or front_camera_to_ego.shape != (b, 4, 4)):
                raise ValueError("calibrated BEV fusion needs front features, [B,3,3] intrinsics, and [B,4,4] camera_to_ego")
            maps = list(reversed([projection(feature.to(features.dtype))
                                  for feature, projection in zip(front_features, self.feature_projections)]))
            features = features + self._project_front(maps[0], front_intrinsics, front_camera_to_ego, self.query_hw)
        else:
            maps = []
        for index, (hw, refine) in enumerate(zip(self.stage_hws, self.refinement)):
            features = F.interpolate(features, size=hw, mode="bilinear", align_corners=False)
            if index + 1 < len(maps):
                features = features + self._project_front(maps[index + 1], front_intrinsics, front_camera_to_ego, hw)
            features = refine(features)
        return self.output(features)
