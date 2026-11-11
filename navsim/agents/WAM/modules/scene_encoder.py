"""Extract the *output* of DrivoR's learned scene registers per frame."""

from __future__ import annotations

import torch
from torch import nn
from omegaconf import OmegaConf

from ..config import WAMConfig


class SceneEncoder(nn.Module):
    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.config = config
        # Import lazily so world dynamics can be tested without timm/checkpoints.
        from navsim.agents.drivoR.layers.image_encoder.dinov2_lora import ImgEncoder

        image_config = OmegaConf.create(dict(
            model_name=config.image_model_name,
            model_weights=config.image_model_weights,
            image_size=config.image_size,
            num_scene_tokens=config.registers_per_camera,
            tf_d_model=config.hidden_dim,
            use_lora=config.image_use_lora,
            finetune=config.image_finetune,
            lora_rank=config.image_lora_rank,
            focus_front_cam=False,
            use_feature_pooling=False,
            compress_fc=False,
            in_chans=3,
        ))
        self.backbone = ImgEncoder(image_config)
        self.backbone.use_grid_mask = config.image_grid_mask
        self.scene_embeds = nn.Parameter(
            torch.randn(1, config.num_cameras, config.registers_per_camera,
                        self.backbone.num_features) * 1e-6
        )
        self.num_cameras = config.num_cameras
        self.num_tokens = config.num_scene_tokens
        self.hidden_dim = config.hidden_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens, _ = self._encode(images, return_depth_features=False)
        return tokens

    def forward_with_depth_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Encode scene registers plus front-camera DINO feature maps.

        The maps correspond to ``config.depth_feature_blocks`` in ascending
        transformer-block order and retain the ViT patch grid.
        """
        tokens, features = self._encode(images, return_depth_features=True)
        assert features is not None
        return tokens, features

    def _encode(
        self, images: torch.Tensor, *, return_depth_features: bool
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if images.ndim != 5 or images.shape[1] != self.num_cameras:
            raise ValueError("images must have shape [B, num_cameras, 3, H, W]")
        encoded = self.backbone(
            images,
            self.scene_embeds.expand(images.shape[0], -1, -1, -1),
            return_blocks=(self.config.depth_feature_blocks
                           if return_depth_features else None),
        )
        if return_depth_features:
            tokens, features = encoded
        else:
            tokens, features = encoded, None
        expected = (images.shape[0], self.num_tokens, self.hidden_dim)
        if tuple(tokens.shape) != expected:
            raise RuntimeError(f"scene encoder produced {tuple(tokens.shape)}, expected {expected}")
        return tokens, features
