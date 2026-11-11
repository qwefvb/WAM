"""Configuration for the world-action model.

Image dimensions use (width, height), as in the existing DrivoR encoder.
Output map dimensions use (height, width), as in PyTorch tensors.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class WAMConfig:
    num_cameras: int = 4
    registers_per_camera: int = 16
    hidden_dim: int = 256
    memory_registers: int = 32
    num_steps: int = 8
    num_heads: int = 4
    predictor_layers: int = 4
    memory_layers: int = 2
    trajectory_layers: int = 2
    refinement_rounds: int = 1
    # WAMAgent applies this only in stage="joint". Direct WAMModel callers
    # can configure the same boundary with set_world_model_frozen().
    freeze_world_model_in_joint: bool = True
    planning_adapter_dim: int = 128
    planning_adapter_scale: float = 0.01
    # Planning queries may read imagined memory without allowing planning
    # losses to update the world model through that read path. The recurrent
    # memory itself remains attached for the next world-model rollout step.
    detach_memory_for_trajectory: bool = True
    num_candidates: int = 64
    score_ffn_dim: int = 1024
    noc: float = 1.0
    dac: float = 1.0
    ddc: float = 0.0
    ttc: float = 5.0
    ep: float = 5.0
    comfort: float = 2.0
    ego_dim: int = 11
    step_seconds: float = 0.5
    depth_query_hw: Tuple[int, int] = (35, 63)
    depth_output_hw: Tuple[int, int] = (280, 504)
    depth_fpn_dim: int = 128
    depth_feature_blocks: Tuple[int, ...] = (3, 7, 11)
    bev_query_hw: Tuple[int, int] = (32, 64)
    bev_output_hw: Tuple[int, int] = (128, 256)
    bev_fpn_dim: int = 128
    bev_feature_blocks: Tuple[int, ...] = (3, 7, 11)
    bev_projection_heights_m: Tuple[float, ...] = (0.0, 1.0, 2.0)
    bev_extent_m: Tuple[float, float, float, float] = (0.0, 32.0, -32.0, 32.0)
    bev_classes: int = 8

    # Loss weights. These mirror DrivoR's effective planning configuration:
    # only the final proposal set is supervised and candidate diversity is
    # disabled. Depth/BEV weights remain WAM-specific world-model terms.
    depth_weight: float = 0.5
    bev_weight: float = 0.5
    trajectory_weight: float = 1.0
    inter_weight: float = 0.0
    prev_weight: float = 0.0
    score_weight: float = 1.0
    score_component_weight: float = 6.0
    current_depth_weight: float = 1.0
    current_bev_weight: float = 1.0

    image_size: Tuple[int, int] = (1148, 672)
    image_model_name: str = "timm/vit_small_patch14_reg4_dinov2.lvd142m"
    image_model_weights: Optional[str] = "weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"
    image_use_lora: bool = True
    image_finetune: bool = False
    image_lora_rank: int = 32
    image_grid_mask: bool = True

    def __post_init__(self) -> None:
        if min(self.num_cameras, self.registers_per_camera, self.hidden_dim,
               self.memory_registers, self.num_steps, self.num_heads,
               self.predictor_layers, self.memory_layers,
               self.trajectory_layers, self.bev_classes, self.num_candidates,
               self.score_ffn_dim, self.depth_fpn_dim, self.bev_fpn_dim,
               self.planning_adapter_dim) < 1:
            raise ValueError("WAM dimensions and layer counts must be positive")
        if not self.planning_adapter_scale > 0:
            raise ValueError("planning_adapter_scale must be positive")
        if min(self.noc, self.dac, self.ddc, self.ttc, self.ep, self.comfort) < 0:
            raise ValueError("score weights must be nonnegative")
        if min(self.depth_weight, self.bev_weight, self.trajectory_weight,
               self.inter_weight, self.prev_weight, self.score_weight,
               self.score_component_weight, self.current_depth_weight,
               self.current_bev_weight) < 0:
            raise ValueError("loss weights must be nonnegative")
        if self.ttc + self.ep + self.comfort <= 0:
            raise ValueError("at least one additive score weight must be positive")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.refinement_rounds < 1 or self.step_seconds <= 0:
            raise ValueError("refinement_rounds and step_seconds must be positive")
        for hw in (self.depth_query_hw, self.depth_output_hw,
                   self.bev_query_hw, self.bev_output_hw):
            if len(hw) != 2 or min(hw) < 1:
                raise ValueError("spatial dimensions must be positive (height, width) pairs")
        if not self.depth_feature_blocks or any(index < 0 for index in self.depth_feature_blocks):
            raise ValueError("depth_feature_blocks must contain non-negative block indices")
        if tuple(sorted(set(self.depth_feature_blocks))) != self.depth_feature_blocks:
            raise ValueError("depth_feature_blocks must be strictly increasing")
        if not self.bev_feature_blocks or any(index < 0 for index in self.bev_feature_blocks):
            raise ValueError("bev_feature_blocks must contain non-negative block indices")
        if tuple(sorted(set(self.bev_feature_blocks))) != self.bev_feature_blocks:
            raise ValueError("bev_feature_blocks must be strictly increasing")
        if self.bev_feature_blocks != self.depth_feature_blocks:
            raise ValueError("BEV and depth feature blocks must match the shared DINO features")
        if not self.bev_projection_heights_m:
            raise ValueError("bev_projection_heights_m must not be empty")

    @property
    def num_scene_tokens(self) -> int:
        return self.num_cameras * self.registers_per_camera
