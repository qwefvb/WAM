"""NAVSIM builders for WAM observations and recorded future supervision.

BEV uses WoTE's eight classes in the *current* ego frame. Rows increase
with forward x and columns increase with leftward y.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import affinity
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import SemanticMapLayer

from navsim.common.dataclasses import AgentInput, Scene
from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder, AbstractTargetBuilder,
)

from .modules.action_encoder import ActionEncoder
from .config import WAMConfig


CAMERAS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
STATIC_TYPES = frozenset((TrackedObjectType.CZONE_SIGN,
                          TrackedObjectType.BARRIER,
                          TrackedObjectType.TRAFFIC_CONE,
                          TrackedObjectType.GENERIC_OBJECT))
MAP_LAYERS = (SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION,
              SemanticMapLayer.WALKWAYS, SemanticMapLayer.LANE_CONNECTOR)


class WAMFeatureBuilder(AbstractFeatureBuilder):
    """Build one observed frame; uint8 images are normalized by WAMAgent."""

    def __init__(self, config: WAMConfig | None = None) -> None:
        self.config = config or WAMConfig()
        if self.config.num_cameras != len(CAMERAS):
            raise ValueError("the NAVSIM WAM feature builder needs four cameras")

    def get_unique_name(self) -> str:
        return "wam_feature"

    def compute_features(self, agent_input: AgentInput) -> dict[str, torch.Tensor]:
        cameras = agent_input.cameras[-1]
        width, height = self.config.image_size
        images, intrinsics, camera_to_ego = [], [], []
        for name in CAMERAS:
            image = getattr(cameras, name).image
            if image is None:
                raise ValueError(f"current-frame {name} image is missing")
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"current-frame {name} image must be RGB")
            if image.dtype == np.uint8:
                raw = image
            elif np.issubdtype(image.dtype, np.floating):
                if not np.isfinite(image).all() or image.min() < 0:
                    raise ValueError(f"current-frame {name} image has invalid RGB values")
                scale = 255.0 if image.max() <= 1.0 else 1.0
                raw = np.clip(image * scale, 0, 255).astype(np.uint8)
            else:
                raise ValueError(f"current-frame {name} image must be uint8 or float RGB")
            resized = Image.fromarray(raw).resize(
                (width, height), resample=Image.Resampling.BILINEAR
            )
            images.append(torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1))
            if (getattr(cameras, name).intrinsics is None or
                    getattr(cameras, name).camera_to_ego_rotation is None or
                    getattr(cameras, name).camera_to_ego_translation is None):
                raise ValueError(f"current-frame {name} calibration is missing")
            intrinsic = np.asarray(getattr(cameras, name).intrinsics, dtype=np.float32).copy()
            if intrinsic.shape != (3, 3):
                raise ValueError(f"current-frame {name} intrinsics must be 3x3")
            intrinsic[0, (0, 2)] *= width / raw.shape[1]
            intrinsic[1, (1, 2)] *= height / raw.shape[0]
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = getattr(cameras, name).camera_to_ego_rotation
            transform[:3, 3] = getattr(cameras, name).camera_to_ego_translation
            intrinsics.append(torch.from_numpy(intrinsic))
            camera_to_ego.append(torch.from_numpy(transform))
        ego = agent_input.ego_statuses[-1]
        status = torch.as_tensor(np.concatenate((
            np.asarray(ego.ego_pose), np.asarray(ego.ego_velocity),
            np.asarray(ego.ego_acceleration), np.asarray(ego.driving_command),
        )), dtype=torch.float32)
        if status.numel() != self.config.ego_dim:
            raise ValueError(f"ego status must contain {self.config.ego_dim} values")
        return {"current_images": torch.stack(images).unsqueeze(0),
                "current_ego_status": status,
                "camera_intrinsics": torch.stack(intrinsics),
                "camera_to_ego": torch.stack(camera_to_ego)}


class WAMTargetBuilder(AbstractTargetBuilder):
    """Build actual-action depth and WoTE-style BEV labels for eight steps."""

    def __init__(self, config: WAMConfig | None = None,
                 depth_root: str | Path | None = None,
                 depth_split: str = "navtrain") -> None:
        self.config = config or WAMConfig()
        self.depth_root = (Path(depth_root) if depth_root is not None else
                           Path(__file__).resolve().parents[3] / "dataset/depth_labels_da3")
        self.depth_split = depth_split
        if self.config.bev_classes != 8:
            raise ValueError("WoTE BEV targets need bev_classes=8")
        xmin, xmax, ymin, ymax = self.config.bev_extent_m
        height, width = self.config.bev_output_hw
        if (xmin, xmax, ymin, ymax) != (0.0, 32.0, -32.0, 32.0) or (height, width) != (128, 256):
            raise ValueError("WoTE BEV targets need extent (0,32,-32,32) and shape (128,256)")
        self.resolution = 0.25

    def get_unique_name(self) -> str:
        return "wam_target"

    def compute_targets(self, scene: Scene) -> dict[str, torch.Tensor]:
        metadata = scene.scene_metadata
        steps = self.config.num_steps
        current = metadata.num_history_frames - 1
        if metadata.num_future_frames < steps or len(scene.frames) <= current + steps:
            raise ValueError("scene does not contain the configured future horizon")
        trajectory = torch.as_tensor(
            scene.get_future_trajectory(num_trajectory_frames=steps).poses,
            dtype=torch.float32,
        )
        future_actions = ActionEncoder.from_trajectory(
            trajectory.unsqueeze(0), self.config.step_seconds
        ).squeeze(0)
        label_dir = self.depth_root / self.depth_split / metadata.log_name / metadata.initial_token
        current_path = label_dir / f"frame_{current:02d}.npy"
        if not current_path.is_file():
            raise FileNotFoundError(f"WAM depth label missing: {current_path}")
        current_depth, current_depth_valid_mask = self._load_depth(current_path)
        depths, depth_masks = [], []
        for frame_index in range(current + 1, current + steps + 1):
            path = label_dir / f"frame_{frame_index:02d}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"WAM depth label missing: {path}")
            depth, valid = self._load_depth(path)
            depths.append(depth)
            depth_masks.append(valid)
        origin = StateSE2(*scene.frames[current].ego_status.ego_pose)
        map_masks = self._map_masks(scene.map_api, origin)
        current_bev = self._future_bev(
            map_masks, scene.frames[current].annotations, np.zeros(3, dtype=np.float32)
        )
        bevs = [self._future_bev(map_masks, scene.frames[current + step + 1].annotations,
                                 trajectory[step].numpy()) for step in range(steps)]
        return {
            "trajectory": trajectory,
            "future_actions": future_actions,
            "current_depth": current_depth,
            "current_depth_valid_mask": current_depth_valid_mask,
            "current_bev": torch.from_numpy(current_bev.astype(np.int64)),
            "future_depth": torch.stack(depths),
            "depth_valid_mask": torch.stack(depth_masks),
            "future_bev": torch.from_numpy(np.stack(bevs).astype(np.int64)),
        }

    def _load_depth(self, path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        array = np.load(path, allow_pickle=False)
        if array.ndim != 2:
            raise ValueError(f"WAM depth label must be 2D: {path}")
        if tuple(array.shape) != self.config.depth_output_hw:
            raise ValueError(
                f"WAM depth label must keep its native {self.config.depth_output_hw} "
                f"resolution, got {tuple(array.shape)}: {path}"
            )
        raw = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())[None, None]
        valid = torch.isfinite(raw) & (raw > 0)
        clean = torch.where(valid, raw, torch.zeros_like(raw))
        return clean.squeeze(0), valid.squeeze(0)

    def _pixel_points(self, coords: np.ndarray) -> np.ndarray:
        """Return OpenCV (column=y, row=x) coordinates on an x-first map."""
        x_min, _, y_min, _ = self.config.bev_extent_m
        cols = (coords[:, 1] - y_min) / self.resolution
        rows = (coords[:, 0] - x_min) / self.resolution
        return np.stack((cols, rows), axis=-1).astype(np.int32).reshape(-1, 1, 2)

    def _polygon_mask(self, coords: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.config.bev_output_hw, dtype=np.uint8)
        if len(coords) >= 3:
            cv2.fillPoly(mask, [self._pixel_points(coords)], 1)
        return mask.astype(bool)

    def _line_mask(self, coords: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.config.bev_output_hw, dtype=np.uint8)
        if len(coords) >= 2:
            cv2.polylines(mask, [self._pixel_points(coords)], False, 1, thickness=2)
        return mask.astype(bool)

    @staticmethod
    def _local_geometry(geometry: Any, origin: StateSE2) -> Any:
        translated = affinity.translate(geometry, xoff=-origin.x, yoff=-origin.y)
        c, s = np.cos(origin.heading), np.sin(origin.heading)
        return affinity.affine_transform(translated, [c, s, -s, c, 0, 0])

    def _map_masks(self, map_api: Any, origin: StateSE2) -> dict[int, np.ndarray]:
        objects = map_api.get_proximal_map_objects(
            point=origin.point, radius=32.0, layers=list(MAP_LAYERS)
        )
        masks = {label: np.zeros(self.config.bev_output_hw, dtype=bool) for label in (1, 2, 3)}
        for label, layers in ((1, (SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION)),
                              (2, (SemanticMapLayer.WALKWAYS,))):
            for layer in layers:
                for item in objects.get(layer, []):
                    polygon = self._local_geometry(item.polygon, origin)
                    masks[label] |= self._polygon_mask(np.asarray(polygon.exterior.coords))
        for layer in (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR):
            for item in objects.get(layer, []):
                line = self._local_geometry(item.baseline_path.linestring, origin)
                masks[3] |= self._line_mask(np.asarray(line.coords))
        return masks

    @staticmethod
    def _box_corners(x: float, y: float, yaw: float,
                     length: float, width: float) -> np.ndarray:
        rectangle = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                              [-length / 2, -width / 2], [-length / 2, width / 2]])
        c, s = np.cos(yaw), np.sin(yaw)
        return rectangle @ np.array([[c, s], [-s, c]]) + (x, y)

    def _future_bev(self, map_masks: dict[int, np.ndarray],
                    annotations: Any, pose: np.ndarray) -> np.ndarray:
        bev = np.zeros(self.config.bev_output_hw, dtype=np.uint8)
        for label in (1, 2, 3):
            bev[map_masks[label]] = label
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rotation = np.array([[c, s], [-s, c]])
        for label, accepted in ((4, STATIC_TYPES),
                                (5, frozenset((TrackedObjectType.VEHICLE,))),
                                (6, frozenset((TrackedObjectType.PEDESTRIAN,)))):
            for name, box in zip(annotations.names, annotations.boxes):
                if tracked_object_types.get(name) not in accepted:
                    continue
                center = np.asarray(box[:2]) @ rotation + pose[:2]
                corners = self._box_corners(center[0], center[1],
                                            float(box[-1]) + pose[2],
                                            float(box[3]), float(box[4]))
                bev[self._polygon_mask(corners)] = label
        ego_corners = self._box_corners(pose[0], pose[1], pose[2], 4.0, 2.0)
        bev[self._polygon_mask(ego_corners)] = 7
        return bev
