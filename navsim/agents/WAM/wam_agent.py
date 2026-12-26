"""NAVSIM agent adapter for the two WAM training stages.

The default WAM builders supply observed images and recorded future labels.
Stage one needs future depth and BEV labels; the DrivoR target builder does
not provide those labels.
"""

from __future__ import annotations

import math
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig

from .config import WAMConfig
from .wam_features import WAMFeatureBuilder, WAMTargetBuilder
from .losses import WAMLoss
from .wam_model import WAMModel

logger = logging.getLogger(__name__)


class WAMAgent(AbstractAgent):
    """Train WAM in ``world`` or ``joint`` mode using NAVSIM's trainer.

    Stage one (``world``) learns world dynamics from recorded actions, depth
    and BEV. Stage two (``joint``) loads stage-one weights and optimizes
    planning and scoring with a separate scene encoder. The transferred
    world model is trained by recorded-action spatial losses.
    Full world freezing remains an optional baseline.
    ``world_checkpoint_path`` is a model-weight transfer, whereas Lightning's
    ``train_ckpt_path`` resumes an entire training run.
    """

    def __init__(
        self,
        config: WAMConfig | Mapping[str, Any] | None = None,
        stage: str = "world",
        lr_args: Mapping[str, Any] | None = None,
        checkpoint_path: str | None = None,
        world_checkpoint_path: str | None = None,
        loss: WAMLoss | None = None,
        scheduler_args: Mapping[str, Any] | None = None,
        batch_size: int = 64,
        num_gpus: int = 1,
        accumulate_grad_batches: int = 1,
        feature_builders: Sequence | None = None,
        target_builders: Sequence | None = None,
        depth_root: str | None = None,
        depth_split: str = "navtrain",
        gpu_pdm_enabled: bool = False,
        gpu_pdm_context_root: str | None = None,
        gpu_pdm_device: str = "cuda",
        gpu_pdm_use_for_selection: bool = True,
        sensor_config: SensorConfig | None = None,
        progress_bar: bool = True,
        build_model: bool = True,
    ) -> None:
        super().__init__()
        if stage not in ("world", "joint"):
            raise ValueError("stage must be 'world' or 'joint'")
        if checkpoint_path and world_checkpoint_path:
            raise ValueError("specify checkpoint_path or world_checkpoint_path, not both")
        if world_checkpoint_path and stage != "joint":
            raise ValueError("world_checkpoint_path is only valid for the joint stage")
        if not build_model and (checkpoint_path or world_checkpoint_path):
            raise ValueError("checkpoints require build_model=True")
        if config is None:
            config = WAMConfig()
        elif not isinstance(config, WAMConfig):
            config = WAMConfig(**dict(config))
        self._config = config
        self.stage = stage
        # Dataset caching needs only the builders. Avoid loading DINO in every
        # cache worker; normal training/inference keeps the default True.
        self._wam_model = (
            WAMModel(config, build_planning_encoder=stage == "joint") if build_model else None
        )
        if self._wam_model is not None:
            self._wam_model.set_world_model_frozen(
                stage == "joint" and config.freeze_world_model_in_joint
            )
            # Stage-one spatial training never uses planning parameters.
            # In joint training preserve the encoder's DINO/LoRA freeze flags.
            if stage == "world":
                for name in self._wam_model.PLANNING_MODULE_NAMES:
                    getattr(self._wam_model, name).requires_grad_(False)
        self.loss = loss if loss is not None else WAMLoss(
            pdms_score=config.pdms_score,
            depth_weight=config.depth_weight,
            bev_weight=config.bev_weight,
            trajectory_weight=config.trajectory_weight,
            inter_weight=config.inter_weight,
            prev_weight=config.prev_weight,
            score_weight=config.score_weight,
            score_component_weight=config.score_component_weight,
            current_depth_weight=config.current_depth_weight,
            current_bev_weight=config.current_bev_weight,
        )
        self._lr_args = dict(lr_args or {"name": "AdamW", "base_lr": 5e-4,
                                      "base_batch_size": 64})
        self.scheduler_args = scheduler_args
        self.batch_size = batch_size
        self.num_gpus = num_gpus
        self.accumulate_grad_batches = accumulate_grad_batches
        self._feature_builders = (list(feature_builders) if feature_builders is not None
                                  else [WAMFeatureBuilder(config)])
        self._target_builders = (list(target_builders) if target_builders is not None
                                 else [WAMTargetBuilder(config, depth_root, depth_split)])
        self._sensor_config = sensor_config
        self.progress_bar = progress_bar
        self._checkpoint_path = checkpoint_path
        self._gpu_pdm_scorer = None
        self._gpu_pdm_use_for_selection = gpu_pdm_use_for_selection
        if config.pdms_score and (gpu_pdm_enabled or gpu_pdm_context_root is not None):
            if stage != "joint":
                raise ValueError("GPU PDMS online scoring is only valid for the joint stage")
            if gpu_pdm_context_root is None:
                raise ValueError("gpu_pdm_context_root is required when GPU PDMS is enabled")
            from .gpu_pdm_scorer import WAMOnlinePDMScorer
            self._gpu_pdm_scorer = WAMOnlinePDMScorer(
                gpu_pdm_context_root, device=gpu_pdm_device,
                source_interval=config.step_seconds,
                horizon=config.num_steps * config.step_seconds,
            )
        if world_checkpoint_path:
            self._load_model_weights(world_checkpoint_path)
        if self._wam_model is not None:
            logger.info(
                "WAM stage=%s, world_model_frozen=%s, trainable_parameters=%d",
                stage, self._wam_model.world_model_frozen,
                sum(parameter.numel() for parameter in self._wam_model.parameters()
                    if parameter.requires_grad),
            )

    def _require_model(self) -> WAMModel:
        """Return the training model, or explain why a cache-only agent cannot run it."""
        if self._wam_model is None:
            raise RuntimeError("WAMAgent was created with build_model=False and supports builders only")
        return self._wam_model

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        if self._checkpoint_path:
            self._load_model_weights(self._checkpoint_path)

    def _load_model_weights(self, path: str) -> None:
        model = self._require_model()
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        if not isinstance(state, Mapping):
            raise ValueError("checkpoint must contain a state_dict")
        prefixes = ("agent._wam_model.", "_wam_model.")
        model_state = {
            key[len(prefix):]: value
            for key, value in state.items()
            for prefix in prefixes if key.startswith(prefix)
        }
        if not model_state:
            model_state = {key: value for key, value in state.items()
                           if key in model.state_dict()}
        if not model_state:
            raise ValueError(f"no WAM model weights found in {path}")

        # Stage-one and legacy checkpoints only have the world encoder.
        # load_state_dict copies tensors into distinct parameters. Never fill
        # gaps in a partially saved planning encoder.
        if self.stage == "joint" and not any(
            key.startswith("planning_scene_encoder.") for key in model_state
        ):
            model_state.update({
                "planning_" + key: value for key, value in model_state.items()
                if key.startswith("scene_encoder.")
            })

        # World-stage checkpoints contain the trajectory decoder, even
        # though the trajectory decoder is not used by world training.  This
        # includes candidate_queries, whose shape is tied to the number of
        # planning candidates.  Let a joint run change that number by keeping
        # the freshly initialized parameter and still validate every other
        # checkpoint parameter strictly.
        current_state = model.state_dict()
        reinitialized_keys = set()
        # Older checkpoints can lack these modules entirely. A partial
        # module still fails validation.
        for prefix in ("planning_scene_adapter.", "trajectory_memory."):
            module_keys = {key for key in current_state if key.startswith(prefix)}
            if module_keys.isdisjoint(model_state):
                reinitialized_keys.update(module_keys)
        # Scoring heads differ between modes; transfer the remaining model weights.
        score_prefixes = ("candidate_scorer.", "trajectory_decoder.score_head.")
        checkpoint_pdms = any(key.startswith("candidate_scorer.") for key in model_state)
        if checkpoint_pdms != self._config.pdms_score:
            reinitialized_keys.update(key for key in current_state if key.startswith(score_prefixes))
        shape_mismatches = []
        filtered_state = {}
        for key, value in model_state.items():
            if checkpoint_pdms != self._config.pdms_score and key.startswith(score_prefixes):
                continue
            if key.startswith("planning_memory_adapter."):
                continue
            if key not in current_state:
                filtered_state[key] = value
                continue
            if tuple(value.shape) != tuple(current_state[key].shape):
                if key == "trajectory_decoder.candidate_queries":
                    reinitialized_keys.add(key)
                    continue
                shape_mismatches.append(
                    f"{key}: checkpoint {tuple(value.shape)} != "
                    f"model {tuple(current_state[key].shape)}"
                )
            filtered_state[key] = value

        if shape_mismatches:
            raise RuntimeError(
                "checkpoint has incompatible parameter shapes:\n  "
                + "\n  ".join(shape_mismatches)
            )

        result = model.load_state_dict(filtered_state, strict=False)
        unexpected = set(result.unexpected_keys)
        missing = set(result.missing_keys) - reinitialized_keys
        if unexpected or missing:
            details = []
            if missing:
                details.append(f"missing keys: {sorted(missing)}")
            if unexpected:
                details.append(f"unexpected keys: {sorted(unexpected)}")
            raise RuntimeError("checkpoint does not match WAMModel: " + "; ".join(details))
        if reinitialized_keys:
            logger.info(
                "Initialized new or shape-dependent planning parameters: %s",
                ", ".join(sorted(reinitialized_keys)),
            )

    def get_sensor_config(self) -> SensorConfig:
        if self._sensor_config is not None:
            return self._sensor_config
        # Same four-camera convention as WAM's default scene encoder.
        if self._config.num_cameras != 4:
            raise ValueError("provide sensor_config when num_cameras is not 4")
        return SensorConfig(cam_f0=[3], cam_l0=[3], cam_l1=[], cam_l2=[],
                            cam_r0=[3], cam_r1=[], cam_r2=[], cam_b0=[3],
                            lidar_pc=[])

    def get_feature_builders(self) -> list:
        if not self._feature_builders:
            raise ValueError("WAMAgent needs feature_builders for NAVSIM datasets")
        return self._feature_builders

    def get_target_builders(self) -> list:
        # Inference can explicitly disable training targets.
        return self._target_builders

    @staticmethod
    def _observations(features: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        observations = {key: features[key] for key in
                        ("current_images", "history_registers", "history_actions")
                        if key in features}
        if not ("current_images" in observations or
                "history_registers" in observations):
            raise KeyError("features need current_images or history_registers")
        images = observations.get("current_images")
        if images is not None and images.dtype == torch.uint8:
            mean = images.new_tensor((0.485, 0.456, 0.406), dtype=torch.float32)
            std = images.new_tensor((0.229, 0.224, 0.225), dtype=torch.float32)
            observations["current_images"] = (
                images.float() / 255.0 - mean.view(1, 1, 1, 3, 1, 1)
            ) / std.view(1, 1, 1, 3, 1, 1)
        return observations

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self._require_model()
        observations = self._observations(features)
        bev_front_intrinsics = features.get("bev_front_intrinsics")
        bev_front_camera_to_ego = features.get("bev_front_camera_to_ego")
        if bev_front_intrinsics is None and "camera_intrinsics" in features:
            camera_intrinsics = features["camera_intrinsics"]
            if camera_intrinsics.ndim == 5:
                camera_intrinsics = camera_intrinsics[:, 0]
            bev_front_intrinsics = camera_intrinsics[:, 0]
        if bev_front_camera_to_ego is None and "camera_to_ego" in features:
            camera_to_ego = features["camera_to_ego"]
            if camera_to_ego.ndim == 5:
                camera_to_ego = camera_to_ego[:, 0]
            bev_front_camera_to_ego = camera_to_ego[:, 0]
        if self.stage == "world" and self.training and "future_actions" not in features:
            raise KeyError("world training needs future_actions in features")
        if self.stage == "world" and "future_actions" in features:
            return model.forward_world(
                observations, features["future_actions"],
                depth_intrinsics=features.get("depth_intrinsics"),
                current_depth_intrinsics=features.get("current_depth_intrinsics"),
                bev_front_intrinsics=bev_front_intrinsics,
                bev_front_camera_to_ego=bev_front_camera_to_ego,
            )
        ego_status = features.get("current_ego_status", features.get("ego_status"))
        if ego_status is None:
            raise KeyError("joint planning needs current_ego_status or ego_status")
        if self.stage == "joint" and "spatial_supervision_trajectory" in features:
            predictions = model.forward_joint(
                observations, ego_status,
                future_actions=features.get("future_actions"),
                target_trajectory=features.get("spatial_supervision_trajectory"),
                depth_intrinsics=features.get("depth_intrinsics"),
                current_depth_intrinsics=features.get("current_depth_intrinsics"),
                bev_front_intrinsics=bev_front_intrinsics,
                bev_front_camera_to_ego=bev_front_camera_to_ego,
            )
        else:
            predictions = model.forward_joint(
                observations, ego_status,
                current_depth_intrinsics=features.get("current_depth_intrinsics"),
                bev_front_intrinsics=bev_front_intrinsics,
                bev_front_camera_to_ego=bev_front_camera_to_ego,
            )
        return self._attach_gpu_pdm_scores(predictions, features)

    def _attach_gpu_pdm_scores(self, predictions: dict[str, Any],
                               features: Mapping[str, Any]) -> dict[str, Any]:
        """Score final candidates online and optionally select by standard PDMS."""
        if self._gpu_pdm_scorer is None:
            return predictions
        # Keep the learned scorer's choice before optionally replacing it with
        # the oracle/online-PDMS choice below.  The diagnostic answers the
        # useful question: where did the learned top1 land when candidates
        # are ordered by their actual PDMS values?
        scorer_selected_index = predictions["selected_index"]
        tokens = features.get("scenario_token")
        if tokens is None:
            raise KeyError("GPU PDMS scoring requires Dataset's scenario_token feature")
        if isinstance(tokens, str):
            tokens = [tokens]
        with torch.no_grad():
            pdm = self._gpu_pdm_scorer.score(
                predictions["candidate_trajectories"], tokens,
            )
        predictions["pdm_score"] = pdm["final"]
        predictions["pdm_subscores"] = pdm["candidate_subscores"]
        predictions["pdm_global_trajectories"] = pdm["global_trajectory"]
        predictions["pdm_selected_index"] = pdm["final"].argmax(dim=1)
        predictions["pdm_scorer_selected_index"] = scorer_selected_index
        predictions["pdm_top1_true_pdm_rank"] = self._rank_in_scores(
            pdm["final"], scorer_selected_index,
        )
        if self._gpu_pdm_use_for_selection:
            row = torch.arange(
                predictions["candidate_trajectories"].shape[0],
                device=predictions["candidate_trajectories"].device,
            )
            predictions["trajectory"] = predictions["candidate_trajectories"][
                row, predictions["pdm_selected_index"]
            ]
            predictions["selected_index"] = predictions["pdm_selected_index"]
        return predictions

    @staticmethod
    def _rank_in_scores(scores: torch.Tensor,
                        selected_index: torch.Tensor) -> torch.Tensor:
        """Return 1-based descending rank, with equal scores sharing rank."""
        if scores.ndim != 2:
            raise ValueError("scores must have shape [B,N]")
        if selected_index.shape != (scores.shape[0],):
            raise ValueError("selected_index must have shape [B]")
        selected_index = selected_index.to(device=scores.device, dtype=torch.long)
        selected_scores = scores.gather(1, selected_index[:, None])
        return (scores > selected_scores).sum(dim=1) + 1

    def forward_with_targets(self, features: dict[str, torch.Tensor],
                             targets: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Pass targets needed only by the supervised forward."""
        if self.stage == "world":
            if "future_actions" not in targets:
                raise KeyError("world training needs future_actions in targets")
            supervised_features = {**features, "future_actions": targets["future_actions"]}
        else:
            if "trajectory" not in targets:
                raise KeyError("joint training needs trajectory in targets")
            if "future_actions" not in targets:
                raise KeyError("joint training needs future_actions in targets")
            supervised_features = {
                **features,
                # Never present on the ordinary inference path.
                "spatial_supervision_trajectory": targets["trajectory"],
                "future_actions": targets["future_actions"],
            }
        return self.forward(supervised_features)

    def compute_loss(self, features: dict[str, torch.Tensor],
                     targets: dict[str, torch.Tensor],
                     predictions: dict[str, Any]) -> dict[str, torch.Tensor]:
        if self.stage == "world":
            if not ("future_depth" in targets or "future_bev" in targets):
                raise KeyError("world training needs future_depth or future_bev targets")
        elif "trajectory" not in targets:
            raise KeyError("joint training needs trajectory target")
        # GPU PDMS labels are computed for exactly the same refined candidate
        # tensor that the joint forward exposed.  Keep them out of the dataset
        # cache so candidate labels cannot become stale after a model update.
        if self._config.pdms_score and "pdm_subscores" in predictions and "candidate_subscores" not in targets:
            targets = {**targets, "candidate_subscores": predictions["pdm_subscores"].detach()}
        losses = self.loss(predictions, targets)
        if not torch.isfinite(losses["total"]).all():
            bad_losses = [key for key, value in losses.items()
                          if not torch.isfinite(value).all()]
            raise FloatingPointError(
                f"Non-finite WAM training objective before backward: {bad_losses}; "
                f"scenario_tokens={features.get('scenario_token')}"
            )
        # AgentLightningModule logs every item returned here. Keep diagnostics
        # out of ``losses`` so they cannot accidentally affect the optimized
        # total, and compute them under no_grad to avoid retaining the model's
        # forward graph just for logging.
        diagnostics = self._spatial_diagnostics(predictions, targets)
        return {"loss": losses["total"],
                **{key: value for key, value in losses.items() if key != "total"},
                **diagnostics}

    def _spatial_diagnostics(self, predictions: dict[str, Any],
                             targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return logged-only BEV segmentation and depth diagnostics.

        The metric names deliberately start with ``diag_``: unlike entries
        from :class:`WAMLoss`, these detached values are never part of the
        training objective. Current reconstruction and future rollout metrics
        are reported separately when their labels are available.
        """
        diagnostics: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            current = predictions.get("current_reconstruction")
            if current is not None:
                diagnostics.update(self._spatial_metric_values(
                    "current", current, targets,
                ))
            world = (predictions.get("world_supervision")
                     if "trajectory" in predictions else predictions)
            if world is not None and ("depth" in world or "bev" in world):
                diagnostics.update(self._spatial_metric_values(
                    "future", world, targets,
                ))
            true_pdm_rank = predictions.get("pdm_top1_true_pdm_rank")
            if true_pdm_rank is not None:
                diagnostics["diag_pdm_top1_true_pdm_rank"] = (
                    true_pdm_rank.float().mean()
                )
        return diagnostics

    def _spatial_metric_values(self, prefix: str, prediction: dict[str, torch.Tensor],
                               targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Compute metrics for either current reconstruction or future rollout."""
        result: dict[str, torch.Tensor] = {}
        depth_target_key = f"{prefix}_depth"
        bev_target_key = f"{prefix}_bev"
        if "depth" in prediction and depth_target_key in targets:
            result.update(self._depth_diagnostics(
                prefix, prediction["depth"], targets[depth_target_key],
                targets.get(f"{prefix}_depth_valid_mask"),
                targets.get("frame_valid_mask") if prefix == "future" else None,
            ))
        if "bev" in prediction and bev_target_key in targets:
            result.update(WAMAgent._bev_diagnostics(
                prefix, prediction["bev"], targets[bev_target_key],
                targets.get(f"{prefix}_bev_valid_mask"),
                targets.get("frame_valid_mask") if prefix == "future" else None,
            ))
        return result

    def _depth_diagnostics(self, prefix: str, prediction: torch.Tensor,
                           target: torch.Tensor, valid_mask: torch.Tensor | None,
                           frame_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Compute relative-depth quality metrics with per-frame alignment.

        SILog follows the configured training definition.  For the remaining
        metrics, shift log prediction by its mean valid-pixel log residual for
        each sample and rollout frame.  This removes arbitrary global scale
        while retaining relative depth and local geometry errors.
        """
        if target.ndim == prediction.ndim - 1:
            target = target.unsqueeze(-3)
        if target.shape != prediction.shape:
            raise ValueError("depth target shape must match prediction")
        valid = torch.isfinite(target) & (target > 0)
        if valid_mask is not None:
            if valid_mask.ndim == prediction.ndim - 1:
                valid_mask = valid_mask.unsqueeze(-3)
            valid = valid & torch.broadcast_to(valid_mask.bool(), prediction.shape)
        if frame_mask is not None:
            valid = valid & torch.broadcast_to(
                frame_mask.reshape(*frame_mask.shape,
                                   *([1] * (valid.ndim - frame_mask.ndim))),
                prediction.shape,
            )
        log_error = (prediction.detach().clamp_min(1e-3).log()
                     - target.detach().clamp_min(1e-3).log())
        log_error = torch.where(valid, log_error, torch.zeros_like(log_error))
        spatial_dims = (-1, -2, -3)
        count = valid.sum(dim=spatial_dims)
        safe_count = count.clamp_min(1).to(log_error.dtype)
        mean_error = log_error.sum(dim=spatial_dims) / safe_count
        mean_squared_error = log_error.square().sum(dim=spatial_dims) / safe_count
        scale_term = self.loss.silog_lambda if self.loss.relative_depth else 0.0
        silog_variance = (
            mean_squared_error - scale_term * mean_error.square()
        ).clamp_min(0)
        epsilon = torch.finfo(log_error.dtype).eps
        silog_per_frame = (silog_variance + epsilon).sqrt() - epsilon ** 0.5
        valid_frames = count > 0
        silog = (silog_per_frame * valid_frames).sum() / valid_frames.sum().clamp_min(1)

        aligned_log_error = log_error - mean_error.reshape(
            *mean_error.shape, *([1] * len(spatial_dims))
        )
        aligned_prediction = prediction.detach().clamp_min(1e-3) * torch.exp(
            -mean_error.reshape(*mean_error.shape, *([1] * len(spatial_dims)))
        )
        # Invalid targets may be NaN. Substitute a benign value before the
        # arithmetic below because NaN * False would still be NaN.
        safe_target = torch.where(valid, target.detach(), torch.ones_like(target))
        valid_count = valid.sum().clamp_min(1).to(log_error.dtype)
        aligned_abs_rel = (
            ((aligned_prediction - safe_target).abs() / safe_target) * valid
        ).sum() / valid_count
        depth_ratio = torch.maximum(
            aligned_prediction / safe_target, safe_target / aligned_prediction,
        )
        aligned_delta1 = ((depth_ratio < 1.25) & valid).sum() / valid_count

        horizontal_error = aligned_log_error[..., :, 1:] - aligned_log_error[..., :, :-1]
        horizontal_valid = valid[..., :, 1:] & valid[..., :, :-1]
        vertical_error = aligned_log_error[..., 1:, :] - aligned_log_error[..., :-1, :]
        vertical_valid = valid[..., 1:, :] & valid[..., :-1, :]
        gradient = (
            (horizontal_error.abs() * horizontal_valid).sum()
            + (vertical_error.abs() * vertical_valid).sum()
        ) / (horizontal_valid.sum() + vertical_valid.sum()).clamp_min(1).to(log_error.dtype)
        return {
            f"diag_{prefix}_depth_silog": silog,
            f"diag_{prefix}_depth_aligned_abs_rel": aligned_abs_rel,
            f"diag_{prefix}_depth_aligned_delta1": aligned_delta1,
            f"diag_{prefix}_depth_aligned_log_gradient": gradient,
        }

    @staticmethod
    def _bev_diagnostics(prefix: str, prediction: torch.Tensor,
                         target: torch.Tensor, valid_mask: torch.Tensor | None,
                         frame_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if prediction.ndim not in (4, 5):
            raise ValueError("BEV prediction must be [B,C,H,W] or [B,K,C,H,W]")
        if target.shape != prediction.shape[:prediction.ndim - 3] + prediction.shape[-2:]:
            raise ValueError("BEV target shape must match prediction")
        valid = target != -1
        if valid_mask is not None:
            valid = valid & torch.broadcast_to(valid_mask.bool(), target.shape)
        if frame_mask is not None:
            valid = valid & torch.broadcast_to(
                frame_mask.reshape(*frame_mask.shape,
                                   *([1] * (valid.ndim - frame_mask.ndim))),
                target.shape,
            )
        num_classes = prediction.shape[-3]
        predicted = prediction.detach().argmax(dim=-3)
        target = target.detach().long()
        valid = valid & (target >= 0) & (target < num_classes)
        count = valid.sum().clamp_min(1)
        pixel_accuracy = ((predicted == target) & valid).sum() / count
        encoded = target[valid] * num_classes + predicted[valid]
        confusion = torch.bincount(encoded, minlength=num_classes ** 2).reshape(
            num_classes, num_classes
        ).to(dtype=prediction.dtype)
        intersection = confusion.diag()
        union = confusion.sum(0) + confusion.sum(1) - intersection
        present = union > 0
        miou = (intersection[present] / union[present]).mean() if present.any() else pixel_accuracy * 0
        return {
            f"diag_{prefix}_bev_pixel_accuracy": pixel_accuracy,
            f"diag_{prefix}_bev_miou": miou,
        }

    def get_optimizers(self):
        model = self._require_model()
        args = self._lr_args
        effective_global_batch = (
            self.batch_size * self.num_gpus * self.accumulate_grad_batches
        )
        if effective_global_batch <= 0 or args["base_batch_size"] <= 0:
            raise ValueError("batch sizes must be positive")
        lr = args["base_lr"] * math.sqrt(
            effective_global_batch / args["base_batch_size"]
        )
        optimizer_type = {"Adam": torch.optim.Adam,
                          "AdamW": torch.optim.AdamW}.get(args["name"])
        if optimizer_type is None:
            raise ValueError("optimizer must be Adam or AdamW")
        parameter_groups = []
        for group_name, module_names in (
            ("world", model.WORLD_MODULE_NAMES),
            ("planning", model.PLANNING_MODULE_NAMES),
        ):
            parameters = [parameter for name in module_names
                          for parameter in getattr(model, name).parameters()
                          if parameter.requires_grad]
            if parameters:
                scale = (self._config.world_model_lr_scale
                         if self.stage == "joint" and group_name == "world" else 1.0)
                parameter_groups.append({"params": parameters, "lr": lr * scale,
                                         "name": group_name})
        optimizer = optimizer_type(parameter_groups, lr=lr)
        if self.scheduler_args is None:
            return [optimizer]
        scheduler_args = (OmegaConf.to_container(self.scheduler_args, resolve=True)
                          if OmegaConf.is_config(self.scheduler_args)
                          else dict(self.scheduler_args))
        steps = math.ceil(scheduler_args["dataset_size"] / effective_global_batch)
        total_steps = steps * scheduler_args["num_epochs"]
        if total_steps < 2:
            raise ValueError("scheduler needs at least two optimization steps")
        warmup = max(1, min(total_steps - 1, int(total_steps * 0.1)))
        ramp = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-6, total_iters=warmup
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [ramp, cosine], milestones=[warmup]
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def get_training_callbacks(self) -> list:
        # AgentLightningModule logs losses per step, so no epoch metric is
        # available for a monitored best checkpoint.
        return [ModelCheckpoint(
                    filename="epoch-{epoch:02d}-step-{step}",
                    save_last=True,
                    save_top_k=-1,
                    every_n_epochs=1,
                ),
                LearningRateMonitor(logging_interval="step")]

    def get_validation_visualization_callback(self, dataset: Any, output_dir: str | Path,
                                              num_scenes: int = 5):
        """Create the optional fixed-sample validation renderer."""
        from .validation_visualization_callback import WAMValidationVisualizationCallback
        return WAMValidationVisualizationCallback(dataset, output_dir, num_scenes)
