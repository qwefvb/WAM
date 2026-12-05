"""Losses for reconstruction, real-action world learning and joint planning."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .modules.scorer import SCORE_KEYS


DEFAULT_BEV_CLASS_WEIGHTS = (0.5, 0.8, 1.0, 1.2, 2.5, 2.0, 3.0, 2.0)
FUTURE_DEPTH_FRAME_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.5, 0.2, 0.2, 0.1)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    mask = mask.to(dtype=values.dtype, device=values.device)
    mask = torch.broadcast_to(mask, values.shape)
    return (values * mask).sum() / mask.sum().clamp_min(1)


class WAMLoss(nn.Module):
    def __init__(self, depth_weight: float = 1.0,
                 bev_weight: float = 1.0,
                 trajectory_weight: float = 1.0,
                 inter_weight: float = 1.0,
                 prev_weight: float = 1.0,
                 score_weight: float = 1.0,
                 score_component_weight: float = 1.0,
                 relative_depth: bool = True,
                 silog_lambda: float = 0.85,
                 depth_gradient_weight: float = 0.5,
                 bev_class_weights: torch.Tensor | None = None,
                 current_depth_weight: float = 2.0,
                 current_bev_weight: float = 2.0,
                 pdms_score: bool = True) -> None:
        super().__init__()
        self.pdms_score = pdms_score
        self.depth_weight = depth_weight
        self.bev_weight = bev_weight
        self.current_depth_weight = current_depth_weight
        self.current_bev_weight = current_bev_weight
        self.trajectory_weight = trajectory_weight
        self.inter_weight = inter_weight
        self.prev_weight = prev_weight
        self.score_weight = score_weight
        self.score_component_weight = score_component_weight
        self.relative_depth = relative_depth
        if not 0 <= silog_lambda <= 1:
            raise ValueError("silog_lambda must be in [0, 1]")
        if depth_gradient_weight < 0:
            raise ValueError("depth_gradient_weight must be non-negative")
        self.silog_lambda = silog_lambda
        self.depth_gradient_weight = depth_gradient_weight
        # The NAVSIM WAM BEV target has eight classes. Keep supplied weights
        # as an override for experiments, but balance normal training by default.
        self._default_bev_class_weights = bev_class_weights is None
        if bev_class_weights is None:
            bev_class_weights = torch.tensor(DEFAULT_BEV_CLASS_WEIGHTS, dtype=torch.float32)
        self.register_buffer("bev_class_weights", bev_class_weights)

    def depth(self, prediction: torch.Tensor, target: torch.Tensor,
              valid_mask: torch.Tensor | None = None,
              frame_mask: torch.Tensor | None = None, *,
              frame_weights: tuple[float, ...] | None = None) -> torch.Tensor:
        if frame_weights is not None and prediction.ndim != 5:
            raise ValueError("weighted depth prediction must be [B,K,C,H,W]")
        if target.ndim == prediction.ndim - 1:
            target = target.unsqueeze(-3)
        if target.shape != prediction.shape:
            raise ValueError("depth target shape must match prediction")
        # Pixel counts and spatial sums can exceed FP16's finite range even
        # for ordinary depth maps. Keep SILog and gradient reductions in FP32;
        # the cast preserves the gradient path to the mixed-precision head.
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        if target.dtype in (torch.float16, torch.bfloat16):
            target = target.float()
        valid = torch.isfinite(target) & (target > 0)
        if valid_mask is not None:
            if valid_mask.ndim == prediction.ndim - 1:
                valid_mask = valid_mask.unsqueeze(-3)
            valid = valid & torch.broadcast_to(valid_mask.bool(), prediction.shape)
        if frame_mask is not None:
            valid = valid & torch.broadcast_to(
                frame_mask.reshape(*frame_mask.shape, *([1] * (valid.ndim - frame_mask.ndim))),
                prediction.shape,
            )
        # SILog operates independently on each predicted frame. This avoids a
        # global scale offset in one horizon step cancelling another step's
        # error. ``relative_depth=False`` retains the prior public option by
        # disabling SILog's scale-invariant term.
        # Mask before nonlinear operations so ignored NaN/Inf labels cannot
        # create undefined derivatives, including on wholly invalid frames.
        safe_prediction = torch.where(valid, prediction, torch.ones_like(prediction))
        safe_target = torch.where(valid, target, torch.ones_like(target))
        log_error = safe_prediction.clamp_min(1e-3).log() - safe_target.clamp_min(1e-3).log()
        log_error = torch.where(valid, log_error, torch.zeros_like(log_error))
        spatial_dims = (-1, -2, -3)
        count = valid.sum(dim=spatial_dims)
        safe_count = count.clamp_min(1).to(log_error.dtype)
        mean_error = log_error.sum(dim=spatial_dims) / safe_count
        mean_squared_error = log_error.square().sum(dim=spatial_dims) / safe_count
        scale_term = self.silog_lambda if self.relative_depth else 0.0
        silog_variance = (mean_squared_error - scale_term * mean_error.square()).clamp_min(0)
        # The offset makes the derivative finite for an exact reconstruction,
        # while subtracting it keeps the SILog value itself unchanged at zero.
        epsilon = torch.finfo(log_error.dtype).eps
        silog = (silog_variance + epsilon).sqrt() - epsilon ** 0.5
        valid_frames = count > 0

        # Compare first-order changes in log-depth only where both pixels in
        # each finite-difference pair are valid.
        horizontal_error = log_error[..., :, 1:] - log_error[..., :, :-1]
        horizontal_valid = valid[..., :, 1:] & valid[..., :, :-1]
        vertical_error = log_error[..., 1:, :] - log_error[..., :-1, :]
        vertical_valid = valid[..., 1:, :] & valid[..., :-1, :]
        # For future depth, reduce the batch and pixels while keeping time.
        gradient_dims = (0, *spatial_dims) if frame_weights is not None else None
        gradient_sum = (
            (horizontal_error.abs() * horizontal_valid).sum(dim=gradient_dims)
            + (vertical_error.abs() * vertical_valid).sum(dim=gradient_dims)
        )
        gradient_count = (
            horizontal_valid.sum(dim=gradient_dims) + vertical_valid.sum(dim=gradient_dims)
        )
        gradient = gradient_sum / gradient_count.clamp_min(1).to(log_error.dtype)
        if frame_weights is None:
            return _masked_mean(silog, valid_frames) + self.depth_gradient_weight * gradient

        valid_per_step = valid_frames.sum(dim=0)
        silog_per_step = (silog * valid_frames).sum(dim=0) / valid_per_step.clamp_min(1)
        steps = silog_per_step.numel()
        weights = frame_weights[:steps] + (1.0,) * max(0, steps - len(frame_weights))
        loss_per_step = silog_per_step + self.depth_gradient_weight * gradient
        # Average over supervised steps so each weight is a direct multiplier.
        return _masked_mean(loss_per_step * loss_per_step.new_tensor(weights), valid_per_step > 0)

    def bev(self, prediction: torch.Tensor, target: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
            frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if prediction.ndim == 5:
            b, k, c, h, w = prediction.shape
            pred_flat = prediction.reshape(b * k, c, h, w)
            target_flat = target.reshape(b * k, h, w).long()
        elif prediction.ndim == 4:
            pred_flat = prediction
            target_flat = target.long()
        else:
            raise ValueError("BEV prediction must be [B,C,H,W] or [B,K,C,H,W]")
        if target_flat.shape != (pred_flat.shape[0], *pred_flat.shape[-2:]):
            raise ValueError("BEV target shape must match prediction")
        class_weights = self.bev_class_weights
        # Unit-test models can intentionally use fewer than the production
        # eight classes. Do not apply the default eight-class vector there;
        # explicitly supplied incompatible weights still produce an error.
        if class_weights is not None and class_weights.numel() != pred_flat.shape[1]:
            if self._default_bev_class_weights:
                class_weights = None
            else:
                raise ValueError("bev_class_weights must contain one value per BEV class")
        loss = F.cross_entropy(pred_flat, target_flat,
                               weight=class_weights,
                               ignore_index=-1, reduction="none").reshape(target.shape)
        valid = target != -1
        if valid_mask is not None:
            valid = valid & torch.broadcast_to(valid_mask.bool(), target.shape)
        if frame_mask is not None:
            valid = valid & torch.broadcast_to(
                frame_mask.reshape(*frame_mask.shape, *([1] * (valid.ndim - frame_mask.ndim))),
                target.shape,
            )
        return _masked_mean(loss, valid)

    @staticmethod
    def trajectory(prediction: torch.Tensor, target: torch.Tensor,
                   frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.shape[-1] != 3:
            raise ValueError("trajectory and target must be [B,K,3]")
        # Match DrivoR: all state dimensions, including heading, receive L1
        # imitation supervision.
        return _masked_mean((prediction - target).abs().sum(-1), frame_mask)

    @staticmethod
    def candidate_cost(prediction: torch.Tensor, target: torch.Tensor,
                       frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Per-sample, per-candidate imitation cost [B,N]."""
        if prediction.ndim != 4 or target.shape != prediction.shape[:1] + prediction.shape[2:]:
            raise ValueError("candidates must be [B,N,K,3], target [B,K,3]")
        # This is DrivoR's per-candidate trajectory distance before its
        # best-of-N reduction: mean_t ||proposal_t - expert_t||_1.
        cost = (prediction - target[:, None]).abs().sum(-1)
        if frame_mask is None:
            return cost.mean(-1)
        mask = frame_mask.to(cost.dtype)[:, None, :]
        return (cost * mask).sum(-1) / mask.sum(-1).clamp_min(1)

    def diversity(self, candidates: torch.Tensor) -> torch.Tensor:
        """DrivoR's inter-proposal diversity objective.

        Minimising the returned negative nearest-neighbour distance spreads
        the closest pair of full trajectories apart. The diagonal offset is
        deliberately retained to match DrivoR exactly.
        """
        if candidates.shape[1] < 2:
            return candidates.sum() * 0
        distance = torch.linalg.vector_norm(
            candidates[:, :, None] - candidates[:, None], ord=1, dim=-1
        ).mean(-1)
        distance = distance + (distance == 0)
        return -distance.amin(1).amin(1).mean()

    @staticmethod
    def _score_component_targets(
        labels: dict[str, torch.Tensor] | torch.Tensor,
        expected_shape: torch.Size,
    ) -> dict[str, torch.Tensor]:
        if isinstance(labels, torch.Tensor):
            if labels.shape != (*expected_shape, 7):
                raise ValueError("DrivoR score tensor must be [B,N,7]")
            # DrivoR metric order: NOC, DAC, progress, TTC, comfort, DDC,
            # and a final aggregate value that is not a criterion label.
            result = {
                "no_at_fault_collisions": labels[..., 0],
                "drivable_area_compliance": labels[..., 1],
                "ego_progress": labels[..., 2],
                "time_to_collision_within_bound": labels[..., 3],
                "comfort": labels[..., 4],
                "driving_direction_compliance": labels[..., 5],
            }
        elif isinstance(labels, dict):
            result = labels
        else:
            raise TypeError("candidate_subscores must be a dict or [B,N,7] tensor")
        if set(result) != set(SCORE_KEYS):
            raise ValueError("candidate_subscores needs all six DrivoR criteria")
        if any(value.shape != expected_shape for value in result.values()):
            raise ValueError("each candidate_subscore must be [B,N]")
        return result

    def _component_losses(
        self, logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
        losses: dict[str, torch.Tensor],
    ) -> None:
        count = len(labels)
        for name, target in labels.items():
            target = target.to(device=logits[name].device, dtype=logits[name].dtype)
            valid = torch.isfinite(target)
            if name == "time_to_collision_within_bound":
                valid = valid & (target != 2.0)  # DrivoR's unknown TTC code.
            if name in ("no_at_fault_collisions", "driving_direction_compliance"):
                target = torch.where(target == 0.5, torch.zeros_like(target), target)
            target = torch.where(valid, target, torch.zeros_like(target))
            valid = valid & (target >= 0) & (target <= 1)
            criterion = F.binary_cross_entropy_with_logits(
                logits[name], target.clamp(0, 1), reduction="none"
            )
            losses[f"score_{name}"] = (
                _masked_mean(criterion, valid)
                * self.score_component_weight / count
            )

    def _world_losses(self, output: dict, targets: dict,
                      losses: dict[str, torch.Tensor]) -> None:
        mask = targets.get("frame_valid_mask")
        if "future_depth" in targets:
            losses["depth"] = self.depth(
                output["depth"], targets["future_depth"],
                targets.get("depth_valid_mask"), mask,
                frame_weights=FUTURE_DEPTH_FRAME_WEIGHTS,
            ) * self.depth_weight
        if "future_bev" in targets:
            losses["bev"] = self.bev(
                output["bev"], targets["future_bev"],
                targets.get("bev_valid_mask"), mask,
            ) * self.bev_weight

    def _current_reconstruction_losses(self, output: dict, targets: dict,
                                       losses: dict[str, torch.Tensor]) -> None:
        """Supervise spatial decoders on the observed scene registers."""
        reconstruction = output.get("current_reconstruction")
        if reconstruction is None:
            return
        if "current_depth" in targets:
            losses["current_depth"] = self.depth(
                reconstruction["depth"], targets["current_depth"],
                targets.get("current_depth_valid_mask"),
            ) * self.current_depth_weight
        if "current_bev" in targets:
            losses["current_bev"] = self.bev(
                reconstruction["bev"], targets["current_bev"],
                targets.get("current_bev_valid_mask"),
            ) * self.current_bev_weight

    def forward(self, output: dict, targets: dict) -> dict[str, torch.Tensor]:
        """Returns individual weighted losses and their differentiable total."""
        if "trajectory" in output:
            reference = output["trajectory"]
        else:
            reference = output["registers"]
        losses: dict[str, torch.Tensor] = {}
        if "trajectory" in output:
            self._current_reconstruction_losses(output, targets, losses)
            if "world_supervision" in output:
                self._world_losses(output["world_supervision"], targets, losses)
            if "trajectory" in targets:
                target = targets["trajectory"]
                mask = targets.get("frame_valid_mask")
                # WAM has one initial proposal set followed by a proposal set
                # after every imagined world step. Treat those exactly as
                # DrivoR's proposal_list: best-of-N imitation plus its
                # full-trajectory inter-proposal objective, accumulated with
                # prev_weight. The final candidates are the final entry of
                # this list, so they must not be counted a second time.
                proposal_sets = [output["initial_candidates"]]
                for rollout in output["planning_rounds"]:
                    intermediate = rollout["trajectory_intermediates"]
                    for step in range(intermediate.shape[2]):
                        proposal_sets.append(intermediate[:, :, step])
                trajectory_loss = target.new_zeros(())
                final_costs = None
                for proposals in proposal_sets:
                    costs = self.candidate_cost(proposals, target, mask)
                    min_loss = costs.min(dim=1).values.mean()
                    if "trajectory_long" in targets:
                        min_loss = min_loss + self.candidate_cost(
                            proposals, targets["trajectory_long"], mask
                        ).min(dim=1).values.mean()
                    inter_loss = self.diversity(proposals)
                    trajectory_loss = (
                        self.prev_weight * trajectory_loss
                        + min_loss + self.inter_weight * inter_loss
                    )
                    final_costs = costs
                losses["trajectory"] = trajectory_loss * self.trajectory_weight
                component_labels = None
                if self.pdms_score and "candidate_subscores" in targets:
                    component_labels = self._score_component_targets(
                        targets["candidate_subscores"],
                        output["candidate_scores"].shape,
                    )
                    self._component_losses(
                        output["candidate_score_logits"],
                        component_labels,
                        losses,
                    )
                # External quality must match these exact refined candidates.
                # With no quality or criterion labels, imitation distance is
                # only a provisional target for learning candidate ranking.
                if not self.pdms_score:
                    score_target = final_costs.detach().argmin(dim=1)
                elif "candidate_quality" in targets:
                    quality = targets["candidate_quality"]
                    if quality.shape != output["candidate_scores"].shape:
                        raise ValueError("candidate_quality must be [B,N]")
                    score_target = quality.detach().argmax(dim=1)
                elif component_labels is None:
                    score_target = final_costs.detach().argmin(dim=1)
                else:
                    score_target = None
                if score_target is not None:
                    losses["score"] = F.cross_entropy(
                        output["candidate_scores"], score_target
                    ) * self.score_weight
        elif "memories" in output:
            self._current_reconstruction_losses(output, targets, losses)
            self._world_losses(output, targets, losses)
        else:
            if "depth" in targets:
                losses["depth"] = self.depth(
                    output["depth"], targets["depth"],
                    targets.get("depth_valid_mask"),
                ) * self.depth_weight
            if "bev" in targets:
                losses["bev"] = self.bev(
                    output["bev"], targets["bev"],
                    targets.get("bev_valid_mask"),
                ) * self.bev_weight
        optimized_losses = losses
        if output.get("world_model_frozen", False):
            # Keep spatial losses visible to the logger without including
            # them (even as zero-weight terms) in the planning objective.
            spatial_keys = {"current_depth", "current_bev", "depth", "bev"}
            optimized_losses = {key: value for key, value in losses.items()
                                if key not in spatial_keys}
        losses["total"] = (
            torch.stack(list(optimized_losses.values())).sum()
            if optimized_losses else reference.sum() * 0
        )
        return losses
