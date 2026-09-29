"""Two-stage world-action model with causal imagined rollouts."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .modules.action_encoder import ActionEncoder
from .config import WAMConfig
from .modules.memory_register import MemoryRegister
from .modules.scene_encoder import SceneEncoder
from .modules.scorer import CandidateScorer
from .modules.spatial_heads import BEVHead, DepthHead
from .modules.trajectory_decoder import TrajectoryDecoder
from .modules.world_predictor import WorldPredictor


class WAMModel(nn.Module):
    """A model-only API; the caller owns data loading and optimization.

    An injected scene_encoder must map [B,N,3,H,W] to [B,scene_tokens,D].
    """

    def __init__(self, config: WAMConfig | None = None,
                 scene_encoder: nn.Module | None = None) -> None:
        super().__init__()
        self.config = config or WAMConfig()
        self.scene_encoder = scene_encoder if scene_encoder is not None else SceneEncoder(self.config)

        self.action_encoder = ActionEncoder(self.config.hidden_dim, self.config.step_seconds)
        self.world_predictor = WorldPredictor(self.config)
        self.memory_register = MemoryRegister(self.config)
        self.depth_head = DepthHead(self.config)
        self.bev_head = BEVHead(self.config)
        self.trajectory_decoder = TrajectoryDecoder(self.config)
        self.candidate_scorer = CandidateScorer(self.config)

    def _encode_history(self, observations: dict[str, torch.Tensor]
                        ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        depth_features = None
        if "history_registers" in observations:
            history = observations["history_registers"]
        elif "current_images" in observations:
            images = observations["current_images"]
            if images.ndim != 6 or images.shape[2] != self.config.num_cameras:
                raise ValueError("current_images must be [B,1,num_cameras,3,H,W]")
            encoded_history = []
            for index in range(images.shape[1]):
                if (index == images.shape[1] - 1 and
                        hasattr(self.scene_encoder, "forward_with_depth_features")):
                    scene, depth_features = self.scene_encoder.forward_with_depth_features(
                        images[:, index]
                    )
                else:
                    scene = self.scene_encoder(images[:, index])
                encoded_history.append(scene)
            history = torch.stack(encoded_history, dim=1)
        else:
            raise KeyError("observations needs current_images or history_registers")
        if (history.ndim != 4 or history.shape[2:] !=
                (self.config.num_scene_tokens, self.config.hidden_dim)):
            raise ValueError("history_registers must be [B,H,num_scene_tokens,hidden_dim]")
        history_action_tokens = None
        if history.shape[1] > 1:
            actions = observations.get("history_actions")
            if actions is None or actions.shape != (history.shape[0], history.shape[1] - 1, 5):
                raise ValueError("multiple history frames require history_actions [B,H-1,5]")
            history_action_tokens = self.action_encoder(
                actions.reshape(-1, 5)
            ).reshape(history.shape[0], history.shape[1] - 1, -1)
        memory = self.memory_register.initialize(
            history[:, -1], history[:, :-1], history_action_tokens
        )
        return history[:, -1], memory, depth_features

    def _rollout(self, scene: torch.Tensor, memory: torch.Tensor,
                 actions: torch.Tensor, *,
                 queries: torch.Tensor | None = None,
                 reference_trajectory: torch.Tensor | None = None,
                 depth_intrinsics: torch.Tensor | None = None,
                 depth_features: tuple[torch.Tensor, ...] | None = None,
                 bev_front_intrinsics: torch.Tensor | None = None,
                 bev_front_camera_to_ego: torch.Tensor | None = None,
                 decode_spatial: bool = True) -> dict[str, Any]:
        if actions.ndim != 3 or actions.shape[0] != scene.shape[0] or actions.shape[-1] != 5:
            raise ValueError("actions must be [B,K,5]")
        steps = actions.shape[1]
        if not 1 <= steps <= self.config.num_steps:
            raise ValueError("rollout steps outside configured horizon")
        if depth_intrinsics is not None and depth_intrinsics.shape != (scene.shape[0], steps, 3, 3):
            raise ValueError("depth_intrinsics must be [B,K,3,3] in output-pixel units")
        predicted, memories, depths, bevs, trajectory_intermediates = [], [], [], [], []
        # Retain the exact, partly revised trajectory and raw action used at
        # every planning step. Joint training selects this action path for
        # spatial supervision.
        action_trajectories, rollout_actions = [], []
        plan = reference_trajectory
        committed_poses = []
        for step in range(steps):
            if plan is None:
                raw_action = actions[:, step]
            else:
                # Future actions follow the revised plan. Keep the already
                # imagined path prefix fixed within this rollout.
                motion_plan = (
                    plan if not committed_poses else
                    torch.cat((torch.stack(committed_poses, dim=1), plan[:, step:]), dim=1)
                )
                raw_action = ActionEncoder.from_trajectory(
                    motion_plan, self.config.step_seconds
                )[:, step]
                committed_poses.append(plan[:, step])
                action_trajectories.append(motion_plan)
                rollout_actions.append(raw_action)
            action = self.action_encoder(raw_action)
            successor = self.world_predictor(scene, memory, action, step)
            memory = self.memory_register(memory, scene, successor, action)
            if queries is not None:
                queries = self.trajectory_decoder.interact(queries, memory, step)
                if plan is not None:
                    plan = self.trajectory_decoder.refine(queries, plan)
                    trajectory_intermediates.append(plan)
            predicted.append(successor)
            memories.append(memory)
            if decode_spatial:
                intrinsics = None if depth_intrinsics is None else depth_intrinsics[:, step]
                depths.append(self.depth_head(successor, intrinsics, depth_features))
                bevs.append(self.bev_head(successor, depth_features,
                                           bev_front_intrinsics, bev_front_camera_to_ego))
        result: dict[str, Any] = {
            "registers": torch.stack(predicted, dim=1),
            "memories": torch.stack(memories, dim=1),
            "final_memory": memory,
        }
        if queries is not None:
            result["trajectory_queries"] = queries
            if trajectory_intermediates:
                result["trajectory_intermediates"] = torch.stack(
                    trajectory_intermediates, dim=1
                )
                result["refined_trajectory"] = plan
            result["action_trajectories"] = torch.stack(action_trajectories, dim=1)
            result["rollout_actions"] = torch.stack(rollout_actions, dim=1)
        if decode_spatial:
            result["depth"] = torch.stack(depths, dim=1)
            result["bev"] = torch.stack(bevs, dim=1)
        return result

    def forward_reconstruction(self, images: torch.Tensor,
                               depth_intrinsics: torch.Tensor | None = None,
                               bev_front_intrinsics: torch.Tensor | None = None,
                               bev_front_camera_to_ego: torch.Tensor | None = None
                               ) -> dict[str, torch.Tensor]:
        """Preheat the scene registers and both spatial heads."""
        if hasattr(self.scene_encoder, "forward_with_depth_features"):
            scene, depth_features = self.scene_encoder.forward_with_depth_features(images)
        else:
            scene, depth_features = self.scene_encoder(images), None
        return {
            "registers": scene,
            "depth": self.depth_head(scene, depth_intrinsics, depth_features),
            "bev": self.bev_head(scene, depth_features, bev_front_intrinsics,
                                 bev_front_camera_to_ego),
        }

    def _decode_current_reconstruction(
        self, scene: torch.Tensor, current_depth_intrinsics: torch.Tensor | None,
        depth_features: tuple[torch.Tensor, ...] | None = None,
        bev_front_intrinsics: torch.Tensor | None = None,
        bev_front_camera_to_ego: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode the observed current-frame scene registers."""
        return {
            "registers": scene,
            "depth": self.depth_head(scene, current_depth_intrinsics, depth_features),
            "bev": self.bev_head(scene, depth_features, bev_front_intrinsics,
                                 bev_front_camera_to_ego),
        }

    def forward_world(self, observations: dict[str, torch.Tensor],
                      future_actions: torch.Tensor, *,
                      depth_intrinsics: torch.Tensor | None = None,
                      current_depth_intrinsics: torch.Tensor | None = None,
                      bev_front_intrinsics: torch.Tensor | None = None,
                      bev_front_camera_to_ego: torch.Tensor | None = None
                      ) -> dict[str, Any]:
        """Stage 1: supervise current reconstruction and future rollouts."""
        scene, memory, depth_features = self._encode_history(observations)
        output = self._rollout(
            scene, memory, future_actions, depth_intrinsics=depth_intrinsics,
            depth_features=depth_features,
            bev_front_intrinsics=bev_front_intrinsics,
            bev_front_camera_to_ego=bev_front_camera_to_ego,
        )
        output["current_reconstruction"] = self._decode_current_reconstruction(
            scene, current_depth_intrinsics, depth_features, bev_front_intrinsics,
            bev_front_camera_to_ego,
        )
        return output

    def forward_joint(self, observations: dict[str, torch.Tensor],
                      ego_status: torch.Tensor, *,
                      future_actions: torch.Tensor | None = None,
                      target_trajectory: torch.Tensor | None = None,
                      depth_intrinsics: torch.Tensor | None = None,
                      current_depth_intrinsics: torch.Tensor | None = None,
                      bev_front_intrinsics: torch.Tensor | None = None,
                      bev_front_camera_to_ego: torch.Tensor | None = None
                      ) -> dict[str, Any]:
        """Refine candidates and decode the observed scene registers."""
        scene, initial_memory, depth_features = self._encode_history(observations)
        if ego_status.ndim == 3:
            ego_status = ego_status[:, -1]
        initial_candidates, initial_queries = self.trajectory_decoder.initialize(
            scene, ego_status
        )
        batch, candidates, steps, _ = initial_candidates.shape
        if steps != self.config.num_steps:
            raise RuntimeError("trajectory decoder horizon disagrees with config")
        scene_flat = scene[:, None].expand(
            batch, candidates, *scene.shape[1:]
        ).reshape(batch * candidates, *scene.shape[1:])
        memory_flat = initial_memory[:, None].expand(
            batch, candidates, *initial_memory.shape[1:]
        ).reshape(batch * candidates, *initial_memory.shape[1:])

        def candidate_rollout(plan: torch.Tensor, queries: torch.Tensor | None = None
                              ) -> dict[str, Any]:
            flat_plan = plan.reshape(batch * candidates, steps, 3)
            flat_queries = None if queries is None else queries.reshape(
                batch * candidates, steps, self.config.hidden_dim
            )
            output = self._rollout(
                scene_flat, memory_flat,
                ActionEncoder.from_trajectory(flat_plan, self.config.step_seconds),
                queries=flat_queries,
                reference_trajectory=flat_plan if flat_queries is not None else None,
                decode_spatial=False,
            )
            return {
                name: value.reshape(batch, candidates, *value.shape[1:])
                for name, value in output.items()
            }

        trajectory = initial_candidates
        rounds = []
        for _ in range(self.config.refinement_rounds):
            rollout = candidate_rollout(trajectory, initial_queries)
            trajectory = rollout["refined_trajectory"]
            rounds.append(rollout)

        # Score each detached proposal against the fixed observed scene.
        scoring_trajectory = trajectory.detach()
        scores, score_logits = self.candidate_scorer(scoring_trajectory, scene)
        selected_index = scores.argmax(dim=1)
        row = torch.arange(batch, device=scores.device)
        result: dict[str, Any] = {
            "current_reconstruction": self._decode_current_reconstruction(
                scene, current_depth_intrinsics, depth_features, bev_front_intrinsics,
                bev_front_camera_to_ego,
            ),
            "trajectory": trajectory[row, selected_index],
            "initial_trajectory": initial_candidates[row, selected_index],
            "candidate_trajectories": trajectory,
            "initial_candidates": initial_candidates,
            "candidate_scores": scores,
            "candidate_score_logits": score_logits,
            "selected_index": selected_index,
            "planning_rounds": rounds,
        }
        if target_trajectory is not None:
            if target_trajectory.shape != (batch, self.config.num_steps, 3):
                raise ValueError("target_trajectory must be [B,num_steps,3]")
            # Candidate identity may differ at each rollout step. Compare the
            # complete trajectory that yielded that step's action with the
            # expert, then use its raw action for the spatial rollout.
            final_round = rounds[-1]
            action_plans = final_round["action_trajectories"]
            action_candidates = final_round["rollout_actions"]
            costs = (action_plans - target_trajectory[:, None, None]).abs().sum(-1).mean(-1)
            spatial_indices = costs.argmin(dim=1)
            gather_index = spatial_indices[:, None, :, None].expand(
                -1, 1, -1, action_candidates.shape[-1]
            )
            spatial_actions = action_candidates.gather(1, gather_index).squeeze(1)
            result["world_supervision"] = self._rollout(
                scene, initial_memory, spatial_actions,
                depth_intrinsics=depth_intrinsics,
                depth_features=depth_features,
                bev_front_intrinsics=bev_front_intrinsics,
                bev_front_camera_to_ego=bev_front_camera_to_ego,
            )
            result["spatial_supervision_indices"] = spatial_indices
            result["spatial_supervision_actions"] = spatial_actions
        elif future_actions is not None:
            # Compatibility path for callers without an expert trajectory.
            if future_actions.shape != (batch, self.config.num_steps, 5):
                raise ValueError("future_actions must be [B,num_steps,5]")
            world = self._rollout(
                scene, initial_memory, future_actions,
                depth_intrinsics=depth_intrinsics,
                depth_features=depth_features,
                bev_front_intrinsics=bev_front_intrinsics,
                bev_front_camera_to_ego=bev_front_camera_to_ego,
            )
            result["world_supervision"] = world
        return result

    def forward(self, observations: dict[str, torch.Tensor],
                ego_status: torch.Tensor, *,
                current_depth_intrinsics: torch.Tensor | None = None,
                bev_front_intrinsics: torch.Tensor | None = None,
                bev_front_camera_to_ego: torch.Tensor | None = None
                ) -> dict[str, Any]:
        """Inference consumes observed history and current ego status only."""
        return self.forward_joint(
            observations, ego_status,
            current_depth_intrinsics=current_depth_intrinsics,
            bev_front_intrinsics=bev_front_intrinsics,
            bev_front_camera_to_ego=bev_front_camera_to_ego,
        )
