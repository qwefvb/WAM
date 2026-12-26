"""Checks for NAVSIM stage routing and checkpoint transfer."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from .test_wam import TinyEncoder, tiny_model
from .losses import WAMLoss
from .wam_agent import WAMAgent
from .wam_model import WAMModel


class WAMAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_agent(self, stage, **kwargs):
        config = tiny_model().config
        return self.make_agent_with_config(config, stage, **kwargs)

    def make_agent_with_config(self, config, stage, **kwargs):
        with patch("navsim.agents.WAM.wam_agent.WAMModel",
                   side_effect=lambda cfg, **kw: WAMModel(cfg, scene_encoder=TinyEncoder(), **kw)):
            return WAMAgent(config=config, stage=stage,
                            feature_builders=[], target_builders=[], **kwargs)

    def test_stage_one_trains_and_validates_world_branch(self):
        agent = self.make_agent("world")
        features = {
            "current_images": torch.randn(1, 1, 2, 3, 8, 8),
            "future_actions": torch.randn(1, 2, 5),
        }
        targets = {
            "future_depth": torch.rand(1, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (1, 2, 4, 6)),
        }
        for mode in (True, False):
            agent.train(mode)
            output = agent(features)
            self.assertIn("memories", output)
            self.assertNotIn("candidate_trajectories", output)
            losses = agent.compute_loss(features, targets, output)
            self.assertEqual(set(losses), {
                "loss", "depth", "bev",
                "diag_future_depth_silog",
                "diag_future_depth_aligned_abs_rel",
                "diag_future_depth_aligned_delta1",
                "diag_future_depth_aligned_log_gradient",
                "diag_future_bev_pixel_accuracy",
                "diag_future_bev_miou",
            })
            self.assertTrue(torch.isfinite(losses["loss"]))
            self.assertTrue(all(not value.requires_grad for key, value in losses.items()
                                if key.startswith("diag_")))

    def test_depth_diagnostics_align_scale_per_rollout_frame(self):
        loss = WAMLoss(silog_lambda=0.6, depth_gradient_weight=0.25)
        agent = self.make_agent("world", loss=loss)
        target = torch.tensor([[
            [[[1.0, 2.0], [4.0, 8.0]]],
            [[[2.0, 3.0], [5.0, 7.0]]],
        ]])
        prediction = target * torch.tensor([[[[[3.0]]], [[[0.25]]]]])
        # Excluding the final rollout frame must affect both diagnostics and
        # the relative metrics, while a uniform scale error in the valid frame
        # is removed by log-domain alignment.
        frame_mask = torch.tensor([[True, False]])

        diagnostics = agent._depth_diagnostics(
            "future", prediction, target, None, frame_mask,
        )
        torch.testing.assert_close(
            diagnostics["diag_future_depth_aligned_abs_rel"], torch.tensor(0.0),
        )
        torch.testing.assert_close(
            diagnostics["diag_future_depth_aligned_delta1"], torch.tensor(1.0),
        )
        self.assertGreater(diagnostics["diag_future_depth_silog"], 0)
        torch.testing.assert_close(
            diagnostics["diag_future_depth_aligned_log_gradient"], torch.tensor(0.0),
        )

    def test_learned_top1_rank_in_true_pdm_scores_is_one_based(self):
        scores = torch.tensor([
            [0.2, 0.9, 0.4, 0.7],
            [0.8, 0.8, 0.1, 0.3],
        ])
        selected_index = torch.tensor([3, 1])
        rank = WAMAgent._rank_in_scores(scores, selected_index)
        torch.testing.assert_close(rank, torch.tensor([2, 1]))

    def test_supervised_forward_uses_target_actions_and_inference_does_not(self):
        from navsim.planning.training.agent_lightning_module import AgentLightningModule

        features = {
            "current_images": torch.randint(0, 256, (1, 1, 2, 3, 8, 8), dtype=torch.uint8),
            "current_ego_status": torch.randn(1, 11),
        }
        target = {
            "future_actions": torch.randn(1, 2, 5),
            "future_depth": torch.rand(1, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (1, 2, 4, 6)),
            "trajectory": torch.randn(1, 2, 3),
        }
        observations = WAMAgent._observations(features)
        expected = (features["current_images"].float() / 255 -
                    torch.tensor([.485, .456, .406]).view(1, 1, 1, 3, 1, 1)) / \
                   torch.tensor([.229, .224, .225]).view(1, 1, 1, 3, 1, 1)
        torch.testing.assert_close(observations["current_images"], expected)
        self.assertNotIn("future_actions", features)
        for stage in ("world", "joint"):
            agent = self.make_agent(stage)
            module = AgentLightningModule(agent)
            with patch.object(module, "log"):
                agent.train()
                training_loss = module._step((features, target), "train")
                self.assertTrue(torch.isfinite(training_loss))
                agent.eval()
                validation_loss = module.validation_step((features, target), 0)
                self.assertTrue(torch.isfinite(validation_loss))
            supervised = agent.forward_with_targets(features, target)
            self.assertIn("world_supervision" if stage == "joint" else "memories", supervised)
            if stage == "joint":
                torch.testing.assert_close(
                    supervised["spatial_supervision_actions"],
                    target["future_actions"],
                )
            inference = agent.forward(features)
            self.assertIn("trajectory", inference)
            self.assertNotIn("world_supervision", inference)
            self.assertNotIn("future_actions", features)

    def test_joint_loads_world_checkpoint_and_trains_planning(self):
        world = self.make_agent("world")
        with torch.no_grad():
            world._wam_model.scene_encoder.slots.fill_(0.42)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world.ckpt"
            torch.save({"state_dict": {f"agent._wam_model.{key}": value
                                       for key, value in world._wam_model.state_dict().items()}}, path)
            joint = self.make_agent("joint", world_checkpoint_path=str(path))
        model = joint._wam_model
        torch.testing.assert_close(model.planning_scene_encoder.slots, world._wam_model.scene_encoder.slots)
        self.assertNotEqual(model.planning_scene_encoder.slots.data_ptr(), model.scene_encoder.slots.data_ptr())
        torch.testing.assert_close(
            joint._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight,
            world._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight,
        )
        features = {
            "current_images": torch.randn(1, 1, 2, 3, 8, 8),
            "current_ego_status": torch.randn(1, 11),
        }
        target = {"trajectory": torch.randn(1, 2, 3)}
        output = joint(features)
        self.assertIn("candidate_trajectories", output)
        losses = joint.compute_loss(features, target, output)
        self.assertIn("trajectory", losses)
        losses["loss"].backward()
        # Planning trains its own memory and decoder after world weight transfer.
        self.assertIsNone(joint._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad)
        self.assertIsNotNone(joint._wam_model.trajectory_memory.initial.grad)
        self.assertIsNotNone(joint._wam_model.trajectory_decoder.refine_head.weight.grad)

    def test_joint_checkpoint_preserves_distinct_encoder_weights(self):
        source = self.make_agent("joint")._wam_model
        with torch.no_grad():
            source.planning_scene_encoder.slots.add_(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "joint.ckpt"
            state = source.state_dict()
            torch.save(state, path)
            agent = self.make_agent("joint", checkpoint_path=str(path))
            agent.initialize()
            model = agent._wam_model
            torch.testing.assert_close(model.scene_encoder.slots, source.scene_encoder.slots)
            torch.testing.assert_close(model.planning_scene_encoder.slots,
                                       source.planning_scene_encoder.slots)
            del state["planning_scene_encoder.slots"]
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, "planning_scene_encoder.slots"):
                agent.initialize()

    def test_joint_freeze_switch_and_optimizer_parameter_boundary(self):
        for frozen in (True, False):
            agent = self.make_agent_with_config(
                replace(tiny_model().config, freeze_world_model_in_joint=frozen), "joint",
            )
            agent.train()
            model = agent._wam_model
            self.assertEqual(model.world_model_frozen, frozen)
            self.assertEqual(model.scene_encoder.training, not frozen)
            optimizer = agent.get_optimizers()[0]
            groups = {group["name"]: group for group in optimizer.param_groups}
            self.assertEqual(set(groups), {"planning"} if frozen else {"planning", "world"})
            if not frozen:
                self.assertAlmostEqual(groups["world"]["lr"] / groups["planning"]["lr"], 0.1)
            optimized = {id(parameter) for group in optimizer.param_groups
                         for parameter in group["params"]}
            expected = {id(parameter) for parameter in model.parameters()
                        if parameter.requires_grad}
            self.assertEqual(optimized, expected)
            for name in model.WORLD_MODULE_NAMES:
                self.assertTrue(all(parameter.requires_grad == (not frozen)
                                    for parameter in getattr(model, name).parameters()))
            self.assertTrue(all(parameter.requires_grad
                                for name in model.PLANNING_MODULE_NAMES
                                for parameter in getattr(model, name).parameters()))
            if not frozen:
                output = agent.forward_with_targets({
                    "current_images": torch.randn(1, 1, 2, 3, 8, 8),
                    "current_ego_status": torch.randn(1, 11),
                }, {
                    "trajectory": torch.randn(1, 2, 3),
                    "future_actions": torch.randn(1, 2, 5),
                })
                losses = agent.loss(output, {
                    "trajectory": torch.randn(1, 2, 3),
                    "future_depth": torch.rand(1, 2, 1, 4, 6) + 1,
                })
                torch.testing.assert_close(losses["total"], sum(
                    value for key, value in losses.items() if key != "total"
                ))
                losses["total"].backward()
                self.assertIsNotNone(model.world_predictor.action_affine.weight.grad)

        world = self.make_agent("world")._wam_model
        self.assertFalse(world.world_model_frozen)
        self.assertTrue(all(not parameter.requires_grad
                            for name in world.PLANNING_MODULE_NAMES
                            for parameter in getattr(world, name).parameters()))

    def test_world_lr_scale_preserves_stage_one_and_scheduler_ratios(self):
        config = replace(tiny_model().config, world_model_lr_scale=0.05)
        world = self.make_agent_with_config(config, "world")
        optimizer = world.get_optimizers()[0]
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["name"], "world")
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-4)
        joint = self.make_agent_with_config(
            config, "joint", scheduler_args={"dataset_size": 640, "num_epochs": 2},
        )
        optimizers, schedulers = joint.get_optimizers()
        optimizer, scheduler = optimizers[0], schedulers[0]["scheduler"]
        for _ in range(15):
            groups = {group["name"]: group for group in optimizer.param_groups}
            self.assertAlmostEqual(groups["world"]["lr"] / groups["planning"]["lr"], 0.05)
            optimizer.step()
            scheduler.step()

    def test_world_lr_scale_validation(self):
        for value in (0, -0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "world_model_lr_scale"):
                replace(tiny_model().config, world_model_lr_scale=value)

    def test_legacy_checkpoint_initializes_missing_planning_modules(self):
        source = self.make_agent("world")._wam_model
        legacy = {key: value for key, value in source.state_dict().items()
                  if not key.startswith(("planning_scene_adapter.", "trajectory_memory."))}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.ckpt"
            torch.save(legacy, path)
            target = self.make_agent("joint", world_checkpoint_path=str(path))._wam_model
            for key, value in legacy.items():
                torch.testing.assert_close(target.state_dict()[key], value)
            tokens = torch.randn(2, 4, 16)
            torch.testing.assert_close(target.planning_scene_adapter(tokens), tokens,
                                       rtol=0, atol=0)
            prior = dict(legacy)
            for key, value in source.planning_scene_adapter.state_dict().items():
                prior[f"planning_scene_adapter.{key}"] = value
                prior[f"planning_memory_adapter.{key}"] = value
            torch.save({"state_dict": {f"agent._wam_model.{key}": value
                                       for key, value in prior.items()}}, path)
            target = self.make_agent("joint", world_checkpoint_path=str(path))._wam_model
            for key, value in prior.items():
                if not key.startswith("planning_memory_adapter."):
                    torch.testing.assert_close(target.state_dict()[key], value)

            # Missing world weights and incomplete planning states must
            # still fail instead of silently changing the pretrained model.
            broken_world = dict(legacy)
            broken_world.pop("world_predictor.action_affine.weight")
            torch.save(broken_world, path)
            with self.assertRaisesRegex(RuntimeError, "missing keys"):
                self.make_agent("joint", world_checkpoint_path=str(path))
            partial = dict(source.state_dict())
            partial.pop("trajectory_memory.initial")
            torch.save(partial, path)
            with self.assertRaisesRegex(RuntimeError, "missing keys"):
                self.make_agent("joint", world_checkpoint_path=str(path))

    def test_joint_reinitializes_candidate_queries_when_count_changes(self):
        base_config = tiny_model().config
        world_config = replace(base_config, num_candidates=2)
        joint_config = replace(base_config, num_candidates=4)
        world = self.make_agent_with_config(world_config, "world")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world.ckpt"
            torch.save({"state_dict": {
                f"agent._wam_model.{key}": value
                for key, value in world._wam_model.state_dict().items()
            }}, path)
            joint = self.make_agent_with_config(
                joint_config, "joint", world_checkpoint_path=str(path),
            )

        torch.testing.assert_close(
            joint._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight,
            world._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight,
        )
        self.assertEqual(
            tuple(joint._wam_model.trajectory_decoder.candidate_queries.shape),
            (1, 4, 1, 16),
        )


if __name__ == "__main__":
    unittest.main()
