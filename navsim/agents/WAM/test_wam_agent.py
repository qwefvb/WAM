"""Checks for NAVSIM stage routing and checkpoint transfer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .test_wam import TinyEncoder, tiny_model
from .wam_agent import WAMAgent
from .wam_model import WAMModel


class WAMAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_agent(self, stage, **kwargs):
        config = tiny_model().config
        with patch("navsim.agents.WAM.wam_agent.WAMModel",
                   side_effect=lambda cfg: WAMModel(cfg, scene_encoder=TinyEncoder())):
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
                "diag_future_depth_relative_smooth_l1",
                "diag_future_depth_relative_log_rmse",
                "diag_future_bev_pixel_accuracy",
                "diag_future_bev_miou",
            })
            self.assertTrue(torch.isfinite(losses["loss"]))
            self.assertTrue(all(not value.requires_grad for key, value in losses.items()
                                if key.startswith("diag_")))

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
            inference = agent.forward(features)
            self.assertIn("trajectory", inference)
            self.assertNotIn("world_supervision", inference)
            self.assertNotIn("future_actions", features)

    def test_joint_loads_world_checkpoint_and_trains_planning(self):
        world = self.make_agent("world")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world.ckpt"
            torch.save({"state_dict": {f"agent._wam_model.{key}": value
                                       for key, value in world._wam_model.state_dict().items()}}, path)
            joint = self.make_agent("joint", world_checkpoint_path=str(path))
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
        self.assertIsNotNone(joint._wam_model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad)


if __name__ == "__main__":
    unittest.main()
