"""Behavior checks for action conditioning and the joint gradient path."""

import unittest

import torch
from torch import nn

from .modules.action_encoder import ActionEncoder
from .config import WAMConfig
from .losses import WAMLoss
from .wam_model import WAMModel


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 16)
        self.slots = nn.Parameter(torch.randn(1, 4, 16) * 0.1)

    def forward(self, images):
        return self.projection(images.mean((-1, -2)).mean(1))[:, None] + self.slots


def tiny_model(pdms_score=True):
    config = WAMConfig(
        pdms_score=pdms_score, num_cameras=2, registers_per_camera=2, hidden_dim=16,
        memory_registers=4, num_steps=2, num_heads=4,
        num_candidates=4, planning_adapter_dim=8,
        predictor_layers=1, memory_layers=1, trajectory_layers=1,
        depth_query_hw=(2, 3), depth_output_hw=(4, 6),
        bev_query_hw=(2, 3), bev_output_hw=(4, 6), bev_classes=3,
        depth_feature_blocks=(3, 7), bev_feature_blocks=(3, 7),
    )
    return WAMModel(config, scene_encoder=TinyEncoder())


class WAMBehaviorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_imitation_score_uses_final_decoder_queries_and_expert_label(self):
        model = tiny_model(pdms_score=False)
        output = model({"current_images": torch.randn(2, 1, 2, 3, 8, 8)},
                       torch.randn(2, 11))
        target = output["candidate_trajectories"][:, 1].detach().clone()
        targets = {"trajectory": target,
                   "candidate_quality": torch.tensor([[1., 0., 0., 0.]]).expand(2, -1),
                   "candidate_subscores": torch.zeros(2, 4, 7)}
        losses = WAMLoss(pdms_score=False, prev_weight=0, inter_weight=0)(output, targets)
        expected = torch.nn.functional.cross_entropy(output["candidate_scores"],
                                                     torch.ones(2, dtype=torch.long))
        torch.testing.assert_close(losses["score"], expected)
        self.assertEqual(output["candidate_score_logits"], {})
        self.assertFalse(any(key.startswith("score_") for key in losses))
        losses["score"].backward()
        self.assertGreater(model.trajectory_decoder.score_head[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.trajectory_decoder.memory_attn.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.trajectory_decoder.refine_head.weight.grad)
        row = torch.arange(2)
        torch.testing.assert_close(output["trajectory"],
                                   output["candidate_trajectories"][row, output["selected_index"]])

    def test_planning_memory_reads_each_predicted_scene_and_is_recurrent(self):
        model = tiny_model()
        predicted_scenes = []
        memory_updates = []
        decoder_memories = []
        predictor_hook = model.world_predictor.register_forward_hook(
            lambda module, inputs, output: predicted_scenes.append(output)
        )
        memory_hook = model.trajectory_memory.register_forward_hook(
            lambda module, inputs, output: memory_updates.append((inputs, output))
        )
        decoder_hook = model.trajectory_decoder.memory_attn.register_forward_pre_hook(
            lambda module, inputs: decoder_memories.append(inputs[1])
        )
        observations = {"current_images": torch.randn(2, 1, 2, 3, 8, 8)}
        try:
            output = model(observations, torch.randn(2, 11))
        finally:
            predictor_hook.remove()
            memory_hook.remove()
            decoder_hook.remove()
        self.assertEqual(len(memory_updates), model.config.num_steps)
        for step, ((_, scene), updated_memory) in enumerate(memory_updates):
            predicted_scene = predicted_scenes[step]
            torch.testing.assert_close(scene, predicted_scene, rtol=0, atol=0)
            self.assertFalse(scene.requires_grad)
            self.assertIs(decoder_memories[step], updated_memory)
        self.assertIs(memory_updates[1][0][0], memory_updates[0][1])
        self.assertEqual(tuple(output["trajectory"].shape), (2, 2, 3))
        self.assertEqual(
            tuple(output["planning_rounds"][0]["trajectory_intermediates"].shape),
            (2, 4, 2, 2, 3),
        )
        loss = WAMLoss(score_weight=0, inter_weight=0, prev_weight=0)(
            output, {"trajectory": torch.randn(2, 2, 3)}
        )["total"]
        loss.backward()
        self.assertGreater(model.trajectory_memory.initial.grad.abs().sum().item(), 0)
        self.assertGreater(model.trajectory_memory.read_scene.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.trajectory_decoder.memory_attn.in_proj_weight.grad.abs().sum().item(), 0)
        row = torch.arange(2)
        torch.testing.assert_close(
            output["trajectory"],
            output["candidate_trajectories"][row, output["selected_index"]],
        )

    def test_trajectory_loss_only_reaches_planning_encoder(self):
        model = tiny_model()
        observations = {"current_images": torch.randn(2, 1, 2, 3, 8, 8)}
        output = model(observations, torch.randn(2, 11))
        loss = WAMLoss(score_weight=0, inter_weight=0, prev_weight=0)(
            output, {"trajectory": torch.randn(2, 2, 3)}
        )["total"]
        loss.backward()
        self.assertIsNone(
            model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad
        )
        self.assertIsNone(model.memory_register.initial.grad)
        self.assertIsNone(model.action_encoder.net[0].weight.grad)
        self.assertIsNone(model.scene_encoder.projection.weight.grad)
        self.assertGreater(model.planning_scene_encoder.projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.planning_scene_encoder.slots.grad.abs().sum().item(), 0)
        self.assertIsNotNone(model.trajectory_decoder.refine_head.weight.grad)

    def test_joint_losses_isolate_encoders_and_world_dynamics(self):
        model = tiny_model()
        output = model.forward_joint(
            {"current_images": torch.randn(2, 1, 2, 3, 8, 8)},
            torch.randn(2, 11), future_actions=torch.randn(2, 2, 5),
        )
        losses = WAMLoss()(output, {
            "trajectory": torch.randn(2, 2, 3),
            "candidate_subscores": torch.ones(2, 4, 7),
            "current_depth": torch.rand(2, 1, 4, 6) + 1,
            "current_bev": torch.randint(0, 3, (2, 4, 6)),
            "future_depth": torch.rand(2, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (2, 2, 4, 6)),
        })
        spatial_keys = {"current_depth", "current_bev", "depth", "bev"}
        planning_loss = sum(value for key, value in losses.items()
                            if key not in spatial_keys | {"total"})
        planning_loss.backward(retain_graph=True)
        for name in model.WORLD_MODULE_NAMES:
            self.assertTrue(all(parameter.grad is None
                                for parameter in getattr(model, name).parameters()), name)
        for name in model.PLANNING_MODULE_NAMES:
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for parameter in getattr(model, name).parameters()), name)
        self.assertFalse(output["planning_rounds"][0]["memories"].requires_grad)
        self.assertTrue(output["world_supervision"]["memories"].requires_grad)
        model.zero_grad(set_to_none=True)
        # Future-only supervision must still reach every world module,
        # including the encoder and recurrent memory.
        (losses["depth"] + losses["bev"]).backward()
        for name in model.WORLD_MODULE_NAMES:
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for parameter in getattr(model, name).parameters()), name)
        for name in model.PLANNING_MODULE_NAMES:
            self.assertTrue(all(parameter.grad is None
                                for parameter in getattr(model, name).parameters()), name)

    def test_mixed_precision_planning_does_not_detach_world_weights(self):
        model = tiny_model()
        targets = {
            "trajectory": torch.randn(2, 2, 3),
            "future_depth": torch.rand(2, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (2, 2, 4, 6)),
        }
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = model.forward_joint(
                {"current_images": torch.randn(2, 1, 2, 3, 8, 8)},
                torch.randn(2, 11), future_actions=torch.randn(2, 2, 5),
                target_trajectory=targets["trajectory"],
            )
            losses = WAMLoss()(output, targets)
        (losses["depth"] + losses["bev"]).backward()
        for name in ("action_encoder", "world_predictor", "memory_register"):
            missing = [key for key, parameter in getattr(model, name).named_parameters()
                       if parameter.requires_grad and parameter.grad is None]
            self.assertEqual(missing, [], f"{name}: {missing}")

    def test_frozen_world_survives_planning_updates_with_identical_spatial_outputs(self):
        class StatefulEncoder(TinyEncoder):
            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm1d(16)
                self.dropout = nn.Dropout(0.5)

            def forward(self, images):
                tokens = super().forward(images)
                return self.dropout(self.norm(tokens.transpose(1, 2)).transpose(1, 2))

        torch.manual_seed(4)
        model = WAMModel(tiny_model().config, scene_encoder=StatefulEncoder()).eval()
        observations = {"current_images": torch.randn(2, 1, 2, 3, 8, 8,
                                                       requires_grad=True)}
        actions = torch.randn(2, 2, 5, requires_grad=True)
        ego = torch.randn(2, 11)
        targets = {
            "trajectory": torch.randn(2, 2, 3),
            "current_depth": torch.rand(2, 1, 4, 6) + 1,
            "current_bev": torch.randint(0, 3, (2, 4, 6)),
            "future_depth": torch.rand(2, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (2, 2, 4, 6)),
            "candidate_subscores": torch.ones(2, 4, 7),
        }
        with torch.no_grad():
            baseline = model.forward_world(observations, actions)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        model.set_world_model_frozen(True)
        model.train()
        frozen_baseline = model.forward_joint(
            observations, ego, future_actions=actions,
            target_trajectory=targets["trajectory"],
        )
        # Switching execution modes may select a numerically equivalent MHA
        # kernel. Once frozen, optimizer steps must preserve outputs exactly.
        for key in ("depth", "bev", "registers", "memories"):
            torch.testing.assert_close(frozen_baseline["world_supervision"][key], baseline[key])
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=0.01,
        )
        for _ in range(3):
            model.train()
            self.assertTrue(all(not getattr(model, name).training
                                for name in model.WORLD_MODULE_NAMES))
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_joint(
                observations, ego, future_actions=actions,
                target_trajectory=targets["trajectory"],
            )
            self.assertFalse(output["world_supervision"]["depth"].requires_grad)
            self.assertFalse(output["world_supervision"]["registers"].requires_grad)
            losses = WAMLoss()(output, targets)
            spatial = {"current_depth", "current_bev", "depth", "bev"}
            torch.testing.assert_close(losses["total"], sum(
                value for key, value in losses.items() if key not in spatial | {"total"}
            ))
            losses["total"].backward()
            for name in model.PLANNING_MODULE_NAMES:
                self.assertTrue(any(parameter.grad is not None and
                                    parameter.grad.abs().sum() > 0
                                    for parameter in getattr(model, name).parameters()), name)
            self.assertIsNotNone(observations["current_images"].grad)
            self.assertIsNone(actions.grad)
            optimizer.step()
        for name in model.WORLD_MODULE_NAMES:
            for key, value in model.state_dict().items():
                if key.startswith(name + "."):
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertTrue(all(parameter.grad is None
                                for parameter in getattr(model, name).parameters()))
        for key in ("planning_scene_encoder.slots", "planning_scene_adapter.up.weight", "trajectory_memory.initial"):
            self.assertFalse(torch.equal(model.state_dict()[key], before[key]))
        after = model.forward_joint(
            observations, ego, future_actions=actions,
            target_trajectory=targets["trajectory"],
        )
        for key in ("depth", "bev", "registers", "memories"):
            torch.testing.assert_close(after["world_supervision"][key],
                                       frozen_baseline["world_supervision"][key],
                                       rtol=0, atol=0)
        for key in ("depth", "bev"):
            torch.testing.assert_close(after["current_reconstruction"][key],
                                       frozen_baseline["current_reconstruction"][key],
                                       rtol=0, atol=0)

    def test_unfreezing_restores_original_trainability_and_spatial_gradients(self):
        model = tiny_model()
        # Represent the already frozen DINO parameters in the tiny encoder.
        model.scene_encoder.projection.weight.requires_grad_(False)
        flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        model.set_world_model_frozen(True)
        model.set_world_model_frozen(True)
        model.eval()
        model.train()
        model.set_world_model_frozen(False)
        self.assertFalse(model.world_model_frozen)
        self.assertTrue(all(getattr(model, name).training for name in model.WORLD_MODULE_NAMES))
        self.assertEqual(flags, {name: parameter.requires_grad
                                 for name, parameter in model.named_parameters()})
        output = model.forward_world(
            {"current_images": torch.randn(1, 1, 2, 3, 8, 8)},
            torch.randn(1, 2, 5),
        )
        WAMLoss()(output, {
            "future_depth": torch.rand(1, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (1, 2, 4, 6)),
        })["total"].backward()
        self.assertIsNotNone(model.world_predictor.action_affine.weight.grad)
        self.assertIsNotNone(model.depth_head.output[-1].weight.grad)
        self.assertIsNone(model.scene_encoder.projection.weight.grad)

    def test_stage_one_uses_depth_and_bev_without_future_register_targets(self):
        model = tiny_model()
        observations = {"current_images": torch.randn(2, 1, 2, 3, 8, 8)}
        actual_actions = torch.tensor([
            [[1., 0., 0., 1., .5], [1., 0., 0., 1., .5]],
            [[.5, 0., 0., 1., .5], [.5, 0., 0., 1., .5]],
        ])
        output = model.forward_world(observations, actual_actions)
        self.assertEqual(tuple(output["registers"].shape), (2, 2, 4, 16))
        self.assertEqual(tuple(output["current_reconstruction"]["depth"].shape), (2, 1, 4, 6))
        self.assertEqual(tuple(output["current_reconstruction"]["bev"].shape), (2, 3, 4, 6))
        self.assertNotIn("target_registers", output)
        labels = {
            "future_depth": torch.rand(2, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (2, 2, 4, 6)),
        }
        losses = WAMLoss()(output, labels)
        self.assertEqual(set(losses), {"depth", "bev", "total"})
        losses["total"].backward()
        grad = model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_current_reconstruction_loss_reaches_scene_encoder(self):
        model = tiny_model()
        output = model.forward_world(
            {"current_images": torch.randn(2, 1, 2, 3, 8, 8)},
            torch.randn(2, 2, 5),
        )
        losses = WAMLoss()(output, {
            "current_depth": torch.rand(2, 1, 4, 6) + 1,
            "current_bev": torch.randint(0, 3, (2, 4, 6)),
        })
        self.assertEqual(set(losses), {"current_depth", "current_bev", "total"})
        losses["total"].backward()
        self.assertIsNotNone(model.scene_encoder.slots.grad)
        self.assertGreater(model.scene_encoder.slots.grad.abs().sum().item(), 0)

    def test_current_bev_uses_its_separate_default_weight(self):
        prediction = torch.tensor([[[[2.0]], [[0.0]], [[-1.0]]]])
        target = torch.tensor([[[0]]])
        criterion = WAMLoss()
        output = {
            "registers": torch.empty(1),
            "current_reconstruction": {"bev": prediction},
            "memories": torch.empty(1),
            "bev": prediction[:, None],
        }
        losses = criterion(output, {
            "current_bev": target,
            "future_bev": target[:, None],
        })
        raw_bev = criterion.bev(prediction, target)
        torch.testing.assert_close(losses["current_bev"], 2 * raw_bev)
        torch.testing.assert_close(losses["bev"], raw_bev)

    def test_current_depth_uses_its_separate_default_weight(self):
        prediction = torch.tensor([[[[2.0]]]])
        target = torch.tensor([[[[1.0]]]])
        criterion = WAMLoss(relative_depth=False)
        output = {
            "registers": torch.empty(1),
            "memories": torch.empty(1),
            "current_reconstruction": {"depth": prediction},
            "depth": prediction[:, None],
        }
        losses = criterion(output, {
            "current_depth": target,
            "future_depth": target[:, None],
        })
        raw_depth = criterion.depth(prediction, target)
        torch.testing.assert_close(losses["current_depth"], 2 * raw_depth)
        torch.testing.assert_close(losses["depth"], raw_depth)

    def test_future_depth_weights_apply_to_the_full_loss_of_each_step(self):
        frame = torch.tensor([[[[1.0, 2.0], [4.0, 8.0]]]])
        prediction = frame[:, None].repeat(2, 8, 1, 1, 1).requires_grad_()
        target = torch.ones_like(prediction)
        valid_frames = torch.ones(2, 8, dtype=torch.bool)
        valid_frames[0, 4:] = False
        weights = torch.tensor([1., 1., 1., 1., 0.5, 0.2, 0.2, 0.1])
        criterion = WAMLoss(depth_weight=0.5)
        world = {"registers": torch.empty(1), "memories": torch.empty(1),
                 "depth": prediction}
        targets = {"future_depth": target, "frame_valid_mask": valid_frames}
        loss = criterion(world, targets)["depth"]
        frame_loss = criterion.depth(frame, torch.ones_like(frame))
        torch.testing.assert_close(loss, 0.5 * weights.mean() * frame_loss)
        joint = {"trajectory": torch.empty(1), "world_supervision": world}
        torch.testing.assert_close(criterion(joint, targets)["depth"], loss)

        loss.backward()
        expected_ratio = weights * valid_frames.sum(0)[0] / valid_frames.sum(0)
        torch.testing.assert_close(
            prediction.grad[1], prediction.grad[1, :1] * expected_ratio[:, None, None, None]
        )
        self.assertEqual(prediction.grad[0, 4:].count_nonzero().item(), 0)

    def test_joint_world_supervision_has_no_register_loss(self):
        model = tiny_model()
        observations = {"current_images": torch.randn(2, 1, 2, 3, 8, 8)}
        expert = torch.randn(2, 2, 3)
        actual_actions = ActionEncoder.from_trajectory(expert, .5)
        output = model.forward_joint(
            observations, torch.randn(2, 11), future_actions=actual_actions
        )
        self.assertEqual(tuple(output["current_reconstruction"]["depth"].shape), (2, 1, 4, 6))
        self.assertEqual(tuple(output["current_reconstruction"]["bev"].shape), (2, 3, 4, 6))
        labels = {
            "trajectory": expert,
            "future_depth": torch.rand(2, 2, 1, 4, 6) + 1,
            "future_bev": torch.randint(0, 3, (2, 2, 4, 6)),
        }
        losses = WAMLoss()(output, labels)
        self.assertIn("depth", losses)
        self.assertIn("bev", losses)
        self.assertIn("trajectory", losses)
        self.assertNotIn("latent", losses)
        self.assertNotIn("target_registers", output["world_supervision"])
        losses["total"].backward()
        self.assertIsNotNone(model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad)

    def test_real_action_world_targets_do_not_enter_planning(self):
        model = tiny_model().eval()
        observations = {"current_images": torch.randn(1, 1, 2, 3, 8, 8)}
        ego = torch.randn(1, 11)
        first = torch.zeros(1, 2, 5)
        first[..., 3] = 1
        first[..., 4] = 0.5
        second = first.clone()
        second[..., 0] = 8
        with torch.no_grad():
            a = model.forward_joint(observations, ego, future_actions=first)
            b = model.forward_joint(observations, ego, future_actions=second)
        torch.testing.assert_close(a["candidate_trajectories"],
                                   b["candidate_trajectories"])
        torch.testing.assert_close(a["candidate_scores"], b["candidate_scores"])
        self.assertNotIn("target_registers", a["world_supervision"])
        self.assertFalse(torch.allclose(
            a["world_supervision"]["registers"],
            b["world_supervision"]["registers"],
        ))

    def test_candidate_scores_use_observed_scene_without_scoring_rollout(self):
        model = tiny_model().eval()
        observations = {"current_images": torch.randn(1, 1, 2, 3, 8, 8)}
        with torch.no_grad():
            model.planning_scene_encoder.slots.add_(1)
        predictor_calls = []
        scored_scenes = []
        predictor_hook = model.world_predictor.register_forward_pre_hook(
            lambda module, inputs: predictor_calls.append(inputs[3])
        )
        scorer_hook = model.candidate_scorer.register_forward_pre_hook(
            lambda module, inputs: scored_scenes.append(inputs[1].detach().clone())
        )
        try:
            output = model(observations, torch.randn(1, 11))
        finally:
            predictor_hook.remove()
            scorer_hook.remove()
        self.assertEqual(tuple(output["candidate_trajectories"].shape),
                         (1, 4, 2, 3))
        self.assertEqual(tuple(output["candidate_scores"].shape), (1, 4))
        self.assertEqual(predictor_calls, [0, 1])
        self.assertEqual(len(scored_scenes), 1)
        planning_tokens = model.planning_scene_encoder(observations["current_images"][:, -1])
        torch.testing.assert_close(scored_scenes[0], planning_tokens)
        self.assertNotIn("candidate_rollout", output)
        quality = torch.tensor([[0., 0., 10., 0.]])
        target = {"trajectory": torch.randn(1, 2, 3),
                  "candidate_quality": quality}
        losses = WAMLoss()(output, target)
        expected = torch.nn.functional.cross_entropy(
            output["candidate_scores"], torch.tensor([2])
        )
        torch.testing.assert_close(losses["score"], expected)
        losses["score"].backward()
        self.assertIsNone(model.world_predictor.blocks[0].cross_attn.in_proj_weight.grad)
        self.assertIsNone(model.memory_register.initial.grad)
        self.assertIsNone(model.trajectory_decoder.initial_head.weight.grad)
        self.assertIsNone(model.trajectory_decoder.refine_head.weight.grad)
        self.assertIsNone(model.trajectory_decoder.candidate_queries.grad)
        self.assertIsNone(model.scene_encoder.projection.weight.grad)
        self.assertGreater(model.planning_scene_encoder.projection.weight.grad.abs().sum().item(), 0)
        self.assertIsNotNone(model.planning_scene_adapter.up.weight.grad)
        self.assertIsNotNone(
            model.candidate_scorer.pred_score["ego_progress"][-1].weight.grad
        )

    def test_drivor_component_scores(self):
        model = tiny_model().eval()
        output = model(
            {"current_images": torch.randn(2, 1, 2, 3, 8, 8)},
            torch.randn(2, 11),
        )
        logits = output["candidate_score_logits"]
        self.assertEqual(len(logits), 6)
        for value in logits.values():
            self.assertEqual(tuple(value.shape), (2, 4))
        from .modules.scorer import CandidateScorer
        torch.testing.assert_close(
            output["candidate_scores"],
            CandidateScorer.aggregate(logits, model.candidate_scorer.weights),
        )
        labels = torch.zeros(2, 4, 7)
        labels[..., :6] = 1.0
        labels[..., 3] = 2.0  # Unknown TTC must be excluded.
        losses = WAMLoss()(output, {
            "trajectory": torch.randn(2, 2, 3),
            "candidate_subscores": labels,
        })
        self.assertNotIn("score", losses)  # Component supervision takes precedence.
        self.assertIn("score_ego_progress", losses)
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()
        self.assertIsNotNone(
            model.candidate_scorer.pred_score["comfort"][-1].weight.grad
        )

    def test_eight_world_steps_are_accumulated_like_drivor_proposals(self):
        from dataclasses import replace

        model = WAMModel(replace(tiny_model().config, num_steps=8),
                         scene_encoder=TinyEncoder()).eval()
        output = model(
            {"history_registers": torch.randn(1, 1, 4, 16)},
            torch.randn(1, 11),
        )
        intermediate = output["planning_rounds"][0]["trajectory_intermediates"]
        self.assertEqual(tuple(intermediate.shape), (1, 4, 8, 8, 3))
        torch.testing.assert_close(intermediate[:, :, -1],
                                   output["candidate_trajectories"])
        losses = WAMLoss()(output, {"trajectory": torch.randn(1, 8, 3)})
        self.assertIn("trajectory", losses)
        self.assertNotIn("diversity", losses)

    def test_predictor_uses_observed_scene_and_evolving_memory(self):
        model = tiny_model().eval()
        observed = torch.randn(1, 3, 4, 16)
        observations = {
            "history_registers": observed,
            "history_actions": torch.randn(1, 2, 5),
        }
        seen = []
        hook = model.world_predictor.register_forward_pre_hook(
            lambda module, inputs: seen.append(
                (inputs[0].detach().clone(), inputs[1].detach().clone())
            )
        )
        try:
            output = model.forward_world(observations, torch.randn(1, 2, 5))
        finally:
            hook.remove()
        self.assertEqual(len(seen), 2)
        for scene, _ in seen:
            torch.testing.assert_close(scene, observed[:, -1])
        torch.testing.assert_close(seen[1][1], output["memories"][:, 0])

    def test_memory_previous_is_always_the_observed_t_scene(self):
        model = tiny_model().eval()
        observed = torch.randn(1, 3, 4, 16)
        observations = {
            "history_registers": observed,
            "history_actions": torch.randn(1, 2, 5),
        }
        seen = []
        hook = model.memory_register.register_forward_hook(
            lambda module, inputs, output: seen.append(inputs[1].detach().clone())
        )
        try:
            model.forward_world(observations, torch.randn(1, 2, 5))
            self.assertEqual(len(seen), 2)
            for previous in seen:
                torch.testing.assert_close(previous, observed[:, -1])
            seen.clear()
            model(observations, torch.randn(1, 11))
            # Only the planning rollout updates memory.
            self.assertEqual(len(seen), 2)
            for previous in seen:
                torch.testing.assert_close(
                    previous, observed[:, -1].expand(4, -1, -1)
                )
        finally:
            hook.remove()

    def test_trajectory_loss_matches_drivor_stage_accumulation(self):
        model = tiny_model().eval()
        observed = {"history_registers": torch.randn(1, 1, 4, 16)}
        raw_actions = []
        hook = model.action_encoder.register_forward_pre_hook(
            lambda module, inputs: raw_actions.append(inputs[0].detach().clone())
        )
        try:
            output = model(observed, torch.randn(1, 11))
        finally:
            hook.remove()
        intermediate = output["planning_rounds"][0]["trajectory_intermediates"]
        self.assertEqual(tuple(intermediate.shape), (1, 4, 2, 2, 3))
        torch.testing.assert_close(
            intermediate[:, :, -1], output["candidate_trajectories"]
        )
        self.assertEqual(len(raw_actions), 2)
        initial = output["initial_candidates"].reshape(4, 2, 3)
        revised = intermediate[:, :, 0].reshape(4, 2, 3)
        motion_plan = torch.cat((initial[:, :1], revised[:, 1:]), dim=1)
        expected_action = ActionEncoder.from_trajectory(
            motion_plan, model.config.step_seconds
        )[:, 1]
        torch.testing.assert_close(raw_actions[1], expected_action)
        target = torch.randn(1, 2, 3)
        weight = 0.4
        inter_weight, prev_weight = 0.4, 0.7
        losses = WAMLoss(inter_weight=inter_weight, prev_weight=prev_weight)(
            output, {"trajectory": target}
        )
        expected = target.new_zeros(())
        for proposals in (output["initial_candidates"],
                          intermediate[:, :, 0], intermediate[:, :, 1]):
            min_loss = WAMLoss.candidate_cost(proposals, target).min(dim=1).values.mean()
            expected = prev_weight * expected + min_loss + inter_weight * WAMLoss().diversity(proposals)
        torch.testing.assert_close(losses["trajectory"], expected)

    def test_actions_and_invalid_depth(self):
        trajectory = torch.tensor([[[0., 1., 1.5707963268],
                                    [-1., 1., 1.5707963268]]])
        actions = ActionEncoder.from_trajectory(trajectory, 0.5)
        torch.testing.assert_close(actions[0, 1, :2], torch.tensor([0., 1.]),
                                   atol=1e-5, rtol=0)
        prediction = torch.ones(1, 1, 2, 2, requires_grad=True)
        target = torch.tensor([[[[1., float("nan")], [2., 0.]]]])
        loss = WAMLoss().depth(prediction, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_depth_is_silog_plus_log_depth_gradient(self):
        prediction = torch.tensor([[[[1.0, 2.0], [4.0, 8.0]]]])
        target = torch.ones_like(prediction)
        criterion = WAMLoss(silog_lambda=0.85, depth_gradient_weight=0.5)

        error = prediction.log()
        epsilon = torch.finfo(error.dtype).eps
        expected_silog = (
            error.square().mean() - 0.85 * error.mean().square()
            + epsilon
        ).sqrt() - epsilon ** 0.5
        expected_gradient = (
            (error[..., :, 1:] - error[..., :, :-1]).abs().sum()
            + (error[..., 1:, :] - error[..., :-1, :]).abs().sum()
        ) / 4
        torch.testing.assert_close(
            criterion.depth(prediction, target),
            expected_silog + 0.5 * expected_gradient,
        )

    def test_depth_gradient_ignores_invalid_pixel_pairs(self):
        prediction = torch.tensor([[[[1.0, 4.0], [1.0, 1.0]]]])
        target = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])
        criterion = WAMLoss(silog_lambda=0.0, depth_gradient_weight=1.0)

        # The only non-zero neighbouring residual touches the invalid pixel.
        torch.testing.assert_close(criterion.depth(prediction, target), torch.tensor(0.0))

    def test_depth_head_fuses_configured_dino_feature_levels(self):
        model = tiny_model()
        tokens = torch.randn(2, 4, 16, requires_grad=True)
        dino_features = tuple(torch.randn(2, 16, 2, 3, requires_grad=True)
                              for _ in model.config.depth_feature_blocks)
        depth = model.depth_head(tokens, depth_features=dino_features)
        self.assertEqual(tuple(depth.shape), (2, 1, 4, 6))
        depth.mean().backward()
        self.assertTrue(all(feature.grad is not None for feature in dino_features))

    def test_bev_head_accepts_calibrated_front_feature_fusion(self):
        model = tiny_model()
        tokens = torch.randn(2, 4, 16)
        dino_features = tuple(torch.randn(2, 16, 2, 3, requires_grad=True)
                              for _ in model.config.bev_feature_blocks)
        intrinsics = torch.tensor([[[8., 0., 4.], [0., 8., 4.], [0., 0., 1.]]]).expand(2, -1, -1)
        camera_to_ego = torch.eye(4).expand(2, -1, -1)
        bev = model.bev_head(tokens, dino_features, intrinsics, camera_to_ego)
        self.assertEqual(tuple(bev.shape), (2, 3, 4, 6))
        bev.mean().backward()
        self.assertTrue(all(feature.grad is not None for feature in dino_features))


if __name__ == "__main__":
    unittest.main()
