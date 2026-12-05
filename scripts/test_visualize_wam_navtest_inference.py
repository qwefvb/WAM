"""Unit tests for the pure helpers in the WAM navtest visualization script."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


SCRIPT_PATH = Path(__file__).with_name("visualize_wam_navtest_inference.py")
SPEC = importlib.util.spec_from_file_location("wam_navtest_visualization", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
viz = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viz)


class WAMNavtestVisualizationTest(unittest.TestCase):
    def test_resolve_device_auto_and_cpu(self) -> None:
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(viz.resolve_device("auto").type, "cpu")
            self.assertEqual(viz.resolve_device("cpu").type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                viz.resolve_device("cuda")

    def test_apply_split_defaults_uses_trainval_for_navtrain(self) -> None:
        args = type("Arguments", (), {
            "split": "navtrain", "navtrain_log_split": "train", "data_path": None,
            "sensor_blobs_path": None, "output_dir": None,
        })()
        viz.apply_split_defaults(args)
        self.assertEqual(args.data_path.name, "trainval")
        self.assertEqual(args.sensor_blobs_path.name, "trainval")
        self.assertEqual(args.output_dir.name, "wam_navtrain_train_inference_visualization")

    def test_select_candidate_tokens_is_seeded_without_file_prevalidation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "logs"
            labels = root / "depth/navtest"
            data.mkdir(parents=True)
            for index, token in enumerate(("a", "b", "missing")):
                log = f"log_{index}"
                (data / f"{log}.pkl").touch()
                token_dir = labels / log / token
                token_dir.mkdir(parents=True)
                for frame in range(3, 12):
                    if token == "missing" and frame == 11:
                        continue
                    (token_dir / f"frame_{frame:02d}.npy").touch()
            first = viz.select_candidate_tokens(root / "depth", "navtest", 2, seed=7)
            second = viz.select_candidate_tokens(root / "depth", "navtest", 2, seed=7)
            self.assertEqual(first, second)
            self.assertEqual(set(first), {"a", "b", "missing"})

    def test_align_depth_scale_for_display_matches_target_scale(self) -> None:
        prediction = torch.tensor([[[1.0, 2.0], [4.0, 8.0]]])
        target = prediction * 10
        aligned, scale = viz.align_depth_scale_for_display(
            prediction, target, torch.ones_like(prediction, dtype=torch.bool)
        )
        self.assertAlmostEqual(scale, 10.0, places=5)
        torch.testing.assert_close(aligned, target)

    def test_silog_removes_global_scale_and_miou_ignores_absent_classes(self) -> None:
        target = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
        self.assertAlmostEqual(viz.silog(target * 3, target), 0.0, places=6)
        prediction = torch.tensor([[0, 1], [1, 0]])
        self.assertAlmostEqual(viz.bev_miou(prediction, prediction), 1.0, places=6)
        self.assertAlmostEqual(viz.bev_miou(prediction, 1 - prediction), 0.0, places=6)

    def test_current_and_future_frame_values_align(self) -> None:
        predictions = {
            "current_reconstruction": {
                "depth": torch.full((1, 1, 2, 2), 3.0),
                "bev": torch.nn.functional.one_hot(torch.ones((1, 2, 2), dtype=torch.long), 8).permute(0, 3, 1, 2).float(),
            },
            "depth": torch.full((1, 8, 1, 2, 2), 4.0),
            "bev": torch.nn.functional.one_hot(torch.full((1, 8, 2, 2), 2, dtype=torch.long), 8).permute(0, 1, 4, 2, 3).float(),
        }
        targets = {
            "current_depth": torch.full((1, 2, 2), 30.0),
            "current_depth_valid_mask": torch.ones((1, 2, 2), dtype=torch.bool),
            "current_bev": torch.ones((2, 2), dtype=torch.long),
            "future_depth": torch.full((8, 1, 2, 2), 40.0),
            "depth_valid_mask": torch.ones((8, 1, 2, 2), dtype=torch.bool),
            "future_bev": torch.full((8, 2, 2), 2, dtype=torch.long),
        }
        current = viz._frame_values(predictions, targets, 0)
        future = viz._frame_values(predictions, targets, 1)
        self.assertEqual(current[0][0, 0, 0].item(), 3.0)
        self.assertEqual(current[1][0, 0, 0].item(), 30.0)
        self.assertEqual(future[0][0, 0, 0].item(), 4.0)
        self.assertEqual(future[1][0, 0, 0].item(), 40.0)
        self.assertTrue(torch.equal(current[3], targets["current_bev"]))
        self.assertTrue(torch.equal(future[3], targets["future_bev"][0]))
        joint_predictions = {
            "current_reconstruction": predictions["current_reconstruction"],
            "world_supervision": {"depth": predictions["depth"], "bev": predictions["bev"]},
        }
        joint_future = viz._frame_values(joint_predictions, targets, 1)
        for actual, expected in zip(joint_future, future):
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
