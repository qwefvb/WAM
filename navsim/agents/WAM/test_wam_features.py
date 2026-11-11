"""Checks WAM's NAVSIM feature, depth and WoTE-style BEV alignment."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from shapely.geometry import LineString, Polygon
from nuplan.common.maps.abstract_map import SemanticMapLayer

from .modules.action_encoder import ActionEncoder
from .config import WAMConfig
from .modules.spatial_heads import BEVHead
from .wam_features import WAMFeatureBuilder, WAMTargetBuilder


class FakeMap:
    def get_proximal_map_objects(self, point, radius, layers):
        lane = SimpleNamespace(
            polygon=Polygon([(12, -2), (16, -2), (16, 2), (12, 2)]),
            baseline_path=SimpleNamespace(linestring=LineString([(12, 0), (16, 0)])),
        )
        walkway = SimpleNamespace(
            polygon=Polygon([(20, -2), (23, -2), (23, 2), (20, 2)]),
        )
        return {
            SemanticMapLayer.LANE: [lane],
            SemanticMapLayer.INTERSECTION: [],
            SemanticMapLayer.WALKWAYS: [walkway],
            SemanticMapLayer.LANE_CONNECTOR: [],
        }


class WAMBuilderTest(unittest.TestCase):
    def setUp(self):
        self.config = WAMConfig(image_size=(4, 4), depth_output_hw=(2, 2))

    def test_current_camera_features_are_uint8_and_have_no_future_inputs(self):
        cameras = SimpleNamespace(**{
            name: SimpleNamespace(
                image=np.full((3, 3, 3), index * 30, dtype=np.uint8),
                intrinsics=np.array([[3., 0., 1.5], [0., 3., 1.5], [0., 0., 1.]], dtype=np.float32),
                camera_to_ego_rotation=np.eye(3, dtype=np.float32),
                camera_to_ego_translation=np.array([index, 0., 0.], dtype=np.float32),
            )
            for index, name in enumerate(("cam_f0", "cam_b0", "cam_l0", "cam_r0"))
        })
        cameras.cam_r0.image = np.full((3, 3, 3), 0.5, dtype=np.float32)
        ego = SimpleNamespace(
            ego_pose=np.zeros(3), ego_velocity=np.array([1, 2]),
            ego_acceleration=np.array([3, 4]), driving_command=np.array([0, 1, 0, 0]),
        )
        features = WAMFeatureBuilder(self.config).compute_features(
            SimpleNamespace(cameras=[cameras], ego_statuses=[ego])
        )
        self.assertEqual(set(features), {
            "current_images", "current_ego_status", "camera_intrinsics", "camera_to_ego",
        })
        self.assertEqual(features["current_images"].shape, (1, 4, 3, 4, 4))
        self.assertEqual(features["current_images"].dtype, torch.uint8)
        self.assertEqual(features["current_images"][0, 2, 0, 0, 0].item(), 60)
        self.assertEqual(features["current_images"][0, 3, 0, 0, 0].item(), 127)
        self.assertEqual(features["current_ego_status"].shape, (11,))
        self.assertEqual(features["camera_intrinsics"].shape, (4, 3, 3))
        self.assertEqual(features["camera_to_ego"].shape, (4, 4, 4))
        torch.testing.assert_close(features["camera_intrinsics"][0, 0, 0], torch.tensor(4.0))
        torch.testing.assert_close(features["camera_to_ego"][3, :3, 3], torch.tensor([3., 0., 0.]))

    def make_scene(self):
        trajectory = np.stack((np.arange(1, 9, dtype=np.float32) * 2,
                               np.zeros(8, dtype=np.float32),
                               np.zeros(8, dtype=np.float32)), axis=-1)
        boxes = np.array([[3, 0, 0, 2, 1, 1, 0],
                          [6, 5, 0, 1, 1, 1, 0],
                          [7, -5, 0, 1, 1, 1, 0]], dtype=np.float32)
        future = [SimpleNamespace(annotations=SimpleNamespace(
            boxes=boxes, names=["vehicle", "traffic_cone", "pedestrian"]
        )) for _ in range(8)]
        current = SimpleNamespace(
            ego_status=SimpleNamespace(ego_pose=np.zeros(3)),
            annotations=SimpleNamespace(
                boxes=boxes, names=["vehicle", "traffic_cone", "pedestrian"]
            ),
        )
        metadata = SimpleNamespace(num_history_frames=4, num_future_frames=10,
                                   log_name="example_log", initial_token="example_token")
        scene = SimpleNamespace(
            scene_metadata=metadata,
            frames=[None, None, None, current] + future,
            map_api=FakeMap(),
            get_future_trajectory=lambda num_trajectory_frames: SimpleNamespace(
                poses=trajectory[:num_trajectory_frames]
            ),
        )
        return scene, trajectory

    def test_depth_actions_and_eight_class_current_frame_bev(self):
        scene, trajectory = self.make_scene()
        with tempfile.TemporaryDirectory() as directory:
            label_dir = Path(directory) / "navtrain/example_log/example_token"
            label_dir.mkdir(parents=True)
            for index in range(3, 12):
                depth = np.full((2, 2), float(index), dtype=np.float32)
                if index == 4:
                    depth[0, 0] = np.nan
                np.save(label_dir / f"frame_{index:02d}.npy", depth)
            builder = WAMTargetBuilder(self.config, directory)
            targets = builder.compute_targets(scene)
            self.assertEqual(targets["future_depth"].shape, (8, 1, 2, 2))
            self.assertEqual(targets["future_bev"].shape, (8, 128, 256))
            self.assertEqual(targets["current_depth"].shape, (1, 2, 2))
            self.assertEqual(targets["current_bev"].shape, (128, 256))
            self.assertEqual(targets["future_bev"].dtype, torch.int64)
            self.assertFalse(targets["depth_valid_mask"][0, 0, 0, 0])
            self.assertTrue(targets["depth_valid_mask"][0, 0, 1, 1])
            self.assertEqual(targets["future_depth"][1, 0, 1, 1].item(), 5)
            self.assertEqual(targets["current_depth"][0, 1, 1].item(), 3)
            torch.testing.assert_close(targets["trajectory"], torch.from_numpy(trajectory))
            torch.testing.assert_close(
                targets["future_actions"],
                ActionEncoder.from_trajectory(torch.from_numpy(trajectory)[None], .5)[0],
            )
            current_bev = targets["current_bev"]
            self.assertEqual(current_bev[0, 128].item(), 7)
            self.assertEqual(current_bev[12, 128].item(), 5)
            bev = targets["future_bev"][0]
            self.assertEqual(bev[8, 128].item(), 7)   # Actual future ego, x=2.
            self.assertEqual(bev[20, 128].item(), 5)  # Vehicle at x=2+3.
            self.assertEqual(bev[32, 148].item(), 4)  # Cone at x=2+6, y=5.
            self.assertEqual(bev[36, 108].item(), 6)  # Pedestrian at x=2+7, y=-5.
            self.assertEqual(bev[56, 132].item(), 1)  # Lane polygon.
            self.assertEqual(bev[56, 128].item(), 3)  # Centerline overrides lane.
            self.assertEqual(bev[84, 128].item(), 2)  # Walkway.
            self.assertEqual(targets["future_bev"][1, 28, 128].item(), 5)
            (label_dir / "frame_11.npy").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "frame_11.npy"):
                builder.compute_targets(scene)

    def test_bev_query_uses_cell_centers(self):
        config = WAMConfig(hidden_dim=16, num_heads=4,
                           bev_query_hw=(2, 4), bev_output_hw=(4, 8))
        head = BEVHead(config)
        seen = []
        projection = head.coord_proj.forward
        def capture(coords):
            seen.append(coords.detach().clone())
            return projection(coords)
        with patch.object(head.coord_proj, "forward", side_effect=capture):
            head(torch.zeros(1, 4, 16))
        torch.testing.assert_close(
            seen[0][0, :, 0].reshape(2, 4),
            torch.tensor([[8., 8., 8., 8.], [24., 24., 24., 24.]]),
        )
        torch.testing.assert_close(
            seen[0][0, :, 1].reshape(2, 4)[0],
            torch.tensor([-24., -8., 8., 24.]),
        )

    def test_future_box_rotation_and_bev_edges(self):
        builder = WAMTargetBuilder(self.config)
        empty_maps = {label: np.zeros((128, 256), dtype=bool) for label in (1, 2, 3)}
        annotations = SimpleNamespace(
            names=["vehicle"], boxes=np.array([[3, 0, 0, 1, 1, 1, 0]], dtype=np.float32)
        )
        bev = builder._future_bev(empty_maps, annotations,
                                  np.array([2, 0, np.pi / 2]))
        self.assertEqual(bev[8, 140], 5)  # Rotated vehicle at (2, 3).
        self.assertEqual(bev[8, 128], 7)
        self.assertEqual(builder._pixel_points(np.array([[0, -32], [31.75, 31.75]])).reshape(2, 2).tolist(),
                         [[0, 0], [255, 127]])


if __name__ == "__main__":
    unittest.main()
