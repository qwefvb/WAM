#!/usr/bin/env python3
"""Export WAM supervision for the observed frame and its next eight frames.

Each scene is written as one 9-row figure: the front-camera RGB image, the
front-camera DA3 depth label, and the WAM/WoTE 8-class BEV target per row.
The script deliberately uses ``WAMTargetBuilder`` so the BEV shown here is
identical to the label used by world-model training.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


BEV_COLORS = (
    "#101010", "#8ecae6", "#ffd166", "#ffffff", "#9d9d9d",
    "#e63946", "#a8dadc", "#7b2cbf",
)
BEV_LABELS = "background, lane/intersection, walkway, centerline, static, vehicle, pedestrian, ego"


def _arguments() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-scenes", type=int, default=3, help="number of valid scenes to export")
    parser.add_argument("--split", choices=("navtrain", "navtest"), default="navtrain")
    parser.add_argument("--data-path", type=Path, default=root / "dataset/navsim_logs/trainval")
    parser.add_argument("--sensor-blobs-path", type=Path, default=root / "dataset/sensor_blobs/trainval")
    parser.add_argument("--depth-root", type=Path, default=root / "dataset/depth_labels_da3")
    parser.add_argument("--maps-root", type=Path, default=root / "dataset/maps")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs/wam_scene_horizon")
    return parser.parse_args()


def _front_image(cameras: object) -> np.ndarray:
    """Return the front WAM camera image for one scene frame."""
    image = getattr(cameras, "cam_f0").image
    if image is None:
        raise ValueError("front camera cam_f0 is unavailable")
    return np.asarray(image)

def _select_tokens(depth_root: Path, split: str, data_path: Path, count: int) -> list[str]:
    """Select tokens with every required DA3 label and an available log pickle."""
    tokens: list[str] = []
    for label_dir in sorted((depth_root / split).glob("*/*")):
        log_name = label_dir.parent.name
        if not (data_path / f"{log_name}.pkl").is_file():
            continue
        if all((label_dir / f"frame_{index:02d}.npy").is_file() for index in range(3, 12)):
            tokens.append(label_dir.name)
        if len(tokens) == count:
            break
    if len(tokens) < count:
        raise RuntimeError(f"only found {len(tokens)} scenes with frames 03--11 in {depth_root / split}")
    return tokens


def _render_scene(scene: object, targets: dict, destination: Path) -> None:
    metadata = scene.scene_metadata
    current = metadata.num_history_frames - 1
    depths = [targets["current_depth"][0].numpy(), *targets["future_depth"][:, 0].numpy()]
    depth_masks = [targets["current_depth_valid_mask"][0].numpy(), *targets["depth_valid_mask"][:, 0].numpy()]
    bevs = [targets["current_bev"].numpy(), *targets["future_bev"].numpy()]
    valid_depth = np.concatenate([depth[mask] for depth, mask in zip(depths, depth_masks)])
    vmin, vmax = np.percentile(valid_depth, (2, 98)) if valid_depth.size else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1.0

    figure, axes = plt.subplots(3, 9, figsize=(27, 8.5), constrained_layout=True)
    figure.suptitle(f"WAM labels | {metadata.log_name} | token {metadata.initial_token}", fontsize=15)
    for step, (depth, mask, bev) in enumerate(zip(depths, depth_masks, bevs)):
        frame_index = current + step
        time_label = "current\nt+0 · 0.0 s" if step == 0 else f"future\nt+{step} · {step * 0.5:.1f} s"
        rgb_axis, depth_axis, bev_axis = axes[:, step]
        rgb_axis.imshow(_front_image(scene.frames[frame_index].cameras))
        rgb_axis.set_title(time_label, fontsize=9, pad=5)
        shown_depth = np.ma.masked_where(~mask, depth)
        depth_axis.imshow(shown_depth, cmap="magma", vmin=vmin, vmax=vmax)
        bev_axis.imshow(bev, cmap=ListedColormap(BEV_COLORS), vmin=0, vmax=7,
                        origin="lower", interpolation="nearest")
        for axis in (rgb_axis, depth_axis, bev_axis):
            axis.set_xticks([])
            axis.set_yticks([])
        bev_axis.set_aspect("equal")
    for axis, label in zip(axes[:, 0], ("Front RGB", "DA3 depth (m)", "WAM 8-class BEV")):
        axis.set_ylabel(label, fontsize=11, fontweight="bold", labelpad=10)
    figure.text(0.5, 0.002, f"BEV classes: {BEV_LABELS}", ha="center", fontsize=9)
    figure.savefig(destination.with_suffix(".png"), dpi=160, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = _arguments()
    if args.num_scenes < 1:
        raise ValueError("--num-scenes must be positive")
    # navsim.common.dataclasses reads this variable during import.
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(args.maps_root))

    from navsim.agents.WAM.config import WAMConfig
    from navsim.agents.WAM.wam_features import WAMTargetBuilder
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter, SensorConfig

    tokens = _select_tokens(args.depth_root, args.split, args.data_path, args.num_scenes)
    sensors = SensorConfig(
        cam_f0=True, cam_l0=False, cam_l1=False, cam_l2=False,
        cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False, lidar_pc=False,
    )
    loader = SceneLoader(
        data_path=args.data_path, sensor_blobs_path=args.sensor_blobs_path,
        scene_filter=SceneFilter(num_history_frames=4, num_future_frames=8,
                                 frame_interval=1, has_route=False, tokens=tokens),
        sensor_config=sensors,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    builder = WAMTargetBuilder(WAMConfig(num_steps=8), args.depth_root, args.split)
    exported = []
    for token in tokens:
        scene = loader.get_scene_from_token(token)
        targets = builder.compute_targets(scene)
        destination = args.output_dir / f"{len(exported):02d}_{scene.scene_metadata.log_name}_{token}"
        _render_scene(scene, targets, destination)
        exported.append(destination)
        print(destination.with_suffix(".png"))
        print(destination.with_suffix(".svg"))


if __name__ == "__main__":
    main()
