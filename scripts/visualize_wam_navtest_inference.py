#!/usr/bin/env python3
"""Visualize WAM world-model depth and BEV rollouts on a NAVSIM split.

For each selected scene, this script writes nine PNG files for frames 03--11.
The observed frame is decoded from WAM's current reconstruction; the following
eight frames are world-model rollouts conditioned on recorded future actions.
Joint mode also exports the model's scored planning candidates. Existing WAM
training caches can supply features and labels when raw depth labels are absent.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch


BEV_COLORS = (
    "#101010", "#8ecae6", "#ffd166", "#ffffff", "#9d9d9d",
    "#e63946", "#a8dadc", "#7b2cbf",
)
BEV_LABELS = "background, lane/intersection, walkway, centerline, static, vehicle, pedestrian, ego"
FRAME_INDICES = tuple(range(3, 12))
VIDEO_FPS = 2.0


def log(message: str) -> None:
    """Print progress immediately, including when stdout is redirected."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def _arguments() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default="exp/wam/wam_stage1_world/lightning_logs/version_3/checkpoints/last.ckpt",
                        help="WAM checkpoint (.ckpt); select its stage with --stage")
    parser.add_argument("--split", choices=("navtrain", "navtest"), default="navtest",
                        help="labelled NAVSIM split to sample")
    parser.add_argument("--stage", choices=("world", "joint"), default="world",
                        help="joint also exports scored candidate trajectories")
    parser.add_argument("--navtrain-log-split", choices=("train", "val", "all"),
                        default="train",
                        help="log partition to sample when --split=navtrain (default: train)")
    parser.add_argument("--num-scenes", type=int, default=10,
                        help="number of valid scenes to export")
    parser.add_argument("--seed", type=int, default=2,
                        help="seed used to sample valid scenes")
    parser.add_argument("--device", default="auto",
                        help="auto (default), cpu, cuda, or a device such as cuda:0")
    parser.add_argument("--data-path", type=Path,
                        default=None,
                        help="NAVSIM log directory (defaults from --split)")
    parser.add_argument("--sensor-blobs-path", type=Path,
                        default=None,
                        help="NAVSIM sensor-blob directory (defaults from --split)")
    parser.add_argument("--depth-root", type=Path,
                        default=root / "dataset/depth_labels_da3")
    parser.add_argument("--cache-path", type=Path, default=None,
                        help="use existing wam_feature.gz/wam_target.gz training caches")
    parser.add_argument("--maps-root", type=Path, default=root / "dataset/maps")
    parser.add_argument("--output-dir", type=Path,
                        default=None,
                        help="export directory (defaults from --split)")
    return parser.parse_args()


def apply_split_defaults(args: argparse.Namespace) -> None:
    """Fill paths whose conventional location depends on the selected split."""
    root = Path(__file__).resolve().parents[1]
    dataset_partition = "trainval" if args.split == "navtrain" else "test"
    if args.data_path is None:
        args.data_path = root / "dataset/navsim_logs" / dataset_partition
    if args.sensor_blobs_path is None:
        args.sensor_blobs_path = root / "dataset/sensor_blobs" / dataset_partition
    if args.output_dir is None:
        suffix = f"_{args.navtrain_log_split}" if args.split == "navtrain" else ""
        args.output_dir = root / "outputs" / f"wam_{args.split}{suffix}_inference_visualization"


def resolve_device(requested: str) -> torch.device:
    """Resolve and validate a user-facing torch device argument."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid --device {requested!r}") from error
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device requests CUDA, but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"--device requests cuda:{device.index}, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are available"
            )
    return device


def navtrain_log_names(partition: str) -> set[str] | None:
    """Load a configured navtrain log partition, or return all logs."""
    if partition == "all":
        return None
    split_file = (Path(__file__).resolve().parents[1] / "navsim/planning/script/config/training"
                  / "default_train_val_test_log_split.yaml")
    section = f"{partition}_logs:"
    selected: set[str] = set()
    in_section = False
    for line in split_file.read_text().splitlines():
        if line.endswith("_logs:"):
            in_section = line == section
            continue
        if in_section and line.startswith("  - "):
            selected.add(line.removeprefix("  - "))
    if not selected:
        raise RuntimeError(f"no {partition} log names found in {split_file}")
    return selected


def select_candidate_tokens(depth_root: Path, split: str, count: int, seed: int,
                            log_names: set[str] | None = None) -> list[str]:
    """Return a reproducibly shuffled list of labelled split candidates.

    File existence is intentionally not pre-validated here: on HDD-backed
    datasets that requires many metadata reads. Invalid candidates are instead
    reported and skipped when their scene is actually loaded.
    """
    if count < 1:
        raise ValueError("--num-scenes must be positive")
    labels_path = depth_root / split
    log(f"scanning labelled {split} scenes under {labels_path}")
    label_dirs = sorted(labels_path.glob("*/*"))
    candidates = [label_dir.name for label_dir in label_dirs
                  if log_names is None or label_dir.parent.name in log_names]
    log(f"found {len(candidates)} label directories; sampling without pre-validation")
    if len(candidates) < count:
        raise RuntimeError(
            f"only found {len(candidates)} {split} label directories; need {count}"
        )
    random.Random(seed).shuffle(candidates)
    log(f"selected from {len(candidates)} candidate scenes (seed={seed})")
    return candidates


def silog(prediction: torch.Tensor, target: torch.Tensor,
          valid_mask: torch.Tensor | None = None) -> float:
    """Per-frame scale-invariant log RMSE on finite, positive target pixels."""
    prediction = prediction.detach().float()
    target = target.detach().float()
    valid = torch.isfinite(prediction) & torch.isfinite(target) & (target > 0)
    if valid_mask is not None:
        valid = valid & valid_mask.detach().bool()
    if not valid.any():
        return float("nan")
    residual = prediction[valid].clamp_min(1e-3).log() - target[valid].clamp_min(1e-3).log()
    return float((residual - residual.mean()).square().mean().sqrt().cpu())


def bev_miou(predicted_classes: torch.Tensor, target: torch.Tensor,
             num_classes: int = 8, valid_mask: torch.Tensor | None = None) -> float:
    """Mean IoU over classes whose union is present in one frame."""
    prediction = predicted_classes.detach().long()
    target = target.detach().long()
    valid = ((target >= 0) & (target < num_classes) &
             (prediction >= 0) & (prediction < num_classes))
    if valid_mask is not None:
        valid = valid & valid_mask.detach().bool()
    if not valid.any():
        return float("nan")
    values = []
    for class_index in range(num_classes):
        predicted = (prediction == class_index) & valid
        actual = (target == class_index) & valid
        union = (predicted | actual).sum()
        if union:
            values.append((predicted & actual).sum().float() / union.float())
    return float(torch.stack(values).mean().cpu())


def _as_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _front_image(scene: Any, frame_index: int) -> np.ndarray:
    image = scene.frames[frame_index].cameras.cam_f0.image
    if image is None:
        raise ValueError(f"frame {frame_index:02d} front camera cam_f0 is unavailable")
    return np.asarray(image)


def _depth_limits(prediction: torch.Tensor, target: torch.Tensor,
                  valid_mask: torch.Tensor) -> tuple[float, float]:
    valid = valid_mask.bool() & torch.isfinite(target) & (target > 0)
    values = torch.cat((prediction[valid], target[valid])).detach().float().cpu().numpy()
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(values, (2, 98))
    return (float(vmin), float(vmax if vmax > vmin else vmin + 1.0))


def align_depth_scale_for_display(prediction: torch.Tensor, target: torch.Tensor,
                                  valid_mask: torch.Tensor
                                  ) -> tuple[torch.Tensor, float]:
    """Align a relative-depth prediction to target scale for visualization.

    WAM is trained with a scale-invariant log-depth loss, so its absolute
    depth scale is unconstrained.  This applies the optimal multiplicative
    scale in log space using only valid target pixels; it does not alter model
    outputs or reported metrics.
    """
    valid = (valid_mask.bool() & torch.isfinite(prediction) & torch.isfinite(target)
             & (prediction > 0) & (target > 0))
    if not valid.any():
        return prediction, 1.0
    log_scale = (target[valid].log() - prediction[valid].log()).mean()
    scale = log_scale.exp()
    return prediction * scale, float(scale.detach().cpu())


def render_frame(destination: Path, *, scene: Any, frame_index: int,
                 prediction_depth: torch.Tensor, target_depth: torch.Tensor,
                 depth_mask: torch.Tensor, prediction_bev: torch.Tensor,
                 target_bev: torch.Tensor) -> dict[str, float]:
    """Render one RGB/depth/BEV comparison figure and return its metrics."""
    # WAM predictions live on the inference device, while targets are loaded
    # from NumPy files on CPU. Metrics and boolean indexing require operands on
    # one device; conversion back to CPU happens only in ``_as_numpy`` below.
    target_depth = target_depth.to(prediction_depth.device)
    depth_mask = depth_mask.to(prediction_depth.device)
    target_bev = target_bev.to(prediction_bev.device)
    score_silog = silog(prediction_depth, target_depth, depth_mask)
    score_miou = bev_miou(prediction_bev, target_bev)
    display_depth, depth_scale = align_depth_scale_for_display(
        prediction_depth, target_depth, depth_mask
    )
    vmin, vmax = _depth_limits(display_depth, target_depth, depth_mask)
    mask = _as_numpy(depth_mask.squeeze()).astype(bool)
    predicted_depth = np.ma.masked_where(~mask, _as_numpy(display_depth.squeeze()))
    actual_depth = np.ma.masked_where(~mask, _as_numpy(target_depth.squeeze()))

    figure = plt.figure(figsize=(11, 13), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, height_ratios=(1.15, 1, 1))
    rgb_axis = figure.add_subplot(grid[0, :])
    predicted_depth_axis = figure.add_subplot(grid[1, 0])
    target_depth_axis = figure.add_subplot(grid[1, 1])
    predicted_bev_axis = figure.add_subplot(grid[2, 0])
    target_bev_axis = figure.add_subplot(grid[2, 1])

    metadata = scene.scene_metadata
    figure.suptitle(
        f"WAM world rollout | {metadata.log_name} | {metadata.initial_token} | frame {frame_index:02d}",
        fontsize=12,
    )
    rgb_axis.imshow(_front_image(scene, frame_index))
    rgb_axis.set_title("Front RGB")
    predicted_depth_axis.imshow(predicted_depth, cmap="magma", vmin=vmin, vmax=vmax)
    predicted_depth_axis.set_title(
        f"Predicted depth (scale ×{depth_scale:.3g}) | sLog: {score_silog:.4f}"
    )
    target_depth_axis.imshow(actual_depth, cmap="magma", vmin=vmin, vmax=vmax)
    target_depth_axis.set_title("Ground-truth depth")
    colormap = ListedColormap(BEV_COLORS)
    # WAM tensors store y from right (-) to left (+) as columns increase.
    # Flip only for display so screen-left remains ego-left, matching NAVSIM's
    # standard BEV view; metrics retain the original tensor convention.
    displayed_prediction_bev = prediction_bev.flip(-1)
    displayed_target_bev = target_bev.flip(-1)
    predicted_bev_axis.imshow(_as_numpy(displayed_prediction_bev), cmap=colormap, vmin=0, vmax=7,
                              origin="lower", interpolation="nearest")
    predicted_bev_axis.set_title(f"Predicted BEV | mIoU: {score_miou:.4f}")
    target_bev_axis.imshow(_as_numpy(displayed_target_bev), cmap=colormap, vmin=0, vmax=7,
                           origin="lower", interpolation="nearest")
    target_bev_axis.set_title("Ground-truth BEV")
    for axis in (rgb_axis, predicted_depth_axis, target_depth_axis,
                 predicted_bev_axis, target_bev_axis):
        axis.set_xticks([])
        axis.set_yticks([])
    predicted_bev_axis.set_aspect("equal")
    target_bev_axis.set_aspect("equal")
    figure.text(0.5, 0.005, f"BEV classes: {BEV_LABELS}", ha="center", fontsize=8)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return {"silog": score_silog, "miou": score_miou}


def _batch(values: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.unsqueeze(0).to(device) for name, value in values.items()}


def _frame_values(predictions: dict[str, Any], targets: dict[str, torch.Tensor],
                  step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return prediction/target tensors for step 0 (current) through 8."""
    if step == 0:
        current = predictions["current_reconstruction"]
        return (current["depth"][0], targets["current_depth"],
                targets["current_depth_valid_mask"], current["bev"][0].argmax(dim=0),
                targets["current_bev"])
    future = step - 1
    world = predictions.get("world_supervision", predictions)
    return (world["depth"][0, future], targets["future_depth"][future],
            targets["depth_valid_mask"][future], world["bev"][0, future].argmax(dim=0),
            targets["future_bev"][future])


def _write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    fields = ("scene_index", "log_name", "token", "frame_index", "silog", "miou", "image_path")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_scene_video(image_paths: Iterable[Path], destination: Path,
                      fps: float = VIDEO_FPS) -> None:
    """Encode rendered frames as a browser-compatible H.264 MP4."""
    paths = list(image_paths)
    if not paths:
        raise ValueError("cannot create a scene video without rendered frames")
    if fps <= 0:
        raise ValueError("video FPS must be positive")
    ffmpeg_in_environment = Path(sys.executable).with_name("ffmpeg")
    ffmpeg = shutil.which("ffmpeg") or (
        str(ffmpeg_in_environment) if ffmpeg_in_environment.is_file() else None)
    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg is required to encode H.264 video; install it in the active environment"
        )
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                              capture_output=True, text=True, check=True).stdout
    encoder = "libx264" if "libx264 " in encoders else "libopenh264"

    frame_directory = paths[0].parent
    if any(path.parent != frame_directory or not path.name.startswith("frame_")
           or path.suffix.lower() != ".png" for path in paths):
        raise ValueError("scene video frames must be frame_*.png files in one directory")
    temporary = destination.with_name(f"{destination.stem}.tmp{destination.suffix}")
    completed = subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps),
         "-pattern_type", "glob", "-i", str(frame_directory / "frame_*.png"),
         "-frames:v", str(len(paths)), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
         "-c:v", encoder, "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(temporary)],
        capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            "FFmpeg H.264 encoding failed: " + completed.stderr.strip()[-1000:]
        )
    temporary.replace(destination)


def main() -> None:
    args = _arguments()
    apply_split_defaults(args)
    started_at = time.perf_counter()
    log(f"starting WAM {args.split} visualization")
    log(f"checkpoint={args.checkpoint}")
    log(f"data_path={args.data_path}")
    log(f"sensor_blobs_path={args.sensor_blobs_path}")
    log(f"output_dir={args.output_dir}; requested_scenes={args.num_scenes}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {args.checkpoint}")
    device = resolve_device(args.device)
    log(f"using device={device}")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(args.maps_root))

    # Imports after NUPLAN_MAPS_ROOT is set because NAVSIM reads it at import time.
    log("importing NAVSIM/WAM modules")
    from navsim.agents.WAM.config import WAMConfig
    from navsim.agents.WAM.wam_agent import WAMAgent
    from navsim.agents.WAM.wam_features import WAMFeatureBuilder, WAMTargetBuilder
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter, SensorConfig

    allowed_logs = navtrain_log_names(args.navtrain_log_split) if args.split == "navtrain" else None
    if allowed_logs is not None:
        log(f"restricting navtrain sampling to {len(allowed_logs)} {args.navtrain_log_split} logs")
    cache_paths = {}
    if args.cache_path is not None:
        log(f"scanning WAM caches under {args.cache_path}")
        cache_paths = {path.name: path for log_dir in sorted(args.cache_path.iterdir())
                       if log_dir.is_dir() and (allowed_logs is None or log_dir.name in allowed_logs)
                       for path in sorted(log_dir.iterdir()) if path.is_dir()}
        candidates = list(cache_paths)
        random.Random(args.seed).shuffle(candidates)
        log(f"sampling {len(candidates)} cached scenes (seed={args.seed})")
        if len(candidates) < args.num_scenes:
            raise RuntimeError("insufficient cached scenes")
    else:
        candidates = select_candidate_tokens(
            args.depth_root, args.split, args.num_scenes, args.seed, allowed_logs
        )
    log("constructing scene loader")
    sensors = SensorConfig(
        cam_f0=True, cam_l0=True, cam_l1=False, cam_l2=False,
        cam_r0=True, cam_r1=False, cam_r2=False, cam_b0=True, lidar_pc=False,
    )
    loader = None if cache_paths else SceneLoader(
        data_path=args.data_path,
        sensor_blobs_path=args.sensor_blobs_path,
        scene_filter=SceneFilter(num_history_frames=4, num_future_frames=8,
                                 frame_interval=1, has_route=False, tokens=candidates),
        sensor_config=sensors,
    )
    log("constructing WAM feature and target builders")
    config = WAMConfig(num_steps=8)
    feature_builder = WAMFeatureBuilder(config)
    target_builder = WAMTargetBuilder(config, args.depth_root, args.split)
    log("loading WAM checkpoint")
    agent = WAMAgent(config=config, stage=args.stage, checkpoint_path=str(args.checkpoint),
                     feature_builders=[], target_builders=[])
    agent.initialize()
    agent.to(device).eval()
    log("WAM checkpoint loaded and model is ready")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_config.json").write_text(json.dumps(
        {key: str(value) if isinstance(value, Path) else value
         for key, value in vars(args).items()}, indent=2) + "\n")

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    exported_scenes = 0
    with torch.inference_mode():
        for token in candidates:
            if exported_scenes >= args.num_scenes:
                break
            try:
                scene_started_at = time.perf_counter()
                log(f"scene {exported_scenes + 1}/{args.num_scenes}: loading token={token}")
                if cache_paths:
                    from navsim.planning.training.dataset import load_feature_target_from_pickle
                    cache_dir = cache_paths[token]
                    loader = SceneLoader(
                        data_path=args.data_path, sensor_blobs_path=args.sensor_blobs_path,
                        scene_filter=SceneFilter(num_history_frames=4, num_future_frames=8,
                                                 frame_interval=1, has_route=False,
                                                 tokens=[token], log_names=[cache_dir.parent.name]),
                        sensor_config=SensorConfig(cam_f0=True, cam_l0=False, cam_l1=False,
                                                   cam_l2=False, cam_r0=False, cam_r1=False,
                                                   cam_r2=False, cam_b0=False, lidar_pc=False),
                    )
                scene = loader.get_scene_from_token(token)
                log(f"scene {exported_scenes + 1}/{args.num_scenes}: building input features")
                features = _batch(
                    load_feature_target_from_pickle(cache_dir / "wam_feature.gz") if cache_paths
                    else feature_builder.compute_features(scene.get_agent_input()), device)
                log(f"scene {exported_scenes + 1}/{args.num_scenes}: loading depth/BEV targets")
                targets = (load_feature_target_from_pickle(cache_dir / "wam_target.gz") if cache_paths
                           else target_builder.compute_targets(scene))
                log(f"scene {exported_scenes + 1}/{args.num_scenes}: running world-model rollout")
                predictions = agent.forward_with_targets(features, _batch(targets, device))
                metadata = scene.scene_metadata
                scene_dir = args.output_dir / f"{exported_scenes:02d}_{metadata.log_name}_{token}"
                scene_dir.mkdir(parents=True, exist_ok=True)
                if args.stage == "joint":
                    from navsim.agents.WAM.validation_visualization_callback import WAMValidationVisualizationCallback
                    WAMValidationVisualizationCallback._render_trajectory_bev(
                        scene_dir / "trajectory_bev.png",
                        predictions["current_reconstruction"]["bev"],
                        targets["current_bev"], predictions["candidate_trajectories"],
                        targets["trajectory"], predictions.get("selected_index"),
                        predictions.get("candidate_scores"),
                    )
                scene_rows = []
                image_paths = []
                for step, frame_index in enumerate(FRAME_INDICES):
                    log(f"scene {exported_scenes + 1}/{args.num_scenes}: rendering frame {frame_index:02d} ({step + 1}/{len(FRAME_INDICES)})")
                    values = _frame_values(predictions, targets, step)
                    image_path = scene_dir / f"frame_{frame_index:02d}.png"
                    metrics = render_frame(
                        image_path, scene=scene, frame_index=frame_index,
                        prediction_depth=values[0], target_depth=values[1], depth_mask=values[2],
                        prediction_bev=values[3], target_bev=values[4],
                    )
                    scene_rows.append({
                        "scene_index": exported_scenes, "log_name": metadata.log_name,
                        "token": token, "frame_index": frame_index, **metrics,
                        "image_path": str(image_path.relative_to(args.output_dir)),
                    })
                    image_paths.append(image_path)
                video_path = scene_dir / "rollout.mp4"
                log(f"scene {exported_scenes + 1}/{args.num_scenes}: encoding {video_path.name} at {VIDEO_FPS:g} FPS")
                write_scene_video(image_paths, video_path)
                rows.extend(scene_rows)
                exported_scenes += 1
                log(f"exported {scene_dir} in {time.perf_counter() - scene_started_at:.1f}s")
            except Exception as error:  # Continue sampling until enough valid scenes are rendered.
                failures.append(f"{token}: {type(error).__name__}: {error}")
                log(f"skipped {failures[-1]}")
    log(f"writing metrics for {len(rows)} rendered frames")
    _write_rows(args.output_dir / "metrics.csv", rows)
    if failures:
        (args.output_dir / "skipped_scenes.txt").write_text("\n".join(failures) + "\n")
    if exported_scenes < args.num_scenes:
        raise RuntimeError(
            f"exported only {exported_scenes}/{args.num_scenes} valid scenes; "
            f"see {args.output_dir / 'skipped_scenes.txt'}"
        )
    log(
        f"done: {exported_scenes} scenes, {len(rows)} images, device={device}, "
        f"elapsed={time.perf_counter() - started_at:.1f}s"
    )


if __name__ == "__main__":
    main()
