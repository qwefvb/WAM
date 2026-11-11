"""Save a small, stable set of WAM validation rollouts after every epoch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pytorch_lightning as pl
import torch


BEV_COLORS = ("#101010", "#8ecae6", "#ffd166", "#ffffff", "#9d9d9d", "#e63946", "#a8dadc", "#7b2cbf")
BEV_EXTENT_M = (0.0, 32.0, -32.0, 32.0)  # x_min, x_max, y_min, y_max


def _to_device(values: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in values.items()}


def _depth_for_display(prediction: torch.Tensor, target: torch.Tensor,
                       valid_mask: torch.Tensor) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    valid = valid_mask.bool() & torch.isfinite(prediction) & torch.isfinite(target)
    valid &= (prediction > 0) & (target > 0)
    if valid.any():
        prediction = prediction * (target[valid].log() - prediction[valid].log()).mean().exp()
    mask = ~valid.squeeze().detach().cpu().numpy()
    return (np.ma.masked_where(mask, prediction.squeeze().detach().float().cpu().numpy()),
            np.ma.masked_where(mask, target.squeeze().detach().float().cpu().numpy()))


class WAMValidationVisualizationCallback(pl.Callback):
    """Render fixed validation samples after validation, on global rank zero only.

    Cache-only WAM datasets retain the current camera image but not future RGB
    frames. Each rollout image shows the observed front image and its matching
    predicted/ground-truth depth and BEV output. Joint-stage outputs also get a
    BEV plot with every predicted candidate trajectory.
    """

    def __init__(self, dataset: Any, output_dir: str | Path, num_scenes: int = 5) -> None:
        super().__init__()
        if num_scenes < 1:
            raise ValueError("num_scenes must be positive")
        self._dataset = dataset
        self._output_dir = Path(output_dir)
        self._num_scenes = num_scenes

    def on_validation_epoch_end(self, trainer: pl.Trainer,
                                pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        scene_count = min(self._num_scenes, len(self._dataset))
        if scene_count == 0:
            return
        epoch_dir = self._output_dir / f"epoch_{trainer.current_epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        was_training = pl_module.training
        pl_module.eval()
        try:
            with torch.inference_mode():
                for index in range(scene_count):
                    features, targets = self._dataset[index][:2]
                    features = _to_device(features, pl_module.device)
                    targets = _to_device(targets, pl_module.device)
                    features = {key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
                                for key, value in features.items()}
                    targets = {key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
                               for key, value in targets.items()}
                    predictions = pl_module.agent.forward_with_targets(features, targets)
                    self._render_scene(epoch_dir / f"scene_{index:02d}", features,
                                       targets, predictions)
        finally:
            pl_module.train(was_training)

    @staticmethod
    def _render_scene(destination: Path, features: Mapping[str, torch.Tensor],
                      targets: Mapping[str, torch.Tensor], predictions: Mapping[str, Any]) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        image = features["current_images"][0, 0, 0].permute(1, 2, 0).detach().cpu().numpy()

        candidate_trajectories = predictions.get("candidate_trajectories")
        if candidate_trajectories is not None:
            current_prediction = predictions.get("current_reconstruction")
            WAMValidationVisualizationCallback._render_trajectory_bev(
                destination / "trajectory_bev.png",
                (current_prediction.get("bev")
                 if isinstance(current_prediction, Mapping) else None),
                targets.get("current_bev"),
                candidate_trajectories,
                targets.get("trajectory"),
                predictions.get("selected_index"),
                predictions.get("candidate_scores"),
            )

        current = predictions.get("current_reconstruction")
        future = predictions.get("world_supervision", predictions)
        if current is None or "depth" not in future or "bev" not in future:
            return
        frames = [("current", current["depth"][0], targets["current_depth"][0],
                   targets["current_depth_valid_mask"][0], current["bev"][0].argmax(0),
                   targets["current_bev"][0])]
        frames.extend((f"rollout_{step + 1:02d}", future["depth"][0, step],
                       targets["future_depth"][0, step], targets["depth_valid_mask"][0, step],
                       future["bev"][0, step].argmax(0), targets["future_bev"][0, step])
                      for step in range(future["depth"].shape[1]))
        cmap = ListedColormap(BEV_COLORS)
        for label, predicted_depth, target_depth, depth_mask, predicted_bev, target_bev in frames:
            displayed_prediction, displayed_target = _depth_for_display(predicted_depth, target_depth, depth_mask)
            values = np.concatenate((displayed_prediction.compressed(), displayed_target.compressed()))
            vmin, vmax = (np.percentile(values, (2, 98)) if values.size else (0.0, 1.0))
            if vmax <= vmin:
                vmax = vmin + 1.0
            figure, axes = plt.subplots(3, 2, figsize=(11, 13), constrained_layout=True)
            axes[0, 0].imshow(image)
            axes[0, 0].set_title("Observed front RGB")
            axes[0, 1].axis("off")
            axes[1, 0].imshow(displayed_prediction, cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, 0].set_title("Predicted depth (scale aligned)")
            axes[1, 1].imshow(displayed_target, cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, 1].set_title("Ground-truth depth")
            axes[2, 0].imshow(predicted_bev.flip(-1).detach().cpu().numpy(), cmap=cmap, vmin=0, vmax=7, origin="lower", interpolation="nearest")
            axes[2, 0].set_title("Predicted BEV")
            axes[2, 1].imshow(target_bev.flip(-1).detach().cpu().numpy(), cmap=cmap, vmin=0, vmax=7, origin="lower", interpolation="nearest")
            axes[2, 1].set_title("Ground-truth BEV")
            for axis in axes.flat:
                axis.set_xticks([])
                axis.set_yticks([])
            figure.savefig(destination / f"{label}.png", dpi=160, bbox_inches="tight")
            plt.close(figure)

    @staticmethod
    def _render_trajectory_bev(
        destination: Path,
        predicted_bev: torch.Tensor | None,
        target_bev: torch.Tensor | None,
        candidate_trajectories: torch.Tensor,
        target_trajectory: torch.Tensor | None,
        selected_index: torch.Tensor | None,
        candidate_scores: torch.Tensor | None,
    ) -> None:
        """Render all candidate plans in the current ego-frame BEV.

        WAM's BEV target uses rows for forward ``x`` and columns for leftward
        ``y``. Matplotlib therefore plots ``(y, x)`` and reverses the lateral
        axis, matching NAVSIM's regular BEV visualizations.
        """
        if not isinstance(candidate_trajectories, torch.Tensor):
            return
        if candidate_trajectories.ndim == 4:
            candidate_trajectories = candidate_trajectories[0]
        if candidate_trajectories.ndim != 3 or candidate_trajectories.shape[-1] < 2:
            return

        candidates = candidate_trajectories.detach().float().cpu().numpy()
        count = candidates.shape[0]
        selected = WAMValidationVisualizationCallback._first_index(selected_index)
        score = WAMValidationVisualizationCallback._first_row(candidate_scores)
        expert = WAMValidationVisualizationCallback._first_trajectory(target_trajectory)

        if isinstance(predicted_bev, torch.Tensor) and predicted_bev.ndim == 4:
            predicted_bev = predicted_bev[0]
        if isinstance(target_bev, torch.Tensor) and target_bev.ndim == 3:
            target_bev = target_bev[0]

        backgrounds = []
        if isinstance(predicted_bev, torch.Tensor):
            backgrounds.append(("Predicted current BEV", predicted_bev))
        if isinstance(target_bev, torch.Tensor):
            backgrounds.append(("Ground-truth current BEV", target_bev))
        if not backgrounds:
            backgrounds = [("BEV", None)]

        figure, axes = plt.subplots(
            1, len(backgrounds), figsize=(7.5 * len(backgrounds), 7.5),
            squeeze=False, constrained_layout=True,
        )
        axes = axes[0]
        rank_order = WAMValidationVisualizationCallback._score_rank_order(score, count)
        if (score is None or len(score) != count) and 0 <= selected < count:
            rank_order = np.concatenate((
                np.asarray([selected], dtype=np.int64),
                rank_order[rank_order != selected],
            ))
        ranks = np.empty(count, dtype=np.int64)
        ranks[rank_order] = np.arange(1, count + 1)
        top1 = int(rank_order[0]) if count else -1
        # Keep the ranked alternatives readable over the semantic BEV: the
        # best alternatives are warm and more opaque, while lower-ranked ones
        # fade into a cool blue-gray.
        rank_cmap = LinearSegmentedColormap.from_list(
            "candidate_rank",
            ("#f4a261", "#e9c46a", "#6a9fb5", "#264653"),
        )
        rank_norm = Normalize(vmin=2, vmax=max(count, 2))
        for axis, (title, background) in zip(axes, backgrounds):
            if background is not None:
                WAMValidationVisualizationCallback._draw_bev_raster(axis, background)
            else:
                axis.set_facecolor("#101010")
            # Draw low-ranked modes first so high-ranked modes remain visible
            # when many trajectories overlap.
            for candidate_index in rank_order[1:][::-1]:
                trajectory = candidates[candidate_index]
                finite = np.isfinite(trajectory[:, :2]).all(axis=1)
                if finite.sum() < 2:
                    continue
                points = trajectory[finite]
                rank_fraction = float(rank_norm(ranks[candidate_index]))
                emphasis = 1.0 - rank_fraction
                axis.plot(
                    points[:, 1], points[:, 0],
                    color=rank_cmap(rank_fraction),
                    linewidth=0.65 + 0.85 * emphasis ** 1.5,
                    alpha=0.10 + 0.34 * emphasis ** 1.25,
                    zorder=4 + emphasis,
                )
                if ranks[candidate_index] <= 5:
                    axis.scatter(
                        points[-1, 1], points[-1, 0],
                        color=rank_cmap(rank_fraction), s=12,
                        alpha=0.8, zorder=6,
                    )

            if 0 <= top1 < count:
                selected_points = candidates[top1]
                finite = np.isfinite(selected_points[:, :2]).all(axis=1)
                if finite.sum() >= 2:
                    points = selected_points[finite]
                    axis.plot(
                        points[:, 1], points[:, 0], color="#ff1744",
                        linewidth=2.8, zorder=8,
                    )
                    axis.scatter(
                        points[-1, 1], points[-1, 0], color="#ff1744",
                        edgecolors="white", linewidths=0.8, s=30, zorder=9,
                    )

            if expert is not None and expert.shape[0] >= 2:
                finite = np.isfinite(expert[:, :2]).all(axis=1)
                if finite.sum() >= 2:
                    points = expert[finite]
                    axis.plot(
                        points[:, 1], points[:, 0], color="#00e676",
                        linewidth=2.2, linestyle="--", zorder=7,
                    )
                    axis.scatter(
                        points[-1, 1], points[-1, 0], color="#00e676",
                        edgecolors="white", linewidths=0.8, s=26, zorder=9,
                    )

            axis.plot(0.0, 0.0, marker="x", color="white", markersize=8,
                      markeredgewidth=1.2, linestyle="None", zorder=10)
            axis.set_title(title)
            axis.set_xlabel("lateral y (m; left is positive)")
            axis.set_ylabel("forward x (m)")
            axis.set_xlim(BEV_EXTENT_M[3], BEV_EXTENT_M[2])
            axis.set_ylim(BEV_EXTENT_M[0], BEV_EXTENT_M[1])
            axis.set_aspect("equal", adjustable="box")
            axis.grid(color="white", alpha=0.12, linewidth=0.5)

        if count > 1:
            colorbar = figure.colorbar(
                ScalarMappable(norm=rank_norm, cmap=rank_cmap),
                ax=list(axes), fraction=0.025, pad=0.02,
            )
            colorbar.set_label("other-candidate score rank (lower is better)")
        score_text = ""
        if score is not None and 0 <= top1 < len(score):
            score_text = f"; top-1 score={score[top1]:.3f}"
        figure.suptitle(
            f"WAM multimodal trajectory prediction: {count} modes; colors by score rank{score_text}"
        )
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        plt.close(figure)

    @staticmethod
    def _score_rank_order(score: np.ndarray | None, count: int) -> np.ndarray:
        """Return candidate indices ordered by descending score."""
        if count == 0:
            return np.empty(0, dtype=np.int64)
        if score is None or len(score) != count:
            return np.arange(count, dtype=np.int64)
        sortable = np.nan_to_num(score, nan=-np.inf)
        return np.argsort(-sortable, kind="stable")

    @staticmethod
    def _draw_bev_raster(axis: plt.Axes, bev: torch.Tensor) -> None:
        values = bev.detach().cpu()
        if values.ndim == 3:
            values = values.argmax(dim=0)
        if values.ndim != 2:
            return
        values = values.numpy()
        class_count = max(len(BEV_COLORS), int(np.nanmax(values)) + 1)
        colors = list(BEV_COLORS)
        if class_count > len(colors):
            colors.extend(["#cccccc"] * (class_count - len(colors)))
        axis.imshow(
            values, cmap=ListedColormap(colors), vmin=0, vmax=class_count - 1,
            origin="lower", extent=(BEV_EXTENT_M[2], BEV_EXTENT_M[3],
                                     BEV_EXTENT_M[0], BEV_EXTENT_M[1]),
            interpolation="nearest", aspect="equal", zorder=1,
        )

    @staticmethod
    def _first_index(value: torch.Tensor | None) -> int:
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            return -1
        return int(value.detach().reshape(-1)[0].cpu().item())

    @staticmethod
    def _first_row(value: torch.Tensor | None) -> np.ndarray | None:
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            return None
        value = value.detach().float().cpu()
        return value[0].numpy() if value.ndim > 1 else value.numpy()

    @staticmethod
    def _first_trajectory(value: torch.Tensor | None) -> np.ndarray | None:
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            return None
        value = value.detach().float().cpu()
        if value.ndim == 3:
            value = value[0]
        if value.ndim != 2 or value.shape[-1] < 2:
            return None
        return value.numpy()

