"""Online GPU PDMS adapter for WAM candidate trajectories.

WAM predicts local rear-axle poses at 0.5 s intervals.  ``gpu-plan-scorer``
consumes global rear-axle poses at 0.1 s intervals, including the current
pose.  This module owns that boundary so the model and the metric library
cannot silently disagree about coordinates or the time axis.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch


class WAMOnlinePDMScorer:
    """Batch GPU scorer backed by the standard NAVSIM PDMS kernel."""

    # These arrays are the compiled scorer representation written by
    # extract_navsim_cache.py.  Refuse the old canonical-only NPZ here: it
    # would silently reintroduce polygon splitting, lane simplification and
    # CPU Shapely construction on every training batch.
    _PREPARED_CONTEXT_KEYS = (
        "driv_vertices", "driv_offsets", "driv_bbox",
        "isect_vertices", "isect_offsets", "isect_bbox",
        "route_vertices", "route_offsets", "route_bbox",
        "lane_vertices", "lane_offsets", "lane_bbox", "lane_edge_table",
        "tl_vertices", "tl_offsets", "tl_bbox", "tl_frames",
    )

    def __init__(self, context_root: str | Path, device: str | torch.device = "cuda",
                 source_interval: float = 0.5, horizon: float = 4.0) -> None:
        self.context_root = Path(context_root)
        if not self.context_root.is_dir():
            raise FileNotFoundError(f"GPU PDMS context directory does not exist: {self.context_root}")
        self.device = torch.device(device)
        self.source_interval = float(source_interval)
        self.horizon = float(horizon)
        if self.source_interval <= 0 or self.horizon <= 0:
            raise ValueError("source_interval and horizon must be positive")
        self._npz_index: dict[str, list[Path]] | None = None
        self._pkl_index: dict[str, list[Path]] | None = None

        self._score_pdms_v1 = self._load_backend()

    @staticmethod
    def _load_backend():
        """Import gps from an editable install or this source checkout."""
        try:
            from gps.navsim.pdm_scorer import score_pdms_v1
            return score_pdms_v1
        except ModuleNotFoundError as exc:
            if exc.name != "gps":
                raise
        repo_root = Path(__file__).resolve().parents[3]
        gps_src = repo_root / "gpu-plan-scorer" / "src"
        if not gps_src.is_dir():
            raise ImportError(
                "gpu-plan-scorer is not installed and its source directory was not found"
            )
        sys.path.insert(0, str(gps_src))
        from gps.navsim.pdm_scorer import score_pdms_v1
        return score_pdms_v1

    def _context_path(self, token: str) -> Path:
        # Prefer prepared scene-token.npz files.  Fall back to the original
        # NAVSIM layout for migration; raw caches are prepared once in RAM.
        if self._npz_index is None:
            index: dict[str, list[Path]] = {}
            for path in self.context_root.rglob("*.npz"):
                index.setdefault(path.stem, []).append(path)
            self._npz_index = index

        npz_matches = self._npz_index.get(token, [])
        if len(npz_matches) == 1:
            return npz_matches[0]
        if len(npz_matches) > 1:
            raise RuntimeError(f"multiple .npz files match scenario token {token!r}: {npz_matches}")

        # NAVSIM stores each raw cache at <log>/<split>/<scene-token>/
        # metric_cache.pkl.  Build only an in-memory path index once; the
        # cache payload itself is still loaded lazily per requested scene.
        if self._pkl_index is None:
            index: dict[str, list[Path]] = {}
            for path in self.context_root.rglob("metric_cache.pkl"):
                index.setdefault(path.parent.name, []).append(path)
            self._pkl_index = index
        matches = self._pkl_index.get(token, [])
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(
                f"no metric_cache.pkl for scenario token {token!r} under {self.context_root}"
            )
        raise RuntimeError(f"multiple metric_cache.pkl files match token {token!r}: {matches}")

    @staticmethod
    def _load_npz_context(path: Path) -> dict[str, np.ndarray]:
        """Load one pre-materialized scorer context from an NPZ file."""
        with np.load(path, allow_pickle=False) as data:
            context = {key: data[key] for key in data.files}
        missing = [key for key in WAMOnlinePDMScorer._PREPARED_CONTEXT_KEYS
                   if key not in context]
        if missing:
            raise RuntimeError(
                f"NPZ {path} is missing prepared GPU-PDMS arrays: {missing}. "
                "Re-run gpu-plan-scorer/tools/extract_navsim_cache.py; "
                "the online scorer intentionally does not rebuild them.")
        return context

    @staticmethod
    def _load_metric_cache_arrays(path: Path) -> dict[str, np.ndarray]:
        """Read one compressed MetricCache and materialize scorer arrays in RAM."""
        repo_root = Path(__file__).resolve().parents[3]
        tools_dir = repo_root / "gpu-plan-scorer" / "tools"
        if not tools_dir.is_dir():
            raise ImportError(f"metric-cache loader was not found: {tools_dir}")
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        from extract_navsim_cache import load_cache, metric_cache_to_arrays

        cache = load_cache(path)
        try:
            return metric_cache_to_arrays(cache)
        finally:
            del cache

    def _load_context(self, token: str) -> dict[str, np.ndarray]:
        """Load one scene context without retaining it between batches."""
        path = self._context_path(token)
        if path.suffix == ".npz":
            return self._load_npz_context(path)
        return self._load_metric_cache_arrays(path)

    @staticmethod
    def local_to_global_10hz(local_trajectory: torch.Tensor,
                             ego_rear: torch.Tensor,
                             source_interval: float = 0.5,
                             horizon: float = 4.0) -> torch.Tensor:
        """Convert ``[B,N,K,3]`` WAM poses to ``[B,N,41,3]`` global poses.

        The source includes the current pose at t=0 followed by WAM's K
        predictions.  Interpolation is written with integer source indices,
        matching ``InterpolatedTrajectory.get_state_at_times`` at 10 Hz.
        """
        if local_trajectory.ndim != 4 or local_trajectory.shape[-1] != 3:
            raise ValueError("local_trajectory must have shape [B,N,K,3]")
        if ego_rear.shape != (local_trajectory.shape[0], 3):
            raise ValueError("ego_rear must have shape [B,3]")
        B, N, K, _ = local_trajectory.shape
        expected_horizon = K * source_interval
        if not np.isclose(expected_horizon, horizon, rtol=0, atol=1e-6):
            raise ValueError(
                f"WAM horizon mismatch: K={K}, interval={source_interval}, "
                f"horizon={horizon}"
            )
        dtype = torch.float64
        local = local_trajectory.to(dtype=dtype)
        zero = torch.zeros(B, N, 1, 3, dtype=dtype, device=local.device)
        source = torch.cat((zero, local), dim=2)
        # InterpolatedTrajectory uses an unwrap-then-linear-interpolate
        # AngularInterpolator.  Apply the same unwrap before sampling so a
        # candidate crossing +/-pi does not take the long turn.
        heading = source[..., 2]
        adjustment = torch.zeros_like(heading)
        adjustment[..., 1:] = torch.cumsum(
            torch.round((heading[..., 1:] - heading[..., :-1]) / (2.0 * np.pi)),
            dim=-1,
        )
        source[..., 2] = heading - (2.0 * np.pi) * adjustment

        query_count = int(round(horizon / 0.1)) + 1
        q = torch.arange(query_count, device=local.device, dtype=dtype) * (0.1 / source_interval)
        left = q.floor().long().clamp_max(K - 1)
        alpha = (q - left.to(dtype)).view(1, 1, -1, 1)
        left_pose = source.index_select(2, left)
        right_pose = source.index_select(2, left + 1)
        local_10hz = left_pose + alpha * (right_pose - left_pose)

        origin = ego_rear.to(device=local.device, dtype=dtype)
        x0, y0, h0 = origin.unbind(dim=-1)
        c, s = torch.cos(h0), torch.sin(h0)
        x = x0[:, None, None] + c[:, None, None] * local_10hz[..., 0] - s[:, None, None] * local_10hz[..., 1]
        y = y0[:, None, None] + s[:, None, None] * local_10hz[..., 0] + c[:, None, None] * local_10hz[..., 1]
        h = h0[:, None, None] + local_10hz[..., 2]
        h = torch.remainder(h + np.pi, 2.0 * np.pi) - np.pi
        return torch.stack((x, y, h), dim=-1)

    def score(self, local_trajectories: torch.Tensor,
              scenario_tokens: Sequence[str] | Iterable[str]) -> dict[str, torch.Tensor]:
        """Score a WAM candidate batch and return component tensors.

        Returned tensors are shaped ``[B,N]``.  ``final`` is the standard
        PDMS value used by ``navsim.evaluate.pdm_score`` when both sides are
        fed the same perfect-tracking 41-frame states.
        """
        if local_trajectories.ndim != 4:
            raise ValueError("local_trajectories must have shape [B,N,K,3]")
        tokens = [str(token) for token in scenario_tokens]
        if len(tokens) != local_trajectories.shape[0]:
            raise ValueError("scenario_tokens length must equal the batch size")
        finite_samples = torch.isfinite(local_trajectories).flatten(1).all(dim=1)
        if not finite_samples.all():
            bad_tokens = [token for token, valid in zip(tokens, finite_samples.tolist())
                          if not valid]
            raise FloatingPointError(
                f"Non-finite candidate trajectories before GPU PDMS; scenario_tokens={bad_tokens}"
            )
        # Context arrays are intentionally scoped to this batch.  Caching them
        # on the scorer makes memory grow with every unique training scene;
        # each DDP rank would otherwise retain its own copy for the whole run.
        # De-duplicate only within the current batch so repeated tokens are
        # still loaded once while the batch is being scored.
        batch_contexts = {token: self._load_context(token)
                          for token in dict.fromkeys(tokens)}
        contexts = [batch_contexts[token] for token in tokens]

        from gps.navsim.pdm_scorer import NavsimSceneBatch

        scene = NavsimSceneBatch(contexts, device=str(self.device))
        ego_rear = torch.as_tensor(
            np.stack([context["ego_rear"] for context in contexts]),
            dtype=torch.float64,
            device=local_trajectories.device,
        )
        global_trajectories = self.local_to_global_10hz(
            local_trajectories, ego_rear, self.source_interval, self.horizon
        )
        result = self._score_pdms_v1(global_trajectories, scene)
        result["global_trajectory"] = global_trajectories
        result["candidate_subscores"] = torch.stack((
            result["nc"], result["dac"], result["progress"], result["ttc"],
            result["comfort"], result["ddc"], result["final"],
        ), dim=-1)
        return result
