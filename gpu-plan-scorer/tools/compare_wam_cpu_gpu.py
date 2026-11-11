"""Compare WAM's online GPU PDMS with the repository CPU scorer.

The comparison deliberately skips ``PDMSimulator`` on both sides and feeds
the same 41 perfect-tracking states to the two scorers.  This is the parity
contract of gpu-plan-scorer; comparing a GPU perfect-tracking scorer with the
official LQR/bicycle rollout would test two different metrics.
"""

from __future__ import annotations

import argparse
import lzma
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gpu-plan-scorer" / "src"))

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (  # noqa: E402
    PDMScorer,
    PDMScorerConfig,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (  # noqa: E402
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)
from gps.navsim.comfort import states_from_poses  # noqa: E402
from navsim.agents.WAM.gpu_pdm_scorer import WAMOnlinePDMScorer  # noqa: E402


KEYS = ("nc", "dac", "progress", "ttc", "comfort", "ddc", "final")


def _load_cache(path: Path):
    return pickle.loads(lzma.decompress(path.read_bytes()))


def _cpu_scores(states: np.ndarray, cache) -> dict[str, float]:
    scorer = PDMScorer(
        proposal_sampling=__import__(
            "nuplan.planning.simulation.trajectory.trajectory_sampling",
            fromlist=["TrajectorySampling"],
        ).TrajectorySampling(num_poses=40, interval_length=0.1),
        config=PDMScorerConfig(),
    )
    proposal_states = states[None] if states.ndim == 2 else states
    row = scorer.score_proposals(
        proposal_states, cache.observation, cache.centerline,
        cache.route_lane_ids, cache.drivable_area_map,
    )
    # score_proposals in this checkout returns an ndarray.  Reading the
    # scorer's arrays avoids any dataframe dtype/coercion differences.
    return {
        "nc": scorer._multi_metrics[MultiMetricIndex.NO_COLLISION].copy(),
        "dac": scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA].copy(),
        "progress": scorer._weighted_metrics[WeightedMetricIndex.PROGRESS].copy(),
        "ttc": scorer._weighted_metrics[WeightedMetricIndex.TTC].copy(),
        "comfort": scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE].copy(),
        "ddc": scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION].copy(),
        "final": np.asarray(row).copy(),
    }


def compare(metric_cache_root: Path, context_root: Path, limit: int,
            device: str) -> int:
    paths = sorted(metric_cache_root.rglob("metric_cache.pkl"))[:limit]
    if not paths:
        raise FileNotFoundError(f"no metric_cache.pkl under {metric_cache_root}")
    online = WAMOnlinePDMScorer(context_root, device=device)
    failures = 0
    for path in paths:
        token = path.parent.name
        cache = _load_cache(path)
        if hasattr(cache, "human_trajectory"):
            local = np.asarray(cache.human_trajectory.poses, dtype=np.float64)
        else:
            # The checked-in legacy MetricCache contains no expert trajectory.
            # Use a stationary WAM-shaped proposal solely to exercise the
            # scorer parity contract on that cache; current NAVSIM caches use
            # their recorded human trajectory above.
            local = np.zeros((8, 3), dtype=np.float64)
            print(f"  {token}: legacy cache has no human_trajectory; using zero proposal")
        if local.shape != (8, 3):
            print(f"SKIP {token}: expected WAM [8,3], got {local.shape}")
            continue
        # Include moving and turning proposals as well as the recorded/legacy
        # base proposal.  This exercises collision, TTC, progress and comfort
        # branches instead of only the all-zero edge case.
        t = np.arange(1, 9, dtype=np.float64) * 0.5
        probes = [local]
        straight = np.zeros((8, 3), dtype=np.float64)
        straight[:, 0] = 0.4 * t
        probes.append(straight)
        lateral = np.zeros((8, 3), dtype=np.float64)
        lateral[:, 0] = 0.25 * t
        lateral[:, 1] = 0.8 * np.sin(0.35 * t)
        probes.append(lateral)
        turning = np.zeros((8, 3), dtype=np.float64)
        turning[:, 0] = 0.3 * t
        turning[:, 2] = 0.08 * t
        probes.append(turning)
        local_batch = np.stack(probes, axis=0)
        local_t = torch.from_numpy(local_batch)[None]
        ctx = online._load_context(token)
        ego_rear = torch.from_numpy(np.asarray(ctx["ego_rear"], dtype=np.float64))[None]
        global_t = online.local_to_global_10hz(local_t, ego_rear)
        poses = global_t.numpy()[0]
        states = states_from_poses(poses[None])[0]
        cpu = _cpu_scores(states, cache)
        gpu_raw = online.score(local_t, [token])
        gpu = {key: gpu_raw[key].detach().cpu().numpy()[0] for key in KEYS}
        diffs = {key: gpu[key] - cpu[key] for key in KEYS}
        exact = all(np.all(np.abs(diffs[key]) == 0.0) for key in KEYS)
        # Continuous progress/final can differ by a few ulps between numpy and
        # torch.  The production parity gate is 1e-6, while all discrete
        # components must remain bitwise equal.
        parity = (
            all(np.array_equal(gpu[key], cpu[key]) for key in ("nc", "dac", "ttc", "comfort", "ddc"))
            and np.all(np.abs(diffs["progress"]) <= 1e-6)
            and np.all(np.abs(diffs["final"]) <= 1e-6)
        )
        diff_text = " ".join(
            f"{key}:max={np.max(np.abs(diffs[key])):.3e}" for key in KEYS
        )
        print(f"{'OK' if parity else 'FAIL'} {token} exact={exact} {diff_text}")
        if not parity:
            for key in KEYS:
                if not np.array_equal(gpu[key], cpu[key]):
                    print(f"  {key} cpu={cpu[key].tolist()} gpu={gpu[key].tolist()}")
        failures += int(not parity)
    print(f"GPU/CPU PDMS parity: {'PASS' if failures == 0 else 'FAIL'} "
          f"({failures} failures)")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metric_cache_root", type=Path)
    parser.add_argument("context_root", type=Path)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    raise SystemExit(compare(args.metric_cache_root, args.context_root, args.limit, args.device))


if __name__ == "__main__":
    main()
