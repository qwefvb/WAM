"""NAVSIM lane_keeping 打分——devkit 语义锚。

devkit pdm_scorer.py `_calculate_lane_keeping`（L615-643）逐行语义：

- ego **box 中心点**（BBCoordsIndex.CENTER = 后轴 + 1.461·航向）到
  centerline LineString 的 shapely 距离 > 0.5 m（config
  lane_keeping_deviation_limit）→ consecutive_exceeds += 1；
  ≤ 0.5 m → 重置 0；
- **INTERSECTION 内的帧 `continue` 透明跳过**——计数器既不加也不
  重置，被交口帧分隔的 exceed 段仍连续累计（L631-635）；
- consecutive_exceeds ≥ ceil(2.0s / 0.1s) = 20（config
  lane_keeping_horizon_window）→ 分数 0 并 break；否则 1.0。
- 逐帧 [0, num_poses] = 41 帧全量（T=41）。
"""
import lzma
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parent.parent
TENSOR_ROOT = Path("/mnt/data/navsim/exp/navsim-mini-tensors")
CACHE_ROOT = Path("/mnt/data/navsim/exp/metric_cache")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "../../cache/sources/navsim"))
sys.path.insert(0, str(ROOT / "../../cache/sources/nuplan-devkit"))

from gps.navsim.pdm_scorer import NavsimSceneBatch  # noqa: E402
from gps.navsim.lane_keeping import lane_keeping_score  # noqa: E402
from test_parity_navsim_ttc import (  # noqa: E402
    _resample, _isect_mask_shapely, REAR_TO_CENTER,
)


def _shapely_reference_lk(scene, npzs, trajs):
    """fp64 shapely 重建 lane_keeping：(B,N) ∈ {0,1}。"""
    B, N, T, _ = trajs.shape
    traj = trajs.detach().cpu().numpy().astype(np.float64)
    origin = scene.grid_origins.cpu().numpy().astype(np.float64)
    traj_l = traj.copy()
    traj_l[..., :2] -= origin[:, None, None, :]
    cl = scene.centerline.cpu().numpy().astype(np.float64) - origin[:, None, :]
    cl_valid = scene.cl_valid.cpu().numpy()

    scores = np.ones((B, N), dtype=np.float64)
    for b in range(B):
        line = LineString(cl[b][cl_valid[b]])
        centers = traj_l[b, :, :, :2] + REAR_TO_CENTER * np.stack(
            [np.cos(traj_l[b, :, :, 2]), np.sin(traj_l[b, :, :, 2])], axis=-1)  # (N,T,2)
        pts_flat = centers.reshape(-1, 2)
        isect = _isect_mask_shapely(npzs[b], pts_flat).reshape(N, T)
        dist = np.array([[Point(*centers[n, t]).distance(line)
                          for t in range(T)] for n in range(N)])
        exceed = dist > 0.5
        for n in range(N):
            consec = 0
            for t in range(T):
                if isect[n, t]:
                    continue  # devkit L631-635：透明跳过（不加不重置）
                if exceed[n, t]:
                    consec += 1
                else:
                    consec = 0
                if consec >= 20:  # ceil(2.0 / 0.1)
                    scores[b, n] = 0.0
                    break
    return scores


def _build_fixture(scene_offset, n_scenes):
    paths = sorted(CACHE_ROOT.rglob("*/metric_cache.pkl"))[scene_offset:scene_offset + n_scenes]
    npzs, trajs = [], []
    for cp in paths:
        cache = pickle.loads(lzma.decompress(cp.read_bytes()))
        ego0 = cache.ego_state.rear_axle
        h_local = np.asarray(cache.human_trajectory.poses, dtype=np.float64)
        c0, s0 = np.cos(ego0.heading), np.sin(ego0.heading)
        g = np.stack([ego0.x + c0 * h_local[:, 0] - s0 * h_local[:, 1],
                      ego0.y + s0 * h_local[:, 0] + c0 * h_local[:, 1],
                      ego0.heading + h_local[:, 2]], axis=-1)
        base = _resample(g)
        cands = [base]
        for dy in (-1.0, 1.0):
            t2 = base.copy()
            c, s = np.cos(base[0, 2]), np.sin(base[0, 2])
            t2[:, 0] += -s * dy * np.linspace(0, 1, 41)
            t2[:, 1] += c * dy * np.linspace(0, 1, 41)
            cands.append(t2)
        trajs.append(np.stack(cands[:3]))
        npzs.append(dict(np.load(TENSOR_ROOT / f"{cp.parent.name}.npz", allow_pickle=True)))
    scene = NavsimSceneBatch(npzs)
    traj = torch.tensor(np.stack(trajs), device="cuda")
    return scene, npzs, traj


@pytest.mark.parametrize("scene_offset,n_scenes", [(0, 3), (3, 4)])
def test_parity_navsim_lane_keeping(scene_offset, n_scenes):
    scene, npzs, traj = _build_fixture(scene_offset, n_scenes)
    score_gpu = lane_keeping_score(traj, scene)
    score_ref = _shapely_reference_lk(scene, npzs, traj)
    assert torch.equal(score_gpu.cpu(), torch.tensor(score_ref)), (
        f"lane_keeping parity broken\n gpu={score_gpu.cpu().tolist()}\n"
        f" ref={score_ref.tolist()}")
