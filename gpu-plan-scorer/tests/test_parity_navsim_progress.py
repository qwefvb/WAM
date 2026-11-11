"""NAVSIM progress 子项 parity（docs/benchmarks.md §3.3 验收顺序 1）。

两层对拍：
(a) 投影层——devkit PDMPath.project（scorer 同源 LineString.project）
    vs 我方 centerline_project：随机折线/点 + 端部 clamp，|Δ| = 0；
(b) 归一化层——devkit _aggregate_pdm_scores 的 progress 分支公式
    （源码逐行核对 2026-09-10）：masked = raw × 乘性门控，
    norm = max(masked)，norm ≤ 5 m 全置 1，否则 clip(raw/norm)。
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/navsim"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/nuplan-devkit"))

from gps.navsim.pdm_metrics import (  # noqa: E402
    PROGRESS_DISTANCE_THRESHOLD,
    centerline_project,
    ego_progress_score,
)

rng = np.random.default_rng(7)


def _random_path(M: int) -> np.ndarray:
    return np.cumsum(rng.normal(size=(M, 2)), axis=0)


def test_project_vs_devkit_pdmpath():
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
    from nuplan.common.actor_state.state_representation import StateSE2

    cl = _random_path(300)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    path = PDMPath([StateSE2(p[0], p[1], 0.0) for p in cl])
    pts = rng.normal(size=(500, 2)) * 20 + cl.mean(axis=0)
    from shapely.geometry import Point as _Pt

    ref = np.array([path.project(_Pt(*pt)) for pt in pts])
    ours = centerline_project(torch.tensor(pts), torch.tensor(cl), torch.tensor(cum)).numpy()
    assert np.abs(ref - ours).max() == 0.0


def test_project_endpoint_clamp():
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
    from nuplan.common.actor_state.state_representation import StateSE2

    cl = _random_path(120)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    path = PDMPath([StateSE2(p[0], p[1], 0.0) for p in cl])
    pts = np.stack([cl[0] - [5.0, 0.0], cl[-1] + [3.0, 3.0], cl[3] + [0.1, 0.0]])
    from shapely.geometry import Point as _Pt

    ref = np.array([path.project(_Pt(*pt)) for pt in pts])
    ours = centerline_project(torch.tensor(pts), torch.tensor(cl), torch.tensor(cum)).numpy()
    assert np.abs(ref - ours).max() == 0.0


def test_progress_normalization_semantics():
    # (a) 门控失败者不进分母；(b) norm ≤ 5 m 全 1；(c) clip(0,1)
    B, N, T = 2, 6, 41
    cl = _random_path(200)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    # 构造后轴轨迹：沿 centerline 起步、不同终点
    start = cl[0]
    trajs = np.zeros((B, N, T, 3))
    trajs[..., :2] = start
    trajs[:, 0, -1, :2] = cl[-1]  # 大 progress
    trajs[:, 1, -1, :2] = start + [4.0, 0.0]  # raw < 5 m
    trajs[:, 2, -1, :2] = cl[-1]
    trajs[:, 3, -1, :2] = cl[0]  # 折返 → clip 0
    mult = np.ones((B, N))
    mult[:, 2] = 0.0  # 门控失败：不应抬高分母

    # 手写 devkit 公式参考
    from shapely.geometry import LineString, Point

    ls = LineString(cl)
    raw = np.zeros((B, N))
    for b in range(B):
        for n in range(N):
            c0 = trajs[b, n, 0, :2] + 1.461 * np.array([np.cos(trajs[b, n, 0, 2]), np.sin(trajs[b, n, 0, 2])])
            c1 = trajs[b, n, -1, :2] + 1.461 * np.array([np.cos(trajs[b, n, -1, 2]), np.sin(trajs[b, n, -1, 2])])
            raw[b, n] = max(0.0, ls.project(Point(c1)) - ls.project(Point(c0)))
    masked = raw * mult
    norm_c = masked.max(axis=1, keepdims=True)
    ref = np.where(norm_c > PROGRESS_DISTANCE_THRESHOLD, np.clip(raw / norm_c, 0, 1), 1.0)

    ours = ego_progress_score(
        torch.tensor(trajs), torch.tensor(cl), torch.tensor(cum), torch.tensor(mult)
    ).numpy()
    assert np.abs(ours - ref).max() == 0.0
    # 语义抽检：折返 = 0；norm > 5 m 时 raw<5 m 的候选按比例归一（
    # 非全 1——devkit 语义：全 1 仅当 norm ≤ 5 m）；门控失败者不抬分母
    assert ours[0, 3] == 0.0
    assert norm_c.min() > PROGRESS_DISTANCE_THRESHOLD  # 本用例 norm 大
    assert ours[:, 1].max() < 1.0  # raw≈4m 被按比例归一而非置 1
    # 门控置零者（b=1 col=2）若 raw 为最大者被排除后，分母取次大
