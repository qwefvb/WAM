"""NAVSIM history_comfort——devkit 语义锚（双锚点）。

1. **devkit 函数本体**为参照：直接 import
   `pdm_comfort_metrics.ego_is_comfortable` 与本库
   `ego_is_comfortable_np` 在随机状态场上逐位比对（同一 scipy 调用
   序 → 必须完全一致）——锚定 savgol 链、移轴公式、严格边界、
   window-5 quirk 的全部转写。
2. 全链（位姿 fd 派生 + history padding + 分组）对 devkit 本体。
语义背景见 src/gps/navsim/comfort.py 模块 docstring。
"""
import lzma
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
TENSOR_ROOT = Path("/mnt/data/navsim/exp/navsim-mini-tensors")
CACHE_ROOT = Path("/mnt/data/navsim/exp/metric_cache")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "../../cache/sources/navsim"))
sys.path.insert(0, str(ROOT / "../../cache/sources/nuplan-devkit"))

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (  # noqa: E402
    ego_is_comfortable as devkit_ego_is_comfortable,
)
from gps.navsim.comfort import (  # noqa: E402
    ego_is_comfortable_np, history_comfort, states_from_poses,
)
from gps.navsim.pdm_scorer import NavsimSceneBatch  # noqa: E402
from test_parity_navsim_lane_keeping import _build_fixture  # noqa: E402


def test_comfort_chain_vs_devkit():
    rng = np.random.default_rng(11)
    B, n_time = 16, 57  # 15~40 帧 history + 41 典型范围
    states = rng.normal(size=(B, n_time, 11)) * np.array(
        [5, 5, 3, 8, 2, 3, 1, 0.3, 0.5, 0.8, 0.4])
    time_s = np.arange(n_time) * 0.1
    ref = devkit_ego_is_comfortable(states, time_s).all(axis=-1)
    ours = ego_is_comfortable_np(states, time_s).all(axis=-1)
    assert np.array_equal(ours, ref), (
        f"comfort 链与 devkit 本体不一致：{(ours != ref).sum()}/{B} 行")


def test_comfort_chain_boundary_strict():
    """严格不等式锚（G4 修复：旧用例只喂全零、从未碰边界）：
    (1) `_within` 级确定性用例——阈值**等值判负**、内点判正；
    (2) devkit `_within_bound` 函数本体双锚（同输入同输出）；
    (3) 链级：常量信号恰好取边界值过完整 savgol 链，与 devkit
    本体逐式比对（fp 行为两侧一致，不预设落点方向）。"""
    from gps.navsim.comfort import (
        _within, MIN_LON_ACCEL, MAX_LON_ACCEL, MAX_ABS_LAT_ACCEL,
        MAX_ABS_MAG_JERK, MAX_ABS_LON_JERK, MAX_ABS_YAW_ACCEL,
        MAX_ABS_YAW_RATE)
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        _within_bound)

    bounds = [(MIN_LON_ACCEL, MAX_LON_ACCEL), (-MAX_ABS_LAT_ACCEL, MAX_ABS_LAT_ACCEL),
              (-MAX_ABS_MAG_JERK, MAX_ABS_MAG_JERK), (-MAX_ABS_LON_JERK, MAX_ABS_LON_JERK),
              (-MAX_ABS_YAW_ACCEL, MAX_ABS_YAW_ACCEL), (-MAX_ABS_YAW_RATE, MAX_ABS_YAW_RATE)]
    for lo, hi in bounds:
        for x in (lo, hi):                       # 等值 → 判负
            ours = bool(np.asarray(_within(np.array([[x]]), lo, hi)).ravel()[0])
            dev = bool(_within_bound(np.array([[x]]), lo, hi)[0])
            assert ours is False, f'等值应判负（strict）: x={x} 区间=({lo},{hi})'
            assert dev is False, 'devkit _within_bound 本体应判负'
        for x in (lo + 1e-6, hi - 1e-6):         # 内点 → 判正
            ours = bool(np.asarray(_within(np.array([[x]]), lo, hi)).ravel()[0])
            dev = bool(_within_bound(np.array([[x]]), lo, hi)[0])
            assert ours is True and dev is True

    # 链级：常量信号 = 边界值（savgol 对常量保值）——与 devkit 本体
    # 逐式一致（严格性在链内的 fp 行为两侧同源）
    n_time = 57
    time_s = np.arange(n_time) * 0.1
    for fill in (MAX_LON_ACCEL, MIN_LON_ACCEL, MAX_ABS_LAT_ACCEL, -MAX_ABS_LAT_ACCEL):
        states = np.zeros((1, n_time, 11))
        idx = 5 if fill in (MAX_LON_ACCEL, MIN_LON_ACCEL) else 6
        states[..., idx] = fill
        ours = np.all(np.asarray(ego_is_comfortable_np(states, time_s)), axis=-1)
        dev = np.all(np.asarray(devkit_ego_is_comfortable(states, time_s)), axis=-1)
        assert np.array_equal(ours, dev), f'链级边界填充 {fill} 两侧不一致'

    # 全零 → 全部指标 0 → within 内 → True（原用例保留）
    states = np.zeros((1, n_time, 11))
    assert np.all(np.asarray(ego_is_comfortable_np(states, time_s)))
    assert np.all(np.asarray(devkit_ego_is_comfortable(states, time_s)))


def test_history_comfort_fixture():
    scene, npzs, traj = _build_fixture(0, 3)
    hc_gpu = history_comfort(traj, scene)
    # 参照：devkit 本体 + 同一派生/padding 约定
    B, N, T, _ = traj.shape
    traj_np = traj.detach().cpu().numpy().astype(np.float64)
    prop = states_from_poses(traj_np)
    ref = np.zeros((B, N))
    for b in range(B):
        h = scene.history_list[b]
        if h.shape[0] > 0:
            states = np.concatenate([
                np.broadcast_to(h[None, None], (1, N, h.shape[0], 11))[0], prop[b]],
                axis=1)
        else:
            states = prop[b]
        time_s = np.arange(states.shape[1]) * 0.1
        ref[b] = devkit_ego_is_comfortable(states, time_s).all(axis=-1)
    assert np.array_equal(hc_gpu.cpu().numpy(), ref.astype(np.float32)), (
        f"history_comfort 全链与 devkit 本体不一致\n gpu={hc_gpu.cpu().tolist()}\n"
        f" ref={ref.tolist()}")


def test_comfort_spike_smoke():
    # 猛烈加速度尖峰 → 不舒适（sanity，非 devkit 对拍）
    scene, npzs, traj = _build_fixture(0, 1)
    bad = traj.clone()
    bad[:, :, 20, 0] += 5.0  # 0.1s 内 5m 位移跳变 → a ~ 500 m/s²
    hc = history_comfort(bad, scene)
    assert (hc == 0).all(), f"尖峰轨迹应判不舒适：{hc.tolist()}"
