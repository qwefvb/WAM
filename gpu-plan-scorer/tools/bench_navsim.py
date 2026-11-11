"""NAVSIM v1 打分链真实分布 bench（B=256, N=8, T=41）。

候选分布 = human 轨迹 + 横移/速度扰动（贴车道，近似训练时
proposal 分布）——随机点分布会大量落 band/出界触发精判爆炸，
是分布假象（见 TRIAGE 2026-09-16）。结果写入 stdout；人工汇总
入 docs/bench_gpu_3090.json。

用法：uv run python tools/bench_navsim.py [n_scenes] [--json PATH]
"""
import json
import pickle
import lzma
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '../../cache/sources/navsim'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '../../cache/sources/nuplan-devkit'))

from gps.navsim.pdm_scorer import NavsimSceneBatch, score_pdm_v1  # noqa: E402
from gps.navsim.ego_area_nc import ego_area_axes, no_at_fault_collision  # noqa: E402

CACHE_ROOT = Path('/mnt/data/navsim/exp/metric_cache')
TENSOR_ROOT = Path('/mnt/data/navsim/exp/navsim-mini-tensors')


def resample(h, T=41, dt=0.1):
    out = np.zeros((T, 3)); n = len(h)
    for i in range(T):
        t = i * dt
        if t <= (n - 1) * 0.5:
            f = t / 0.5; a, b = int(f), min(int(f) + 1, n - 1); w = f - a
            out[i] = h[a] * (1 - w) + h[b] * w
        else:
            v = (h[-1, :2] - h[-2, :2]) / 0.5
            out[i, :2] = h[-1, :2] + v * (t - (n - 1) * 0.5); out[i, 2] = h[-1, 2]
    return out


def main(n_scenes=256, n_props=8):
    paths = sorted(CACHE_ROOT.rglob('*/metric_cache.pkl'))[:n_scenes]
    npzs, trajs = [], []
    for cp in paths:
        cache = pickle.loads(lzma.decompress(cp.read_bytes()))
        ego0 = cache.ego_state.rear_axle
        h_local = np.asarray(cache.human_trajectory.poses, dtype=np.float64)
        if len(h_local) != 8:
            # 静态 ego（全局位姿常值）——全零轨迹是全局坐标 (0,0)，
            # 局部化后变 -origin 即坐标系损坏（NC 断言会抓）
            st = np.tile([ego0.x, ego0.y, ego0.heading], (41, 1))
            trajs.append(np.tile(st, (n_props, 1, 1)))
            npzs.append(dict(np.load(TENSOR_ROOT / f'{cp.parent.name}.npz', allow_pickle=True)))
            continue
        c0, s0 = np.cos(ego0.heading), np.sin(ego0.heading)
        g = np.stack([ego0.x + c0 * h_local[:, 0] - s0 * h_local[:, 1],
                      ego0.y + s0 * h_local[:, 0] + c0 * h_local[:, 1],
                      ego0.heading + h_local[:, 2]], axis=-1)
        base = resample(g)
        cands = [base]
        # 横移扰动（±0.5/1/1.5m）+ 前向伸缩（近似 proposal 分布）
        for dy in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
            t2 = base.copy()
            c, s = np.cos(base[0, 2]), np.sin(base[0, 2])
            t2[:, 0] += -s * dy * np.linspace(0, 1, 41)
            t2[:, 1] += c * dy * np.linspace(0, 1, 41)
            cands.append(t2)
        for sc in (0.85, 1.15):
            # 绕 ego 起点缩放【局部位移】——直接乘全局 UTM 坐标会把
            # 候选送到 100km 外（3998552*0.15≈600km 级，曾绕过所有
            # 计时检查、被 NC 坐标系断言抓出）
            t2 = base.copy()
            t2[:, 0] = base[0, 0] + sc * (base[:, 0] - base[0, 0])
            t2[:, 1] = base[0, 1] + sc * (base[:, 1] - base[0, 1])
            cands.append(t2)
        trajs.append(np.stack(cands[:n_props]))
        npzs.append(dict(np.load(TENSOR_ROOT / f'{cp.parent.name}.npz', allow_pickle=True)))

    B = len(npzs)
    scene = NavsimSceneBatch(npzs)
    trajs = torch.tensor(np.stack(trajs)).to('cuda')
    nd = torch.zeros(B, n_props, 41, dtype=torch.bool, device='cuda')
    ml = torch.zeros(B, n_props, 41, dtype=torch.bool, device='cuda')

    def timeit(fn, n=10):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(n):
            fn()
        t1.record(); torch.cuda.synchronize()
        return t0.elapsed_time(t1) / n

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t_ea = timeit(lambda: ego_area_axes(trajs, scene.grids, scene.grid_origins,
                                        scene.grid_res, scene.driv_geom, scene.lane_geom))
    t_nc = timeit(lambda: no_at_fault_collision(
        trajs, scene.track_boxes, scene.track_vel, scene.track_valid,
        scene.track_types, nd, ml, scene_origin=scene.grid_origins))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t_all = timeit(lambda: score_pdm_v1(trajs, scene))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20

    result = {
        'B': B, 'N': n_props, 'T': 41,
        'ego_area_axes_ms': round(t_ea, 1),
        'no_at_fault_collision_ms': round(t_nc, 1),
        'score_pdm_v1_total_ms': round(t_all, 1),
        'peak_mib': round(peak),
        'note': 'real candidate distribution (human + lateral/scale perturbations)',
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 256
    main(n)
