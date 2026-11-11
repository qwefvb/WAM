"""multiple_lanes 语义对拍：shapely 实现公式 vs devkit 判据复刻。

devkit 判据（pdm_scorer._calculate_ego_area）：≥2 个 lane 面
（LANE|LANE_CONNECTOR）各含至少一角点，且无任何 lane 面含全部
4 角。参考用 metric cache 的 PDMDrivableMap 面直接 shapely 判定。
"""
import pickle
import lzma
from pathlib import Path

import numpy as np
import torch
import pytest
from shapely.geometry import Polygon, Point

from gps.navsim.pdm_scorer import NavsimSceneBatch, _multiple_lanes_shapely

CACHE_ROOT = Path('/mnt/data/navsim/exp/metric_cache')
TENSOR_ROOT = Path('/mnt/data/navsim/exp/navsim-mini-tensors')

requires_data = pytest.mark.skipif(
    not CACHE_ROOT.exists() or not TENSOR_ROOT.exists(),
    reason="NAVSIM metric cache / tensors not available on this machine")


def _resample(h, T=41, dt=0.1):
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


REAR, HL, HW = 1.461, 2.588, 1.1485


def _corners_np(t):
    x, y, h = t[..., 0], t[..., 1], t[..., 2]
    c, s = np.cos(h), np.sin(h)
    cx, cy = x + REAR * c, y + REAR * s
    return np.stack([np.stack([cx + HL * c - HW * s, cy + HL * s + HW * c], -1),
                     np.stack([cx - HL * c - HW * s, cy - HL * s + HW * c], -1),
                     np.stack([cx - HL * c + HW * s, cy - HL * s - HW * c], -1),
                     np.stack([cx + HL * c + HW * s, cy + HL * s - HW * c], -1)], -2)


@requires_data
def test_multiple_lanes_matches_devkit_formula():
    """6 场景 × (human + 2 横移) × 41 帧，0 mismatch。"""
    tot = mm = 0
    paths = sorted(CACHE_ROOT.rglob('*/metric_cache.pkl'))[:6]
    for cache_path in paths:
        cache = pickle.loads(lzma.decompress(cache_path.read_bytes()))
        geoms = list(cache.drivable_area_map._geometries)
        types = cache.drivable_area_map.map_types
        ego0 = cache.ego_state.rear_axle
        h_local = np.asarray(cache.human_trajectory.poses, dtype=np.float64)
        if len(h_local) != 8:
            continue
        c0, s0 = np.cos(ego0.heading), np.sin(ego0.heading)
        g = np.stack([ego0.x + c0 * h_local[:, 0] - s0 * h_local[:, 1],
                      ego0.y + s0 * h_local[:, 0] + c0 * h_local[:, 1],
                      ego0.heading + h_local[:, 2]], axis=-1)
        trajs = np.stack([_resample(g)])
        for dy in (-1.5, 1.5):
            t2 = trajs[0].copy()
            c, s = np.cos(trajs[0][0, 2]), np.sin(trajs[0][0, 2])
            t2[:, 0] += -s * dy * np.linspace(0, 1, 41)
            t2[:, 1] += c * dy * np.linspace(0, 1, 41)
            trajs = np.concatenate([trajs, t2[None]], axis=0)
        lane_idcs = [i for i, t in enumerate(types) if int(t.value) in (0, 11)]
        polys = [Polygon(np.asarray(geoms[k].exterior.coords)[:-1]) for k in lane_idcs]
        corn = _corners_np(trajs)
        P = trajs.shape[0]
        ml_ref = np.zeros((P, 41), bool)
        for pi in range(P):
            for ti in range(41):
                cin = [[polys[k].contains(Point(*pt)) for pt in corn[pi, ti]] for k in range(len(polys))]
                pf = [sum(cin[k]) for k in range(len(polys))]
                ml_ref[pi, ti] = (sum(1 for pc in pf if pc >= 1) > 1) and not any(pc == 4 for pc in pf)
        npz = dict(np.load(TENSOR_ROOT / f'{cache_path.parent.name}.npz', allow_pickle=True))
        scene = NavsimSceneBatch([npz])
        ml = _multiple_lanes_shapely(torch.tensor(trajs)[None].to('cuda'), scene)[0].cpu().numpy()
        mm += int((ml != ml_ref).sum())
        tot += ml_ref.size
    assert mm == 0, f'{mm}/{tot} mismatch'
