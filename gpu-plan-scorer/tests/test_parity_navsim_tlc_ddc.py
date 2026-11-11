"""NAVSIM TLC + DDC 打分——devkit 语义锚。

TLC（pdm_scorer.py `_calculate_traffic_light_compliance` L582-614）：
逐帧 ego box polygon 与红灯 lane-connector polygon（t=0 RED 状态
快照、全程静态——devkit `_get_traffic_light_geometries` 只收
route 上 status=RED 的 connector **整面**）shapely `intersects`
（接触=相交）；任一帧相交 → 0.0，否则 1.0。乘性项。

DDC（pdm_scorer.py `_calculate_driving_direction_compliance`
L431-476 + `_calculate_ego_area` L359-361）：
- oncoming_progress[t] = ‖center[t] − center[t−1]‖（t≥1；center =
  ego box 中心）；
- oncoming 判定 = **中心点不在任何 on-route lane 面内**（名称误导，
  无航向参与；on-route = LANE|LANE_CONNECTOR ∧ token ∈
  route_lane_ids）；INTERSECTION 帧清零（L450-457）；
- 滑窗和 [max(0,t−10), t]（horizon=1.0s/0.1=10 步）取全时域 max：
  < 2.0 → 1.0；< 6.0 → 0.5；else 0.0。乘性项。
"""
import lzma
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent
TENSOR_ROOT = Path("/mnt/data/navsim/exp/navsim-mini-tensors")
CACHE_ROOT = Path("/mnt/data/navsim/exp/metric_cache")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "../../cache/sources/navsim"))
sys.path.insert(0, str(ROOT / "../../cache/sources/nuplan-devkit"))

from gps.navsim.pdm_scorer import NavsimSceneBatch  # noqa: E402
from gps.navsim.tlc_ddc import traffic_light_compliance, driving_direction_compliance  # noqa: E402
from gps.navsim.ego_area_nc import ego_polygons_corners  # noqa: E402
from test_parity_navsim_lane_keeping import _build_fixture  # noqa: E402
from test_parity_navsim_ttc import REAR_TO_CENTER, _corners  # noqa: E402


def _ref_tlc(npzs, trajs):
    """fp64 shapely 重建 TLC：(B,N) ∈ {0,1}（逐帧激活，G7 语义）。"""
    B, N, T, _ = trajs.shape
    traj = trajs.detach().cpu().numpy().astype(np.float64)
    scores = np.ones((B, N))
    for b in range(B):
        npz = npzs[b]
        tv = np.asarray(npz["tl_verts"], dtype=np.float64)
        to = np.asarray(npz["tl_offsets"], dtype=np.int64)
        tlf = np.asarray(npz["tl_frames"], dtype=np.int64)  # 面激活帧
        polys = [(int(tlf[i]), Polygon(tv[to[i]:to[i + 1]]))
                 for i in range(len(to) - 1)]
        if not polys:
            continue
        for n in range(N):
            done = False
            for t in range(T):
                x, y, h = traj[b, n, t]
                ep = Polygon(_corners(x + REAR_TO_CENTER * np.cos(h),
                                      y + REAR_TO_CENTER * np.sin(h),
                                      h, 2.588, 1.1485))
                for f_pg, pg in polys:
                    if f_pg == t and ep.intersects(pg):
                        scores[b, n] = 0.0
                        done = True
                        break
                if done:
                    break
    return scores


def _ref_ddc(npzs, trajs):
    """fp64 shapely 重建 DDC：(B,N) ∈ {0, 0.5, 1}。"""
    from shapely import contains_xy
    B, N, T, _ = trajs.shape
    traj = trajs.detach().cpu().numpy().astype(np.float64)
    scores = np.zeros((B, N))
    for b in range(B):
        npz = npzs[b]
        pt = np.asarray(npz["poly_types"])
        pr = np.asarray(npz["poly_route"]).astype(bool)
        verts = np.asarray(npz["poly_vertices"], dtype=np.float64)
        offs = np.asarray(npz["poly_offsets"], dtype=np.int64)
        route_polys = [Polygon(verts[offs[i]:offs[i + 1]])
                       for i in np.nonzero(np.isin(pt, (0, 11)) & pr)[0]]
        isect_polys = [Polygon(verts[offs[i]:offs[i + 1]])
                       for i in np.nonzero(pt == 1)[0]]
        route_tree = shapely.STRtree(route_polys) if route_polys else None
        isect_tree = shapely.STRtree(isect_polys) if isect_polys else None
        for n in range(N):
            h = traj[b, n, :, 2]
            centers = traj[b, n, :, :2] + REAR_TO_CENTER * np.stack(
                [np.cos(h), np.sin(h)], axis=-1)
            oncoming = np.ones(T, dtype=bool)
            isect = np.zeros(T, dtype=bool)
            for t in range(T):
                if route_tree is not None:
                    if len(route_tree.query(shapely.points(*centers[t]), predicate="within")) > 0:
                        oncoming[t] = False
                if isect_tree is not None:
                    if len(isect_tree.query(shapely.points(*centers[t]), predicate="within")) > 0:
                        isect[t] = True
            step = np.zeros(T)
            step[1:] = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
            step[~(oncoming & ~isect)] = 0.0
            win = np.array([step[max(0, t - 10):t + 1].sum() for t in range(T)])
            mx = win.max()
            scores[b, n] = 1.0 if mx < 2.0 else (0.5 if mx < 6.0 else 0.0)
    return scores


def _build_tl_fixture(n_scenes=3):
    """动态选取含红灯面的场景（TLC 门控有实际输入）。"""
    tl_paths = []
    for p in sorted(TENSOR_ROOT.glob("*.npz")):
        d = dict(np.load(p, allow_pickle=True))
        if len(d["tl_offsets"]) > 1:
            tl_paths.append(p.stem)
        if len(tl_paths) >= 20:
            break
    npzs, trajs = [], []
    from test_parity_navsim_ttc import _resample
    for name in tl_paths[:n_scenes]:
        cp = next(CACHE_ROOT.rglob(f"{name}/metric_cache.pkl"))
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
        npzs.append(dict(np.load(TENSOR_ROOT / f"{name}.npz", allow_pickle=True)))
    scene = NavsimSceneBatch(npzs)
    traj = torch.tensor(np.stack(trajs), device="cuda")
    return scene, npzs, traj


@pytest.mark.parametrize("batch", [0])
def test_parity_navsim_tlc(batch):
    scene, npzs, traj = _build_tl_fixture(n_scenes=3)
    tlc_gpu = traffic_light_compliance(traj, scene)
    tlc_ref = _ref_tlc(npzs, traj)
    assert torch.equal(tlc_gpu.cpu(), torch.tensor(tlc_ref)), (
        f"TLC parity broken\n gpu={tlc_gpu.cpu().tolist()}\n ref={tlc_ref.tolist()}")


@pytest.mark.parametrize("scene_offset,n_scenes", [(0, 3), (3, 4)])
def test_parity_navsim_ddc(scene_offset, n_scenes):
    scene, npzs, traj = _build_fixture(scene_offset, n_scenes)
    ddc_gpu = driving_direction_compliance(traj, scene)
    ddc_ref = _ref_ddc(npzs, traj)
    assert np.allclose(ddc_gpu.cpu().numpy(), ddc_ref, atol=1e-6), (
        f"DDC parity broken\n gpu={ddc_gpu.cpu().tolist()}\n ref={ddc_ref.tolist()}")
