"""NAVSIM TTC（time_to_collision）打分——devkit 语义锚。

devkit pdm_scorer.py `_calculate_ttc`（L492-580）逐行语义：

- 分数二值：1.0 或 0.0（`np.minimum(scores, 0.0)` 单调，永不恢复）。
- 事件几何：ego box 在 time_idx∈[0,32)（10Hz）沿**航向单位向量 ×
  速度标量**平移 Δt∈{0,0.3,0.6,0.9}s（future_time_idcs=[0,3,6,9]
  × interval 0.1s = **整数帧**），与观测在**帧 current_time_idx =
  time_idx+future_time_idx**（0..40）求交（intersects，接触=相交）。
  观测几何 = 逐帧插值 GT（2Hz 锤点插值 10Hz，metric_cache 的
  `_interpolate_gt_observation`；observation 以 observation_sample
  _res=1 构建 → `_global_to_local_idcs` 恒等映射，**无 5Hz 量化**）。
  （旧版记载的“5Hz 量化双时钟”是读 closed-loop 默认 res=2 的误读，
  2026-09-25 e2e 对拍钉死，勿再回退。）
- 事件序消耗（temp_collided_track_ids）：种子 = observation.
  collided_track_ids，评测路径（update_detections_tracks L349）
  显式重置为 **[]**（closed-loop update() L209-219 才预置 t=0
  接触集——两路径不同）；跳过条件（red_light / token∈消耗集 /
  ego 速度 < 5e-3 严格）直接 continue **不消耗**；仅**无责事件**
  （else 分支）append 消耗 token；有责事件不消耗（但分数已 0，
  幂等）。⇒ 每 token 的**首个合格事件**（(t,step) 字典序）决定
  其全部贡献。
- 定责（L566-580）：ahead（相对角 <30°，NaN=不
  成立）OR ((ml|nd(time_idx) OR **ego 后轴点 ∈ INTERSECTION 层**)
  AND NOT behind(>150°))。相对角 = ego 后轴 time_idx 位姿航向 vs
  **障碍物未来帧质心**（centroid@current_time_idx；heading 静态但
  不参与角度计算）。
- 速度约定：devkit 用 _states 速度场；本库从位姿前向差分派生
  （perfect-tracking 输入约定，与 NC 一致）。
- _ttc_time_idcs：首个有责事件的 time_idx（min 聚合）。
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
from gps.navsim.ego_area_nc import ego_polygons_corners, ego_area_axes  # noqa: E402
from gps.navsim.ttc import time_to_collision, _aggregate_first_hit  # noqa: E402

REAR_TO_CENTER = 1.461
STOPPED_SPEED_THRESHOLD_TTC = 5e-3  # devkit config（严格 <，NC 是 ≤5e-2）
FUTURE_TIME_IDCS = (0, 3, 6, 9)  # devkit future_time_idcs（10Hz 步）
T_EV = 32  # time_idx ∈ [0, 31]（num_poses=40，devkit range(40-9+1)；此前误按 41 多一步）


def test_aggregate_first_hit_empty_agent_dimension_returns_no_ttc():
    """An all-empty scene batch has no TTC violation."""
    B, N, A = 2, 3, 0
    contact = torch.empty((B, N, T_EV, 4, A), dtype=torch.bool)
    fault3 = torch.empty((B, N, T_EV, 4, A), dtype=torch.int8)
    speed_ok = torch.ones((B, N, T_EV), dtype=torch.bool)
    gate = torch.zeros((B, N, T_EV), dtype=torch.bool)
    s_init = torch.empty((B, A), dtype=torch.bool)

    score, first_t = _aggregate_first_hit(
        contact, fault3, speed_ok, gate, s_init,
        B, N, A, T_EV, torch.device("cpu"),
    )

    assert score.shape == (B, N)
    assert first_t.shape == (B, N)
    assert torch.equal(score, torch.ones((B, N)))
    assert torch.isinf(first_t).all()


def _resample(h, T=41, dt=0.1):
    n = len(h)
    t_src = np.arange(n) * 0.5
    out = np.zeros((T, 3))
    for i in range(T):
        t = i * dt
        if t >= (n - 1) * 0.5:
            v = (h[-1, :2] - h[-2, :2]) / 0.5
            out[i, :2] = h[-1, :2] + v * (t - (n - 1) * 0.5)
            out[i, 2] = h[-1, 2]
        else:
            j = min(int(t / 0.5), n - 2)
            u = (t - t_src[j]) / 0.5
            out[i, :2] = h[j, :2] + u * (h[j + 1, :2] - h[j, :2])
            out[i, 2] = h[j, 2] + u * (h[j + 1, 2] - h[j, 2])
    return out


def _corners(cx, cy, ang, hl, hw):
    c, s = np.cos(ang), np.sin(ang)
    return [(cx + hl * c - hw * s, cy + hl * s + hw * c),
            (cx - hl * c - hw * s, cy - hl * s + hw * c),
            (cx - hl * c + hw * s, cy - hl * s - hw * c),
            (cx + hl * c + hw * s, cy + hl * s - hw * c)]


def _ego_poly(traj_xyh, t):
    ang = traj_xyh[t, 2]
    cx = traj_xyh[t, 0] + REAR_TO_CENTER * np.cos(ang)
    cy = traj_xyh[t, 1] + REAR_TO_CENTER * np.sin(ang)
    return Polygon(_corners(cx, cy, ang, 2.588, 1.1485))


def _isect_mask_shapely(npz, pts_local):
    """(F,2) 点 → (F,) bool：INTERSECTION 面（poly_types==1）contains
    （shapely 严格 contains，边界 False——devkit is_in_layer 同语义）。"""
    pt = np.asarray(npz["poly_types"])
    verts = np.asarray(npz["poly_vertices"], dtype=np.float64)
    verts = verts - np.asarray(npz["grid_origin"], dtype=np.float64)  # 局部化（与 GPU geom 同约定）
    offs = np.asarray(npz["poly_offsets"], dtype=np.int64)
    rings = [verts[offs[i]:offs[i + 1]] for i in np.nonzero(pt == 1)[0]]
    out = np.zeros(len(pts_local), dtype=bool)
    polys = [Polygon(r) for r in rings if len(r) >= 3]
    if not polys:
        return out
    tree = shapely.STRtree(polys)
    pts = shapely.points(pts_local)
    hits = tree.query(pts, predicate="within")
    out[np.unique(hits[0])] = True
    return out


def _shapely_reference_ttc(scene, npzs, trajs, ml, nd):
    """fp64 shapely 重建 TTC：(score (B,N) ∈ {0,1}, first_t (B,N) float)。

    trajs: (B,N,T,3) fp64 全局后轴位姿；ml/nd: (B,N,T) bool（外部
    已锚定的 ego 区域输入，与 NC 参考同约定）。
    """
    B, N, T, _ = trajs.shape
    traj = trajs.detach().cpu().numpy().astype(np.float64)
    origin = scene.grid_origins.cpu().numpy().astype(np.float64)
    traj_l = traj.copy()
    traj_l[..., :2] -= origin[:, None, None, :]
    # 逐帧契约（2026-09-25 e2e 对拍后）：观测几何 = devkit 打分
    # 帧轴逐帧 box（2Hz GT 插值 10Hz），事件帧 = t+fut 精确帧
    # （旧版 5Hz 量化外推是 res=2 误读）
    boxes = scene.track_boxes.cpu().numpy().astype(np.float64).copy()
    boxes[..., :2] -= origin[:, None, None, :]         # (B,A,T,5)
    valid = scene.track_valid.cpu().numpy()            # (B,A,T)
    hl_all = boxes[:, :, 0, 3] / 2
    hw_all = boxes[:, :, 0, 4] / 2
    A = boxes.shape[1]

    # ego 速度（前向差分，末帧重复——states_from_poses 单源约定）
    diff = traj_l[:, :, 1:, :2] - traj_l[:, :, :-1, :2]
    ego_speed = np.concatenate(
        [np.linalg.norm(diff, axis=-1), np.linalg.norm(diff[:, :, -1:], axis=-1)],
        axis=2) / 0.1

    scores = np.ones((B, N), dtype=np.float64)
    first_ts = np.full((B, N), np.inf, dtype=np.float64)

    for b in range(B):
        # 障碍物多边形 per devkit 帧 f（逐帧插值 GT，无外推）
        obs_polys = []  # [f][a] = Polygon|None
        for f in range(T):
            row = []
            for a in range(A):
                if not valid[b, a, f]:
                    row.append(None); continue
                row.append(Polygon(_corners(boxes[b, a, f, 0], boxes[b, a, f, 1],
                                            boxes[b, a, f, 2],
                                            hl_all[b, a], hw_all[b, a])))
            obs_polys.append(row)

        # S_init（消耗种子）：评测路径（update_detections_tracks
        # L349）重置 _collided_track_ids = []——种子为空，t=0 帧
        # 接触按普通事件入循环（2026-09-25 e2e 对拍钉死；旧版按
        # closed-loop update() L209-219 预置为误读）
        s_init = np.zeros(A, dtype=bool)

        # INTERSECTION gate 点：后轴 (N,T,2)
        pts = traj_l[b, :, :, :2].reshape(-1, 2)
        isect_pt = _isect_mask_shapely(npzs[b], pts).reshape(N, T)

        for n in range(N):
            consumed = s_init.copy()
            for t in range(T_EV):
                if ego_speed[b, n, t] < STOPPED_SPEED_THRESHOLD_TTC:
                    continue  # devkit L550-552：跳过，不消耗
                speed = ego_speed[b, n, t]
                h = traj_l[b, n, t, 2]
                dxy = np.array([np.cos(h) * speed, np.sin(h) * speed])
                gate = bool(ml[b, n, t]) or bool(nd[b, n, t]) or bool(isect_pt[n, t])
                for fut in FUTURE_TIME_IDCS:
                    cti = t + fut                        # agent 帧 = 精确帧
                    # ego box 投影（平移不转向）
                    ep = _ego_poly(traj_l[b, n], t)
                    if fut > 0:
                        from shapely.affinity import translate
                        ep = translate(ep, dxy[0] * fut * 0.1, dxy[1] * fut * 0.1)
                    for a in range(A):
                        if consumed[a] or obs_polys[cti][a] is None:
                            continue
                        if not ep.intersects(obs_polys[cti][a]):
                            continue
                        # 定责（devkit L566-580）：相对角 = ego 后轴
                        # t 帧航向 vs 障碍物未来帧质心
                        cen = obs_polys[cti][a].centroid
                        vec = np.array([cen.x - traj_l[b, n, t, 0],
                                        cen.y - traj_l[b, n, t, 1]])
                        nrm = np.linalg.norm(vec)
                        dot = (np.cos(h) * vec[0] + np.sin(h) * vec[1]) / nrm if nrm > 0 else np.nan
                        ang = np.arccos(dot) if np.isfinite(dot) else np.nan
                        ahead = bool(ang < np.deg2rad(30)) if np.isfinite(ang) else False
                        behind = bool(ang > np.deg2rad(150)) if np.isfinite(ang) else False
                        if ahead or (gate and not behind):
                            scores[b, n] = min(scores[b, n], 0.0)
                            first_ts[b, n] = min(first_ts[b, n], t)
                        else:
                            consumed[a] = True  # 无责事件消耗 token
    return scores, first_ts


@pytest.mark.parametrize("scene_offset,n_scenes", [(0, 3), (3, 4)])
def test_parity_navsim_ttc(scene_offset, n_scenes):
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
    B, N, T = len(npzs), 3, 41
    scene = NavsimSceneBatch(npzs)
    traj = torch.tensor(np.stack(trajs), device="cuda")
    corners = ego_polygons_corners(traj)
    flat = corners.reshape(B, N * T * 4, 2)
    from gps.navsim.ego_areas import contains_grid_raster
    from gps.navsim.ego_area_nc import _multiple_lanes_mask
    corner_in = contains_grid_raster(flat, scene.grids, scene.grid_origins,
                                     scene.grid_res, scene.driv_geom).reshape(B, N, T, 4)
    nd = (corner_in.sum(-1) < 4)
    ml = torch.cat([
        _multiple_lanes_mask(fl.view(-1, N, T, 4, 2), scene.lane_geom)
        for fl in (flat - scene.grid_origins[:, None, :])])

    score_gpu, first_t_gpu = time_to_collision(
        traj, scene, nd, ml, scene_origin=scene.grid_origins)
    score_ref, first_t_ref = _shapely_reference_ttc(scene, npzs, traj, ml, nd)

    assert torch.equal(score_gpu.cpu(), torch.tensor(score_ref)), (
        f"TTC parity broken: score\n gpu={score_gpu.cpu().tolist()}\n"
        f" ref={score_ref.tolist()}")
    # first_t 一致（仅在 score==0 处有意义）
    viol = score_ref == 0
    if viol.any():
        fg = first_t_gpu.cpu().numpy()
        assert np.array_equal(fg[viol], first_t_ref[viol]), (
            f"ttc_time_idcs 不一致\ngpu={fg[viol].tolist()}\nref={first_t_ref[viol].tolist()}")
