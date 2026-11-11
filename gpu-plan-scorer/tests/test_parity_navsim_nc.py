"""NAVSIM NC（无责任碰撞）parity 测试：GPU kernel vs shapely 参考。

参考实现按 devkit 语义逐式重建（fp64 shapely OBB intersects +
解析 behind/front 判定），与 torch GPU 路径 |Δ|=0（分数为三值
{0, 0.5, 1}，整型语义，宪法 §1.2）。

参考实现语义（与 no_at_fault_collision 对齐）：
- 候选 OBB：后轴位姿 → 4 角点（REAR_TO_CENTER 前移 + 半长宽）；
  agent OBB：**逐帧** box（devkit 打分帧轴 2Hz GT 插值 10Hz，
  旧帧0+vel0 外推已废）；
- colliding：ego OBB intersects agent OBB（接触=碰撞，fp64）；
- 定责：devkit `get_collision_type` **函数本体**（duck-typing shim
  喂 tracked_object 字段）——elif 链 stopped_ego → stopped_track →
  behind(ACTIVE_REAR，无责短路) → 前杠(ACTIVE_FRONT) → lateral；
- 门控（pdm_scorer L412-418）：{ACTIVE_FRONT, STOPPED_TRACK} 或
  (ml|nd ∧ ACTIVE_LATERAL) 有责；有责分层：tracked_object_type ∈
  AGENT_TYPES（{0,1,2,7}）→ 0.0、否则 0.5；**无责恒 1.0**；
  首碰帧定责，多 agent 取 min。

ml/nd 输入取 GPU 路径结果（其 parity 由 test_parity_navsim_ml.py
单独锚定），本测试锚定 NC 几何分类与聚合。
"""
import sys
import pickle
import lzma
from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon, LineString
from shapely import intersects as shp_intersects

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gps.navsim.pdm_scorer import NavsimSceneBatch, score_pdm_v1  # noqa: E402
from gps.navsim.ego_area_nc import (  # noqa: E402
    no_at_fault_collision, ego_polygons_corners, ego_area_axes,
    REAR_TO_CENTER, STOPPED_SPEED_THRESHOLD, _first_hit_scores,
)

CACHE_ROOT = Path("/mnt/data/navsim/exp/metric_cache")
TENSOR_ROOT = Path("/mnt/data/navsim/exp/navsim-mini-tensors")
N_SCENES = 8
N_CANDS = 3


def test_first_hit_scores_empty_agent_dimension_returns_no_collision():
    """An all-empty scene batch should score every candidate as NC=1."""
    B, N, T = 2, 3, 41
    colliding = torch.empty((B, N, T, 0), dtype=torch.bool)
    at_fault = torch.empty((B, N, T, 0), dtype=torch.bool)
    is_agent = torch.empty((B, 0), dtype=torch.bool)

    scores = _first_hit_scores(colliding, at_fault, is_agent)

    assert scores.shape == (B, N)
    assert scores.dtype == torch.float32
    assert torch.equal(scores, torch.ones((B, N)))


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


# ---- devkit 定责函数本体锚（G3 修复） ----
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import (
    get_collision_type as _devkit_collision_type)
from nuplan.planning.metrics.utils.collision_utils import CollisionType as _CollisionType
from nuplan.common.actor_state.tracked_objects_types import (
    AGENT_TYPES as _AGENT_TYPES)
_AGENT_TYPE_IDS = frozenset(int(m.value) for m in _AGENT_TYPES)  # {0,1,2,7}


class _VecShim:
    def __init__(self, sp):
        self._sp = float(sp)

    def magnitude(self):
        return self._sp


class _TrackShim:
    """get_collision_type/is_track_stopped 消费字段的 duck-typing shim。"""

    def __init__(self, heading, speed, ttype):
        self.box = type('_B', (), {'center': type('_C', (), {'heading': float(heading)})()})()
        self.velocity = _VecShim(speed)
        self.tracked_object_type = int(ttype)


def _corners(cx, cy, ang, hl, hw):
    c, s = np.cos(ang), np.sin(ang)
    return [(cx + hl * c - hw * s, cy + hl * s + hw * c),
            (cx - hl * c - hw * s, cy - hl * s + hw * c),
            (cx - hl * c + hw * s, cy - hl * s - hw * c),
            (cx + hl * c + hw * s, cy + hl * s - hw * c)]


def _shapely_reference(scene, trajs, ml, nd):
    """fp64 shapely 重建 NC 分数：(B,N) ∈ {0, 0.5, 1}（逐帧观测）。

    trajs: (B,N,T,3) torch fp64 全局后轴位姿。逐帧契约（2026-09-25
    e2e 对拍后）：agent 几何 = devkit 打分帧轴逐帧 box（2Hz GT 插值
    10Hz），不再外推。QUIRK 照抄 devkit：is_track_stopped 用
    unique_objects 首见帧速度。
    """
    B, N, T, _ = trajs.shape
    traj = trajs.detach().cpu().numpy().astype(np.float64)
    origin = scene.grid_origins.cpu().numpy().astype(np.float64)
    # 局部化（与 GPU 路径一致；fp64 下无损）
    traj_l = traj.copy()
    traj_l[..., :2] -= origin[:, None, None, :]
    boxes = scene.track_boxes.cpu().numpy().astype(np.float64).copy()
    boxes[..., :2] -= origin[:, None, None, :]        # (B,A,T,5) 逐帧
    vel = scene.track_vel.cpu().numpy().astype(np.float64)  # (B,A,T,2)
    valid = scene.track_valid.cpu().numpy()                 # (B,A,T)
    _agt_ids = __import__("gps.navsim.ego_area_nc", fromlist=["AGENT_TYPE_IDS"]).AGENT_TYPE_IDS
    is_agent = torch.isin(scene.track_types,
                          torch.tensor(list(_agt_ids), device=scene.track_types.device)).cpu().numpy()
    hl_all = boxes[:, :, 0, 3] / 2                    # 尺寸逐帧不变
    hw_all = boxes[:, :, 0, 4] / 2
    A = boxes.shape[1]

    # 首见帧速度（QUIRK：is_track_stopped 消费 unique_objects 首见帧）
    types_np = torch.as_tensor(scene.track_types).cpu().numpy()  # (B,A)
    first_idx = valid.argmax(axis=2)                  # (B,A) 首个 True 帧
    b_ix = np.arange(B)[:, None]
    first_speed = np.hypot(vel[b_ix, np.arange(A)[None, :], first_idx, 0],
                           vel[b_ix, np.arange(A)[None, :], first_idx, 1])

    # ego 速度（前向差分，末帧重复——与 states_from_poses 单源约定）
    diff = traj_l[:, :, 1:, :2] - traj_l[:, :, :-1, :2]
    ego_speed = np.concatenate(
        [np.linalg.norm(diff, axis=-1), np.linalg.norm(diff[:, :, -1:], axis=-1)],
        axis=2) / 0.1

    scores_ref = np.ones((B, N), dtype=np.float64)
    for b in range(B):
        agent_polys = []   # (T,A) shapely 或 None
        agent_info = []    # (T,A) (cx, cy, ang, hl, hw)
        for t in range(T):
            row_p, row_i = [], []
            for a in range(A):
                if not valid[b, a, t]:
                    row_p.append(None); row_i.append(None); continue
                cx, cy = boxes[b, a, t, 0], boxes[b, a, t, 1]
                ang = boxes[b, a, t, 2]
                poly = Polygon(_corners(cx, cy, ang, hl_all[b, a], hw_all[b, a]))
                row_p.append(poly)
                row_i.append((cx, cy, ang, hl_all[b, a], hw_all[b, a]))
            agent_polys.append(row_p)
            agent_info.append(row_i)
        for n in range(N):
            cand_scores = []
            for a in range(A):
                if not valid[b, a].any():
                    continue
                score = 1.0
                first_t = None
                for t in range(T):
                    if agent_polys[t][a] is None:
                        continue
                    ego_ang = traj_l[b, n, t, 2]
                    ego_cx = traj_l[b, n, t, 0] + REAR_TO_CENTER * np.cos(ego_ang)
                    ego_cy = traj_l[b, n, t, 1] + REAR_TO_CENTER * np.sin(ego_ang)
                    ego_poly = Polygon(_corners(
                        ego_cx, ego_cy, ego_ang,
                        2.588, 1.1485))
                    if not shp_intersects(ego_poly, agent_polys[t][a]):
                        continue
                    if first_t is None:
                        first_t = t
                if first_t is not None:
                    # devkit 语义（pdm_scorer.py L383-418）：定责只在
                    # 首碰帧；无责首碰把 token 加入 collided_track_ids
                    # （消耗），后续帧跳过。有责：动态 agent 0.0、静态 0.5。
                    t = first_t
                    ego_ang = traj_l[b, n, t, 2]
                    rx, ry = traj_l[b, n, t, 0], traj_l[b, n, t, 1]
                    ego_cx = rx + REAR_TO_CENTER * np.cos(ego_ang)
                    ego_cy = ry + REAR_TO_CENTER * np.sin(ego_ang)
                    ego_poly = Polygon(_corners(ego_cx, ego_cy, ego_ang, 2.588, 1.1485))
                    cx, cy, ang, hl, hw = agent_info[t][a]
                    apoly = agent_polys[t][a]
                    # 定责 = devkit get_collision_type **函数本体**
                    # （双锚，2026-09-25 收官评审 G3：旧参照是实现
                    # 公式的镜像，链序误读曾穿过全部测试层）。tracked
                    # object 用 duck-typing shim 喂其真实消费字段。
                    state_row = np.zeros(11, dtype=np.float64)
                    state_row[0], state_row[1], state_row[2] = rx, ry, ego_ang
                    sp_ = ego_speed[b, n, t]
                    state_row[3] = np.cos(ego_ang) * sp_
                    state_row[4] = np.sin(ego_ang) * sp_
                    to_shim = _TrackShim(ang, first_speed[b, a], float(types_np[b, a]))
                    ctype = _devkit_collision_type(state_row, ego_poly, to_shim, apoly)
                    ml_nd = bool(ml[b, n, t].item() or nd[b, n, t].item())
                    at_fault = (ctype in (_CollisionType.ACTIVE_FRONT_COLLISION,
                                          _CollisionType.STOPPED_TRACK_COLLISION)
                                or (ml_nd and ctype == _CollisionType.ACTIVE_LATERAL_COLLISION))
                    if at_fault:
                        score = 0.0 if int(types_np[b, a]) in _AGENT_TYPE_IDS else 0.5
                cand_scores.append(score)
            if cand_scores:
                scores_ref[b, n] = min(cand_scores)
    return torch.tensor(scores_ref, device=trajs.device)  # 跟随 torch 输入设备


@pytest.mark.parametrize("scene_offset", [0, 8])
def test_parity_navsim_nc(scene_offset):
    paths = sorted(CACHE_ROOT.rglob("*/metric_cache.pkl"))[scene_offset:scene_offset + N_SCENES]
    npzs, trajs = [], []
    for cp in paths:
        cache = pickle.loads(lzma.decompress(cp.read_bytes()))
        ego0 = cache.ego_state.rear_axle
        h_local = np.asarray(cache.human_trajectory.poses, dtype=np.float64)
        if len(h_local) != 8:
            trajs.append(np.zeros((N_CANDS, 41, 3)))
            npzs.append(dict(np.load(TENSOR_ROOT / f"{cp.parent.name}.npz", allow_pickle=True)))
            continue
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
        trajs.append(np.stack(cands[:N_CANDS]))
        npzs.append(dict(np.load(TENSOR_ROOT / f"{cp.parent.name}.npz", allow_pickle=True)))
    B, N, T = len(npzs), N_CANDS, 41
    scene = NavsimSceneBatch(npzs)
    traj_gpu = torch.tensor(np.stack(trajs)).to("cuda")

    nd, ml = None, None
    from gps.navsim.ego_areas import contains_grid_raster
    corners = ego_polygons_corners(traj_gpu)
    flat = corners.reshape(B, N * T * 4, 2)
    corner_in = contains_grid_raster(flat, scene.grids, scene.grid_origins,
                                     scene.grid_res, scene.driv_geom).reshape(B, N, T, 4)
    nd_gpu = (corner_in.sum(-1) < 4)
    from gps.navsim.ego_area_nc import _multiple_lanes_mask
    fl = (flat - scene.grid_origins[:, None, :])
    ml_gpu = torch.cat([
        _multiple_lanes_mask(fl[b0:b0 + 32].view(-1, N, T, 4, 2), scene.lane_geom)
        for b0 in range(0, B, 32)])
    nd, ml = nd_gpu, ml_gpu

    nc_gpu = no_at_fault_collision(traj_gpu, scene.track_boxes, scene.track_vel,
                                   scene.track_valid, scene.track_types, nd, ml,
                                   scene_origin=scene.grid_origins)
    nc_ref = _shapely_reference(scene, traj_gpu, ml, nd)
    assert torch.equal(nc_gpu, nc_ref), (
        f"NC parity broken: {(nc_gpu != nc_ref).sum().item()} mismatches\n"
        f"gpu={nc_gpu.cpu().tolist()}\nref={nc_ref.cpu().tolist()}")


@pytest.mark.parametrize("scene_offset", [0])
def test_parity_navsim_nc_cpu_fallback(scene_offset):
    """CPU 回退路径：traj 不在 CUDA → 走 torch 链（Triton 跳过），
    参考实现同 fp64——两链等价性在 CPU 侧独立锚定。"""
    import test_parity_navsim_nc as tmod
    paths = sorted(CACHE_ROOT.rglob("*/metric_cache.pkl"))[scene_offset:scene_offset + 2]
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
        trajs.append(np.stack(cands[:N_CANDS]))
        npzs.append(dict(np.load(TENSOR_ROOT / f"{cp.parent.name}.npz", allow_pickle=True)))
    B, N, T = len(npzs), N_CANDS, 41
    scene = NavsimSceneBatch(npzs, device="cpu")
    traj_cpu = torch.tensor(np.stack(trajs))
    from gps.navsim.ego_areas import contains_grid_raster
    from gps.navsim.ego_area_nc import _multiple_lanes_mask
    corners = ego_polygons_corners(traj_cpu)
    flat = corners.reshape(B, N * T * 4, 2)
    corner_in = contains_grid_raster(flat, scene.grids, scene.grid_origins,
                                     scene.grid_res, scene.driv_geom).reshape(B, N, T, 4)
    nd = (corner_in.sum(-1) < 4)
    ml = torch.cat([
        _multiple_lanes_mask(fl.view(-1, N, T, 4, 2), scene.lane_geom)
        for fl in (flat - scene.grid_origins[:, None, :])])
    nc_gpu_formula = no_at_fault_collision(traj_cpu, scene.track_boxes, scene.track_vel,
                                           scene.track_valid, scene.track_types, nd, ml,
                                           scene_origin=scene.grid_origins)
    nc_ref = _shapely_reference(scene, traj_cpu, ml, nd)
    assert torch.equal(nc_gpu_formula, nc_ref)


def test_degenerate_scene_no_lanes():
    """退化场景：无 lane 面但 drivable 面存在——ml 恒 False、NC 不崩。"""
    G = 64
    verts = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=np.float64)
    npz = {
        "poly_vertices": verts,
        "poly_offsets": np.array([0, 4], dtype=np.int64),
        "poly_bbox": np.array([[0, 0, 20, 20]], dtype=np.float64),
        "poly_types": np.array([16], dtype=np.int8),  # 仅 DRIVABLE_AREA，无 lane
        "grid": np.ones((G, G), dtype=np.uint8),  # 1=inside（测试点在真面内）
        "grid_origin": np.array([10.0, 10.0]),
        "grid_res": np.array(0.5),
        "centerline": np.linspace([0, 0], [10, 0], 50, dtype=np.float64),
        "cum_arclen": np.linspace(0, 10, 50, dtype=np.float64),
        # 逐帧契约（41 帧 devkit 打分帧轴）：远离场景的静止车辆
        "track_boxes": np.tile(np.array([[[50, 50, 0.0, 4.0, 2.0]]], dtype=np.float64), (41, 1, 1)),
        "track_vel": np.zeros((41, 1, 2), dtype=np.float64),
        "track_valid": np.ones((41, 1), dtype=bool),
        "track_types": np.array([0], dtype=np.int8),
        # v2 字段（DDC/TLC/comfort 契约）
        "poly_route": np.array([False]),
        "tl_verts": np.zeros((0, 2)),
        "tl_offsets": np.array([0], dtype=np.int64),
        "tl_frames": np.zeros(0, dtype=np.int16),
        "history_states": np.zeros((0, 11)),
    }
    scene = NavsimSceneBatch([npz])
    T = 41
    traj = torch.zeros(1, 2, T, 3, dtype=torch.float64, device="cuda")
    traj[..., 0] = 5.0
    traj[..., 1] = 10.0
    nd, ml = ego_area_axes(traj, scene.grids, scene.grid_origins, scene.grid_res,
                           scene.driv_geom, scene.lane_geom)
    assert not ml.any(), "无 lane 面时 multiple_lanes 应恒 False"
    assert not nd.any(), "ego 静止于 drivable 内，non_drivable 应恒 False"
    out = score_pdm_v1(traj, scene)
    assert torch.all(out["nc"] == 1.0), "无碰撞时 NC 应为 1"
    assert torch.all(out["dac"] == 1.0), "drivable 内 DAC 应为 1"
