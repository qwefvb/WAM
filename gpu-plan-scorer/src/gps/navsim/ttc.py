"""NAVSIM TTC（time_to_collision）——GPU batch 实现。

devkit 语义锚与逐行依据见 tests/test_parity_navsim_ttc.py 模块
docstring（pdm_scorer.py `_calculate_ttc` L492-580 +
pdm_observation.py 帧映射/消耗规则）。要点（2026-09-25 e2e 对拍
后逐帧化——旧版"5Hz 量化外推"是 closed-loop res=2 的误读，评测
路径（metric cache）的 observation 为 res=1 逐帧精确）：

- 事件 = (time_idx t ∈ [0,32), future step s ∈ {0,3,6,9} 整数帧
  （10Hz）；ego box 沿航向×速度平移 s·0.1s，与观测**第 t+s 帧**
  的障碍物 box（逐帧插值 GT，无外推）求交（接触=相交）。
- 架构（2026-09-25 拆分）：triton mask kernel 出三态接触掩码
  （0=miss/1=contact/2=near）+ fault 三态 → **fp64 事件重判**
  （贴边带双向修正，_sat.contact_rejudge_fp64_events）→ torch
  first-hit 聚合。融合状态机无法在消费前修正，故拆。
- 合格事件 = 接触 ∧ ego 速度(t) ≥ 5e-3（严格）∧ token ∉ 消耗集。
  评测路径消耗种子为空（update_detections_tracks L349 重置
  _collided_track_ids；closed-loop update() L209-219 才预置 t=0
  接触集——两路径不同，勿混）。
- 每 token 首个合格事件定责：ahead（dot > cos30）OR
  ((ml|nd|isect)(t) ∧ NOT behind(dot < cos150))——有责 → 分数 0 +
  记录 t；无责 → 消耗 token。分数二值 (B,N)。
- 角度约定（get_agent_relative_angle）：相对角 = ego 后轴 t 帧航向
  vs 障碍物**事件帧质心**的位置向量（仅位置，track heading 不参与）；
  nrm=0 → dot=0（⟺90°，ahead/behind 均 False，与 devkit NaN
  等价）。
"""
import numpy as np
import torch

from gps.navsim.ego_area_nc import ego_polygons_corners
from gps.navsim.ego_areas import contains_points_any
from gps.navsim._sat import ego_frame

REAR_TO_CENTER = 1.461
STOPPED_SPEED_THRESHOLD_TTC = 5e-3  # devkit config（严格 <）
FUTURE_TIME_IDCS = (0, 3, 6, 9)     # devkit future_time_idcs（10Hz 整数帧）
# Compatibility fallback for old 41-frame context dumps. Standard exports
# contain 51 track frames and evaluate all 41 proposal time indices.
T_EV = 32
COS30 = float(np.cos(np.deg2rad(30.0)))
COS150 = float(np.cos(np.deg2rad(150.0)))


def ego_speeds_fd(traj: torch.Tensor, frame_interval: float = 0.1) -> torch.Tensor:
    """(B,N,T,3) → (B,N,T) 前向差分速度（末帧重复）——与
    states_from_poses 同一单源约定（devkit 读 _states 速度场，
    e2e 的 fd 重填即此约定，勿再改向）。"""
    diff = traj[:, :, 1:, :2] - traj[:, :, :-1, :2]
    return torch.cat([diff.norm(dim=-1), diff[:, :, -1:].norm(dim=-1)], dim=2) / frame_interval


def time_to_collision(traj: torch.Tensor, scene, ego_area_nd: torch.Tensor,
                      ego_area_ml: torch.Tensor,
                      scene_origin: torch.Tensor = None):
    """TTC 打分：(score (B,N) float32 ∈ {0,1}, first_t (B,N) float32)。

    traj: (B,N,T,3) fp64 **全局**后轴位姿（scene_origin 给出时内部
    局部化）；ego_area_nd/ml: (B,N,T) bool（已锚定的 ego 区域输入）。
    first_t = 首个有责事件的 time_idx（无违约 = +inf）。
    """
    B, N, T, _ = traj.shape
    A = scene.track_boxes.shape[1]
    track_t = scene.track_boxes.shape[2]
    max_future = max(FUTURE_TIME_IDCS)
    if track_t <= max_future:
        raise ValueError(
            f"TTC context has only {track_t} track frames; need at least "
            f"{max_future + 1} frames for future offsets {FUTURE_TIME_IDCS}"
        )
    # The CPU scorer loops over every proposal frame. A legacy 41-frame
    # context can only support the first 32 events; current exports have 51
    # frames and therefore use all 41 proposal time indices.
    t_ev = min(T, track_t - max_future)
    device = traj.device

    # 局部化（fp64 先行）→ fp32 快路径；fp64 留真源（重判）
    if scene_origin is not None:
        traj = traj.clone()
        traj[..., :2] = traj[..., :2] - scene_origin[:, None, None, :]
        boxes64 = scene.track_boxes.clone()
        boxes64[..., :2] = boxes64[..., :2] - scene_origin[:, None, None, :]
    else:
        boxes64 = scene.track_boxes
    traj64 = traj
    traj = traj.float()
    _mag = traj[..., :2].abs().amax().item()
    assert _mag < 1e4, f'TTC 输入应为局部坐标（|xy| max={_mag}）'

    corners = ego_polygons_corners(traj)            # (B,N,T,4,2)
    center, e0, e1, h0, h1 = ego_frame(corners)
    rear = traj[..., :2]                             # (B,N,T,2)
    speeds = ego_speeds_fd(traj)                     # (B,N,T)
    speed_ok = speeds >= STOPPED_SPEED_THRESHOLD_TTC

    boxes = boxes64.float()                          # (B,A,T,5) 逐帧
    valid = scene.track_valid.bool()                 # (B,A,T)

    # INTERSECTION gate：后轴点 ∈ 交口面（devkit is_in_layer 语义）
    pts_scene = torch.arange(B, device=device).repeat_interleave(N * T)
    isect = contains_points_any(rear.reshape(-1, 2), pts_scene,
                                scene.isect_geom).reshape(B, N, T)
    gate = ego_area_ml | ego_area_nd | isect        # (B,N,T)

    # 消耗种子：评测路径为空（update_detections_tracks L349 重置
    # _collided_track_ids；closed-loop update() L209-219 才预置 t=0
    # 接触集——两路径不同，勿混）。保留输入槽供 closed-loop 复用。
    s_init = torch.zeros(B, A, dtype=torch.bool, device=device)

    if device.type == 'cuda':
        try:
            from gps.navsim.triton_ttc import triton_ttc_masks
            from gps.navsim._sat import contact_rejudge_fp64_events
            axes = torch.stack([e0[..., 0], e0[..., 1], e1[..., 0], e1[..., 1]], dim=-1).contiguous()
            h2 = torch.stack([h0[..., 0], h1[..., 0]], dim=-1).contiguous()
            mask, fault3 = triton_ttc_masks(
                corners.contiguous(), center.contiguous(), rear.contiguous(),
                axes, h2, speeds.contiguous(), boxes.contiguous(),
                valid.contiguous(), t_ev=t_ev)
            contact = contact_rejudge_fp64_events(traj64, boxes64, mask)
            return _aggregate_first_hit(contact, fault3, speed_ok, gate,
                                        s_init, B, N, A, t_ev, device)
        except Exception as e:
            from gps.navsim._fallback import fallback_log
            fallback_log('TTC', e)

    # CPU/回退链：fp64 直算接触（慢路径以正确性优先，无需重判）
    contact, fault3 = _events_fp64(traj64, boxes64, valid, B, N, T, A, device)
    return _aggregate_first_hit(contact[:, :, :t_ev], fault3[:, :, :t_ev],
                                speed_ok, gate, s_init, B, N, A, t_ev, device)


def _aggregate_first_hit(contact, fault3, speed_ok, gate, s_init,
                         B, N, A, T_EV, device):
    """first-hit 状态机聚合（torch）：contact (B,N,T_EV,4,A) bool、
    fault3 (B,N,T_EV,4,A) int8 三态（0=behind/1=mid/2=ahead）。

    合格 = 接触 ∧ speed_ok(t) ∧ ¬sin_；每 token 首个合格事件定责
    ahead|(gate∧¬behind)；无责消耗、有责计 0。
    """
    # Empty track slots are valid for scenes with no tracked objects.  There
    # can be no TTC violation in that case, so return the neutral score and an
    # infinite first-hit time instead of reducing over dim 2 of an empty
    # [B, N, A] tensor below.
    if A == 0:
        return (
            torch.ones((B, N), device=device, dtype=torch.float32),
            torch.full((B, N), float("inf"), device=device, dtype=torch.float32),
        )

    gate_t = gate[:, :, :T_EV]                          # (B,N,T_EV)
    sok = speed_ok[:, :, :T_EV]                         # (B,N,T_EV)
    E = T_EV * 4
    C = contact.reshape(B, N, E, A)
    FV = fault3.reshape(B, N, E, A)
    # 事件行 (t,si) 的 t = e//4 → gate/sok 广播
    gt = gate_t.reshape(B, N, T_EV, 1).expand(-1, -1, -1, 4).reshape(B, N, E)
    sk = sok.reshape(B, N, T_EV, 1).expand(-1, -1, -1, 4).reshape(B, N, E)
    Q = C & sk.unsqueeze(-1) & ~s_init[:, None, None, :]
    at_fault = (FV == 2) | (gt.unsqueeze(-1) & (FV != 0))  # ahead | (gate&~behind)

    # 首个合格事件：argmax 首个 True（全 False 时 0，由 has 门控）
    # ——替代 where+amin 的 int16 广播物化（68MB 临时量）
    first_e = Q.to(torch.uint8).argmax(dim=2).to(torch.long)  # (B,N,A)
    has = Q.any(dim=2)                                  # (B,N,A)
    b_idx, n_idx, a_idx = torch.meshgrid(
        torch.arange(B, device=device),
        torch.arange(N, device=device),
        torch.arange(A, device=device), indexing='ij')
    fault_first = at_fault[b_idx, n_idx, first_e.clamp(max=E - 1), a_idx]
    boomed = has & fault_first                          # (B,N,A) 首事件有责
    score = torch.where(boomed.any(dim=2),
                        torch.zeros(B, N, device=device),
                        torch.ones(B, N, device=device))
    t_of_e = (first_e // 4).to(torch.float32)
    first_t = torch.where(boomed, t_of_e,
                          torch.full_like(t_of_e, float('inf'))).amin(dim=2)
    return score, first_t


def _events_fp64(traj64, boxes64, valid, B, N, T, A, device):
    """回退事件体（fp64 直算，正确性优先）：→ (contact (B,N,T,4,A)
    bool, fault3 (B,N,T,4,A) int8)。语义与 triton mask kernel 一致。"""
    from gps.navsim._sat import contact_rejudge_fp64_events
    # 候选 mask 用宽松预筛（全 True）→ 重判即为判定（fp64 exact）
    mask = torch.ones(B, N, T, 4, A, dtype=torch.int8, device=device)
    contact = contact_rejudge_fp64_events(traj64, boxes64, mask)
    diff = traj64[:, :, 1:, :2] - traj64[:, :, :-1, :2]
    spd = torch.cat([diff.norm(dim=-1), diff[:, :, -1:].norm(dim=-1)], dim=2) / 0.1
    fault3 = torch.zeros(B, N, T, 4, A, dtype=torch.int8, device=device)
    rear = traj64[..., :2]
    track_t = boxes64.shape[2]
    for si, fut in enumerate(FUTURE_TIME_IDCS):
        f_idx = (torch.arange(T, device=device) + fut).clamp(max=track_t - 1)
        agent_c = boxes64[:, :, f_idx, :2].permute(0, 2, 1, 3)[:, None]  # (B,1,T,A,2)
        vgx = agent_c[..., 0] - rear[:, :, :, None, 0]
        vgy = agent_c[..., 1] - rear[:, :, :, None, 1]
        h = traj64[..., 2]
        e0x, e0y = torch.cos(h), torch.sin(h)
        nrm2 = vgx * vgx + vgy * vgy
        dot = torch.where(nrm2 > 0,
                          (e0x[:, :, :, None] * vgx + e0y[:, :, :, None] * vgy)
                          / torch.sqrt(torch.clamp(nrm2, min=1e-24)),
                          torch.zeros_like(nrm2))
        fault3[:, :, :, si, :] = torch.where(
            dot > COS30, 2, torch.where(dot < COS150, 0, 1)).to(torch.int8)
    return contact, fault3
