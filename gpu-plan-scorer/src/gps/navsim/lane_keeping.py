"""NAVSIM lane_keeping——GPU batch 实现。

devkit 语义锚（pdm_scorer.py `_calculate_lane_keeping` L615-643）：

- ego **box 中心点**（后轴 + 1.461·航向）到 centerline 折线的
  shapely 距离 > 0.5 m（lane_keeping_deviation_limit）计 exceed；
- **INTERSECTION 内的帧透明跳过**——计数器既不加也不重置
  （`continue`），exceed 段被交口帧分隔仍连续累计；
- 连续计数 ≥ ceil(2.0s / 0.1s) = 20（lane_keeping_horizon_window）
  → 0 分；否则 1 分。二值。
- 逐帧扫描 [0, 40]（num_poses+1 = 41 帧全量）。
"""
import math

import torch

from gps.navsim.ego_areas import contains_points_any
from gps.navsim.ttc import REAR_TO_CENTER

LATERAL_DEVIATION_LIMIT = 0.5   # devkit config
LANE_KEEPING_HORIZON_S = 2.0    # devkit config
FRAME_INTERVAL = 0.1


def centerline_distance_batch(points: torch.Tensor, centerline: torch.Tensor,
                              cl_valid: torch.Tensor) -> torch.Tensor:
    """(B,P,2) 点 → (B,P) 到 centerline 折线（(B,M,2) + 有效掩码）的
    最小点-线段距离（shapely distance 等价：端点截断 t∈[0,1]）。"""
    B, P, _ = points.shape
    M = centerline.shape[1]
    a = centerline[:, :-1]                       # (B,S,2)
    b = centerline[:, 1:]                        # (B,S,2)
    S = a.shape[1]
    seg_valid = cl_valid[:, :-1] & cl_valid[:, 1:]  # (B,S)
    dmin = torch.full((B, P), float('inf'), device=points.device,
                      dtype=points.dtype)
    CH = 128
    for s0 in range(0, S, CH):
        s1 = min(s0 + CH, S)
        ab = b[:, s0:s1] - a[:, s0:s1]                     # (B,s,2)
        ap = points.unsqueeze(2) - a[:, s0:s1].unsqueeze(1)  # (B,P,s,2)
        ab2 = (ab * ab).sum(-1).clamp_min(1e-24)           # (B,s)
        t = ((ap * ab.unsqueeze(1)).sum(-1) / ab2.unsqueeze(1)).clamp(0.0, 1.0)
        d2 = ((ap - t.unsqueeze(-1) * ab.unsqueeze(1)) ** 2).sum(-1)  # (B,P,s)
        d2 = d2.masked_fill(~seg_valid[:, s0:s1].unsqueeze(1), float('inf'))
        dmin = torch.minimum(dmin, d2.amin(dim=2))
    return dmin.clamp_max(float('inf')).sqrt()  # 出口一次 sqrt


def lane_keeping_score(traj: torch.Tensor, scene,
                       isect_center: torch.Tensor = None) -> torch.Tensor:
    """lane_keeping 打分：(B,N) float32 ∈ {0,1}。

    traj: (B,N,T,3) fp64 **全局**后轴位姿（内部局部化）；isect_center:
    (B,N,T) bool 可选——box 中心点 ∈ INTERSECTION（缺省内部计算）。
    """
    B, N, T, _ = traj.shape
    device = traj.device
    traj = traj.clone()
    traj[..., :2] = traj[..., :2] - scene.grid_origins[:, None, None, :]
    traj = traj.float()
    _mag = traj[..., :2].abs().amax().item()
    assert _mag < 1e4, f'lane_keeping 输入应为局部坐标（|xy| max={_mag}）'

    h = traj[..., 2]
    centers = traj[..., :2] + REAR_TO_CENTER * torch.stack(
        [torch.cos(h), torch.sin(h)], dim=-1)               # (B,N,T,2)

    if isect_center is None:
        pts_scene = torch.arange(B, device=device).repeat_interleave(N * T)
        isect_center = contains_points_any(
            centers.reshape(-1, 2), pts_scene, scene.isect_geom
        ).reshape(B, N, T)

    cl_local = scene.centerline - scene.grid_origins[:, None, :]  # 双局部一致
    if device.type == 'cuda':
        try:
            from gps.navsim.triton_cl import triton_cl_dist
            dist = triton_cl_dist(
                centers.reshape(B, N * T, 2).contiguous().float(),
                cl_local.contiguous().float(), scene.cl_valid.contiguous()
            )
        except Exception as e:
            from gps.navsim._fallback import fallback_log
            fallback_log('lane-keeping-dist', e)
            dist = centerline_distance_batch(
                centers.reshape(B, N * T, 2), cl_local, scene.cl_valid)
    else:
        dist = centerline_distance_batch(
            centers.reshape(B, N * T, 2), cl_local, scene.cl_valid)
    dist = dist.reshape(B, N, T)                             # (B,N,T)
    exceed = dist > LATERAL_DEVIATION_LIMIT  # 注：dist 已 sqrt

    steps_required = int(math.ceil(LANE_KEEPING_HORIZON_S / FRAME_INTERVAL))
    consec = torch.zeros(B, N, device=device)
    fail = torch.zeros(B, N, dtype=torch.bool, device=device)
    for t in range(T):
        ex = exceed[:, :, t]
        isc = isect_center[:, :, t]
        inc = ex & ~isc
        reset = (~ex) & ~isc
        consec = torch.where(inc, consec + 1,
                             torch.where(reset, torch.zeros_like(consec), consec))
        fail |= consec >= steps_required
    return (~fail).float()
