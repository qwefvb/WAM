"""NAVSIM PDM score 子项（v1）——GPU batch 算子。

子项分别验收（docs/benchmarks.md §3.3）：progress → NC → DAC →
TTC → comfort → 聚合器。与 devkit 的口径差：perfect tracking——
agent 轨迹直接插值消费，不经 PDMSimulator 重演；parity 对比时
devkit 侧同样跳过模拟器。

语义锚点（pdm_scorer.py，2026-09-10 逐行核对）：
- 自车输入一律后轴位姿，kernel 内换算几何中心（rear_axle_to_center
  = 1.461 m，Pacifica，与 nuPlan 侧同值）；
- progress = centerline 弧长投影：end − start，clip ≥ 0（起点为
  场景初始位姿，同一场景所有候选共享）；
- 归一化在聚合层：分母 = max(raw × 乘性门控)；norm ≤ 5 m 全置 1。
"""

import torch


PACIFICA_REAR_TO_CENTER = 1.461
PROGRESS_DISTANCE_THRESHOLD = 5.0  # [m] devkit PDMScorerConfig 默认


def centerline_project(
    points: torch.Tensor, centerline: torch.Tensor, cum_arclen: torch.Tensor
) -> torch.Tensor:
    """点到折线的 shapely `LineString.project` 语义（弧长投影，
    投影点 clamp 到折线端部）。

    points: (P,2)；centerline: (M,2)；cum_arclen: (M,) 前缀弧长。
    返回 (P,) 投影弧长。复杂度 O(P×M)，M≈2k 时 4k 提案 ≈ 8M 元素。
    """
    a = centerline[:-1]  # (M-1,2) 段起点
    d = centerline[1:] - a  # (M-1,2) 段向量
    seg_len2 = (d * d).sum(dim=-1)  # (M-1,)
    # 点到各段投影参数 t（除零段置 0）
    rel = points[:, None, :] - a[None, :, :]  # (P,M-1,2)
    t = (rel * d[None]).sum(dim=-1) / torch.where(seg_len2 > 0, seg_len2, torch.ones_like(seg_len2))
    t = t.clamp(0.0, 1.0)
    foot = a[None] + t[..., None] * d[None]  # (P,M-1,2) 投影点
    dist2 = ((points[:, None, :] - foot) ** 2).sum(dim=-1)  # (P,M-1)
    seg_idx = dist2.argmin(dim=-1)  # (P,)
    seg_len = torch.sqrt(seg_len2)
    proj = cum_arclen[:-1][seg_idx] + t.gather(1, seg_idx[:, None])[:, 0] * seg_len[seg_idx]
    return proj


def centerline_project_batch(
    points: torch.Tensor,
    centerline: torch.Tensor,
    cum_arclen: torch.Tensor,
    cl_valid: torch.Tensor,
) -> torch.Tensor:
    """批量版 centerline_project：centerline pad 到统一 M_max。

    points: (B,P,2)；centerline: (B,M,2)（pad 任意）；cum_arclen: (B,M)；
    cl_valid: (B,M) bool（True=有效顶点；pad 段 seg_len2=0 自然失效，
    但用显式 mask 防御 NaN）。返回 (B,P)。
    复杂度 O(B×P×M)——B×P=2048、M≈2k 时 4M 元素，完全可行。
    """
    a = centerline[:, :-1]  # (B,M-1,2)
    d = centerline[:, 1:] - a  # (B,M-1,2)
    seg_len2 = (d * d).sum(dim=-1)  # (B,M-1)
    valid_seg = cl_valid[:, :-1] & cl_valid[:, 1:]  # (B,M-1)
    rel = points[:, :, None, :] - a[:, None, :, :]  # (B,P,M-1,2)
    t = (rel * d[:, None]).sum(dim=-1) / torch.where(seg_len2[:, None] > 0, seg_len2[:, None], torch.ones_like(seg_len2[:, None]))
    t = t.clamp(0.0, 1.0)
    foot = a[:, None] + t[..., None] * d[:, None]  # (B,P,M-1,2)
    dist2 = ((points[:, :, None, :] - foot) ** 2).sum(dim=-1)  # (B,P,M-1)
    dist2 = torch.where(valid_seg[:, None], dist2, torch.full_like(dist2, float('inf')))
    seg_idx = dist2.argmin(dim=-1)  # (B,P)
    seg_len = torch.sqrt(seg_len2.clamp_min(0))
    proj = (cum_arclen[:, :-1].gather(1, seg_idx)
            + t.gather(2, seg_idx[..., None])[:, :, 0] * seg_len.gather(1, seg_idx))
    return proj


def ego_progress_raw_batch(
    traj: torch.Tensor,
    centerline: torch.Tensor,
    cum_arclen: torch.Tensor,
    cl_valid: torch.Tensor,
) -> torch.Tensor:
    """批量版 ego_progress_raw：(B,N,T,3) → (B,N) raw progress。"""
    centers = _rear_to_center(traj)  # (B,N,T,2)
    B, N = traj.shape[0], traj.shape[1]
    proj_end = centerline_project_batch(centers[:, :, -1], centerline, cum_arclen, cl_valid)
    proj_start = centerline_project_batch(centers[:, 0:1, 0], centerline, cum_arclen, cl_valid)
    raw = proj_end - proj_start[:, 0:1]
    return raw.clamp_min(0.0)


def _rear_to_center(traj: torch.Tensor) -> torch.Tensor:
    """后轴 (…,3) → 中心 (…,2)。"""
    c, s = torch.cos(traj[..., 2]), torch.sin(traj[..., 2])
    return torch.stack(
        [traj[..., 0] + PACIFICA_REAR_TO_CENTER * c, traj[..., 1] + PACIFICA_REAR_TO_CENTER * s], dim=-1
    )


def ego_progress_raw(
    traj: torch.Tensor, centerline: torch.Tensor, cum_arclen: torch.Tensor
) -> torch.Tensor:
    """raw progress（米）：centerline 弧长投影差，clip ≥ 0。

    traj: (B,N,T,3) 后轴位姿 @0.1s；返回 (B,N)。
    """
    centers = _rear_to_center(traj)  # (B,N,T,2)
    P = centers.shape[0] * centers.shape[1]
    flat = centers.reshape(P, centers.shape[-2], 2)
    start = flat[:, 0]
    end = flat[:, -1]
    # 起点全候选相同（同场景），投影一次即可；终点逐候选
    proj_end = centerline_project(end, centerline, cum_arclen)
    proj_start = centerline_project(start, centerline, cum_arclen)
    raw = (proj_end - proj_start[0]).reshape(traj.shape[0], traj.shape[1])
    return raw.clamp_min(0.0)


def progress_score_from_raw(
    raw: torch.Tensor, multiplicative: torch.Tensor
) -> torch.Tensor:
    """聚合层归一化 progress（唯一权威实现）：(B,N) ∈ [0,1]。

    raw: (B,N) 未截断 progress（米）；multiplicative: (B,N) 乘性
    门控积（NC×DAC×…，≥0）。分母 = max(raw × 门控)（proposals 维，
    即 devkit 的 masked-progress 全局 max）；denom ≤ 5 m（
    PROGRESS_DISTANCE_THRESHOLD）时全置 1（devkit
    _aggregate_pdm_scores 语义）。这是扩展 EPDMS 的历史口径；标准
    CPU PDMS 由 ``progress_score_standard_from_raw`` 提供。"""
    masked_max = (raw * multiplicative).amax(dim=1, keepdim=True)
    normalized = torch.where(
        masked_max > PROGRESS_DISTANCE_THRESHOLD,
        (raw / masked_max.clamp_min(1e-9)).clamp(0.0, 1.0),
        torch.ones_like(raw),
    )
    return normalized


def progress_score_standard_from_raw(
    raw: torch.Tensor, multiplicative: torch.Tensor
) -> torch.Tensor:
    """Standard NAVSIM CPU ``PDMScorer`` progress normalization.

    The repository's standard scorer first masks raw progress by NC×DAC,
    then normalizes that masked value.  Keep this separate from the extended
    EPDMS helper above, whose historical contract intentionally normalizes
    raw progress against the masked denominator.
    """
    masked = raw * multiplicative
    masked_max = masked.amax(dim=1, keepdim=True)
    normalized = torch.where(
        masked_max > PROGRESS_DISTANCE_THRESHOLD,
        (masked / masked_max.clamp_min(1e-9)).clamp(0.0, 1.0),
        torch.ones_like(raw),
    )
    return torch.where(multiplicative == 0.0, torch.zeros_like(normalized), normalized)


def ego_progress_score(
    traj: torch.Tensor,
    centerline: torch.Tensor,
    cum_arclen: torch.Tensor,
    multiplicative: torch.Tensor,
) -> torch.Tensor:
    """聚合层归一化 progress：(B,N) ∈ [0,1]（单 centerline 版，
    见 progress_score_from_raw 的语义说明）。"""
    raw = ego_progress_raw(traj, centerline, cum_arclen)
    return progress_score_from_raw(raw, multiplicative)
