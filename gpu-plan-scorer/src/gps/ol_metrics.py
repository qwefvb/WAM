"""开环误差族指标 kernel（M1）：ADE / 最大位移 / 最终位移 / miss rate。

口径：BMK-003 指标计算节 + devkit `PlannerExpertAverageL2ErrorStatistics`
/ `PlannerMissRateStatistics`（实现权威 COD-001 @ e9241677）。

语义（与 devkit 逐点对应）：场景以 comparison_frequency（1 Hz）采样
F 帧；每帧 f 的误差序列 err[f, k] = |planner[f, k+1] - expert[f+k+1]|；
ADE_h = mean(err[:h])、最大位移 max_h = max(err[:h])、final_h = err[h-1]；
miss_rate_h = mean(max_h > thr_h)（严格大于），score = 1[miss_h ≤ 0.3]。

**按视界分计算 + 输入契约**（2026-09-08 用户设计）：每个视界 h 是
一次独立计算，输入契约要求每个有效采样帧的未来不短于 h 步（含当前
共 h+1 个比对点）。契约由本 kernel 断言：违约即抛 ValueError——该
情形下 devkit 无行为（截断分支在专家插值断言处崩溃，2026-09-08
实证），调用方必须保证窗口完整或把场景移出本次调用。由此：
- 余量 ≥8 s 的场景：horizons=(3,5,8) 全部可用，与 devkit 逐位对齐；
- 余量 5 s 的场景：horizons=(3,5) 合法——公式与 devkit 的 5 s 行
  定义完全相同（同一条 |planner−expert| 公式在同一段窗口上），仅
  8 s 行因契约不满足而不可调；这不是降级模式，是定义域按契约划清。

纯函数（宪法 §1.1）：无状态、无 IO；批内 padding 用 NaN + frame_valid
显式掩码（padding 帧不参与契约检查）。H_MAX = 8 为本口径支持的最大
视界（BMK-003 常数）。
"""

import torch

H_MAX = 8  # 最大视界（采样点数，1 Hz × 8 s）


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    x = torch.where(mask, x, torch.full_like(x, float("nan")))
    with torch.no_grad():
        cnt = mask.sum(dim)
    return torch.nansum(x, dim=dim) / cnt.clamp(min=1)


def ol_displacement_errors(
    expert_sampled_xy: torch.Tensor,
    planner_nodes_xy: torch.Tensor,
    frame_valid: torch.Tensor,
    h: int,
) -> torch.Tensor:
    """h 视界的逐帧位移误差序列。

    :param expert_sampled_xy: (B, F+h, 2) 专家采样位姿——每有效帧需
        未来不短于 h 步（含当前共 h+1 点）；padding 帧尾部可为 NaN。
    :param planner_nodes_xy: (B, F, ≥h+1, 2) 每采样帧规划器轨迹节点
        （0..h s @1 Hz；形状可按 H_MAX+1 分配，本视界只消费前 h+1 个）。
    :contract: 节点 k+1 必须恰在专家第 f+k+1 个采样时刻（1 Hz 重合）。
        devkit 对任意采样率的规划轨迹按专家时间戳插值；本 kernel 按位置
        索引，无时间戳输入，重合性无法校验——真实规划器（非 1 s 间距、
        起始时刻偏移）必须先重采样到专家采样时刻再调用（2026-09-08
        独立审查 S3）。
    :param frame_valid: (B, F) 帧有效掩码。
    :param h: 视界（采样点数），1 ≤ h ≤ H_MAX。
    :return: (B, F, h) err[f, k] = |planner[f, k+1] - expert[f+k+1]|。
    :raises ValueError: 输入契约违反——某有效帧的比对窗口含缺失点
        （等价于场景末端余量不足 h 秒；devkit 在此域崩溃，无行为）。
    """
    assert 1 <= h <= H_MAX, f"h={h} 超出口径范围 [1, {H_MAX}]"
    assert expert_sampled_xy.dtype == planner_nodes_xy.dtype == torch.float64
    B, Fh, _ = expert_sampled_xy.shape
    _, F, N, _ = planner_nodes_xy.shape
    # 批内场景 F 不同、pad 到 F_max 时 expert 列数按最大视界分配、
    # planner 节点可能按 9（H_MAX+1）分配：只要求覆盖本视界
    # （窗口取 f..f+h，f<F；节点取前 h+1 个），多出的列/节点不用。
    assert N >= h + 1 and Fh >= F + h, (Fh, F, N, h)
    planner_nodes_xy = planner_nodes_xy[:, :, : h + 1]
    idx = torch.arange(h + 1, device=expert_sampled_xy.device)
    win = expert_sampled_xy[:, idx.unsqueeze(0) + torch.arange(F, device=expert_sampled_xy.device).unsqueeze(1)]
    node_valid = ~torch.isnan(planner_nodes_xy[..., 0])
    win_valid = ~torch.isnan(win[..., 0])
    err = torch.linalg.norm(planner_nodes_xy[:, :, 1:, :] - win[:, :, 1:, :], dim=-1)
    pair_valid = frame_valid.unsqueeze(-1) & node_valid[:, :, 1:] & win_valid[:, :, 1:]
    err = torch.where(pair_valid, err, torch.nan)
    broken = frame_valid.unsqueeze(-1) & torch.isnan(err)
    if bool(broken.any()):
        bad_batches = sorted({int(i[0]) for i in broken.nonzero()})
        raise ValueError(
            f"input contract violated: future shorter than {h} steps "
            f"(h+1={h + 1} points incl. current) for batch indices {bad_batches} "
            f"— devkit has no behavior in this domain (truncation-branch crash); "
            f"shrink the window or drop these scenes from the call"
        )
    return err


# 阈值-视界配对是口径常数（BMK-003：6↔3 s、8↔5 s、16↔8 s），
# 不暴露为参数——重定义阈值属口径修订，须走 KB 流程。
MISS_THRESHOLDS = {3: 6.0, 5: 8.0, 8: 16.0}


def miss_rate(
    expert_sampled_xy: torch.Tensor,
    planner_nodes_xy: torch.Tensor,
    frame_valid: torch.Tensor,
    horizons: tuple = (3, 5, 8),
    max_miss_rate: float = 0.3,
) -> dict:
    """多视界封装：逐 h 独立计算后堆叠（契约按各 h 独立检查，因此
    "余量 5 s 的场景传 horizons=(3,5)" 合法）。

    :return: ade/max/final (B, len(horizons), F)、miss_rate (B, len)、
        score (B,)（float64；score = 1[所有请求视界的 miss ≤ 0.3]）。
    :contract: expert 列数必须恰为 F + max(horizons)（下配违反契约、
        上配时输出宽度歧义，均拒绝）。输入坐标中的 NaN 一律解释为
        padding——真实坐标缺失会被误报为契约违约（独立审查轻微-5）。
    """
    assert set(horizons) <= set(MISS_THRESHOLDS), f"horizons 限于 {sorted(MISS_THRESHOLDS)}"
    B = expert_sampled_xy.shape[0]
    F = planner_nodes_xy.shape[1]
    # 轻微-3（独立审查）：宽度精确断言，避免 broadcast 报错误导排查
    assert expert_sampled_xy.shape[1] == F + max(horizons), (
        f"expert cols {expert_sampled_xy.shape[1]} != F({F}) + max horizon({max(horizons)})"
    )
    # 轻微-4：NaN 填充使 padded 列自描述无效（torch.empty 含未初始化内存）
    device = expert_sampled_xy.device
    out = {k: torch.full((B, len(horizons), F), float("nan"), dtype=torch.float64, device=device)
           for k in ("ade", "max", "final")}
    miss = torch.empty(B, len(horizons), dtype=torch.float64, device=device)
    for i, h in enumerate(horizons):
        err = ol_displacement_errors(expert_sampled_xy, planner_nodes_xy, frame_valid, h)
        out["ade"][:, i] = _masked_mean(err, frame_valid.unsqueeze(-1).expand_as(err), dim=2)
        out["max"][:, i] = err.amax(dim=2)
        out["final"][:, i] = err[:, :, h - 1]
        indicator = (out["max"][:, i] > MISS_THRESHOLDS[h]).double()
        miss[:, i] = _masked_mean(indicator, frame_valid, dim=1)
    out["miss_rate"] = miss
    out["score"] = (miss <= max_miss_rate).all(dim=1).double()
    return out
