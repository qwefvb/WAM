"""PDM 聚合器——devkit `_aggregate_pdm_scores`（L223-253）公式。

final = 乘性积 × 加权均值：

- 乘性积 = NC × DAC × TLC × DDC（MultiMetricIndex 四项，
  prod(axis=0)）；
- progress 归一化：masked = raw × 乘性积；norm = max(masked)
  （本库批内 = 每场景 max，跨场景不打散——devkit 每场景独立调用
  等价）；扩展 EPDMS 使用历史的 raw / norm 口径
  （`progress_score_from_raw`）；标准 PDMS 使用 CPU scorer 的
  masked / norm 口径（`progress_score_standard_from_raw`）；
- 加权均值 = Σ(w_i·s_i)/Σw_i，i ∈ {progress 5, ttc 5,
  lane_keeping 2, history_comfort 2}——**two_frame_extended_comfort
  被显式排除**（devkit mask，L243-245），不入均值；
- final = 乘性积 × 加权均值。

注意：devkit 的"加权项缺失默认 1.0"陷阱不存在于本实现——所有
四项必须显式传入（未实现的子项禁止用 1.0 顶替，那会静默高分）。
"""
import torch

from gps.navsim.pdm_metrics import (
    progress_score_from_raw,
    progress_score_standard_from_raw,
)

WEIGHTS = {
    "progress": 5.0,
    "ttc": 5.0,
    "lane_keeping": 2.0,
    "history_comfort": 2.0,
}


def aggregate_pdm_scores(nc: torch.Tensor, dac: torch.Tensor,
                         tlc: torch.Tensor, ddc: torch.Tensor,
                         prog_raw: torch.Tensor, ttc: torch.Tensor,
                         lane_keeping: torch.Tensor,
                         history_comfort: torch.Tensor) -> dict:
    """→ dict(final (B,N), mult (B,N), progress_norm (B,N))。

    全部输入 (B,N)（nc/dac/tlc/ddc ∈ {0,0.5,1} 乘性项；prog_raw 米；
    其余 ∈ {0,1} 或 comfort 的 {0,1}）。
    """
    mult = nc * dac * tlc * ddc
    progress_norm = progress_score_from_raw(prog_raw, mult)

    w_sum = 0.0
    acc = torch.zeros_like(progress_norm)
    for name, val in (("progress", progress_norm), ("ttc", ttc),
                      ("lane_keeping", lane_keeping),
                      ("history_comfort", history_comfort)):
        w = WEIGHTS[name]
        acc = acc + w * val
        w_sum += w
    weighted_mean = acc / w_sum

    final = mult * weighted_mean
    return {"final": final, "mult": mult, "progress_norm": progress_norm}


def aggregate_pdms_scores(nc: torch.Tensor, dac: torch.Tensor,
                          prog_raw: torch.Tensor, ttc: torch.Tensor,
                          comfort: torch.Tensor) -> dict:
    """Aggregate the standard PDMS formula used by the repository CPU path.

    The extended EPDMS/v2 chain above has additional TLC, DDC and
    lane-keeping terms.  They must not leak into WAM's standard PDMS target.
    """
    mult = nc * dac
    progress_norm = progress_score_standard_from_raw(prog_raw, mult)
    final = mult * (5.0 * ttc + 5.0 * progress_norm + 2.0 * comfort) / 12.0
    return {"final": final, "mult": mult, "progress_norm": progress_norm}
