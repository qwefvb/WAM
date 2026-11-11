"""批量点-折线最小距离——Triton 融合 kernel（fp32）。

语义对齐 lane_keeping.centerline_distance_batch 的 torch 链
（分段点-距 + 有效掩码 + 端点截断 t∈[0,1]，出口 sqrt）：
sep 语义 = min over 有效线段 of |p − lerp(a,b,clamp(t))|²。

grid (B*P,)：每 program 一个点，BLOCK_S 分块循环折线段——
torch 链的 (B,P,CH,2) 临时张量（43MB/块 × 多份）不复存在。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _cl_dist_kernel(
    pts_ptr,     # (B,P,2) fp32
    cl_ptr,      # (B,M,2) fp32 折线顶点
    valid_ptr,   # (B,M) uint8
    B, P, M,
    out_ptr,     # (B,P) fp32（min d²，出口 sqrt）
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= B * P:
        return
    b = pid // P
    p = pid % P
    px = tl.load(pts_ptr + pid * 2 + 0)
    py = tl.load(pts_ptr + pid * 2 + 1)

    min_d2 = 1e30
    n_seg = M - 1
    for s0 in range(0, M, BLOCK_S):
        si = s0 + tl.arange(0, BLOCK_S)
        # 段 si：顶点 si → si+1（越界或任一端无效 → 跳过）
        vm = (si < n_seg)
        v0m = tl.load(valid_ptr + b * M + si, mask=vm, other=0) != 0
        v1m = tl.load(valid_ptr + b * M + si + 1, mask=vm, other=0) != 0
        vm = vm & v0m & v1m
        ax = tl.load(cl_ptr + (b * M + si) * 2 + 0, mask=vm, other=0.0)
        ay = tl.load(cl_ptr + (b * M + si) * 2 + 1, mask=vm, other=0.0)
        bx = tl.load(cl_ptr + (b * M + si + 1) * 2 + 0, mask=vm, other=0.0)
        by = tl.load(cl_ptr + (b * M + si + 1) * 2 + 1, mask=vm, other=0.0)
        apx = px - ax
        apy = py - ay
        abx = bx - ax
        aby = by - ay
        ab2 = abx * abx + aby * aby
        ab2 = tl.where(ab2 > 1e-24, ab2, 1e-24)   # torch clamp_min 同构
        t = (apx * abx + apy * aby) / ab2
        t = tl.minimum(tl.maximum(t, 0.0), 1.0)
        dx = apx - t * abx
        dy = apy - t * aby
        d2 = dx * dx + dy * dy
        d2 = tl.where(vm, d2, 1e30)
        min_d2 = tl.minimum(min_d2, tl.min(d2, axis=0))

    tl.store(out_ptr + pid, tl.sqrt(min_d2))


def triton_cl_dist(points: torch.Tensor, centerline: torch.Tensor,
                   cl_valid: torch.Tensor) -> torch.Tensor:
    """(B,P,2) 点 + (B,M,2) 折线 + (B,M) 有效掩码 → (B,P) 距离。
    异常由调用方捕获回退 torch 链。"""
    B, P, _ = points.shape
    M = centerline.shape[1]
    device = points.device
    out = torch.empty(B, P, dtype=torch.float32, device=device)
    if B * P == 0:
        return out
    assert points.is_contiguous() and centerline.is_contiguous()
    _cl_dist_kernel[(B * P,)](
        points.contiguous(), centerline.contiguous(),
        cl_valid.contiguous().view(torch.uint8),
        B, P, M, out, BLOCK_S=128,
    )
    return out
