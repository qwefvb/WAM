"""lane 精判的 Triton 融合 kernel：even-odd + min dist² 单 pass。

替代 torch 版 contains_pairs_mixed 的 6 次通道 gather + ~20 个
(M,V) 中间张量——融合后每 pair 一次读边表，写 (inside, min_d2)
两个标量，中间张量流量归零（torch 版 ~2GB/256 场景 → 边表
一次性读 ~2MB）。

kernel 契约（与 SceneGeometry.contains_pairs_mixed 对齐）：
- 输入 points (M,2) fp32 局部坐标、face_id (M,) 全局面 id
- 边表 E (6, n_vertices) fp32 channel-major：x1,y1,x2,y2,dx/dy,1/L2
  （dx/dy 在 dy==0 时为 0——straddle 必假；inv_L2 在 L2==0 时为 0）
- 返回 (inside (M,) bool 无 on-seg 检查, min_d2 (M,) fp32)
  ——on-seg 由贴边带重判覆盖（带宽 >> BOUNDARY_EPS），语义见
  SceneGeometry.contains_pairs_mixed 注释
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _refine_kernel(
    pts_ptr,          # (M,2) fp32
    face_ptr,         # (M,) int64
    E_ptr,            # (6, n_vertices) fp32 channel-major
    E_s0,             # E row stride（= n_vertices）
    offs_ptr,         # (n_faces+1,) int64
    M,
    out_inside_ptr,   # (M,) int8 (0/1)
    out_d2_ptr,       # (M,) fp32
    BLOCK_V: tl.constexpr,   # 每次迭代的边数（如 128）
):
    pid = tl.program_id(0)
    if pid >= M:
        return
    f = tl.load(face_ptr + pid)
    v0 = tl.load(offs_ptr + f)
    v1 = tl.load(offs_ptr + f + 1)
    n = v1 - v0

    px = tl.load(pts_ptr + pid * 2 + 0)
    py = tl.load(pts_ptr + pid * 2 + 1)

    crossings = 0
    min_d2 = 1e30
    for vstart in range(0, BLOCK_V * ((n + BLOCK_V - 1) // BLOCK_V), BLOCK_V):
        vi = vstart + tl.arange(0, BLOCK_V)
        vm = vi < n
        ei = v0 + vi
        x1 = tl.load(E_ptr + 0 * E_s0 + ei, mask=vm, other=0.0)
        y1 = tl.load(E_ptr + 1 * E_s0 + ei, mask=vm, other=0.0)
        x2 = tl.load(E_ptr + 2 * E_s0 + ei, mask=vm, other=0.0)
        y2 = tl.load(E_ptr + 3 * E_s0 + ei, mask=vm, other=0.0)
        dod = tl.load(E_ptr + 4 * E_s0 + ei, mask=vm, other=0.0)
        inv_l2 = tl.load(E_ptr + 5 * E_s0 + ei, mask=vm, other=0.0)

        straddle = (y1 > py) != (y2 > py)
        xint = x1 + (py - y1) * dod
        crossings += tl.sum((straddle & (px < xint) & vm).to(tl.int32), axis=0)

        dx = x2 - x1
        dy = y2 - y1
        t = ((px - x1) * dx + (py - y1) * dy) * inv_l2
        t = tl.minimum(tl.maximum(t, 0.0), 1.0)
        qx = x1 + t * dx
        qy = y1 + t * dy
        d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy)
        d2 = tl.where(vm, d2, 1e30)
        min_d2 = tl.minimum(min_d2, tl.min(d2, axis=0))

    tl.store(out_inside_ptr + pid, (crossings % 2) == 1)
    tl.store(out_d2_ptr + pid, min_d2)


def triton_refine(points, face_id, edge_table, offsets):
    """torch 入口：语义对齐 SceneGeometry.contains_pairs_mixed 的
    预判段（无 on-seg）。points fp32 (M,2) 已局部化；edge_table
    fp32 (6,nv) 在同设备。"""
    M = points.shape[0]
    inside = torch.empty(M, dtype=torch.bool, device=points.device)
    d2 = torch.empty(M, dtype=torch.float32, device=points.device)
    if M == 0:
        return inside, d2
    BLOCK_V = 128
    grid = (M,)  # 每 program 处理一个 pair
    _refine_kernel[grid](
        points, face_id.to(torch.int64), edge_table, edge_table.stride(0),
        offsets.to(torch.int64), M, inside, d2, BLOCK_V=BLOCK_V,
    )
    return inside, d2
