"""点∈任一面（any-face contains）——Triton 融合 kernel（fp32）。

grid (P,)：每 program 一个点，**标量循环**所属场景的面——bbox 不含
即跳过（triton 无 continue/break，标量 if 守卫）；命中面走
even-odd + min-d²（triton_refine 同构语义，**逐面 %2 后 OR**——
any-face 语义，跨面奇偶不可累加）；出口 inside (P,) + min_d² (P,)
（贴边带 fp64 重判由调用方按 d²<band² 补）。

替代旧两段式（(F,P_max,4) bbox gather + pair nonzero + refine）：
预筛的 bbox 张量流量（~175MB@B=256）与 pair 物化不复存在。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _contains_any_kernel(
    pts_ptr,       # (P,2) fp32 局部坐标
    scene_ptr,     # (P,) int64 每点所属场景
    base_ptr,      # (B,) int64 每场景面起点
    count_ptr,     # (B,) int64 每场景面数
    fbbox_ptr,     # (F,4) fp32 [minx,miny,maxx,maxy]
    offs_ptr,      # (F+1,) int64
    E_ptr,         # (6, nv) fp32 channel-major 边表
    E_s0,          # 边表行距
    P,
    out_in_ptr,    # (P,) int8
    out_d2_ptr,    # (P,) fp32
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= P:
        return
    px = tl.load(pts_ptr + pid * 2 + 0)
    py = tl.load(pts_ptr + pid * 2 + 1)
    b = tl.load(scene_ptr + pid)
    f0 = tl.load(base_ptr + b)
    nf = tl.load(count_ptr + b)

    any_in = 0
    min_d2 = 1e30
    for j in range(0, nf):
        f = f0 + j
        fx0 = tl.load(fbbox_ptr + f * 4 + 0)
        fy0 = tl.load(fbbox_ptr + f * 4 + 1)
        fx1 = tl.load(fbbox_ptr + f * 4 + 2)
        fy1 = tl.load(fbbox_ptr + f * 4 + 3)
        # triton 不支持 continue/break——标量 if 守卫（bbox 早退）
        act = (px >= fx0) & (px <= fx1) & (py >= fy0) & (py <= fy1)
        if act:
            v0 = tl.load(offs_ptr + f)
            v1 = tl.load(offs_ptr + f + 1)
            n = v1 - v0
            crossings = 0
            for vs in range(0, n, BLOCK_V):
                vi = vs + tl.arange(0, BLOCK_V)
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
            any_in = any_in | ((crossings % 2) == 1)

    tl.store(out_in_ptr + pid, any_in)
    tl.store(out_d2_ptr + pid, min_d2)


def triton_contains_any(points, point_scene, base, count, fbbox, offs, edge_table):
    """→ (inside (P,) bool, d2 (P,) fp32)。异常由调用方捕获回退。"""
    P = points.shape[0]
    device = points.device
    out_in = torch.zeros(P, dtype=torch.bool, device=device)
    out_d2 = torch.full((P,), 1e30, dtype=torch.float32, device=device)
    if P == 0:
        return out_in, out_d2
    assert points.is_contiguous()
    _contains_any_kernel[(P,)](
        points.contiguous().float(), point_scene.to(torch.int64).contiguous(),
        base.to(torch.int64).contiguous(), count.to(torch.int64).contiguous(),
        fbbox.float().contiguous(), offs.to(torch.int64).contiguous(),
        edge_table, edge_table.stride(0), P, out_in, out_d2, BLOCK_V=128,
    )
    return out_in, out_d2


@triton.jit
def _prescreen_kernel(
    fb_ptr,        # (K,4) fp32 帧包围盒 [minx,miny,maxx,maxy]
    scene_ptr,     # (K,) int64 每帧所属场景
    base_ptr,      # (B,) int64 面起点
    count_ptr,     # (B,) int64 面数
    bbox_ptr,      # (F,4) fp32 面 bbox
    out_ptr,       # (K,STRIDE) int8
    K, STRIDE,
):
    """帧-面 bbox 预筛（triton_prescreen_hit 的核心）：每 program
    一帧，标量循环所属场景的面——面 bbox 按场景 L2 缓存命中，替代
    (K,P_max,4) gather（~175MB@B=256，实测 15ms → 1.5ms）。"""
    k = tl.program_id(0)
    if k >= K:
        return
    fx0 = tl.load(fb_ptr + k * 4 + 0)
    fy0 = tl.load(fb_ptr + k * 4 + 1)
    fx1 = tl.load(fb_ptr + k * 4 + 2)
    fy1 = tl.load(fb_ptr + k * 4 + 3)
    b = tl.load(scene_ptr + k)
    f0 = tl.load(base_ptr + b)
    nf = tl.load(count_ptr + b)
    for j in range(0, nf):
        f = f0 + j
        bx0 = tl.load(bbox_ptr + f * 4 + 0)
        by0 = tl.load(bbox_ptr + f * 4 + 1)
        bx1 = tl.load(bbox_ptr + f * 4 + 2)
        by1 = tl.load(bbox_ptr + f * 4 + 3)
        hit = (fx0 <= bx1) & (fx1 >= bx0) & (fy0 <= by1) & (fy1 >= by0)
        tl.store(out_ptr + k * STRIDE + j, hit.to(tl.int8))


def triton_prescreen_hit(frame_bbox, scene_idx, base, count, face_bbox, stride):
    """→ hit (K, stride) int8。异常由调用方捕获回退。"""
    K = frame_bbox.shape[0]
    device = frame_bbox.device
    out = torch.zeros(K, stride, dtype=torch.int8, device=device)
    if K == 0:
        return out
    _prescreen_kernel[(K,)](
        frame_bbox.float().contiguous(), scene_idx.to(torch.int64).contiguous(),
        base.to(torch.int64).contiguous(), count.to(torch.int64).contiguous(),
        face_bbox.float().contiguous(), out, K, stride,
    )
    return out
