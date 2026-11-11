"""NC 精判的 Triton 融合 kernel：SAT + behind + front-hit 单 pass。

替代 torch 版 no_at_fault_collision 的 ~15 个 (B,N,T,A[,4,2]) 中间
张量（仅 rel_e 一项即 344MB @ B=256）——kernel 以 (b,n,t) 为
program、分块循环 A 维 agent，一次读 agent 数据写三个 bool。

语义锚点（与 no_at_fault_collision torch 版逐式对齐，fp32）：
- colliding = valid & ~sep（sep=任一轴组投影间隙>0，接触=碰撞）
- behind = arccos(dot)>150° ⇔ dot < cos(150°)（arccos 单调递减，
  开边界等式测度为零；dot=nrm 归一并 clamp）
- front_hit = 前杠线段（角点 0-3）vs agent OBB slab 相交，公式与
  torch 版逐式相同（含退化方向 ±1e9 哨兵与 inside0/inside3 并集）
- agent 几何 = 逐帧 box（devkit 打分帧轴 t=0..4.0；2026-09-25 逐帧化）
stopped/门控/dedup/first-hit 留在 torch（(B,N,T) 小张量）。
"""
import torch
import triton
import triton.language as tl

import triton as _tr
COS150 = _tr.language.constexpr(-0.8660254037844387)  # cos(150°)；behind ⇔ dot < COS150


@triton.jit
def _nc_kernel(
    corners_ptr,     # (B,N,T,4,2) fp32 ego 角点（局部坐标）
    centers_ptr,     # (B,N,T,2) fp32 ego 中心
    rear_ptr,        # (B,N,T,2) fp32 ego 后轴（behind 参考点）
    axes_ptr,        # (B,N,T,4) fp32 [e0x,e0y,e1x,e1y]
    boxes_ptr,       # (B,A,T,5) fp32 agent 逐帧 box (x,y,heading,hl,hw)
    naxes_ptr,       # (B,A,T,4) fp32 [n0x,n0y,n1x,n1y] torch 预计算逐帧
    valid_ptr,       # (B,A,T) bool
    B, N, T, A,
    coll_ptr,        # (B,N,T,A) int8
    band_ptr,        # (B,N,T,A) int8（gap<=BAND_TAU 贴边带，fp64 重判候选）
    behind_ptr,      # (B,N,T,A) int8
    front_ptr,       # (B,N,T,A) int8
    BLOCK_A: tl.constexpr,
    BAND_TAU: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= B * N * T:
        return
    t = pid % T
    bn = pid // T
    n = bn % N
    b = bn // N

    base = (b * N + n) * T + t

    # 几何全程 fp32（与 torch SAT 同精度域）；此前怀疑的 FMA/顺序
    # 噪声被证伪——58/192 错误实为 hl 全长 bug + 测试输入污染，
    # fp32 修复后与 fp64 shapely 锚 0/192 一致。
    cx = tl.load(centers_ptr + base * 2 + 0)
    cy = tl.load(centers_ptr + base * 2 + 1)
    rx = tl.load(rear_ptr + base * 2 + 0)
    ry = tl.load(rear_ptr + base * 2 + 1)
    e0x = tl.load(axes_ptr + base * 4 + 0)
    e0y = tl.load(axes_ptr + base * 4 + 1)
    e1x = tl.load(axes_ptr + base * 4 + 2)
    e1y = tl.load(axes_ptr + base * 4 + 3)

    # ego 角点在自身轴上的投影 min/max + 前杠角点 0/3
    pr0_min = 1e30
    pr0_max = -1e30
    pr1_min = 1e30
    pr1_max = -1e30
    cbase = base * 8
    for ci in tl.static_range(4):
        cxr = tl.load(corners_ptr + cbase + ci * 2 + 0)
        cyr = tl.load(corners_ptr + cbase + ci * 2 + 1)
        dxr = cxr - cx
        dyr = cyr - cy
        p0 = dxr * e0x + dyr * e0y
        p1 = dxr * e1x + dyr * e1y
        pr0_min = tl.minimum(pr0_min, p0)
        pr0_max = tl.maximum(pr0_max, p0)
        pr1_min = tl.minimum(pr1_min, p1)
        pr1_max = tl.maximum(pr1_max, p1)
    f0x = tl.load(corners_ptr + cbase + 0)
    f0y = tl.load(corners_ptr + cbase + 1)
    f3x = tl.load(corners_ptr + cbase + 6)
    f3y = tl.load(corners_ptr + cbase + 7)

    for a0 in range(0, A, BLOCK_A):
        ai = a0 + tl.arange(0, BLOCK_A)
        am = ai < A
        abt = (b * A + ai) * T + t          # (B,A,T) 逐帧布局
        bx = tl.load(boxes_ptr + abt * 5 + 0, mask=am, other=0.0)
        by = tl.load(boxes_ptr + abt * 5 + 1, mask=am, other=0.0)
        # 存的是全长/全宽——SAT 用半长/半宽（torch 版 /2 同源）
        bhl = tl.load(boxes_ptr + abt * 5 + 3, mask=am, other=0.0) * 0.5
        bhw = tl.load(boxes_ptr + abt * 5 + 4, mask=am, other=0.0) * 0.5
        vld = tl.load(valid_ptr + abt, mask=am, other=0) != 0

        nx = bx
        ny = by

        # agent 轴由 torch 预计算表提供（kernel 内 tl.cos 与
        # torch.cos 存在 1-ulp 差异，会在 SAT 近退化对上翻转）
        n0x = tl.load(naxes_ptr + abt * 4 + 0, mask=am, other=0.0)
        n0y = tl.load(naxes_ptr + abt * 4 + 1, mask=am, other=0.0)
        n1x = tl.load(naxes_ptr + abt * 4 + 2, mask=am, other=0.0)
        n1y = tl.load(naxes_ptr + abt * 4 + 3, mask=am, other=0.0)

        # SAT ego 轴组
        relx = nx - cx
        rely = ny - cy
        nc0 = relx * e0x + rely * e0y
        nc1 = relx * e1x + rely * e1y
        cosd0 = n0x * e0x + n0y * e0y
        sind0 = n1x * e0x + n1y * e0y
        half0 = bhl * tl.abs(cosd0) + bhw * tl.abs(sind0)
        cosd1 = n0x * e1x + n0y * e1y
        sind1 = n1x * e1x + n1y * e1y
        half1 = bhl * tl.abs(cosd1) + bhw * tl.abs(sind1)
        # 四轴分离间隙（gap>0=分离，gap<=0=接触/重叠）——供
        # band（|gap|<τ 贴边带）标记，fp64 重判只处理带内对
        gap = tl.maximum(pr0_min - (nc0 + half0), (nc0 - half0) - pr0_max)
        gap = tl.maximum(gap, tl.maximum(pr1_min - (nc1 + half1),
                                         (nc1 - half1) - pr1_max))

        # SAT nb 轴组：4 ego 角点在 nb 轴上的投影 min/max
        q0min = 1e30
        q0max = -1e30
        q1min = 1e30
        q1max = -1e30
        for ci in tl.static_range(4):
            cxr2 = tl.load(corners_ptr + cbase + ci * 2 + 0)
            cyr2 = tl.load(corners_ptr + cbase + ci * 2 + 1)
            dxr2 = cxr2 - nx
            dyr2 = cyr2 - ny
            q0 = dxr2 * n0x + dyr2 * n0y
            q1 = dxr2 * n1x + dyr2 * n1y
            q0min = tl.minimum(q0min, q0)
            q0max = tl.maximum(q0max, q0)
            q1min = tl.minimum(q1min, q1)
            q1max = tl.maximum(q1max, q1)
        gap = tl.maximum(gap, tl.maximum(q0min - bhl, -(q0max + bhl)))
        gap = tl.maximum(gap, tl.maximum(q1min - bhw, -(q1max + bhw)))
        coll = vld & (gap <= 0)
        band = vld & (gap <= BAND_TAU)

        # behind：arccos(dot)>150° ⇔ dot < cos150（vec 相对后轴）
        dvx = nx - rx
        dvy = ny - ry
        nrm = tl.sqrt(dvx * dvx + dvy * dvy)
        dot = (e0x * dvx + e0y * dvy) / tl.maximum(nrm, 1e-12)
        dot = tl.minimum(tl.maximum(dot, -1.0), 1.0)
        beh = dot < COS150

        # front bumper slab（角点 0-3 线段 vs OBB）
        l0x = (f0x - nx) * n0x + (f0y - ny) * n0y
        l0y = (f0x - nx) * n1x + (f0y - ny) * n1y
        l3x = (f3x - nx) * n0x + (f3y - ny) * n0y
        l3y = (f3x - nx) * n1x + (f3y - ny) * n1y
        segdx = l3x - l0x
        segdy = l3y - l0y
        tmin = tl.full((BLOCK_A,), -1e9, tl.float32)
        tmax = tl.full((BLOCK_A,), 1e9, tl.float32)
        safe = tl.abs(segdx) > 1e-12
        inv = tl.where(safe, 1.0 / tl.where(safe, segdx, 1.0), 0.0)
        in_a = tl.abs(l0x) <= bhl
        t1a = tl.where(safe, (-bhl - l0x) * inv, tl.where(in_a, -1e9, 1e9))
        t2a = tl.where(safe, (bhl - l0x) * inv, tl.where(in_a, 1e9, -1e9))
        tmin = tl.maximum(tmin, tl.minimum(t1a, t2a))
        tmax = tl.minimum(tmax, tl.maximum(t1a, t2a))
        safe2 = tl.abs(segdy) > 1e-12
        inv2 = tl.where(safe2, 1.0 / tl.where(safe2, segdy, 1.0), 0.0)
        in_b = tl.abs(l0y) <= bhw
        t1b = tl.where(safe2, (-bhw - l0y) * inv2, tl.where(in_b, -1e9, 1e9))
        t2b = tl.where(safe2, (bhw - l0y) * inv2, tl.where(in_b, 1e9, -1e9))
        tmin = tl.maximum(tmin, tl.minimum(t1b, t2b))
        tmax = tl.minimum(tmax, tl.maximum(t1b, t2b))
        inside0 = (tl.abs(l0x) <= bhl) & (tl.abs(l0y) <= bhw)
        inside3 = (tl.abs(l3x) <= bhl) & (tl.abs(l3y) <= bhw)
        fhit = ((tmin <= tmax) & (tmax >= 0) & (tmin <= 1)) | inside0 | inside3

        obase = (base) * A + ai
        tl.store(coll_ptr + obase, coll.to(tl.int8), mask=am)
        tl.store(band_ptr + obase, band.to(tl.int8), mask=am)
        tl.store(behind_ptr + obase, beh.to(tl.int8), mask=am)
        tl.store(front_ptr + obase, fhit.to(tl.int8), mask=am)


def triton_nc_core(corners, centers, rear, axes, boxes, naxes, valid):
    """torch 封装：输入同 no_at_fault_collision 语义（局部坐标 fp32）。

    corners (B,N,T,4,2) / centers,rear (B,N,T,2) / axes (B,N,T,4)
    boxes (B,A,T,5) / naxes (B,A,T,4) / valid (B,A,T) bool
    （逐帧 = devkit 打分帧轴，2026-09-25 e2e 对拍后去除 vel0 外推）
    返回 colliding, band, behind, front_hit —— (B,N,T,A) bool。"""
    B, N, T, _, _ = corners.shape
    A = boxes.shape[1]
    # 全部输入强制连续（triton 指针算术假设 dense 布局；traj[..., :2]
    # 切片 .float() 会保留 stride-3 布局——实测导致全量错位读）
    corners = corners.contiguous()
    centers = centers.contiguous()
    rear = rear.contiguous()
    axes = axes.contiguous()
    boxes = boxes.contiguous()
    coll = torch.empty(B, N, T, A, dtype=torch.bool, device=corners.device)
    band = torch.empty_like(coll)
    beh = torch.empty_like(coll)
    fhi = torch.empty_like(coll)
    BLOCK_A = 128
    grid = (B * N * T,)
    naxes = naxes.contiguous()
    _nc_kernel[grid](
        corners, centers, rear, axes, boxes, naxes, valid.contiguous(),
        B, N, T, A, coll, band, beh, fhi, BLOCK_A=BLOCK_A, BAND_TAU=0.05,
    )
    return coll, band, beh, fhi
