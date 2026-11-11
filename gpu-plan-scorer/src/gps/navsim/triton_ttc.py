"""TTC 事件接触判定——Triton mask kernel（fp32 快路径）。

输出 (B,N,T_EV,4,A) 三态接触掩码（0=miss / 1=contact / 2=near
贴边带）与 fault 标记（0=behind / 1=mid / 2=ahead）。**不做**
first-hit 状态机（2026-09-25 拆分）：接触掩码先经 fp64 事件重判
（_sat.contact_rejudge_fp64_events，贴边带双向修正）再进 torch
聚合（time_to_collision 的 first-hit 归约）——融合状态机无法在
消费前修正，故拆。

性能要点：
- 载入最小化：每 (t,si) 只载 bx,by,bhl,bhw（4 float）+ 贴边带
  内 lane 才载 heading；远距 lane 的载入由 mask 跳过（SIMT 不
  分支，但内存流量只花在 nearish lane）；
- agent 轴 in-kernel tl.cos/tl.sin——与 torch.cos 的 1-ulp 差异
  落在贴边带内、由 fp64 重判兜正（"轴必须预计算"的旧约束作废：
  当年无重判护栏，1-ulp 直接翻转判定）。
"""
import numpy as np
import torch
import triton
import triton.language as tl

COS30 = float(np.cos(np.deg2rad(30.0)))
COS150 = float(np.cos(np.deg2rad(150.0)))


@triton.jit
def _ttc_mask_kernel(
    corners_ptr,   # (B,N,T,4,2) fp32 ego 角点（局部）
    center_ptr,    # (B,N,T,2)  fp32 ego 中心
    rear_ptr,      # (B,N,T,2)  fp32 ego 后轴（定责参考点）
    axes_ptr,      # (B,N,T,4)  fp32 [e0x,e0y,e1x,e1y]
    h_ptr,         # (B,N,T,2)  fp32 [h0,h1]
    speed_ptr,     # (B,N,T)    fp32
    boxes_ptr,     # (B,A,T_BOX,5)  fp32 逐帧 box（全长）
    valid_ptr,     # (B,A,T_BOX)    uint8
    span_ptr,      # (B,A,4)    fp32 [minx,miny,maxx,maxy] agent 全程 span±半径
    path_ptr,      # (B,N,4)    fp32 ego 路径 bbox（后轴 + 投影余量 + r_e）
    B, N, T, T_BOX, T_EV, A,
    mask_ptr,      # (B,N,T_EV,4,A) int8 0=miss 1=contact 2=near
    fault_ptr,     # (B,N,T_EV,4,A) int8 0=behind 1=mid 2=ahead
    BLOCK_A: tl.constexpr,
    COS30: tl.constexpr,
    COS150: tl.constexpr,
    BAND_TAU: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= B * N:
        return
    n = pid % N
    b = pid // N
    base_t = (b * N + n) * T

    # ego 路径 bbox（含投影余量与 r_e——span 预筛的保守域）
    px0 = tl.load(path_ptr + (b * N + n) * 4 + 0)
    py0 = tl.load(path_ptr + (b * N + n) * 4 + 1)
    px1 = tl.load(path_ptr + (b * N + n) * 4 + 2)
    py1 = tl.load(path_ptr + (b * N + n) * 4 + 3)

    for a0 in range(0, A, BLOCK_A):
        ai = a0 + tl.arange(0, BLOCK_A)
        am = ai < A
        ab = b * A + ai
        # 车道级 span 预筛：agent 全程 span±半径 vs ego 路径 bbox
        # （含投影余量）——不相交车道的事件载入全部跳过
        sx0 = tl.load(span_ptr + ab * 4 + 0, mask=am, other=1e30)
        sy0 = tl.load(span_ptr + ab * 4 + 1, mask=am, other=1e30)
        sx1 = tl.load(span_ptr + ab * 4 + 2, mask=am, other=-1e30)
        sy1 = tl.load(span_ptr + ab * 4 + 3, mask=am, other=-1e30)
        lane_live = am & (sx0 <= px1) & (sx1 >= px0) & (sy0 <= py1) & (sy1 >= py0)

        for t in range(0, T_EV):
            base = base_t + t
            cx = tl.load(center_ptr + base * 2 + 0)
            cy = tl.load(center_ptr + base * 2 + 1)
            rx = tl.load(rear_ptr + base * 2 + 0)
            ry = tl.load(rear_ptr + base * 2 + 1)
            e0x = tl.load(axes_ptr + base * 4 + 0)
            e0y = tl.load(axes_ptr + base * 4 + 1)
            e1x = tl.load(axes_ptr + base * 4 + 2)
            e1y = tl.load(axes_ptr + base * 4 + 3)
            speed = tl.load(speed_ptr + base)

            # ego 角点半长（未平移不变）+ 半对角（早退半径）
            pr0 = 0.0
            pr1 = 0.0
            cbase = base * 8
            for ci in tl.static_range(4):
                cxr = tl.load(corners_ptr + cbase + ci * 2 + 0)
                cyr = tl.load(corners_ptr + cbase + ci * 2 + 1)
                dxr = cxr - cx
                dyr = cyr - cy
                pr0 = tl.maximum(pr0, tl.abs(dxr * e0x + dyr * e0y))
                pr1 = tl.maximum(pr1, tl.abs(dxr * e1x + dyr * e1y))
            r_e = tl.sqrt(pr0 * pr0 + pr1 * pr1)

            for si in tl.static_range(4):
                fut = si * 3  # FUTURE_TIME_IDCS=(0,3,6,9) 整数帧（10Hz）
                f = t + fut
                abf = (b * A + ai) * T_BOX + f
                bm = am & lane_live
                bx = tl.load(boxes_ptr + abf * 5 + 0, mask=bm, other=0.0)
                by = tl.load(boxes_ptr + abf * 5 + 1, mask=bm, other=0.0)
                bhl = tl.load(boxes_ptr + abf * 5 + 3, mask=bm, other=0.0) * 0.5
                bhw = tl.load(boxes_ptr + abf * 5 + 4, mask=bm, other=0.0) * 0.5
                vld = tl.load(valid_ptr + abf, mask=bm, other=0) != 0

                sh = speed * (fut * 0.1)
                cxp = cx + e0x * sh
                cyp = cy + e0y * sh

                # 早退预筛：中心距 > r_e + r_a + τ ⇒ gap 必 > τ，
                # 非贴边带（内存流量只花在 nearish lane）
                r_a = tl.sqrt(bhl * bhl + bhw * bhw)
                dx0 = bx - cxp
                dy0 = by - cyp
                lim = r_e + r_a + BAND_TAU
                nearish = vld & bm & (dx0 * dx0 + dy0 * dy0 <= lim * lim)

                # 贴边带内 lane 才载 heading + 三角（其余 lane 用
                # 零值算术，出口被 nearish 屏蔽）
                bah = tl.load(boxes_ptr + abf * 5 + 2, mask=nearish, other=0.0)
                n0x = tl.cos(bah)
                n0y = tl.sin(bah)
                n1x = -n0y
                n1y = n0x

                # 四轴分离间隙（gap<=0 接触；gap<=τ 贴边带）
                relx = bx - cxp
                rely = by - cyp
                nc0 = relx * e0x + rely * e0y
                nc1 = relx * e1x + rely * e1y
                half0 = bhl * tl.abs(n0x * e0x + n0y * e0y) + bhw * tl.abs(n1x * e0x + n1y * e0y)
                half1 = bhl * tl.abs(n0x * e1x + n0y * e1y) + bhw * tl.abs(n1x * e1x + n1y * e1y)
                gap = tl.maximum(tl.abs(nc0) - (pr0 + half0), tl.abs(nc1) - (pr1 + half1))
                # agent 轴组：必须用投影中心 (cxp,cyp)——平移后
                # 的 box 在 agent 轴上的投影（用 (cx,cy) 会系统性
                # 抬高 si>0 事件的 gap，2026-09-25 实测全零事故）
                q0 = (cxp - bx) * n0x + (cyp - by) * n0y
                q1 = (cxp - bx) * n1x + (cyp - by) * n1y
                he0 = pr0 * tl.abs(e0x * n0x + e0y * n0y) + pr1 * tl.abs(e1x * n0x + e1y * n0y)
                he1 = pr0 * tl.abs(e0x * n1x + e0y * n1y) + pr1 * tl.abs(e1x * n1x + e1y * n1y)
                gap = tl.maximum(gap, tl.abs(q0) - (bhl + he0))
                gap = tl.maximum(gap, tl.abs(q1) - (bhw + he1))
                contact = nearish & (gap <= 0)
                band = nearish & (gap <= BAND_TAU)
                mval = tl.where(contact, 1, tl.where(band, 2, 0)).to(tl.int8)

                # 定责三态（gate 由聚合层并入）：ahead=2 / behind=0 /
                # mid=1。相对角 = ego 后轴 t 帧航向 vs 事件帧质心
                vgx = bx - rx
                vgy = by - ry
                nrm2 = vgx * vgx + vgy * vgy
                dot = tl.where(nrm2 > 0,
                               (e0x * vgx + e0y * vgy) / tl.sqrt(tl.maximum(nrm2, 1e-24)),
                               0.0)
                fval = tl.where(dot > COS30, 2, tl.where(dot < COS150, 0, 1)).to(tl.int8)

                e_idx = t * 4 + si
                o_base = ((b * N + n) * T_EV * 4 + e_idx) * A + ai
                tl.store(mask_ptr + o_base, mval, mask=am)
                tl.store(fault_ptr + o_base, fval, mask=am)


def triton_ttc_masks(corners, center, rear, axes, h2, speed, boxes, valid, t_ev):
    """→ (mask (B,N,T_EV,4,A) int8, fault (B,N,T_EV,4,A) int8)。
    mask: 0=miss / 1=contact / 2=near；fault: 0=behind / 1=mid /
    2=ahead。异常由调用方捕获回退。

    车道级 span 预筛（wrapper 预计算）：agent 全程 span±外接半径
    vs ego 路径 bbox（后轴轨迹 ± max_speed×0.9s 投影 + r_e）——
    不相交车道的事件载入全部跳过（扫描流量是 mask kernel 主成本）。"""
    B, N, T = speed.shape
    T_BOX = boxes.shape[2]
    A = boxes.shape[1]
    device = speed.device
    mask = torch.zeros(B, N, t_ev, 4, A, dtype=torch.int8, device=device)
    fault = torch.zeros(B, N, t_ev, 4, A, dtype=torch.int8, device=device)
    with torch.no_grad():
        ac = boxes[..., :2]                                  # (B,A,T,2)
        ra = torch.sqrt((boxes[..., 3] / 2) ** 2 + (boxes[..., 4] / 2) ** 2)  # (B,A,T)
        ra_max = ra.amax(dim=2)                              # (B,A)
        span = torch.stack([ac[..., 0].amin(dim=2) - ra_max,
                            ac[..., 1].amin(dim=2) - ra_max,
                            ac[..., 0].amax(dim=2) + ra_max,
                            ac[..., 1].amax(dim=2) + ra_max], dim=-1)  # (B,A,4)
        # 半径必须覆盖"后轴→box 最远点"= 1.461（后轴-中心距）+
        # 半对角——漏掉 1.461 会剪掉贴边车道（2026-09-25 实测）
        r_e = 1.461 + (2.588 ** 2 + 1.1485 ** 2) ** 0.5
        v_max = speed.amax(dim=2)                            # (B,N)
        proj = v_max * 0.9 + 0.05                            # (B,N) 投影+带余量
        rc = rear.contiguous()                               # (B,N,T,2)
        path = torch.stack([rc[..., 0].amin(dim=2) - proj - r_e,
                            rc[..., 1].amin(dim=2) - proj - r_e,
                            rc[..., 0].amax(dim=2) + proj + r_e,
                            rc[..., 1].amax(dim=2) + proj + r_e], dim=-1)  # (B,N,4)
    grid = (B * N,)
    _ttc_mask_kernel[grid](
        corners.contiguous(), center.contiguous(), rear.contiguous(),
        axes.contiguous(), h2.contiguous(), speed.contiguous(),
        boxes.contiguous(), valid.contiguous().view(torch.uint8),
        span.contiguous().float(), path.contiguous().float(),
        B, N, T, T_BOX, t_ev, A, mask, fault,
        BLOCK_A=256, COS30=COS30, COS150=COS150, BAND_TAU=0.05,
    )
    return mask, fault
