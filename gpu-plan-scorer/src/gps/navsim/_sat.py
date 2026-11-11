"""OBB SAT 分离判定（TTC/碰撞链共享原语）。

语义：sep=True ⟺ **严格分离**（任一轴间隙>0 ⇒ 不相交）；接触
（间隙=0）= 相交，与 devkit shapely `intersects` 边界语义一致
（fp32 `>` 比较保证严格性，与 torch SAT 链同精度域）。

张量约定（事件导向，统一广播形态）：
- ego 帧数据 center/e0/e1 (B,N,T,2)、h0/h1 (B,N,T,1)——center
  可为平移后中心（事件投影：center + e0·speed·Δt）；
- agent_c (B,1,Ts,A,2)（Ts=T 逐时刻 / Ts=1 静态广播）；
- agent 静态几何 n0/n1 (B,1,1,A,2)、bhl/bhw (B,1,1,A,1)
  （box0 存全长全宽，调用前 /2）。
- 输出 sep (B,N,T,A)。
"""
import torch


def ego_frame(corners: torch.Tensor):
    """(B,N,T,4,2) 角点（序 [FL, RL, RR, FR]）→ (center, e0, e1, h0, h1)。"""
    center = corners.mean(dim=-2)                       # (B,N,T,2)
    e0 = corners[..., 0, :] - corners[..., 1, :]        # FL-RL 纵向
    e1 = corners[..., 0, :] - corners[..., 3, :]        # FL-FR 横向
    e0 = e0 / e0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d = corners - center.unsqueeze(-2)
    h0 = (d * e0.unsqueeze(-2)).sum(-1).abs().amax(dim=-1).unsqueeze(-1)  # (B,N,T,1)
    h1 = (d * e1.unsqueeze(-2)).sum(-1).abs().amax(dim=-1).unsqueeze(-1)
    return center, e0, e1, h0, h1


def agent_frame_ft(box: torch.Tensor):
    """逐帧版 agent_frame：(B,A,T,5) → (n0, n1, bhl, bhw)，统一
    广播形态 (B,1,T,A,·)（devkit 打分帧轴逐帧几何）。"""
    ang = box[..., 2]                                    # (B,A,T)
    ca, sa = torch.cos(ang), torch.sin(ang)
    n0 = torch.stack([ca, sa], dim=-1).permute(0, 2, 1, 3)[:, None]      # (B,1,T,A,2)
    n1 = torch.stack([-sa, ca], dim=-1).permute(0, 2, 1, 3)[:, None]
    bhl = (box[..., 3] / 2).permute(0, 2, 1)[..., None][:, None]        # (B,1,T,A,1)
    bhw = (box[..., 4] / 2).permute(0, 2, 1)[..., None][:, None]
    return n0, n1, bhl, bhw


def sat_sep(center: torch.Tensor, e0: torch.Tensor, e1: torch.Tensor,
            h0: torch.Tensor, h1: torch.Tensor,
            agent_c: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor,
            bhl: torch.Tensor, bhw: torch.Tensor) -> torch.Tensor:
    """SAT 四轴分离判定 → sep (B,N,T,A) bool。

    全链 keepdim（末维=1）避免半长乘积的广播错位，出口 squeeze。
    """
    eg = center.unsqueeze(-2)   # (B,N,T,1,2)
    e0e = e0.unsqueeze(-2)      # (B,N,T,1,2)
    e1e = e1.unsqueeze(-2)
    h0e = h0.unsqueeze(-1)      # (B,N,T,1,1)
    h1e = h1.unsqueeze(-1)

    rel = agent_c - eg  # (B,1,Ts,A,2) − (B,N,T,1,2) → (B,N,T,A,2)

    # ego 轴（keepdim → (B,N,T,A,1)）
    r0 = (rel * e0e).sum(-1, keepdim=True)
    r1 = (rel * e1e).sum(-1, keepdim=True)
    a0_on_e0 = (n0 * e0e).sum(-1, keepdim=True).abs()
    a1_on_e0 = (n1 * e0e).sum(-1, keepdim=True).abs()
    a0_on_e1 = (n0 * e1e).sum(-1, keepdim=True).abs()
    a1_on_e1 = (n1 * e1e).sum(-1, keepdim=True).abs()
    sep = (r0.abs() > h0e + bhl * a0_on_e0 + bhw * a1_on_e0) | \
          (r1.abs() > h1e + bhl * a0_on_e1 + bhw * a1_on_e1)
    # agent 轴
    r0a = (rel * n0).sum(-1, keepdim=True)
    r1a = (rel * n1).sum(-1, keepdim=True)
    e0_on_a0 = (e0e * n0).sum(-1, keepdim=True).abs()
    e1_on_a0 = (e1e * n0).sum(-1, keepdim=True).abs()
    e0_on_a1 = (e0e * n1).sum(-1, keepdim=True).abs()
    e1_on_a1 = (e1e * n1).sum(-1, keepdim=True).abs()
    sep = sep | (r0a.abs() > bhl + h0e * e0_on_a0 + h1e * e1_on_a0) | \
                (r1a.abs() > bhw + h0e * e0_on_a1 + h1e * e1_on_a1)
    return sep.squeeze(-1)


def contact_rejudge_fp64(traj64: torch.Tensor, agent_boxes64: torch.Tensor,
                         valid: torch.Tensor, band: torch.Tensor,
                         colliding_fp32: torch.Tensor = None,
                         rear_to_center: float = 1.461,
                         h0e: float = 2.588, h1e: float = 1.1485):
    """fp64 SAT 重判贴边带 (b,n,t,a) 对（接触=碰撞，devkit intersects
    口径）——修正 fp32 SAT 边界翻转（**双向**）。

    候选 = band（kernel/torch 链按 |gap|<=τ 标记，τ=0.05m——局部
    坐标 fp32 ulp ~3e-5m 的保守倍数，同 contains 的 BOUNDARY_BAND
    依据）∪ colliding_fp32（保险）。带外对间隙 > τ、fp32/fp64 判定
    必一致，保留原判。2026-09-25 e2e wobble 压测实证 fp32 贴边段
    每周期翻转 2 帧。

    traj64: (B,N,T,3) 后轴位姿（已局部化）；agent_boxes64:
    (B,A,T,5) 逐帧 box（已局部化）；valid: (B,A,T)；
    band/colliding_fp32: (B,N,T,A)。返回重判后的 (B,N,T,A)。
    """
    B, N, T, _ = traj64.shape
    A = agent_boxes64.shape[1]
    device = traj64.device
    cand = band if colliding_fp32 is None else (band | colliding_fp32)
    out = torch.zeros(B, N, T, A, dtype=torch.bool, device=device)
    idx = cand.nonzero(as_tuple=False)                     # (K,4)
    K = idx.shape[0]
    if K == 0:
        return out
    bi, ni, ti, ai = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]

    # fp64 四轴 SAT（与 kernel 同式，接触=碰撞：min margin >= 0）
    hh = traj64[bi, ni, ti, 2]
    e0x, e0y = torch.cos(hh), torch.sin(hh)
    e1x, e1y = -e0y, e0x
    ecx = traj64[bi, ni, ti, 0] + rear_to_center * e0x
    ecy = traj64[bi, ni, ti, 1] + rear_to_center * e0y
    bcx = agent_boxes64[bi, ai, ti, 0]
    bcy = agent_boxes64[bi, ai, ti, 1]
    bah = agent_boxes64[bi, ai, ti, 2]
    bhl = agent_boxes64[bi, ai, ti, 3] / 2
    bhw = agent_boxes64[bi, ai, ti, 4] / 2
    n0x, n0y = torch.cos(bah), torch.sin(bah)
    n1x, n1y = -n0y, n0x
    relx, rely = bcx - ecx, bcy - ecy
    m1 = h0e + bhl * (n0x * e0x + n0y * e0y).abs() + bhw * (n1x * e0x + n1y * e0y).abs() \
        - (relx * e0x + rely * e0y).abs()
    m2 = h1e + bhl * (n0x * e1x + n0y * e1y).abs() + bhw * (n1x * e1x + n1y * e1y).abs() \
        - (relx * e1x + rely * e1y).abs()
    m3 = bhl + h0e * (e0x * n0x + e0y * n0y).abs() + h1e * (e1x * n0x + e1y * n0y).abs() \
        - (relx * n0x + rely * n0y).abs()
    m4 = bhw + h0e * (e0x * n1x + e0y * n1y).abs() + h1e * (e1x * n1x + e1y * n1y).abs() \
        - (relx * n1x + rely * n1y).abs()
    m = torch.minimum(torch.minimum(m1, m2), torch.minimum(m3, m4))
    out[bi, ni, ti, ai] = m >= 0                             # 接触=碰撞
    return out


def contact_rejudge_fp64_events(traj64: torch.Tensor, agent_boxes64: torch.Tensor,
                                mask: torch.Tensor,
                                rear_to_center: float = 1.461,
                                h0e: float = 2.588, h1e: float = 1.1485,
                                frame_interval: float = 0.1):
    """TTC 事件贴边带 fp64 SAT 重判（接触=碰撞，双向修正）。

    事件几何 = ego box（后轴位姿 + 航向×速度×(fut·0.1s) 平移）vs
    agent 逐帧 box（帧 t+fut）。候选 = mask>0（triton mask kernel
    的 contact∪near 贴边带）；带外 gap>τ 判定必一致。速度用 fp64
    前向差分（states_from_poses 单源约定）。

    traj64: (B,N,T,3)；agent_boxes64: (B,A,T,5)（均已局部化）；
    mask: (B,N,T_EV,4,A) int8。返回 contact (B,N,T_EV,4,A) bool。
    """
    B, N, T, _ = traj64.shape
    T_EV = mask.shape[2]
    A = mask.shape[4]
    device = traj64.device
    out = torch.zeros(B, N, T_EV, 4, A, dtype=torch.bool, device=device)
    idx = (mask > 0).nonzero(as_tuple=False)               # (K,5)
    K = idx.shape[0]
    if K == 0:
        return out
    bi, ni, ti, si, ai = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]
    fut = si * 3
    track_t = agent_boxes64.shape[2]
    f = (ti + fut).clamp(max=track_t - 1)

    # ego 事件投影（fp64）
    diff = traj64[:, :, 1:, :2] - traj64[:, :, :-1, :2]
    spd = torch.cat([diff.norm(dim=-1), diff[:, :, -1:].norm(dim=-1)],
                    dim=2) / frame_interval                # (B,N,T) 前向 fd
    h = traj64[bi, ni, ti, 2]
    e0x, e0y = torch.cos(h), torch.sin(h)
    e1x, e1y = -e0y, e0x
    sh = spd[bi, ni, ti] * (fut.to(torch.float64) * frame_interval)
    ecx = traj64[bi, ni, ti, 0] + rear_to_center * e0x + e0x * sh
    ecy = traj64[bi, ni, ti, 1] + rear_to_center * e0y + e0y * sh

    bcx = agent_boxes64[bi, ai, f, 0]
    bcy = agent_boxes64[bi, ai, f, 1]
    bah = agent_boxes64[bi, ai, f, 2]
    bhl = agent_boxes64[bi, ai, f, 3] / 2
    bhw = agent_boxes64[bi, ai, f, 4] / 2
    n0x, n0y = torch.cos(bah), torch.sin(bah)
    n1x, n1y = -n0y, n0x
    relx, rely = bcx - ecx, bcy - ecy
    m1 = h0e + bhl * (n0x * e0x + n0y * e0y).abs() + bhw * (n1x * e0x + n1y * e0y).abs() \
        - (relx * e0x + rely * e0y).abs()
    m2 = h1e + bhl * (n0x * e1x + n0y * e1y).abs() + bhw * (n1x * e1x + n1y * e1y).abs() \
        - (relx * e1x + rely * e1y).abs()
    m3 = bhl + h0e * (e0x * n0x + e0y * n0y).abs() + h1e * (e1x * n0x + e1y * n0y).abs() \
        - (relx * n0x + rely * n0y).abs()
    m4 = bhw + h0e * (e0x * n1x + e0y * n1y).abs() + h1e * (e1x * n1x + e1y * n1y).abs() \
        - (relx * n1x + rely * n1y).abs()
    m = torch.minimum(torch.minimum(m1, m2), torch.minimum(m3, m4))
    out[bi, ni, ti, si, ai] = m >= 0
    return out
