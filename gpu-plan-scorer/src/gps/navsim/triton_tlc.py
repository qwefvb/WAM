"""TLC poly-poly 相交（ego box vs 红灯 connector 面）——Triton 融合
kernel（fp32），事件空间版。

语义 = tlc_ddc 的 (b)+(c) 段（顶点∈闭盒 ∨ 边对相交含共线触碰），
与 shapely `intersects`（接触=相交）parity 锚定。

事件空间设计：事件 = (面 f, 帧 t, 候选 n)——f 的所有 (n,t) 行
（164k 量级）一次性进 kernel；bbox 不相交的事件在 kernel 内**首部
早退**（省全部顶点循环）——python 侧零收集循环、零 nonzero 同步。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tlc_kernel(
    ev_face_ptr,   # (E,) int64 面索引（flat 表）
    ev_row_ptr,    # (E,) int64 行 = b*N+n
    ev_t_ptr,      # (E,) int64 帧 t
    corners_ptr,   # (B*N*T, 8) fp32 ego 角点 flat
    frame_ptr,     # (B*N*T, 4) fp32 [e0x,e0y,e1x,e1y]
    h_ptr,         # (B*N*T, 2) fp32 [h0,h1]
    center_ptr,    # (B*N*T, 2) fp32
    fbbox_ptr,     # (F, 4) fp32 [minx,miny,maxx,maxy]
    verts_ptr,     # (ΣV,2) fp32 面顶点 flat
    offs_ptr,      # (F+1,) int64
    E, T,
    out_ptr,       # (E,) int8
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= E:
        return
    f = tl.load(ev_face_ptr + pid)
    row = tl.load(ev_row_ptr + pid)
    t = tl.load(ev_t_ptr + pid)
    base = row * T + t

    cbase = base * 8
    px0 = tl.load(corners_ptr + cbase + 0)
    py0 = tl.load(corners_ptr + cbase + 1)
    px1 = tl.load(corners_ptr + cbase + 2)
    py1 = tl.load(corners_ptr + cbase + 3)
    px2 = tl.load(corners_ptr + cbase + 4)
    py2 = tl.load(corners_ptr + cbase + 5)
    px3 = tl.load(corners_ptr + cbase + 6)
    py3 = tl.load(corners_ptr + cbase + 7)

    # bbox 早退：ego box bbox vs 面 bbox（接触=相交，闭区间）
    ex0 = tl.minimum(tl.minimum(px0, px1), tl.minimum(px2, px3))
    ey0 = tl.minimum(tl.minimum(py0, py1), tl.minimum(py2, py3))
    ex1 = tl.maximum(tl.maximum(px0, px1), tl.maximum(px2, px3))
    ey1 = tl.maximum(tl.maximum(py0, py1), tl.maximum(py2, py3))
    fx0 = tl.load(fbbox_ptr + f * 4 + 0)
    fy0 = tl.load(fbbox_ptr + f * 4 + 1)
    fx1 = tl.load(fbbox_ptr + f * 4 + 2)
    fy1 = tl.load(fbbox_ptr + f * 4 + 3)
    if (ex0 > fx1) | (ex1 < fx0) | (ey0 > fy1) | (ey1 < fy0):
        tl.store(out_ptr + pid, 0)
        return

    v0 = tl.load(offs_ptr + f)
    v1 = tl.load(offs_ptr + f + 1)
    n = v1 - v0

    cx = tl.load(center_ptr + base * 2 + 0)
    cy = tl.load(center_ptr + base * 2 + 1)
    e0x = tl.load(frame_ptr + base * 4 + 0)
    e0y = tl.load(frame_ptr + base * 4 + 1)
    e1x = tl.load(frame_ptr + base * 4 + 2)
    e1y = tl.load(frame_ptr + base * 4 + 3)
    h0 = tl.load(h_ptr + base * 2 + 0)
    h1 = tl.load(h_ptr + base * 2 + 1)

    hit = 0
    for vs in range(0, n, BLOCK_V):
        vi = vs + tl.arange(0, BLOCK_V)
        vm = vi < n
        vx1 = tl.load(verts_ptr + (v0 + vi) * 2 + 0, mask=vm, other=0.0)
        vy1 = tl.load(verts_ptr + (v0 + vi) * 2 + 1, mask=vm, other=0.0)
        vj = tl.where(vi + 1 < n, vi + 1, 0)   # 环边 wrap
        vx2 = tl.load(verts_ptr + (v0 + vj) * 2 + 0, mask=vm, other=0.0)
        vy2 = tl.load(verts_ptr + (v0 + vj) * 2 + 1, mask=vm, other=0.0)

        # (b) 顶点 ∈ 闭盒（接触=相交）
        relx = vx1 - cx
        rely = vy1 - cy
        u0 = relx * e0x + rely * e0y
        u1 = relx * e1x + rely * e1y
        vin = (tl.abs(u0) <= h0) & (tl.abs(u1) <= h1) & vm
        hit += tl.sum(vin.to(tl.int32), axis=0)

        # (c) 4 边 × V 边：ccw 跨立 + 共线触碰（CLRS on-segment）
        for k in range(0, 4):
            if k == 0:
                sax = px0; say = py0; sbx = px1; sby = py1
            elif k == 1:
                sax = px1; say = py1; sbx = px2; sby = py2
            elif k == 2:
                sax = px2; say = py2; sbx = px3; sby = py3
            else:
                sax = px3; say = py3; sbx = px0; sby = py0
            d1 = (say - vy1) * (vx2 - vx1) - (vy2 - vy1) * (sax - vx1)
            d2 = (say - vy2) * (vx2 - vx1) - (vy2 - vy1) * (sax - vx2)
            d3 = (vy1 - say) * (sbx - sax) - (sby - say) * (vx1 - sax)
            d4 = (vy2 - say) * (sbx - sax) - (sby - say) * (vx2 - sax)
            strict = (d1 * d2 < 0) & (d3 * d4 < 0)
            os1 = ((tl.minimum(vx1, vx2) <= sax) & (sax <= tl.maximum(vx1, vx2)) &
                   (tl.minimum(vy1, vy2) <= say) & (say <= tl.maximum(vy1, vy2)))
            os2 = ((tl.minimum(vx1, vx2) <= sbx) & (sbx <= tl.maximum(vx1, vx2)) &
                   (tl.minimum(vy1, vy2) <= sby) & (sby <= tl.maximum(vy1, vy2)))
            os3 = ((tl.minimum(sax, sbx) <= vx1) & (vx1 <= tl.maximum(sax, sbx)) &
                   (tl.minimum(say, sby) <= vy1) & (vy1 <= tl.maximum(say, sby)))
            os4 = ((tl.minimum(sax, sbx) <= vx2) & (vx2 <= tl.maximum(sax, sbx)) &
                   (tl.minimum(say, sby) <= vy2) & (vy2 <= tl.maximum(say, sby)))
            touch = ((d1 == 0) & os1) | ((d2 == 0) & os2) | \
                    ((d3 == 0) & os3) | ((d4 == 0) & os4)
            hit += tl.sum(((strict | touch) & vm).to(tl.int32), axis=0)

    tl.store(out_ptr + pid, (hit > 0).to(tl.int8))


def triton_tlc_events(ev_face, ev_row, ev_t, corners_flat, frame, h2,
                      center, fbbox, verts, offs, T):
    """→ hit (E,) int8。异常由调用方捕获回退。"""
    E = ev_face.shape[0]
    device = ev_face.device
    out = torch.zeros(E, dtype=torch.int8, device=device)
    if E == 0:
        return out
    _tlc_kernel[(E,)](
        ev_face.to(torch.int64).contiguous(),
        ev_row.to(torch.int64).contiguous(),
        ev_t.to(torch.int64).contiguous(),
        corners_flat.contiguous(), frame.contiguous(), h2.contiguous(),
        center.contiguous(), fbbox.contiguous(), verts.contiguous(),
        offs.to(torch.int64).contiguous(), E, T, out, BLOCK_V=128,
    )
    return out
