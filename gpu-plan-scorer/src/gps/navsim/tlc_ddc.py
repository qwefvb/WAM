"""NAVSIM TLC（traffic_light_compliance）+ DDC（driving_direction）
——GPU batch 实现。

TLC 语义锚（pdm_scorer.py L582-614）：逐帧 ego box polygon 与**红灯
lane-connector polygon**（t=0 状态快照、全程静态；devkit
_get_traffic_light_geometries 只收 route 上 status=RED 的 connector
整面）做 shapely `intersects`——接触=相交，任一帧相交 → 0.0，否则
1.0。乘性项。

DDC 语义锚（pdm_scorer.py L431-476）：
- oncoming_progress[t] = ‖center[t] − center[t−1]‖（t≥1），其中
  center = ego box 中心（后轴 + 1.461·航向）；
- **oncoming 判定 = 中心点不在任何 on-route lane 面内**（L359-361
  ——名字有误导，实际无航向参与）；且 INTERSECTION 帧清零
  （L450-457）；
- 滑窗（horizon = 1.0s / 0.1 = 10 步）窗口内进度和，取全时域 max：
  < 2.0 m → 1.0；< 6.0 m → 0.5；否则 0.0。乘性项。

poly-poly 相交的精确三段式（ego box 凸 vs connector 任意多边形，
接触=相交）：任一 ego 角 ∈ connector ∨ 任一 connector 顶点 ∈ ego
box ∨ 任一对边相交（含端点触碰）。
"""
import numpy as np
import torch

from gps.navsim.ego_areas import contains_points_any
from gps.navsim.ttc import REAR_TO_CENTER

DDC_HORIZON_STEPS = 10    # devkit driving_direction_horizon 1.0s / 0.1
DDC_COMPLIANCE_M = 2.0    # devkit config
DDC_VIOLATION_M = 6.0     # devkit config


def _contains_points_any_fp64(points_local: torch.Tensor,
                               point_scene: torch.Tensor,
                               geom) -> torch.Tensor:
    """Exact GPU polygon membership for DDC's threshold-sensitive masks.

    DDC compares a distance window against 2m/6m thresholds.  A fp32
    lane-boundary membership flip changes which displacement terms enter that
    window, even when all subsequent arithmetic is fp64.  Use the raw fp64
    geometry retained by ``SceneGeometry`` and its GPU torch pair path; this
    is still device-side execution and avoids a CPU fallback.
    """
    from gps.navsim.ego_areas import _pair_based_contains

    exact_geom = geom._fp64_geom()
    return _pair_based_contains(
        points_local.to(dtype=torch.float64), point_scene,
        exact_geom, len(exact_geom.offsets) - 1)


def _scene_onehot(b_idx: int, B: int, device) -> torch.Tensor:
    m = torch.zeros(B, dtype=torch.bool, device=device)
    m[b_idx] = True
    return m[:, None]


def _seg_intersect(p0, p1, q0, q1) -> torch.Tensor:
    """线段相交（含端点触碰）→ bool。p0/p1: (...,2)；q0/q1: (...,2)
    广播相容。标准 ccw 跨立测试（含共线触碰情形的边界包容）。"""
    def ccw(a, b, c):
        return ((c[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0])
                - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    d1 = ccw(q0, q1, p0)
    d2 = ccw(q0, q1, p1)
    d3 = ccw(p0, p1, q0)
    d4 = ccw(p0, p1, q1)
    strict = ((d1 * d2 < 0) & (d3 * d4 < 0))

    def _on_seg(a, b, c):
        # 共线前提下 c 落在 ab 线段内（含端点）——CLRS ON-SEGMENT
        return ((torch.minimum(a[..., 0], b[..., 0]) <= c[..., 0]) &
                (c[..., 0] <= torch.maximum(a[..., 0], b[..., 0])) &
                (torch.minimum(a[..., 1], b[..., 1]) <= c[..., 1]) &
                (c[..., 1] <= torch.maximum(a[..., 1], b[..., 1])))

    # 退化触碰（shapely intersects 包含）：共线 + 端点落段内
    touch = ((d1 == 0) & _on_seg(q0, q1, p0)) | ((d2 == 0) & _on_seg(q0, q1, p1)) | \
            ((d3 == 0) & _on_seg(p0, p1, q0)) | ((d4 == 0) & _on_seg(p0, p1, q1))
    return strict | touch


def traffic_light_compliance(traj: torch.Tensor, scene) -> torch.Tensor:
    """TLC 打分：(B,N) float32 ∈ {0,1}（任一帧 ego box ∩ **该帧激活**
    红灯面 → 0）。

    v3 逐帧激活（2026-09-25 收官评审 G7 修复）：devkit 红灯集合逐帧
    构建（update_detections_tracks 逐 idx 调
    _get_traffic_light_geometries；navsim_scenario 逐帧 is_red），
    旧 t=0 快照静态复用是未声明的乘性项偏差。事件 = (面, 候选)，
    ego box 取面的激活帧——量 ~faces×N（数千级），全程 **fp64**
    向量化（免 band 机器），三段式 = shapely intersects 语义：
    (a) 角∈面（even-odd） (b) 面顶点∈盒 (c) 边对相交含共线触碰。
    """
    from gps.navsim.ego_area_nc import ego_polygons_corners
    B, N, T, _ = traj.shape
    device = traj.device
    if scene.tl_geom is None or len(scene.tl_geom.offsets) == 1:
        return torch.ones(B, N, device=device)

    # fp64 局部坐标（真源精度；事件量小，无成本顾虑）
    traj64 = traj.clone()
    traj64[..., :2] = traj64[..., :2] - scene.grid_origins[:, None, None, :]
    corners = ego_polygons_corners(traj64)             # (B,N,T,4,2) fp64
    center, e0, e1, _, _ = _ego_frame64(corners)

    verts = scene.tl_geom.vertices.double()            # (ΣV,2) 局部 fp64
    offs = scene.tl_geom.offsets
    face_frame = scene.tl_face_frame                   # (Ftot,)
    Ftot = face_frame.shape[0]
    face_scene = torch.as_tensor(
        np.repeat(np.arange(B), scene.tl_geom.scene_poly_count.cpu().numpy()),
        dtype=torch.long, device=device)               # (Ftot,)
    lens = (offs[1:] - offs[:-1])                      # (Ftot,)
    Vmax = int(lens.max()) if Ftot else 0
    if Ftot == 0:
        return torch.ones(B, N, device=device)

    # 事件 = (面, 候选)：ego box 帧 = 面激活帧
    ev_face = torch.arange(Ftot, device=device).repeat_interleave(N)
    ev_n = torch.arange(N, device=device).repeat(Ftot)
    ev_b = face_scene.repeat_interleave(N)
    ev_f = face_frame.repeat_interleave(N).clamp(max=T - 1)
    K = ev_face.shape[0]

    # ego box（事件帧）
    idx = (ev_b, ev_n, ev_f)
    box = corners[idx]                                  # (K,4,2)
    cxy = center[idx]                                   # (K,2)
    ee0 = e0[idx]                                       # (K,2)
    ee1 = e1[idx]
    h0 = ((box - cxy[:, None]) * ee0[:, None]).sum(-1).abs().amax(dim=-1)  # (K,)
    h1 = ((box - cxy[:, None]) * ee1[:, None]).sum(-1).abs().amax(dim=-1)

    # bbox 预筛（接触必 bbox 相交）——padded 环张量 (K,Vmax,2) 是
    # 内存爆点（K=面×候选、Vmax 全批最大环长），先缩 K 再展开
    fbb = scene.tl_geom.bboxes.double()[ev_face]           # (K,4)
    ex0 = box[..., 0].min(dim=-1).values
    ey0 = box[..., 1].min(dim=-1).values
    ex1 = box[..., 0].max(dim=-1).values
    ey1 = box[..., 1].max(dim=-1).values
    keep = ((ex0 <= fbb[:, 2]) & (ex1 >= fbb[:, 0]) &
            (ey0 <= fbb[:, 3]) & (ey1 >= fbb[:, 1]))
    ksel = keep.nonzero(as_tuple=False)[:, 0]
    if ksel.numel() == 0:
        return torch.ones(B, N, device=device)
    box = box[ksel]; cxy = cxy[ksel]; ee0 = ee0[ksel]; ee1 = ee1[ksel]
    h0 = h0[ksel]; h1 = h1[ksel]
    ev_face = ev_face[ksel]; ev_b = ev_b[ksel]; ev_n = ev_n[ksel]
    K = ksel.shape[0]

    # 事件分块（CHUNK 内 padded 环临时驻留缓存；不分块时 (K,Vmax)
    # fp64 临时 ~76MB×60 次逐元素过 = 39ms 访存病，2026-09-25 实测）
    CHUNK = 2048
    hit = torch.zeros(K, dtype=torch.bool, device=device)
    # 全量另存——循环内重绑定短名后不能再用短名切片（第二块会切成
    # 空，2026-09-25 实测）
    box_all, cxy_all = box, cxy
    ee0_all, ee1_all = ee0, ee1
    h0_all, h1_all = h0, h1
    ef_all = ev_face
    for k0 in range(0, K, CHUNK):
        k1 = min(K, k0 + CHUNK)
        Kc = k1 - k0
        box = box_all[k0:k1]; cxy = cxy_all[k0:k1]
        ee0 = ee0_all[k0:k1]; ee1 = ee1_all[k0:k1]
        h0 = h0_all[k0:k1]; h1 = h1_all[k0:k1]
        ev_face = ef_all[k0:k1]

        # 面顶点 padded (K,Vmax,2) + 有效掩码
        vidx = torch.arange(Vmax, device=device)[None, :] + offs[ev_face][:, None]
        vmask = torch.arange(Vmax, device=device)[None, :] < lens[ev_face][:, None]
        vidx = vidx.clamp(max=verts.shape[0] - 1)
        ring = verts[vidx]                                  # (K,Vmax,2)
        rx, ry = ring[..., 0], ring[..., 1]

        # 环边 (rx,ry)→(nx,ny)：下一顶点（wrap 回 0）——提出角点环
        nxt = torch.arange(Vmax, device=device)[None, :] + 1
        nidx = torch.where(nxt < lens[ev_face][:, None], nxt, 0)
        nx = torch.gather(rx, 1, nidx)
        ny = torch.gather(ry, 1, nidx)
        dy = ny - ry
        denom = torch.where(dy.abs() > 0, dy, torch.ones_like(dy))
        # (a) ego 角点 ∈ 面（even-odd，fp64）——dy=0 边不跨立（straddle
        # 自动 False），除法退化值由 denom 掩蔽
        corners_in = torch.zeros(Kc, dtype=torch.bool, device=device)
        for ci in range(4):
            px = box[:, ci, 0][:, None]
            py = box[:, ci, 1][:, None]
            straddle = (ry > py) != (ny > py)
            xint = rx + (py - ry) * (nx - rx) / denom
            cross = straddle & (px < xint) & vmask
            corners_in |= (cross.sum(dim=1) % 2) == 1

        # (b) 面顶点 ∈ 盒（凸盒轴判别）
        relx = rx - cxy[:, 0][:, None]
        rely = ry - cxy[:, 1][:, None]
        u0 = relx * ee0[:, 0][:, None] + rely * ee0[:, 1][:, None]
        u1 = relx * ee1[:, 0][:, None] + rely * ee1[:, 1][:, None]
        vert_in = vmask & (u0.abs() <= h0[:, None] + 0) & (u1.abs() <= h1[:, None] + 0)
        vert_in_any = vert_in.any(dim=1)

        # (c) 边对相交（4×V：ccw 跨立 + 共线触碰，CLRS）
        p0 = box[:, 0]; p1 = box[:, 1]; p2 = box[:, 2]; p3 = box[:, 3]
        edge_hit = torch.zeros(Kc, dtype=torch.bool, device=device)
        for (pa, pb) in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
            q0x, q0y = rx, ry
            q1x, q1y = nx, ny
            ax, ay = pa[:, 0][:, None], pa[:, 1][:, None]
            bx, by = pb[:, 0][:, None], pb[:, 1][:, None]
            d1 = (ay - q0y) * (q1x - q0x) - (q1y - q0y) * (ax - q0x)
            # 逐式 CLRS 四方向（d2 用 a vs q1 端点）
            d2 = (ay - q1y) * (q1x - q0x) - (q1y - q0y) * (ax - q1x)
            d3 = (q0y - ay) * (bx - ax) - (by - ay) * (q0x - ax)
            d4 = (q1y - ay) * (bx - ax) - (by - ay) * (q1x - ax)
            strict = (d1 * d2 < 0) & (d3 * d4 < 0)
            os1 = ((torch.minimum(q0x, q1x) <= ax) & (ax <= torch.maximum(q0x, q1x)) &
                   (torch.minimum(q0y, q1y) <= ay) & (ay <= torch.maximum(q0y, q1y)))
            os2 = ((torch.minimum(q0x, q1x) <= bx) & (bx <= torch.maximum(q0x, q1x)) &
                   (torch.minimum(q0y, q1y) <= by) & (by <= torch.maximum(q0y, q1y)))
            os3 = ((torch.minimum(ax, bx) <= q0x) & (q0x <= torch.maximum(ax, bx)) &
                   (torch.minimum(ay, by) <= q0y) & (q0y <= torch.maximum(ay, by)))
            os4 = ((torch.minimum(ax, bx) <= q1x) & (q1x <= torch.maximum(ax, bx)) &
                   (torch.minimum(ay, by) <= q1y) & (q1y <= torch.maximum(ay, by)))
            touch = ((d1 == 0) & os1) | ((d2 == 0) & os2) | \
                    ((d3 == 0) & os3) | ((d4 == 0) & os4)
            edge_hit |= ((strict | touch) & vmask).any(dim=1)
        hit[k0:k1] = corners_in | vert_in_any | edge_hit
    acc = torch.zeros(B * N, dtype=torch.int8, device=device)
    acc.index_add_(0, ev_b * N + ev_n, hit.to(torch.int8))
    return (acc.view(B, N) == 0).float()


def _ego_frame64(corners):
    """fp64 版 ego_frame（同 _sat.ego_frame 语义）。"""
    center = corners.mean(dim=-2)
    e0 = corners[..., 0, :] - corners[..., 1, :]
    e1 = corners[..., 0, :] - corners[..., 3, :]
    e0 = e0 / e0.norm(dim=-1, keepdim=True).clamp(min=1e-300)
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=1e-300)
    d = corners - center.unsqueeze(-2)
    h0 = (d * e0.unsqueeze(-2)).sum(-1).abs().amax(dim=-1).unsqueeze(-1)
    h1 = (d * e1.unsqueeze(-2)).sum(-1).abs().amax(dim=-1).unsqueeze(-1)
    return center, e0, e1, h0, h1


def driving_direction_compliance(traj: torch.Tensor, scene,
                                 isect_center: torch.Tensor = None) -> torch.Tensor:
    """DDC 打分：(B,N) float32 ∈ {0, 0.5, 1}。"""
    from gps.navsim.ego_areas import contains_points_any
    B, N, T, _ = traj.shape
    device = traj.device
    # Keep the progress arithmetic in fp64.  The CPU scorer computes ego
    # center displacements from global float64 states; reducing the same
    # values to local fp32 can move a borderline 2m/6m window across a DDC
    # threshold.  Only the polygon membership query below uses fp32.
    traj64 = traj.to(dtype=torch.float64)
    local64 = traj64.clone()
    local64[..., :2] = local64[..., :2] - scene.grid_origins[:, None, None, :]
    h = local64[..., 2]
    centers = local64[..., :2] + REAR_TO_CENTER * torch.stack(
        [torch.cos(h), torch.sin(h)], dim=-1)          # (B,N,T,2)
    centers_global = traj64[..., :2] + REAR_TO_CENTER * torch.stack(
        [torch.cos(traj64[..., 2]), torch.sin(traj64[..., 2])], dim=-1)

    pts_scene = torch.arange(B, device=device).repeat_interleave(N * T)
    on_route = _contains_points_any_fp64(
        centers.reshape(-1, 2), pts_scene, scene.route_lane_geom
    ).reshape(B, N, T)
    if isect_center is None:
        isect_center = _contains_points_any_fp64(
            centers.reshape(-1, 2), pts_scene, scene.isect_geom
        ).reshape(B, N, T)
    oncoming_mask = ~on_route                          # devkit L359-361

    step = torch.zeros(B, N, T, device=device)
    step[:, :, 1:] = (centers_global[:, :, 1:] - centers_global[:, :, :-1]).norm(dim=-1)
    # The authoritative CPU scorer masks only on-route progress.  Although
    # the intersection mask is also computed for TTC/TLC consumers, it is
    # not applied in PDMScorer._calculate_driving_direction_compliance.
    keep = oncoming_mask
    step = step * keep

    # 滑窗和 [max(0,t-10), t]（**含两端 11 帧**）：cumsum 差分。
    # 2026-09-25 收官评审 G2：旧式 win[t]=c[t]-c[t-10]=Σ[t-9..t] 只
    # 10 帧，恒少一帧——devkit 是 oncoming_progress[:, max(0,t-10):
    # t+1].sum()（t≥10 时 t-10..t 共 11 帧）。win[t] = c[t]-c[t-11]。
    c = step.cumsum(dim=2)
    win = c.clone()
    W = DDC_HORIZON_STEPS + 1
    win[:, :, W:] = c[:, :, W:] - c[:, :, :-W]
    max_prog = win.amax(dim=2)                          # (B,N)
    return torch.where(max_prog < DDC_COMPLIANCE_M, torch.ones_like(max_prog),
                       torch.where(max_prog < DDC_VIOLATION_M,
                                   torch.full_like(max_prog, 0.5),
                                   torch.zeros_like(max_prog)))


def _tlc_hit_torch(corners_k, frame, h2, center, verts, offs, face_idx):
    """torch 回退：(K,4,2) 事件行 → hit (K,) int8（与 kernel 逐式）。"""
    K = corners_k.shape[0]
    device = corners_k.device
    out = torch.zeros(K, dtype=torch.int8, device=device)
    e0 = frame[:, :2]
    e1 = frame[:, 2:]
    for f in torch.unique(face_idx):
        sel = (face_idx == f).nonzero(as_tuple=False)[:, 0]
        v = verts[offs[int(f)]:offs[int(f) + 1]]
        if v.shape[0] < 2:
            continue
        cb = corners_k[sel]
        cen = center[sel]
        e0g = e0[sel]
        e1g = e1[sel]
        h0g = h2[sel, 0:1]
        h1g = h2[sel, 1:2]
        rel = v[None, :, :] - cen[:, None, :]
        u0 = (rel * e0g[:, None, :]).sum(-1)
        u1 = (rel * e1g[:, None, :]).sum(-1)
        res = ((u0.abs() <= h0g) & (u1.abs() <= h1g)).any(dim=-1)
        p0 = cb.unsqueeze(-2)
        p1 = torch.roll(cb, -1, dims=-2).unsqueeze(-2)
        qq0 = v.view(1, 1, -1, 2)
        qq1 = torch.cat([v[1:], v[:1]], dim=0).view(1, 1, -1, 2)
        res = res | _seg_intersect(p0, p1, qq0, qq1).any(dim=(1, 2))
        out[sel] = res.to(torch.int8)
    return out


def isect_mask_centers(traj: torch.Tensor, scene) -> torch.Tensor:
    """box 中心点（后轴 + 1.461·航向）∈ INTERSECTION 面 → (B,N,T)。
    lane_keeping/DDC 共用（同一批点，避免重复查询）。"""
    from gps.navsim.ego_areas import contains_points_any
    B, N, T, _ = traj.shape
    device = traj.device
    tr = traj.clone()
    tr[..., :2] = tr[..., :2] - scene.grid_origins[:, None, None, :]
    tr = tr.float()
    h = tr[..., 2]
    centers = tr[..., :2] + REAR_TO_CENTER * torch.stack(
        [torch.cos(h), torch.sin(h)], dim=-1)
    pts_scene = torch.arange(B, device=device).repeat_interleave(N * T)
    return _contains_points_any_fp64(
        centers.reshape(-1, 2), pts_scene, scene.isect_geom
    ).reshape(B, N, T)
