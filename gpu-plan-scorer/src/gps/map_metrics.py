"""M2 地图算子：DAC（drivable area compliance）批量化。

等价定理（由 devkit 判定链推导，parity 测试机器验证）：
  dac_score = not any_{t,c} [ dist(corner_{t,c}, drivable polygons) >= threshold ]
其中 dist(内点) = 0，drivable polygons = road_segments ∪ intersections ∪
generic_drivable_areas ∪ carpark_areas 四层的单 polygon 展开（与
NuPlanMap._initialize_drivable_area 的 pd.concat 语义一致）。devkit 的
route/候选链（corners_route、center-lane 距离豁免）在该判据下冗余：
角点在 lane 内 ⇒ 在 drivable area 内 ⇒ dist 0；出界 <threshold 不
触发；出界 ≥threshold 触发。

实现（宪法 §1：纯函数、NaN padding + mask、torch-only）：
- 候选裁剪：角点 ±(crop_radius) AABB 与 polygon bbox 相交者入选，
  每帧取前 max_polys 个（按 bbox 中心距排序）。裁剪半径 ≥ threshold
  + margin，bbox 不相交的 polygon 距离必然 > 阈值，漏选安全。
- **假设（洞/interiors）**：输入多边形视为无洞（仅外环）。devkit 的
  shapely 几何尊重洞；若地图多边形带洞，本实现静默高估可行驶范围。
  当前两张 mini 图实测洞数为 0；换图前必须核数（见
  tools/extract_maps.py 同名警告）。
- 点到 polygon 距离：射线法判内点（内点 d=0），否则点到各边线段
  距离取最小。无效边（padding）零贡献。
"""

import torch


def _corners(ego_xy: torch.Tensor, ego_yaw: torch.Tensor, half_length: float, half_width: float) -> torch.Tensor:
    """(B,T,2)/(B,T) -> (B,T,4,2) 角点，顺序 FL,RL,RR,FR（与 devkit 一致，
    对角统一 min 距离下顺序不影响结果）。"""
    hl = ego_xy.new_tensor(half_length)
    hw = ego_xy.new_tensor(half_width)
    # 本体坐标角偏移 (4,2)
    off = torch.stack(
        [
            torch.stack([hl, hw]),
            torch.stack([-hl, hw]),
            torch.stack([-hl, -hw]),
            torch.stack([hl, -hw]),
        ]
    ).to(ego_xy.device)  # (4,2)
    cos = torch.cos(ego_yaw)
    sin = torch.sin(ego_yaw)
    # 旋转：R(yaw) @ off；einsum over 角 (4,2)
    rot_x = cos[..., None] * off[..., 0] - sin[..., None] * off[..., 1]
    rot_y = sin[..., None] * off[..., 0] + cos[..., None] * off[..., 1]
    return torch.stack([ego_xy[..., 0, None] + rot_x, ego_xy[..., 1, None] + rot_y], dim=-1)


def _select_candidates(
    corners: torch.Tensor, poly_bbox: torch.Tensor, max_polys: int, crop_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐帧候选多边形索引。(B,T,4,2) 角点 + (P,4) bbox -> (B,T,K) 索引
    + (B,T,K) 有效 mask。帧级角点 bbox ±crop 与 polygon bbox 相交者入选。
    裁剪必须逐帧：轨迹级 bbox 跨几百米，会把远处 polygon 全卷进来挤掉
    真候选（已实踩）。"""
    B, T, C, _ = corners.shape
    finite = torch.isfinite(corners)
    pt_min = torch.where(finite, corners, torch.inf).amin(dim=2)  # (B,T,2)
    pt_max = torch.where(finite, corners, -torch.inf).amax(dim=2)  # (B,T,2)
    lo = pt_min - crop_radius
    hi = pt_max + crop_radius  # (B,T,2)
    x0, y0, x1, y1 = poly_bbox.unbind(-1)
    inter = (x0[None, None, :] < hi[..., 0, None]) & (x1[None, None, :] > lo[..., 0, None]) & (
        y0[None, None, :] < hi[..., 1, None]
    ) & (y1[None, None, :] > lo[..., 1, None])  # (B,T,P)
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    bc = torch.stack([cx, cy], dim=-1)  # (P,2)
    tc = (lo + hi) / 2  # (B,T,2)
    d = torch.cdist(tc.reshape(-1, 2), bc).reshape(B, T, -1)  # (B,T,P)
    d = torch.where(inter, d, torch.inf)
    k = min(max_polys, poly_bbox.shape[0])
    # S1 守卫（独立审查 2026-09-08）：bbox 相交的候选数超过 topk 宽度
    # 时，中心距排序可能挤掉真实最近多边形（大 polygon 中心远但可含
    # 角点），静默高估距离 → 假 far。devkit 遍历全部候选无截断；
    # 溢出属契约违反（max_polys 不足以承载该图结构），抛错而非静默。
    n_inter = inter.sum(dim=-1)  # (B,T)
    if bool((n_inter > k).any()):
        bad = sorted({(int(b), int(t)) for b, t in (n_inter > k).nonzero()})
        raise ValueError(
            f"candidate overflow: {int(n_inter.max())} bbox-intersecting "
            f"polygons > max_polys={k} at (batch,frame) {bad[:8]} — "
            f"devkit scans all candidates; raise max_polys or restrict the map"
        )
    sel = d.topk(k, dim=-1, largest=False).indices  # (B,T,K)
    valid = torch.gather(inter, -1, sel)
    return sel, valid


def _point_polygon_distance(
    pts: torch.Tensor,  # (M, 2)
    sel: torch.Tensor,  # (M, K) polygon index
    polygons: torch.Tensor,  # (P, V, 2)
    poly_valid: torch.Tensor,  # (P, V) bool
) -> torch.Tensor:
    """点到（候选多边形集的最小）距离，内点为 0。M = B*T*4。"""
    M, K = sel.shape
    V = polygons.shape[1]
    # gather: (M, K, V, 2)
    idx = sel.reshape(M * K)
    poly = polygons[idx].reshape(M, K, V, 2)
    vvalid = poly_valid[idx].reshape(M, K, V)

    px, py = pts[:, 0, None, None], pts[:, 1, None, None]
    ax, ay = poly[..., 0], poly[..., 1]  # (M,K,V)

    # 有效边 = 相邻两点均有效 (M,K,V)，边 i = (v_i, v_{i+1})，环形
    vnext = torch.roll(vvalid, -1, dims=-1)
    evalid = vvalid & vnext  # (M,K,V)
    bx, by = torch.roll(ax, -1, dims=-1), torch.roll(ay, -1, dims=-1)

    # 点到线段距离
    ex, ey = bx - ax, by - ay  # (M,K,V)
    len2 = ex * ex + ey * ey
    len2 = torch.where(len2 == 0, torch.ones_like(len2), len2)
    t = ((px - ax) * ex + (py - ay) * ey) / len2
    t = t.clamp(0.0, 1.0)
    # clamp 后投影点重算（非参数化最近点）
    qx = ax + t * ex
    qy = ay + t * ey
    dseg = torch.sqrt((px - qx) ** 2 + (py - qy) ** 2)
    dseg = torch.where(evalid, dseg, torch.inf)
    d_edge = dseg.amin(dim=-1)  # (M,K) 边距离

    # 内点判定：射线法（+x 方向），无效边不计数
    cond = ((ay > py) != (by > py)) & evalid
    with torch.no_grad():
        xint = ax + (py - ay) * (bx - ax) / torch.where((by - ay) == 0, torch.ones_like(by - ay), by - ay)
    crossings = (cond & (xint > px)).sum(dim=-1)  # (M,K)
    inside = (crossings % 2) == 1

    d_poly = torch.where(inside, torch.zeros_like(d_edge), d_edge)
    return d_poly.amin(dim=-1)  # (M,) 到候选集的最小距离


# 后轴→几何中心前移量（devkit Pacifica：half_length − rear_length
# = 2.588 − 1.127）。devkit 从 db 构建 ego 状态用
# EgoState.build_from_rear_axle（后轴为运动参考点，车辆领域惯例），
# car_footprint.center = 后轴沿朝向前移此量；参考生成器
# tools/make_refs.py 的 REAR_AXLE_TO_CENTER 同值，两处必须一致。
PACIFICA_REAR_TO_CENTER = 2.588 - 1.127


def drivable_area_compliance(
    ego_rear_xy: torch.Tensor,  # (B,T,2) 后轴位姿（db ego_pose 语义）
    ego_yaw: torch.Tensor,  # (B,T)
    polygons: torch.Tensor,  # (P,V,2) NaN padded
    poly_valid: torch.Tensor,  # (P,V) bool
    poly_bbox: torch.Tensor,  # (P,4)
    half_length: float,
    half_width: float,
    threshold: float = 0.3,
    crop_radius: float = 0.5,
    max_polys: int = 8,
) -> torch.Tensor:
    assert crop_radius >= threshold, (
        f"crop_radius={crop_radius} must be >= threshold={threshold}: "
        f"the crop-safety argument (bbox-disjoint ⇒ distance > crop_radius) "
        f"requires it"
    )
    """(B,T,2),(B,T),map -> (B,) bool：not any far（devkit DAC score 同义）。
    输入为后轴位姿；中心 = 后轴沿朝向前移 PACIFICA_REAR_TO_CENTER
    （与 devkit build_from_rear_axle 的 center 语义一致）。padding 帧
    必须以 NaN 填充（本 kernel 无 frame_valid 参数，无效性经 NaN
    传播——比较对 NaN 为 False）；用 0 填充会静默误判。"""
    ego_rear_xy = ego_rear_xy.double()
    ego_yaw = ego_yaw.double()
    polygons = polygons.double()
    poly_bbox = poly_bbox.double()
    center = ego_rear_xy + PACIFICA_REAR_TO_CENTER * torch.stack(
        [torch.cos(ego_yaw), torch.sin(ego_yaw)], dim=-1
    )
    corners = _corners(center, ego_yaw, half_length, half_width)  # (B,T,4,2)
    B, T, C, _ = corners.shape
    sel, cvalid = _select_candidates(corners, poly_bbox, max_polys, crop_radius)  # (B,T,K),(B,T,K)

    flat = corners.reshape(B * T * C, 2)
    sel_pts = sel[:, :, None, :].expand(B, T, C, sel.shape[-1]).reshape(B * T * C, -1)
    d = _point_polygon_distance(flat, sel_pts, polygons, poly_valid)  # (B*T*C,)
    d = torch.where(torch.isfinite(flat).all(-1), d, torch.nan)
    d = d.reshape(B, T, C)

    far = (d >= threshold).any(dim=(1, 2))
    return ~far
