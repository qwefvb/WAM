"""无责任碰撞（no_ego_at_fault_collisions）GPU batch 算子。

devkit 语义（nuplan/planning/metrics/evaluation_metrics/common/
no_ego_at_fault_collisions.py + utils/collision_utils.py，逐行核对
2026-09-08）：

1. **检测**（find_new_collisions）：逐帧有向框相交判定
   （`in_collision` → shapely `Polygon.intersects`，含边界触碰；
   半径预检默认关闭）；每 track 全场景只记一次（首次相交帧）。
2. **分类**（_get_collision_type，elif 优先级短路，阈值 5e-2 m/s）：
   a. 自车速度 ≤ 0.05 → STOPPED_EGO（无责）
   b. track 静止（静态对象恒静止；Agent 速度 ≤ 0.05）→ STOPPED_TRACK（有责）
   c. track 在自车后方（自车后轴 → track 中心向量与自车朝向夹角
      arccos > 150°）→ ACTIVE_REAR（无责）
   d. 自车前保险杠边（角点几何 exterior.coords[0]-[3]，即 FL-FR 连线）
      与 track 框相交 → ACTIVE_FRONT（有责）
   e. 其余 → ACTIVE_LATERAL（有责当且仅当该帧自车**不在**共同或
      连通路径对象中——门控时间轴由调用方提供，见下）
3. **能量 δv**（ego_delta_v_collision，等质量 2000/2000）：
   0.5·√(v² + V² − 2·v·V·cos(ψ_ego − ψ_track))；静态对象 V=0。
4. **计分**（devkit aggregator，BMK-003）：零有责 → 1；否则三类
   （vru/vehicle/object）连乘 max(0, 1 − n/(thr+1))，thr = 0/0/1。

**输入契约**：
- 自车位姿为**后轴**（db ego_pose 语义）；中心 = 后轴沿朝向前移
  PACIFICA_REAR_TO_CENTER（同 map_metrics）。
- track_id 必须在 (b) 内对同一物理 track 跨帧恒定（去重键）；无效
  槽位 track_id 填任意值但 nb_valid=False。
- in_route (B,F)：每帧"自车四角点处于共同或连通路径对象中"布尔
  时间轴。该量的计算依赖逐帧行程依赖缓存（route_extractor 的
  candidates 机制），GPU 不可复现，由参考生成器从 devkit
  EgoLaneChangeStatistics 导出、调用方传入（等价定理不适用的部分，
  见 TRIAGE 2026-09-08）。
"""

import torch

from gps.map_metrics import PACIFICA_REAR_TO_CENTER

HALF_LENGTH = 2.588  # devkit Pacifica front_length+rear_length 之半
HALF_WIDTH = 1.1485
STOPPED_SPEED_THRESHOLD = 5e-2  # is_track_stopped / _get_collision_type
BEHIND_ANGLE_DEG = 150.0  # is_agent_behind angle_tolerance
EGO_MASS_RATIO = 2000.0 / (2000.0 + 2000.0)  # ego_delta_v_collision 默认等质量
SCORE_THRESHOLDS = (0.0, 0.0, 1.0)  # vru / vehicle / object（BMK-003）

# extract_neighbors.CAT_IDS：0=vehicle 1=bicycle 2=pedestrian
# 3=traffic_cone 4=barrier 5=czone_sign 6=generic_object
VRU_CATS = (1, 2)
VEHICLE_CATS = (0,)
OBJECT_CATS = (3, 4, 5, 6)
STATIC_CATS = (3, 4, 5, 6)  # 非 Agent 类型，恒静止（is_track_stopped）


_CONST_CACHE: dict = {}


def _const_tensor(values, ref: torch.Tensor) -> torch.Tensor:
    """模块级常量张量缓存（避免高频路径每次 H2D 拷贝，审计 M4）。"""
    key = (tuple(values), ref.device)
    if key not in _CONST_CACHE:
        _CONST_CACHE[key] = torch.tensor(values, device=ref.device)
    return _CONST_CACHE[key]


def _corners(xy: torch.Tensor, yaw: torch.Tensor, half_length: float, half_width: float) -> torch.Tensor:
    """(…,2)/(…) -> (…,4,2) 角点，顺序 FL,RL,RR,FR（devkit OrientedBox.all_corners）。"""
    hl = xy.new_tensor(half_length)
    hw = xy.new_tensor(half_width)
    off = torch.stack(
        [torch.stack([hl, hw]), torch.stack([-hl, hw]), torch.stack([-hl, -hw]), torch.stack([hl, -hw])]
    )  # (4,2)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rot_x = off[:, 0] * c[..., None] - off[:, 1] * s[..., None]
    rot_y = off[:, 0] * s[..., None] + off[:, 1] * c[..., None]
    return torch.stack([xy[..., None, 0] + rot_x, xy[..., None, 1] + rot_y], dim=-1)


def _obb_intersect(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    """两组角点 (…,4,2) 的 SAT 相交判定（触碰算相交，同 shapely
    intersects 含边界；分离 = 某轴上严格间隙）。返回 (…) bool。"""
    # 投影：角点在单位轴上的点积的 min/max
    def proj(corners: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = corners[..., 0] * ax[..., None] + corners[..., 1] * ay[..., None]  # (…,4)
        return p.amin(dim=-1), p.amax(dim=-1)

    axes = []
    for corners in (c1, c2):
        # 两条本征轴：边 0-3（FL→FR，横向）与边 0-1（FL→RL，纵向）
        e1 = corners[..., 3, :] - corners[..., 0, :]
        e2 = corners[..., 1, :] - corners[..., 0, :]
        for e in (e1, e2):
            n = torch.sqrt((e * e).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
            axes.append(e / n)
    # 广播到对齐后的形状（c1 (B,F,1,4,2) vs c2 (B,F,A,4,2) → (B,F,A)）
    out_shape = torch.broadcast_shapes(c1.shape[:-2], c2.shape[:-2])
    overlap = torch.ones(out_shape, dtype=torch.bool, device=c1.device)
    for ax in axes:
        mn1, mx1 = proj(c1, ax[..., 0], ax[..., 1])
        mn2, mx2 = proj(c2, ax[..., 0], ax[..., 1])
        # shapely touches：区间接触（mx == mn）也算相交 → 非严格
        overlap &= (mx1 >= mn2) & (mx2 >= mn1)
    return overlap


def _segment_intersects_polygon(
    seg_a: torch.Tensor, seg_b: torch.Tensor, poly: torch.Tensor, poly_valid: torch.Tensor
) -> torch.Tensor:
    """线段 (…,2)×2 与多边形 (…,4,2)（邻车框）是否相交（shapely
    LineString.intersects 语义：穿过边界或端点在内均算）。"""
    # 端点在框内（射线法，复用 in/out 判定）
    def inside(pt: torch.Tensor) -> torch.Tensor:
        px, py = pt[..., 0], pt[..., 1]  # (...,1) 可广播
        ax, ay = poly[..., 0], poly[..., 1]
        bx, by = torch.roll(ax, -1, -1), torch.roll(ay, -1, -1)
        evalid = poly_valid & torch.roll(poly_valid, -1, -1)
        cond = ((ay > py[..., None]) != (by > py[..., None])) & evalid
        xint = ax + (py[..., None] - ay) * (bx - ax) / torch.where(
            (by - ay) == 0, torch.ones_like(by - ay), by - ay
        )
        return ((cond & (xint > px[..., None])).sum(dim=-1) % 2) == 1

    hit = inside(seg_a) | inside(seg_b)
    # 线段与框四边相交判定（参数化行列式法，含共线端点触碰）
    ax_, ay_ = seg_a[..., 0], seg_a[..., 1]
    bx, by = seg_b[..., 0], seg_b[..., 1]
    dx, dy = bx - ax_, by - ay_
    for i in range(4):
        j = (i + 1) % 4
        cx_, cy_ = poly[..., i, 0], poly[..., i, 1]
        ex_, ey_ = poly[..., j, 0], poly[..., j, 1]
        fx, fy = ex_ - cx_, ey_ - cy_
        denom = dx * fy - dy * fx
        rc = (cx_ - ax_) * fy - (cy_ - ay_) * fx
        rf = (cx_ - ax_) * dy - (cy_ - ay_) * dx
        parallel = denom.abs() < 1e-12
        with torch.no_grad():
            safe = torch.where(parallel, torch.ones_like(denom), denom)
        t = torch.where(parallel, torch.full_like(denom, -1.0), rc / safe)  # seg 参数 ∈ [0,1]
        u = torch.where(parallel, torch.full_like(denom, -1.0), rf / safe)
        valid_edge = poly_valid[..., i] | poly_valid[..., j]
        hit |= (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1) & valid_edge
    return hit


def at_fault_collisions(
    ego_rear_xy: torch.Tensor,  # (B,F,2)
    ego_yaw: torch.Tensor,  # (B,F)
    ego_speed: torch.Tensor,  # (B,F)
    nb_xy: torch.Tensor,  # (B,F,A,2) 邻车框中心
    nb_yaw: torch.Tensor,  # (B,F,A)
    nb_len: torch.Tensor,  # (B,F,A)
    nb_wid: torch.Tensor,  # (B,F,A)
    nb_speed: torch.Tensor,  # (B,F,A)
    nb_valid: torch.Tensor,  # (B,F,A) bool
    nb_cat: torch.Tensor,  # (B,F,A) int64（extract_neighbors.CAT_IDS）
    nb_track_id: torch.Tensor,  # (B,F,A) int64 去重键（同 (b) 内跨帧恒定；
        # 按批紧凑重索引为 [0, n_tracks)，无效槽位任意但被 nb_valid 掩罩）
    in_route: torch.Tensor,  # (B,F) bool：共同/连通路径对象时间轴
    n_tracks: int | None = None,  # track 总数（传入可消除 .item() 同步）
) -> dict:
    """返回 dict（全部 float64/int64，batch (B,)）：
    counts (B,3) [vru,vehicle,object] 有责次数、score (B,)、
    at_fault (B,F,A) bool（首次相交帧的有责标记）、collision_type
    (B,F,A) int8（devkit CollisionType 编码，非碰撞帧 = -1）、
    delta_v (B,F,A)（碰撞帧能量，非碰撞帧 NaN）。"""
    B, F, A = nb_valid.shape
    assert nb_track_id.shape == (B, F, A) and nb_cat.shape == (B, F, A), (
        f"track_id/cat must be (B,F,A)={B,F,A}, got {tuple(nb_track_id.shape)}/{tuple(nb_cat.shape)}"
    )
    assert in_route.shape == (B, F), f"in_route must be (B,F), got {tuple(in_route.shape)}"
    assert nb_valid.dtype == torch.bool and in_route.dtype == torch.bool
    ego_rear_xy, ego_yaw = ego_rear_xy.double(), ego_yaw.double()
    ego_speed = ego_speed.double()
    nb_xy, nb_yaw, nb_speed = nb_xy.double(), nb_yaw.double(), nb_speed.double()
    nb_len, nb_wid = nb_len.double(), nb_wid.double()

    # 自车中心与角点（devkit car_footprint 语义）
    ego_center = ego_rear_xy + PACIFICA_REAR_TO_CENTER * torch.stack(
        [torch.cos(ego_yaw), torch.sin(ego_yaw)], dim=-1
    )
    ego_corners = _corners(ego_center, ego_yaw, HALF_LENGTH, HALF_WIDTH)  # (B,F,4,2)
    # 邻车尺寸逐元素：角点偏移 (±hl,±hw) 旋转，顺序 FL,RL,RR,FR
    hl, hw = nb_len / 2, nb_wid / 2
    c, s_ = torch.cos(nb_yaw), torch.sin(nb_yaw)
    sx = nb_len.new_tensor([1.0, -1.0, -1.0, 1.0])
    sy = nb_len.new_tensor([1.0, 1.0, -1.0, -1.0])
    lx = sx * hl[..., None]
    ly = sy * hw[..., None]
    nb_corners = torch.stack(
        [nb_xy[..., 0][..., None] + lx * c[..., None] - ly * s_[..., None],
         nb_xy[..., 1][..., None] + lx * s_[..., None] + ly * c[..., None]],
        dim=-1,
    )  # (B,F,A,4,2)

    # 1) 检测：逐帧 SAT 相交。devkit in_collision 默认启用半径预检
    # （collision_by_radius_check，radius_threshold=None → 两框外接圆
    # 半径之和，条件为**严格 <**）：两框恰外切一点时中心距 == 阈值，
    # devkit 判无碰撞而纯 SAT 判 True——对齐此边界语义。
    inter = _obb_intersect(ego_corners[:, :, None, :, :], nb_corners) & nb_valid  # (B,F,A)
    r_ego = torch.hypot(ego_center.new_tensor(2 * HALF_LENGTH), ego_center.new_tensor(2 * HALF_WIDTH)) / 2
    r_nb = torch.hypot(nb_wid, nb_len) / 2
    inter &= (nb_xy - ego_center[:, :, None, :]).norm(dim=-1) < r_ego + r_nb

    # 2) 每 track 首次相交帧去重（track 槽位跨帧可变，按 track_id 散射；
    # float 载体 + amax 归并）。契约：track_id 应按批紧凑重索引为
    # [0, n_tracks)；n_tracks 由调用方传入可消除 .item() 的 GPU→CPU
    # 同步（训练循环高频路径），缺省时回退自动推导。
    if n_tracks is None:
        n_tracks = int(nb_track_id.max().item()) + 1
    idx = torch.where(nb_valid, nb_track_id.clamp_min(0), torch.zeros_like(nb_track_id)).long()
    assert int(idx.max().item() if idx.numel() else 0) < n_tracks, (
        f"track_id {int(idx.max())} out of [0, {n_tracks})"
    )
    seen = torch.zeros(B, F, n_tracks, dtype=torch.double, device=inter.device)
    seen.scatter_reduce_(2, idx, inter.double(), reduce="amax")
    # 帧前已撞 = seen 沿 F 的平移 cummax（bool 不支持 cummax，用 float）
    prior = torch.cat([torch.zeros_like(seen[:, :1]), seen[:, :-1]], dim=1).cummax(dim=1).values
    prior_at = torch.gather(prior, 2, idx).squeeze(-1) > 0  # (B,F,A)
    new_collision = inter & ~prior_at  # 该 track 的首次相交帧
    # S1（审计 2026-09-10）：同帧同 track 多槽位时只保留首个命中槽
    # （devkit find_new_collisions 的时间戳集合在同一帧内即生效）。
    slot = torch.arange(A, device=inter.device)[None, None, :].expand(B, F, A)
    slot = torch.where(new_collision, slot, torch.full_like(slot, A))
    first_by_track = torch.full((B, F, n_tracks), A, dtype=torch.long, device=inter.device)
    first_by_track.scatter_reduce_(2, idx, slot, reduce="amin", include_self=True)
    first_slot = torch.gather(first_by_track, 2, idx).squeeze(-1)
    new_collision &= slot == first_slot

    # 3) 分类（elif 链，同 _get_collision_type 优先级）
    stopped_ego = ego_speed <= STOPPED_SPEED_THRESHOLD  # (B,F)
    static_cat = torch.zeros(7, dtype=torch.bool, device=nb_cat.device)
    static_cat[list(STATIC_CATS)] = True
    is_static = static_cat[nb_cat.long()]  # (B,F,A)
    stopped_track = is_static | (nb_speed <= STOPPED_SPEED_THRESHOLD)

    # 后方判定：arccos(cos) 数值安全，自车用后轴位姿（devkit 语义）
    rel = nb_xy - ego_rear_xy[:, :, None, :]
    heading = torch.stack([torch.cos(ego_yaw), torch.sin(ego_yaw)], dim=-1)  # (B,F,2)
    norm = rel.norm(dim=-1).clamp_min(1e-12)
    cosang = (rel * heading[:, :, None, :]).sum(dim=-1) / norm
    behind = cosang.clamp(-1.0, 1.0).acos() > torch.deg2rad(ego_yaw.new_tensor(BEHIND_ANGLE_DEG))

    # 前保险杠边 = 角点 0(FL)-3(FR)（geometry.exterior.coords[0]/[3]）
    # 线段端点 (B,F,1,2) 与框 (B,F,A,4,2) 广播；顶点有效性 (B,F,A) → (B,F,A,4)
    nb_vert_valid = nb_valid[..., None].expand_as(nb_corners[..., 0])
    front_hit = _segment_intersects_polygon(
        ego_corners[..., 0:1, :], ego_corners[..., 3:4, :], nb_corners, nb_vert_valid
    )

    # 已知非确定源（审计 M1）：devkit arccos 不钳制，dot<-1 时 NaN>thr
    # 为 False（判非后方）；kernel clamp 后 acos(-1)=π 判后方。仅影响
    # collision_type/delta_v 诊断输出，不影响 counts/score（REAR 无责）。
    collision_type = torch.full((B, F, A), -1, dtype=torch.int8, device=nb_cat.device)
    # CollisionType 编码：0 STOPPED_EGO 1 STOPPED_TRACK 2 ACTIVE_FRONT
    # 3 ACTIVE_REAR 4 ACTIVE_LATERAL
    type_ = torch.where(
        stopped_ego[:, :, None],
        torch.full_like(nb_xy[..., 0], 0, dtype=torch.int8),
        torch.where(
            stopped_track,
            torch.full_like(nb_xy[..., 0], 1, dtype=torch.int8),
            torch.where(
                behind,
                torch.full_like(nb_xy[..., 0], 3, dtype=torch.int8),
                torch.where(
                    front_hit,
                    torch.full_like(nb_xy[..., 0], 2, dtype=torch.int8),
                    torch.full_like(nb_xy[..., 0], 4, dtype=torch.int8),
                ),
            ),
        ),
    )
    collision_type = torch.where(new_collision, type_, collision_type)

    # 有责判定：STOPPED_TRACK / ACTIVE_FRONT 恒有责；LATERAL 门控；
    # STOPPED_EGO / REAR 无责
    at_fault = new_collision & (
        (collision_type == 1)
        | (collision_type == 2)
        | ((collision_type == 4) & ~in_route[:, :, None])
    )

    # 4) δv（等质量能量公式；静态对象速度 = 0）
    v, V = ego_speed[:, :, None], torch.where(is_static, torch.zeros_like(nb_speed), nb_speed)
    dpsi = ego_yaw[:, :, None] - nb_yaw
    delta_v = EGO_MASS_RATIO * torch.sqrt(
        v.square() + V.square() - 2 * v * V * torch.cos(dpsi)
    )
    delta_v = torch.where(new_collision, delta_v, torch.full_like(delta_v, float("nan")))

    # 5) 按类型计数与计分
    cat = nb_cat.long()
    is_vru = torch.isin(cat, _const_tensor(VRU_CATS, cat))
    is_veh = torch.isin(cat, _const_tensor(VEHICLE_CATS, cat))
    counts = torch.stack(
        [(at_fault & is_vru).sum(dim=(1, 2)), (at_fault & is_veh).sum(dim=(1, 2)), (at_fault & is_static).sum(dim=(1, 2))],
        dim=-1,
    ).long()
    thr = nb_xy.new_tensor(SCORE_THRESHOLDS)
    per_type = torch.where(counts == 0, torch.ones_like(counts), (1.0 - counts / (thr + 1)).clamp(min=0.0))
    score = per_type.prod(dim=-1)
    return {
        "counts": counts,
        "score": score,
        "at_fault": at_fault,
        "collision_type": collision_type,
        "delta_v": delta_v,
    }
