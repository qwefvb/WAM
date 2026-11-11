"""NAVSIM ego 区域时间轴 + 无责任碰撞（NC）kernel——GPU batch。

语义锚点（pdm_scorer.py / pdm_scorer_utils.py 逐行核对 2026-09-14）：

- non_drivable：某帧 **<4 个角点** 落在 drivable 面集合（实测
  lane ⊆ drivable 并集，差 1 m² 边界噪声）⇒ 全层栅格可用；
- multiple_lanes：**≥2 个 lane 面** 各含至少一角，且无任何 lane
  面含全部 4 角——需逐面计数，走 SceneGeometry 分桶精判；
- DAC = non_drivable 时间轴 any()；
- NC 分类链（stopped 阈值 5e-2 m/s）：ego stopped → 无责；track
  stopped（t=0 速度）→ 有责（agent 0 分 / 非 agent 0.5）；agent
  在后（相对角 >150°，|dot|≤1 内等价；|dot|>1 的 1-ulp 噪声边
  本实现 clamp 后取 0/π 而 devkit arccos→NaN→不成立——已接受
  偏差，勿再写"无 clamp"）→ 无责；前
  保险杠线段（角点 0-3 连线）相交 → 有责；其余 lateral——仅当
  multiple_lanes ∨ non_drivable 才有责；
- 观测 = devkit 打分帧轴逐帧 box（2Hz GT 插值 10Hz；proposal 为
  t=0..4.0 的 41 帧，标准 context 额外保留 10 帧至 t=5.0 供 TTC
  lookahead；旧帧0+vel0 外推与 5Hz 量化映射均已废）；
- 口径差：devkit intersects（边界接触=碰撞）⇒ SAT 分离判据为
  严格间隙 >0；token 去重：每 track 全程只计一次（无责碰撞也
  入已碰集合）；红绿灯 token 跳过 = 对 score 无影响，可省略。
"""

import numpy as np
import torch

STOPPED_SPEED_THRESHOLD = 5e-2  # [m/s]
# 与 nuplan AGENT_TYPES 对齐（VEHICLE/PEDESTRIAN/BICYCLE/EGO）——
# 2026-09-25 收官评审 G11：漏 EGO(7) 会使有责碰撞的 0.0/0.5
# 分层与 devkit 分叉（devkit 判 AGENT=0.0、旧式判 0.5）
AGENT_TYPE_IDS = frozenset({0, 1, 2, 7})  # VEHICLE / PEDESTRIAN / BICYCLE
HALF_L, HALF_W, REAR_TO_CENTER = 2.588, 1.1485, 1.461  # Pacifica


def ego_polygons_corners(traj: torch.Tensor) -> torch.Tensor:
    """后轴轨迹 (B,N,T,3) → 四角点 (B,N,T,4,2)（FL,RL,RR,FR，
    与 devkit BBCoordsIndex 顺序一致）。"""
    x, y, h = traj[..., 0], traj[..., 1], traj[..., 2]
    c, s = torch.cos(h), torch.sin(h)
    cx, cy = x + REAR_TO_CENTER * c, y + REAR_TO_CENTER * s
    return torch.stack(
        [
            torch.stack([cx + HALF_L * c - HALF_W * s, cy + HALF_L * s + HALF_W * c], dim=-1),
            torch.stack([cx - HALF_L * c - HALF_W * s, cy - HALF_L * s + HALF_W * c], dim=-1),
            torch.stack([cx - HALF_L * c + HALF_W * s, cy - HALF_L * s - HALF_W * c], dim=-1),
            torch.stack([cx + HALF_L * c + HALF_W * s, cy + HALF_L * s - HALF_W * c], dim=-1),
        ],
        dim=-2,
    )


def ego_area_axes(
    traj: torch.Tensor,
    grids: torch.Tensor,
    grid_origins: torch.Tensor,
    grid_res: float,
    driv_geom,   # SceneGeometry（drivable 全层，局部化）
    lane_geom,   # SceneGeometry（lane 层，局部化）
) -> tuple[torch.Tensor, torch.Tensor]:
    """→ (non_drivable, multiple_lanes) 各 (B,N,T) bool。"""
    from gps.navsim.ego_areas import contains_grid_raster

    corners = ego_polygons_corners(traj)  # (B,N,T,4,2)
    B, N, T, C, _ = corners.shape
    flat = corners.reshape(B, N * T * C, 2)
    # contains_grid_raster 契约是全局坐标（查表与精判在内部各自
    # 局部化，勿预先减 origin——会双重平移）
    corner_in = contains_grid_raster(flat, grids, grid_origins, grid_res, driv_geom)
    corner_in = corner_in.reshape(B, N, T, C)
    non_drivable = corner_in.sum(dim=-1) < 4

    # ---- multiple_lanes：lane 层逐面角点计数 ----
    # pair 链：帧级 bbox 预筛 + Triton 逐对精判 + 贴边带 fp64 真源
    # 重判。按场景 lane 面数排序分块（prescreen ∝ frames×P_max，
    # 块内同质降 ~40%）。triton_ml 融合 kernel（标量面循环 + 4 角
    # 展开）实测 122ms 反而更慢——寄存器压力 + 12.2% 帧级贴边回落
    # （min-d² 是帧粒度，密集 lane 网下几乎所有帧都有角贴某面边）；
    # 若续做需事件空间设计（(帧,面) 并行 + 逐对贴边粒度）。
    multi_sorted = torch.empty(B, N, T, dtype=torch.bool, device=traj.device)
    counts = lane_geom.poly_count_cpu
    order = np.argsort(counts, kind='stable')
    CHUNK = 128
    for c0 in range(0, B, CHUNK):
        rows = order[c0:c0 + CHUNK]
        b1 = len(rows)
        rows_t = torch.as_tensor(rows, dtype=torch.long, device=traj.device)
        P_chunk = int(counts[rows].max())
        flat_local = (flat[rows_t] - grid_origins[rows_t, None, :])
        multi_sorted[c0:c0 + CHUNK] = _multiple_lanes_mask(
            flat_local.view(b1, N, T, C, 2), lane_geom, p_max=P_chunk,
            scene_rows=rows_t)
    inv = np.empty_like(order)
    inv[order] = np.arange(B)
    multi = multi_sorted[torch.as_tensor(inv, dtype=torch.long, device=traj.device)]
    return non_drivable, multi


def _ml_pair_frames(corners_flat: torch.Tensor, scene_idx: torch.Tensor,
                    g, p_max=None) -> torch.Tensor:
    """(K,4,2) 局部角点 + (K,) 场景索引 → (K,) multiple_lanes
    （融合 kernel 贴边帧回落与 batch 包装共用的 pair 链核心）。原
    batch 语义：

    devkit 判据：≥2 个 lane 面各含至少一角点，且无任何 lane 面
    含全部 4 角。实现：帧级 bbox 预筛（4 角包围盒 ⊇ 角点，与面
    bbox 相交才可能是候选面）→ 候选 (frame, face) 对 → 每对 4 角
    分桶精判 → face 角点计数。帧级预筛把精判对数从"角点×全部
    邻近面"降到"帧×2-6 面"。"""
    frames = corners_flat.shape[0]
    device = corners_flat.device
    C = 4
    pts = corners_flat

    # 帧包围盒（4 角 min/max）
    fmin = pts.amin(dim=1)  # (frames,2)
    fmax = pts.amax(dim=1)
    P_max = p_max if p_max is not None else int(g.scene_poly_count.max())
    n_faces = len(g.offsets) - 1
    # 帧所在场景 → 该场景面段
    frame_rows = scene_idx
    base = g.scene_poly_base[frame_rows][:, None]        # (frames,1)
    ar = torch.arange(P_max, device=device)[None, :]
    cnt = g.scene_poly_count[frame_rows][:, None]
    poly_idx = (base + ar).clamp_max(n_faces - 1)
    valid_poly = ar < cnt
    # 预筛：triton kernel（每 program 一帧、面 bbox L2 缓存命中）
    # ——替代 (frames,P_max,4) bbox gather（~175MB@B=256，实测
    # 15ms → 1.5ms）。CPU/异常回退保留 torch 版。
    frame_bb = torch.stack([fmin[:, 0], fmin[:, 1],
                            fmax[:, 0], fmax[:, 1]], dim=-1)
    if device.type == 'cuda' and g.vertices.dtype == torch.float32:
        try:
            from gps.navsim.triton_contains import triton_prescreen_hit
            hitm = triton_prescreen_hit(frame_bb, frame_rows, g.scene_poly_base,
                                        g.scene_poly_count, g.bboxes, P_max)
            hit = (hitm != 0) & valid_poly
        except Exception as e:
            from gps.navsim._fallback import fallback_log
            fallback_log('ml-prescreen', e)
            bb = g.bboxes[poly_idx]
            hit = ((fmin[:, None, 0] <= bb[..., 2]) & (fmin[:, None, 1] <= bb[..., 3])
                   & (fmax[:, None, 0] >= bb[..., 0]) & (fmax[:, None, 1] >= bb[..., 1])
                   & valid_poly)
    else:
        bb = g.bboxes[poly_idx]
        hit = ((fmin[:, None, 0] <= bb[..., 2]) & (fmin[:, None, 1] <= bb[..., 3])
               & (fmax[:, None, 0] >= bb[..., 0]) & (fmax[:, None, 1] >= bb[..., 1])
               & valid_poly)
    pair = hit.nonzero(as_tuple=False)                   # (M,2) [frame_row, slot]
    face_g = poly_idx[pair[:, 0], pair[:, 1]]            # (M,) 全局面 id
    # 每 pair 4 角精判：角点 (M,C,2)。精判张量 (M',V) 随命中量
    # 平方级膨胀（bench 随机点的 bbox 命中可达百万级）——分批限内存
    # (frame,face) 对在预筛输出中天然唯一（slot=ar 段内不重复）
    # ——直接 bincount 按帧聚合，避免 (frames, n_faces) int32 分配
    # （n_faces 全库 ~3.3 万 → 每 chunk 1.4GB + atomic index_put 66ms）
    # 精判：Triton 融合 kernel（even-odd + min d² 单 pass，36× 于
    # torch 链）→ 贴边带对（<5cm）torch fp64 真源重判（1.2% 量）。
    # CUDA 不可用或 triton 缺失时回退 torch mixed 链。
    pair_flat = pair[:, 0]                              # (M,) frame row
    face_all = face_g.repeat_interleave(C)              # (M*C,)
    pts_all = pts[pair[:, 0]].reshape(-1, 2).to(g.vertices.dtype)
    try:
        from gps.navsim.triton_refine import triton_refine
        if pts_all.is_cuda and g.vertices.dtype == torch.float32:
            inside, d2 = triton_refine(pts_all, face_all, g._edge_table(), g.offsets)
        else:
            raise RuntimeError('triton path unavailable')
        # 贴边带重判（fp64 真源——语义同 contains_pairs_mixed）
        BAND2 = g.BOUNDARY_BAND ** 2
        adj = d2 < BAND2
        if bool(adj.any()):
            sel = adj.nonzero(as_tuple=False)[:, 0]
            fp64g = g._fp64_geom()
            inside[sel] = fp64g.contains_pairs(pts_all[sel].double(), face_all[sel])
        contains = inside
    except Exception:
        contains = g.contains_pairs_mixed(pts_all.reshape(-1, 2), face_all)
    cs = contains.view(-1, C).sum(dim=1).to(torch.float32)  # (M,)
    cnt_ge1 = torch.zeros(frames, dtype=torch.float32, device=device)
    cnt_eq4 = torch.zeros(frames, dtype=torch.float32, device=device)
    cnt_ge1.index_add_(0, pair_flat, (cs >= 1).to(torch.float32))
    cnt_eq4.index_add_(0, pair_flat, (cs >= 4).to(torch.float32))
    faces_with_corner = cnt_ge1
    any_face_all4 = cnt_eq4 > 0
    return (faces_with_corner > 1) & ~any_face_all4


def _multiple_lanes_mask(corners_local: torch.Tensor, g, p_max=None,
                         scene_rows=None) -> torch.Tensor:
    """局部角点 (B,N,T,4,2) → multiple_lanes (B,N,T)（batch 包装）。"""
    B, N, T, C, _ = corners_local.shape
    device = corners_local.device
    if scene_rows is None:
        scene_rows = torch.arange(B, device=device)
    else:
        scene_rows = scene_rows.to(device=device, dtype=torch.long)
        assert scene_rows.shape == (B,)
    scene_idx = scene_rows.repeat_interleave(N * T)
    out = _ml_pair_frames(corners_local.reshape(B * N * T, C, 2), scene_idx,
                          g, p_max=p_max)
    return out.view(B, N, T)


def no_at_fault_collision(traj, nb_boxes, nb_vel, nb_valid, nb_types, ego_area_nd, ego_area_ml,
               scene_origin, frame_interval=0.1):
    """→ (B,N) NC score ∈ {1, 0.5, 0}。

    scene_origin：全局坐标 6.6e5 量级下 fp32 ulp=0.0625 m，会吞掉
    2 cm 级碰撞间隙（实测 2026-09-16）——必须传入场景参考点（如
    栅格原点），内部平移到局部坐标再做全部几何。

    实现：Triton 快路径（triton_nc.SAT+behind+front_hit 单 pass，
    fp32 几何，异常时静默回退本 torch 链——回退可用环境变量
    GPS_NC_DEBUG=1 留痕）；torch 链时间维全向量化，中间张量统一
    (B,N,T,A,...) 约定。SAT 分离 ⇔ 任一轴投影间隙 >0（接触=碰撞，
    对齐 devkit intersects 口径）。首碰帧 = min{t: colliding}
    （不用 argmax：并列最大值不保证首个，且 SAT 在亚毫米间隙帧
    会因 fp32 归约顺序翻转——min 语义下翻转帧 t 更大，不影响
    定责帧选择）。定责只在首碰帧（token 去重：无责碰撞同样入
    已碰集合）。注意 gather 的 idx 形状陷阱（见 vec_score 注），
    首碰取值用高级索引。

    输入契约（2026-09-25 e2e 对拍后逐帧化）：nb_boxes (B,A,T,5)、
    nb_vel (B,A,T,2)、nb_valid (B,A,T) 为 devkit 打分帧轴的逐帧
    观测（2Hz GT 插值 10Hz），不再是帧 0 + vel0 匀速外推。QUIRK
    （照抄 devkit）：`is_track_stopped` 用 unique_objects 的**首见
    帧**速度（非逐帧）——track_stopped 由此构造。"""
    B, N, T, _ = traj.shape
    device = traj.device
    A = nb_boxes.shape[1]
    track_t = nb_boxes.shape[2]
    assert track_t >= T, (
        f'逐帧契约: track 帧数 {track_t} 少于 ego T {T}'
    )
    # Standard contexts retain the additional TTC lookahead frames. NC is a
    # direct proposal-vs-observation metric and consumes only the 41 proposal
    # frames; TTC consumes the full track timeline separately.
    nb_boxes = nb_boxes[:, :, :T]
    nb_vel = nb_vel[:, :, :T]
    nb_valid = nb_valid[:, :, :T]
    traj = traj.clone()
    nb_boxes = nb_boxes.clone()
    traj[..., :2] -= scene_origin[:, None, None, :]
    nb_boxes[..., :2] -= scene_origin[:, None, None, :]

    traj64 = traj          # 已局部化 fp64（contact 重判真源）
    boxes64 = nb_boxes
    traj = traj.float(); nb_boxes = nb_boxes.float(); nb_vel = nb_vel.float()
    # 坐标系契约断言：局部化后坐标应为百米级。若误传已局部化输入
    # （二次减 origin）或全局输入未局部化，此处立即暴露——否则 SAT
    # 全判分离 → NC=1.0 假满分，无任何报错（2026-09-17 真实发生过
    # 同类"坐标系 bug 假分歧"）
    _mag = traj[..., :2].abs().amax().item()
    assert _mag < 1e4, f'NC 输入应为局部坐标（|xy| max={_mag}，疑似全局/双重局部化）'
    corners = ego_polygons_corners(traj)  # (B,N,T,4,2)
    assert corners.shape == (B, N, T, 4, 2)
    centers = traj[..., :2] + REAR_TO_CENTER * torch.stack(
        [torch.cos(traj[..., 2]), torch.sin(traj[..., 2])], dim=-1)
    assert centers.shape == (B, N, T, 2)

    # Triton 融合快路径：SAT+behind+front_hit 单 pass（fp32 几何域，
    # 与 shapely devkit 锚 0/192 对齐）；失败/不可用回退 torch 链。
    # 注意 try/except 会吞异常——分支依赖的变量必须在此前定义
    # （is_agent 曾定义于后文 → NameError 静默回退，bench 数字
    # 不变才暴露）
    is_agent_early = torch.isin(nb_types, torch.tensor(list(AGENT_TYPE_IDS), device=device))
    try:
        if traj.is_cuda:
            from gps.navsim.triton_nc import triton_nc_core
            h0 = traj[..., 2]
            axes = torch.stack([torch.cos(h0), torch.sin(h0),
                                -torch.sin(h0), torch.cos(h0)], dim=-1)
            nh0 = nb_boxes[..., 2]                              # (B,A,T) 逐帧朝向
            naxes = torch.stack([torch.cos(nh0), torch.sin(nh0),
                                 -torch.sin(nh0), torch.cos(nh0)], dim=-1)  # (B,A,T,4)
            colliding, band, behind, front_hit = triton_nc_core(
                corners, centers, traj[..., :2], axes,
                nb_boxes, naxes, nb_valid.bool())
            from gps.navsim._sat import contact_rejudge_fp64
            colliding = contact_rejudge_fp64(traj64, boxes64, nb_valid, band,
                                             colliding_fp32=colliding)
            return _nc_gate_and_score(
                colliding, behind, front_hit, traj,
                _first_frame_speed(nb_vel, nb_valid) <= STOPPED_SPEED_THRESHOLD,
                ego_area_nd, ego_area_ml, is_agent_early, frame_interval)
    except Exception as _e:
        from gps.navsim._fallback import fallback_log
        fallback_log('NC', _e)  # 回退 torch 链

    is_agent = is_agent_early  # (B,A)
    # 逐帧 agent 几何（devkit 打分帧轴；不再外推）
    nbc = nb_boxes[..., :2].permute(0, 2, 1, 3)          # (B,T,A,2)
    assert nbc.shape == (B, T, A, 2)
    nh = nb_boxes[..., 2].permute(0, 2, 1)               # (B,T,A)
    hl = nb_boxes[:, :, 0, 3] / 2                        # (B,A) 尺寸逐帧不变
    hw = nb_boxes[:, :, 0, 4] / 2
    valid_bt = nb_valid.permute(0, 2, 1)                 # (B,T,A)

    h = traj[..., 2]  # (B,N,T)
    e0x, e0y = torch.cos(h), torch.sin(h)
    e1x, e1y = -e0y, e0x
    n0x, n0y = torch.cos(nh), torch.sin(nh)              # (B,T,A)
    n1x, n1y = -n0y, n0x

    # SAT ego 轴组
    ec_rel = corners - centers.unsqueeze(-2)  # (B,N,T,4,2)
    assert ec_rel.shape == (B, N, T, 4, 2)
    pr0 = ec_rel[..., 0] * e0x.unsqueeze(-1) + ec_rel[..., 1] * e0y.unsqueeze(-1)  # (B,N,T,4)
    pr1 = ec_rel[..., 0] * e1x.unsqueeze(-1) + ec_rel[..., 1] * e1y.unsqueeze(-1)
    e0min, e0max = pr0.amin(-1), pr0.amax(-1)  # (B,N,T)
    e1min, e1max = pr1.amin(-1), pr1.amax(-1)
    rel = nbc.unsqueeze(1) - centers.unsqueeze(-2)  # (B,N,T,A,2)
    assert rel.shape == (B, N, T, A, 2)
    nc0 = rel[..., 0] * e0x.unsqueeze(-1) + rel[..., 1] * e0y.unsqueeze(-1)  # (B,N,T,A)
    nc1 = rel[..., 0] * e1x.unsqueeze(-1) + rel[..., 1] * e1y.unsqueeze(-1)
    cosd0 = n0x[:, None] * e0x.unsqueeze(-1) + n0y[:, None] * e0y.unsqueeze(-1)
    sind0 = n1x[:, None] * e0x.unsqueeze(-1) + n1y[:, None] * e0y.unsqueeze(-1)
    half0 = hl[:, None, None, :] * cosd0.abs() + hw[:, None, None, :] * sind0.abs()  # (B,N,T,A)
    cosd1 = n0x[:, None] * e1x.unsqueeze(-1) + n0y[:, None] * e1y.unsqueeze(-1)
    sind1 = n1x[:, None] * e1x.unsqueeze(-1) + n1y[:, None] * e1y.unsqueeze(-1)
    half1 = hl[:, None, None, :] * cosd1.abs() + hw[:, None, None, :] * sind1.abs()
    assert half0.shape == (B, N, T, A)
    gap = torch.maximum(e0min.unsqueeze(-1) - (nc0 + half0),
                        (nc0 - half0) - e0max.unsqueeze(-1))
    gap = torch.maximum(gap, torch.maximum(
        e1min.unsqueeze(-1) - (nc1 + half1),
        (nc1 - half1) - e1max.unsqueeze(-1)))

    # SAT nb 轴组
    rel_e = corners.unsqueeze(3) - nbc.unsqueeze(1).unsqueeze(4)  # (B,N,T,A,4,2)
    assert rel_e.shape == (B, N, T, A, 4, 2)
    # 注意索引陷阱：x[:, None, :, None] 对 3 维是 (B,1,T,1,A)——
    # 未消费维追加在尾，不是目标 (B,1,T,A,1)；用显式 unsqueeze
    n0xu = n0x.unsqueeze(1).unsqueeze(-1)               # (B,1,T,A,1)
    n0yu = n0y.unsqueeze(1).unsqueeze(-1)
    n1xu = n1x.unsqueeze(1).unsqueeze(-1)
    n1yu = n1y.unsqueeze(1).unsqueeze(-1)
    q0 = rel_e[..., 0] * n0xu + rel_e[..., 1] * n0yu    # (B,N,T,A,4)
    q1 = rel_e[..., 0] * n1xu + rel_e[..., 1] * n1yu
    q0min, q0max = q0.amin(-1), q0.amax(-1)  # (B,N,T,A)
    q1min, q1max = q1.amin(-1), q1.amax(-1)
    gap = torch.maximum(gap, torch.maximum(q0min - hl[:, None, None, :],
                                           -(q0max + hl[:, None, None, :])))
    gap = torch.maximum(gap, torch.maximum(q1min - hw[:, None, None, :],
                                           -(q1max + hw[:, None, None, :])))
    colliding = valid_bt[:, None] & (gap <= 0)
    band = valid_bt[:, None] & (gap <= 0.05)   # 贴边带（重判候选）
    assert colliding.shape == (B, N, T, A)

    track_stopped = _first_frame_speed(nb_vel, nb_valid) <= STOPPED_SPEED_THRESHOLD  # (B,A) QUIRK
    vec = nbc.unsqueeze(1) - traj[..., :2].unsqueeze(-2)  # (B,N,T,A,2)
    nrm = vec.norm(dim=-1).clamp_min(1e-12)
    dot = (e0x.unsqueeze(-1) * vec[..., 0] + e0y.unsqueeze(-1) * vec[..., 1]) / nrm
    behind = torch.arccos(dot.clamp(-1.0, 1.0)) > torch.deg2rad(torch.tensor(150.0, device=device))

    # front bumper 线段（角点 0-3，FL→FR）vs OBB slab
    p0 = corners[..., 0, :].unsqueeze(-2) - nbc.unsqueeze(1)  # (B,N,T,A,2)
    p3 = corners[..., 3, :].unsqueeze(-2) - nbc.unsqueeze(1)
    # 转到 nb 局部系：x'=p·n0（长轴），y'=p·n1（短轴）
    l0x = p0[..., 0] * n0x[:, None] + p0[..., 1] * n0y[:, None]  # (B,N,T,A)
    l0y = p0[..., 0] * n1x[:, None] + p0[..., 1] * n1y[:, None]
    l3x = p3[..., 0] * n0x[:, None] + p3[..., 1] * n0y[:, None]
    l3y = p3[..., 0] * n1x[:, None] + p3[..., 1] * n1y[:, None]
    segdx, segdy = l3x - l0x, l3y - l0y
    tmin = torch.full_like(l0x, -1e9)
    tmax = torch.full_like(l0x, 1e9)
    for o, dd, half in ((l0x, segdx, hl), (l0y, segdy, hw)):
        safe = dd.abs() > 1e-12
        inv = 1.0 / torch.where(safe, dd, torch.ones_like(dd))
        # 退化方向（dd≈0）：段在该轴坐标恒为 o——|o|<=half 时轴
        # 无约束 (t1,t2)=(-∞,+∞)；|o|>half 时为空 (+∞,-∞)。旧哨兵
        # 按 o 符号定 t1=t2 使平行穿盒段恒判不相交（G8）
        inside_deg = o.abs() <= half[:, None, None, :]
        t1 = torch.where(safe, (-half[:, None, None, :] - o) * inv,
                         torch.where(inside_deg, torch.full_like(o, -1e9), torch.full_like(o, 1e9)))
        t2 = torch.where(safe, (half[:, None, None, :] - o) * inv,
                         torch.where(inside_deg, torch.full_like(o, 1e9), torch.full_like(o, -1e9)))
        tmin = torch.maximum(tmin, torch.minimum(t1, t2))
        tmax = torch.minimum(tmax, torch.maximum(t1, t2))
    inside0 = (l0x.abs() <= hl[:, None, None, :]) & (l0y.abs() <= hw[:, None, None, :])
    inside3 = (l3x.abs() <= hl[:, None, None, :]) & (l3y.abs() <= hw[:, None, None, :])
    front_hit = ((tmin <= tmax) & (tmax >= 0) & (tmin <= 1)) | inside0 | inside3

    from gps.navsim._sat import contact_rejudge_fp64
    colliding = contact_rejudge_fp64(traj64, boxes64, nb_valid, band,
                                     colliding_fp32=colliding)
    return _nc_gate_and_score(colliding, behind, front_hit, traj,
                              track_stopped, ego_area_nd, ego_area_ml,
                              is_agent, frame_interval)


def _first_frame_speed(vel: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B,A,T,2)/(B,A,T) → (B,A) 首见帧速度模。QUIRK 照抄 devkit：
    is_track_stopped 消费 unique_objects[token]（首见帧 TrackedObject）
    的速度，不是逐帧速度；从未出现的 token 输出 0（由 valid 门控）。"""
    has = valid.any(dim=2)                              # (B,A)
    first_idx = valid.float().argmax(dim=2)             # 首个 True 帧
    b_ix = torch.arange(vel.shape[0], device=vel.device)[:, None].expand(-1, vel.shape[1])
    a_ix = torch.arange(vel.shape[1], device=vel.device)[None, :].expand(vel.shape[0], -1)
    v0 = vel[b_ix, a_ix, first_idx, :]                  # (B,A,2)
    return torch.where(has, v0.norm(dim=-1), torch.zeros_like(v0[..., 0]))  # (B,A)


def _nc_gate_and_score(colliding, behind, front_hit, traj, track_stopped,
                       ego_area_nd, ego_area_ml, is_agent,
                       frame_interval=0.1):
    """门控定责 + first-hit 聚合（torch 链与 Triton 快路径共享——
    公式单处维护，防止漂移；语义见模块 docstring 分类链）。"""
    # ego 速度 = 前向差分（末帧重复）——与 states_from_poses 同一
    # 单源约定（devkit stopped_ego 读 state 速度场；fd 方向不一致会
    # 使两侧 stopped 判定劈叉，2026-09-25 e2e 实证）
    diff = traj[:, :, 1:, :2] - traj[:, :, :-1, :2]
    ego_speed = torch.cat([diff.norm(dim=-1), diff[:, :, -1:].norm(dim=-1)], dim=2) / frame_interval
    stopped_ego = ego_speed <= STOPPED_SPEED_THRESHOLD  # (B,N,T)
    # track_stopped (B,A)：首见帧速度 quirk（见 _first_frame_speed）
    lateral_gate = ego_area_ml | ego_area_nd  # (B,N,T)
    # devkit get_collision_type 的 elif 链（pdm_scorer_utils L40-62）
    # 逐序吸收为布尔式：stopped_ego → 无责；stopped_track → 有责；
    # behind(ACTIVE_REAR) → **无责短路**（先于前杠判定！）；前杠
    # (ACTIVE_FRONT) → 有责；else LATERAL → gate 定责。吸收后：
    # at_fault = ¬se ∧ (st ∨ (¬behind ∧ (front_hit ∨ gate)))。
    # 2026-09-25 收官评审 G1：旧式 front_hit 未被 ¬behind 门控，
    # behind∧front_hit（长车深重叠侧刮）误判有责——与 devkit 的
    # behind 短路链序相反。
    at_fault = ~stopped_ego.unsqueeze(-1) & (
        track_stopped[:, None, None, :]
        | (~behind & (front_hit | lateral_gate.unsqueeze(-1)))
    )
    return _first_hit_scores(colliding, at_fault, is_agent)


def _first_hit_scores(colliding, at_fault, is_agent):
    B, N, T, A = colliding.shape
    # A scene batch can legitimately contain no tracked objects at all.  In
    # that case the candidate has no possible collision and therefore receives
    # the neutral NC score of 1.0.  Reducing over the empty agent dimension
    # would otherwise raise ``amin(): ... non-zero size``.
    if A == 0:
        return colliding.new_ones((B, N), dtype=torch.float32)

    has_any = colliding.any(dim=2)  # (B,N,A)
    # 首碰帧 = min{t: coll}。不用 argmax：并列最大值时不保证返回
    # 首个，且 SAT 在亚毫米间隙帧（fp32 归约顺序）可能翻转——min
    # 语义下翻转帧只会是更大的 t，不影响定责帧选择
    t_range = torch.arange(T, device=colliding.device).view(1, 1, -1, 1)
    first_t = torch.where(colliding, t_range, torch.full_like(t_range, T)).amin(dim=2).clamp(max=T - 1)  # (B,N,A)
    # 注意：gather 要求 idx 除 gather 维外与 input 形状完全一致，
    # idx (B,N,A,1) vs input (B,N,T,A) 末维不匹配 → 行为未定义
    # （2026-09-16 实测静默给出错误结果）；用高级索引
    b_idx, n_idx, a_idx = torch.meshgrid(
        torch.arange(B, device=colliding.device),
        torch.arange(N, device=colliding.device),
        torch.arange(A, device=colliding.device), indexing='ij')
    at_fault_first = at_fault[b_idx, n_idx, first_t, a_idx]  # (B,N,A)
    # is_agent: (A,) 或 (B,A)（跨场景 pad）——统一到可广播 (B,1,A)
    if is_agent.dim() == 1:
        is_agent = is_agent[None, None, :]
    else:
        is_agent = is_agent.unsqueeze(1)
    cand = torch.where(has_any & at_fault_first,
                       torch.where(is_agent, 0.0, 0.5), 1.0)
    return cand.amin(dim=2)




