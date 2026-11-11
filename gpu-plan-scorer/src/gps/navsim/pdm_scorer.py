"""NAVSIM PDM 打分子链装配（v1）：NC + DAC + ego_progress。

聚合语义（pdm_scorer.py `_aggregate_pdm_scores`，2026-09-16 核对）：

- 乘性指标（NC、DAC、DDC、TTC）连乘 → 门控 progress：masked
  progress 的 max 为分母（阈值 5 m，低于则全部归 1）；
- 加权均值（progress 5、ttc 5、lane_keeping 2、comfort 2+2，
  two-frame comfort 排除）× 乘性积 = final。

全七子项 + 聚合器已装配（2026-09-25 收官）：与 devkit PDM score
逐式对齐（e2e 对拍 tools/e2e_devkit.py），已声明偏差见
docs/benchmarks.md（comfort proposal 状态场约定等）。progress
归一化由 aggregate_pdm_scores 内部单源实现（乘性门控=四项积，
devkit masked-progress 口径）。

数据源：extract_navsim_cache.py 导出的 npz（栅格、预拆分 polygon
层、centerline+arclen、track box/vel/type）。新导出文件在离线阶段
完成 drivable/isect/route/lane/tl 几何拆分、lane 简化和 edge table
构建；canonical poly_* 仍保留给 parity/debug。旧 npz 走兼容装配路径。
"""

import numpy as np
import torch

from gps.navsim.ego_areas import SceneGeometry, contains_grid_raster
from gps.navsim.ego_area_nc import ego_area_axes, no_at_fault_collision, ego_polygons_corners

PROGRESS_WEIGHT = 5.0


class NavsimSceneBatch:
    """跨场景批量几何上下文。npz_list: 每场景一个 dict（np.load）。"""

    LANE_TYPES = (0, 11)  # SemanticMapLayer.LANE / LANE_CONNECTOR 值

    _PREPARED_KEYS = (
        "driv_vertices", "driv_offsets", "driv_bbox",
        "isect_vertices", "isect_offsets", "isect_bbox",
        "route_vertices", "route_offsets", "route_bbox",
        "lane_vertices", "lane_offsets", "lane_bbox", "lane_edge_table",
        "tl_vertices", "tl_offsets", "tl_bbox", "tl_frames",
    )

    def __init__(self, npz_list, device="cuda", build_reference=False):
        B = len(npz_list)
        self.device = device
        # Keep the canonical arrays available only for the optional Shapely
        # parity/reference path.  The production prepared path never walks
        # them to rebuild geometry.
        self._npz_list = npz_list
        # np.load 标量为 0-d array（[()] 取值）；兼容存成 1 元素数组的形式
        _gr = npz_list[0]["grid_res"]
        self.grid_res = float(_gr[()] if _gr.ndim == 0 else _gr.ravel()[0])
        grids, origins = [], []
        for d in npz_list:
            grids.append(torch.as_tensor(np.asarray(d["grid"])))
            origins.append(torch.as_tensor(np.asarray(d["grid_origin"], dtype=np.float64)))
        G = grids[0].shape[0]
        self.grids = torch.stack(grids).to(device)          # (B,G,G) uint8
        self.grid_origins = torch.stack(origins).to(device)  # (B,2)
        # Keep a host copy so prepared geometry loading does not force a
        # device-to-host synchronization just to translate polygon vertices.
        self.grid_origins_cpu = np.stack([
            np.asarray(d["grid_origin"], dtype=np.float64) for d in npz_list
        ])
        assert all(g.shape == (G, G) for g in grids), "栅格尺寸跨场景不一致"

        if all(key in d for d in npz_list for key in self._PREPARED_KEYS):
            self._init_prepared_context(npz_list)
            if build_reference:
                self.ensure_shapely_reference()
            return

        # 轨道几何拆层：drivable=全部面；lane=LANE|LANE_CONNECTOR
        # （按面提取顶点段重拼——flat 布局下 lane 面顶点是全量顶点
        # 的子集段，直接截前缀会与 offsets 错位）
        # drivable 精判只需 driv 四层面（lane/connector ⊆ drivable 并集，
        # 已验证 lane_subset_drivable 1m² 噪声——排除后预筛量减半）
        DRIV = (1, 17, 5, 15)  # devkit [ROADBLOCK,INTERSECTION,DRIVABLE_AREA,CARPARK_AREA] 逐名对齐（G6）
        driv_npz = []
        for d in npz_list:
            pt = np.asarray(d["poly_types"])
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)
            mask = np.isin(pt, DRIV)
            sel = np.nonzero(mask)[0]
            rings = [verts[offs[i]:offs[i + 1]] for i in sel]
            driv_npz.append({
                'poly_vertices': np.concatenate(rings) if rings else np.zeros((0, 2)),
                'poly_offsets': np.cumsum([0] + [len(r) for r in rings]),
                'poly_bbox': (np.stack([np.concatenate([r.min(0), r.max(0)]) for r in rings])
                              if rings else np.zeros((0, 4))),
            })
        # INTERSECTION 面（poly_types==1）：TTC lateral gate 的
        # is_in_layer(INTERSECTION) 语义（devkit L566-575）
        ISECT = (1,)
        isect_npz = []
        for d in npz_list:
            pt = np.asarray(d["poly_types"])
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)
            sel = np.nonzero(np.isin(pt, ISECT))[0]
            rings = [verts[offs[i]:offs[i + 1]] for i in sel]
            isect_npz.append({
                'poly_vertices': np.concatenate(rings) if rings else np.zeros((0, 2)),
                'poly_offsets': np.cumsum([0] + [len(r) for r in rings]),
                'poly_bbox': (np.stack([np.concatenate([r.min(0), r.max(0)]) for r in rings])
                              if rings else np.zeros((0, 4))),
            })
        self.isect_geom = SceneGeometry.from_npz_list(isect_npz, device=device,
                                                      grid_origins=self.grid_origins_cpu)
        # v2：on-route lane 面（DDC oncoming 判定，devkit L359-361：
        # 中心点不在任何 on-route lane 面内 = oncoming）+ 红灯
        # connector 面（TLC）
        route_npz, tl_npz = [], []
        tlf_list = []
        for d in npz_list:
            pt = np.asarray(d["poly_types"])
            pr = np.asarray(d["poly_route"]).astype(bool)
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)

            def _sub(mask):
                sel = np.nonzero(mask)[0]
                rings = [verts[offs[i]:offs[i + 1]] for i in sel]
                return {
                    'poly_vertices': np.concatenate(rings) if rings else np.zeros((0, 2)),
                    'poly_offsets': np.cumsum([0] + [len(r) for r in rings]),
                    'poly_bbox': (np.stack([np.concatenate([r.min(0), r.max(0)]) for r in rings])
                                  if rings else np.zeros((0, 4))),
                }

            route_npz.append(_sub(np.isin(pt, NavsimSceneBatch.LANE_TYPES) & pr))
            if "tl_frames" not in d:
                raise KeyError(
                    "npz 缺 tl_frames（TLC v3 逐帧激活契约）——旧导出"
                    "（t=0 快照）已废，请 tools/extract_navsim_cache.py 重导")
            tv = np.asarray(d["tl_verts"], dtype=np.float64)
            to = np.asarray(d["tl_offsets"], dtype=np.int64)
            tlf = np.asarray(d["tl_frames"], dtype=np.int64)
            rings = [tv[to[i]:to[i + 1]] for i in range(len(to) - 1)]
            assert len(rings) == len(tlf), 'tl_frames 须与面表 1:1'
            tlf_list.append(tlf)
            tl_npz.append({
                'poly_vertices': np.concatenate(rings) if rings else np.zeros((0, 2)),
                'poly_offsets': np.cumsum([0] + [len(r) for r in rings]),
                'poly_bbox': (np.stack([np.concatenate([r.min(0), r.max(0)]) for r in rings])
                              if rings else np.zeros((0, 4))),
            })
        self.tl_face_frame = torch.as_tensor(
            np.concatenate(tlf_list) if tlf_list else np.zeros(0, dtype=np.int64),
            dtype=torch.long, device=device)             # (F_total,) 面激活帧
        # history_states（comfort padding，(H,11) 逐场景 ragged）
        self.history_list = [np.asarray(d["history_states"], dtype=np.float64)
                             for d in npz_list]
        self.route_lane_geom = SceneGeometry.from_npz_list(
            route_npz, device=device, grid_origins=self.grid_origins_cpu)
        self.tl_geom = SceneGeometry.from_npz_list(
            tl_npz, device=device, grid_origins=self.grid_origins_cpu)
        self.driv_geom = SceneGeometry.from_npz_list(driv_npz, device=device,
                                                     grid_origins=self.grid_origins_cpu)
        # lane 面 Douglas-Peucker 简化 ε=0.01m：长面（V 数百~959）
        # 主导精判成本（分档桶 V=max(lens)）；边界偏移 <1cm << 贴边
        # 带 5cm——偏移影响的角点必被贴边带捕获走 fp64 重判，parity
        # 不受影响（0/738 重验）
        from shapely.geometry import Polygon as _Spoly
        SIMPLIFY_EPS = 0.01
        lane_npz = []
        for d in npz_list:
            pt = np.asarray(d["poly_types"])
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)
            bb = np.asarray(d["poly_bbox"], dtype=np.float64)
            mask = self._lane_mask(pt)
            seg = np.diff(offs)
            lv, lo, lb = [], [0], []
            for i in np.nonzero(mask)[0]:
                ring = verts[offs[i]:offs[i + 1]]
                if len(ring) > 8:
                    sp = _Spoly(ring).simplify(SIMPLIFY_EPS, preserve_topology=True)
                    r2 = np.asarray(sp.exterior.coords)[:-1]
                    if len(r2) >= 3 and len(r2) < len(ring):
                        ring = r2
                lv.append(ring)
                lo.append(lo[-1] + len(ring))
                lb.append(np.concatenate([ring.min(0), ring.max(0)]))
            lane_npz.append({
                "poly_vertices": np.concatenate(lv) if lv else np.zeros((0, 2)),
                "poly_offsets": np.array(lo, dtype=np.int64),
                "poly_bbox": np.stack(lb) if lb else np.zeros((0, 4)),
            })
        # lane 层用 fp64：角点贴 lane 边界线（车道线行走）时 fp32
        # 1e-5 误差会翻转 even-odd；帧级预筛后精判对数少，fp64 免费
        # lane 层精判走 shapely contains_xy（与 devkit 同引擎；
        # 帧级预筛后每场景一次向量化调用）。fp64 顶点自建，绕开
        # even-odd 自实现与 shapely 的未知分歧。
        from shapely.geometry import Polygon as _Poly
        from shapely import contains_xy as _contains_xy
        self._contains_xy = _contains_xy
        # shapely 参考树（_multiple_lanes_shapely 测试参照用）：必须
        # 用未简化的 lane_npz 原始几何，与下方 GPU geom 的 DP 简化
        # 版本刻意不同——两份数据不共用
        self.lane_polys, self.lane_bboxes, self.lane_scene_idx = [], [], []
        for si, d in enumerate(npz_list):
            pt = np.asarray(d["poly_types"])
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)
            mask = self._lane_mask(pt)
            seg = np.diff(offs)
            for i in np.nonzero(mask)[0]:
                vv = verts[offs[i]:offs[i + 1]]
                self.lane_polys.append(_Poly(vv))
                self.lane_bboxes.append(np.concatenate([vv.min(0), vv.max(0)]))
                self.lane_scene_idx.append(si)
        self.lane_bboxes = np.stack(self.lane_bboxes) if self.lane_bboxes else np.zeros((0, 4))
        self.lane_scene_idx = np.array(self.lane_scene_idx, dtype=np.int64)
        import shapely as _shp
        if self.lane_polys:
            for pg in self.lane_polys:
                _shp.prepare(pg)
            self._lane_tree = _shp.STRtree(self.lane_polys)
        else:
            self._lane_tree = None
        # fp32 顶点 + mixed 精判（fp32 预判 + 贴边对 <5cm fp64 重判）——
        # 与 devkit contains_xy 0/738 对齐，GPU 快路径可行（TRIAGE 记录
        # 的 9/738"非贴边分歧"系坐标系 bug，非算法问题）
        self.lane_geom = SceneGeometry.from_npz_list(lane_npz, device=device,
                                                     grid_origins=self.grid_origins_cpu,
                                                     dtype=torch.float32)
        # centerline 与邻车（A 跨场景不同 → pad 到 max，pad 位
        # valid=False；types pad 0=VEHICLE 但被 valid 屏蔽）
        # centerline pad 到 M_max（批量投影一次张量运算，替代
        # B 次 python 循环——B=256 时循环是 v1 链最大头 ~950ms）
        cl_list = [np.asarray(d["centerline"], dtype=np.float64) for d in npz_list]
        al_list = [np.asarray(d["cum_arclen"], dtype=np.float64) for d in npz_list]
        M_max = max(c.shape[0] for c in cl_list)
        cl_pad = np.zeros((len(cl_list), M_max, 2))
        al_pad = np.zeros((len(cl_list), M_max))
        cl_valid = np.zeros((len(cl_list), M_max), dtype=bool)
        for i, (c, a) in enumerate(zip(cl_list, al_list)):
            m = c.shape[0]
            cl_pad[i, :m] = c
            al_pad[i, :m] = a
            cl_valid[i, :m] = True
            if m < M_max:  # pad 段重复末点（seg_len2=0，valid=False 双保险）
                cl_pad[i, m:] = c[-1]
        self.centerline = torch.as_tensor(cl_pad).to(device)
        self.cum_arclen = torch.as_tensor(al_pad).to(device)
        self.cl_valid = torch.as_tensor(cl_valid).to(device)
        # 逐帧契约（2026-09-25 e2e 对拍后）：track_boxes (B,A,T,5)、
        # track_vel (B,A,T,2)、track_valid (B,A,T) 为 devkit 打分
        # 帧轴的逐帧观测（2Hz GT 插值 10Hz，标准上下文 t=0..5.0 = 51
        # 帧；前 41 帧对应 proposal，后 10 帧是 TTC lookahead）。旧
        # 格式（track_vel0 帧 0 外推）已废——strict loader 直接报错。
        if "track_vel" not in npz_list[0]:
            raise KeyError(
                "npz 缺 track_vel（逐帧契约）——旧导出格式已废，请用 "
                "tools/extract_navsim_cache.py 重新导出（51 帧逐帧）")
        A_max = max(np.asarray(d["track_valid"]).shape[1] for d in npz_list)
        T_obs = int(np.asarray(npz_list[0]["track_valid"]).shape[0])
        boxes, vels, valids, type_rows = [], [], [], []
        for d in npz_list:
            tb = np.asarray(d["track_boxes"], dtype=np.float64)  # (T,A_b,5)
            tv = np.asarray(d["track_vel"], dtype=np.float64)    # (T,A_b,2)
            tvv = np.asarray(d["track_valid"], dtype=bool)       # (T,A_b)
            assert tb.shape[0] == T_obs, f'逐帧契约: 观测帧数 {tb.shape[0]} != {T_obs}'
            Ab = tb.shape[1]
            pb = np.zeros((A_max, T_obs, 5)); pb[:Ab] = tb.transpose(1, 0, 2)
            pv = np.zeros((A_max, T_obs, 2)); pv[:Ab] = tv.transpose(1, 0, 2)
            pvalid = np.zeros((A_max, T_obs), dtype=bool); pvalid[:Ab] = tvv.transpose(1, 0)
            ptypes = np.zeros(A_max, dtype=np.int8)
            # pad 位填 0（=VEHICLE）与真实类型同值——靠 valid 屏蔽；
            # 任何直接消费 track_types 的下游必须先过 valid mask
            ptypes[:Ab] = np.asarray(d["track_types"], dtype=np.int8)
            boxes.append(pb); vels.append(pv); valids.append(pvalid); type_rows.append(ptypes)
        self.track_boxes = torch.stack([torch.as_tensor(x) for x in boxes]).to(device)    # (B,A,T,5)
        self.track_vel = torch.stack([torch.as_tensor(x) for x in vels]).to(device)       # (B,A,T,2)
        self.track_valid = torch.stack([torch.as_tensor(x) for x in valids]).to(device)   # (B,A,T)
        self.track_types = torch.stack([torch.as_tensor(x) for x in type_rows]).to(device)  # (B,A)
        self.A = A_max

    def _init_prepared_context(self, npz_list):
        """Load exporter-prepared static context without semantic rebuilding."""
        origins = self.grid_origins_cpu
        self.isect_geom = SceneGeometry.from_prepared_npz_list(
            npz_list, "isect", device=self.device, grid_origins=origins)
        self.route_lane_geom = SceneGeometry.from_prepared_npz_list(
            npz_list, "route", device=self.device, grid_origins=origins)
        self.tl_geom = SceneGeometry.from_prepared_npz_list(
            npz_list, "tl", device=self.device, grid_origins=origins)
        self.driv_geom = SceneGeometry.from_prepared_npz_list(
            npz_list, "driv", device=self.device, grid_origins=origins)
        self.lane_geom = SceneGeometry.from_prepared_npz_list(
            npz_list, "lane", device=self.device, grid_origins=origins,
            edge_key="lane_edge_table")

        self.tl_face_frame = torch.as_tensor(
            np.concatenate([np.asarray(d["tl_frames"]) for d in npz_list])
            if npz_list else np.zeros(0, dtype=np.int64),
            dtype=torch.long, device=self.device)
        self.history_list = [np.asarray(d["history_states"], dtype=np.float64)
                             for d in npz_list]

        cl_list = [np.asarray(d["centerline"], dtype=np.float64) for d in npz_list]
        al_list = [np.asarray(d["cum_arclen"], dtype=np.float64) for d in npz_list]
        M_max = max(c.shape[0] for c in cl_list)
        cl_pad = np.zeros((len(cl_list), M_max, 2))
        al_pad = np.zeros((len(cl_list), M_max))
        cl_valid = np.zeros((len(cl_list), M_max), dtype=bool)
        for i, (c, a) in enumerate(zip(cl_list, al_list)):
            m = c.shape[0]
            cl_pad[i, :m] = c
            al_pad[i, :m] = a
            cl_valid[i, :m] = True
            if m < M_max:
                cl_pad[i, m:] = c[-1]
        self.centerline = torch.as_tensor(cl_pad).to(self.device)
        self.cum_arclen = torch.as_tensor(al_pad).to(self.device)
        self.cl_valid = torch.as_tensor(cl_valid).to(self.device)

        if "track_vel" not in npz_list[0]:
            raise KeyError(
                "npz 缺 track_vel（逐帧契约）——请用 "
                "tools/extract_navsim_cache.py 重新导出（51 帧逐帧）")
        A_max = max(np.asarray(d["track_valid"]).shape[1] for d in npz_list)
        T_obs = int(np.asarray(npz_list[0]["track_valid"]).shape[0])
        boxes, vels, valids, type_rows = [], [], [], []
        for d in npz_list:
            tb = np.asarray(d["track_boxes"], dtype=np.float64)
            tv = np.asarray(d["track_vel"], dtype=np.float64)
            tvv = np.asarray(d["track_valid"], dtype=bool)
            assert tb.shape[0] == T_obs, f"逐帧契约: 观测帧数 {tb.shape[0]} != {T_obs}"
            Ab = tb.shape[1]
            pb = np.zeros((A_max, T_obs, 5)); pb[:Ab] = tb.transpose(1, 0, 2)
            pv = np.zeros((A_max, T_obs, 2)); pv[:Ab] = tv.transpose(1, 0, 2)
            pvalid = np.zeros((A_max, T_obs), dtype=bool); pvalid[:Ab] = tvv.transpose(1, 0)
            ptypes = np.zeros(A_max, dtype=np.int8)
            ptypes[:Ab] = np.asarray(d["track_types"], dtype=np.int8)
            boxes.append(pb); vels.append(pv); valids.append(pvalid); type_rows.append(ptypes)
        self.track_boxes = torch.stack([torch.as_tensor(x) for x in boxes]).to(self.device)
        self.track_vel = torch.stack([torch.as_tensor(x) for x in vels]).to(self.device)
        self.track_valid = torch.stack([torch.as_tensor(x) for x in valids]).to(self.device)
        self.track_types = torch.stack([torch.as_tensor(x) for x in type_rows]).to(self.device)
        self.A = A_max

        # Shapely is test/reference-only.  It is constructed on demand by
        # _multiple_lanes_shapely, never during online PDMS construction.
        self.lane_polys = None
        self.lane_bboxes = None
        self.lane_scene_idx = None
        self._contains_xy = None
        self._lane_tree = None

    def ensure_shapely_reference(self):
        """Lazily build the CPU reference lane tree for parity tests only."""
        if self._lane_tree is not None:
            return
        from shapely.geometry import Polygon
        from shapely import contains_xy
        import shapely

        lane_polys, lane_bboxes, lane_scene_idx = [], [], []
        for si, d in enumerate(self._npz_list):
            pt = np.asarray(d["poly_types"])
            verts = np.asarray(d["poly_vertices"], dtype=np.float64)
            offs = np.asarray(d["poly_offsets"], dtype=np.int64)
            for i in np.flatnonzero(self._lane_mask(pt)):
                vv = verts[offs[i]:offs[i + 1]]
                lane_polys.append(Polygon(vv))
                lane_bboxes.append(np.concatenate([vv.min(0), vv.max(0)]))
                lane_scene_idx.append(si)
        self.lane_polys = lane_polys
        self.lane_bboxes = (np.stack(lane_bboxes)
                            if lane_bboxes else np.zeros((0, 4)))
        self.lane_scene_idx = np.asarray(lane_scene_idx, dtype=np.int64)
        self._contains_xy = contains_xy
        if self.lane_polys:
            for polygon in self.lane_polys:
                shapely.prepare(polygon)
            self._lane_tree = shapely.STRtree(self.lane_polys)
        else:
            self._lane_tree = None

    @staticmethod
    def _lane_mask(ptypes):
        return np.isin(ptypes, NavsimSceneBatch.LANE_TYPES)

def _multiple_lanes_shapely(traj: torch.Tensor, scene: NavsimSceneBatch) -> torch.Tensor:
    """multiple_lanes (B,N,T)——shapely 精判（devkit 同引擎）。

    【角色】测试参照实现（test_parity_navsim_ml 的参考路径），
    非生产——生产 ml 走 ego_area_axes 的 Triton 融合链。

    批量单次调用：全部帧 bbox 一次 STRtree query（bulk）→ 候选
    (frame, face) 对 → prepared contains_xy 一次 elementwise →
    face 角点计数。faces/树在 NavsimSceneBatch 构造时缓存。"""
    import numpy as _np
    B, N, T, _ = traj.shape
    traj_c = traj.detach().cpu().numpy()
    HL, HW = 2.588, 1.1485
    out = _np.zeros((B, N, T), dtype=bool)
    scene.ensure_shapely_reference()
    if scene._lane_tree is None:
        return torch.from_numpy(out).to(traj.device)
    # 角点（全局）全批一次构造
    c = traj_c[..., :3]
    x, y, h = c[..., 0], c[..., 1], c[..., 2]
    cs, sn = _np.cos(h), _np.sin(h)
    cx, cy = x + 1.461 * cs, y + 1.461 * sn
    corn = _np.stack([_np.stack([cx + HL * cs - HW * sn, cy + HL * sn + HW * cs], -1),
                      _np.stack([cx - HL * cs - HW * sn, cy - HL * sn + HW * cs], -1),
                      _np.stack([cx - HL * cs + HW * sn, cy - HL * sn - HW * cs], -1),
                      _np.stack([cx + HL * cs + HW * sn, cy + HL * sn - HW * cs], -1)], -2)
    frames_flat = corn.reshape(B * N * T, 4, 2)
    fmin = frames_flat.min(axis=1)
    fmax = frames_flat.max(axis=1)
    # shapely.box 向量化一次构造（Python 循环 8200 次 ~250ms 是
    # 之前的主要开销）
    import shapely as _shp2
    boxes = _shp2.box(fmin[:, 0], fmin[:, 1], fmax[:, 0], fmax[:, 1])
    # 无谓词 bbox 查询（R-tree C 层，5ms）：返回 (2,n) = (input_idx,
    # tree_idx) 对；predicate='intersects' 会对每候选项做谓词验证
    # （实测 715ms @ B=32），bbox 相交对直接交给 prepared contains_xy
    tree_pairs = scene._lane_tree.query(boxes)
    fi = _np.asarray(tree_pairs[0])
    face_j = _np.asarray(tree_pairs[1])
    pts = frames_flat[fi]  # (M,4,2)
    res = scene._contains_xy(
        _np.repeat(_np.asarray(scene.lane_polys, dtype=object)[face_j], 4),
        pts.reshape(-1, 2)[:, 0], pts.reshape(-1, 2)[:, 1]).reshape(-1, 4)
    cnt_face = res.sum(axis=1)  # (M,)
    frames_h = fi
    faces_h = face_j
    # per (frame, face) 聚合：face 唯一化
    # (frame,face) 在 query 对中天然唯一 → 无需 ufunc.at（无缓冲
    # ufunc.at 是著名慢操作，实测 ~50ms）；帧级聚合用 bincount
    n_polys = len(scene.lane_polys)
    key = frames_h.astype(np.int64) * (n_polys + 1) + faces_h
    uniq, inv = _np.unique(key, return_inverse=True)
    cnt_u = _np.zeros(len(uniq), dtype=_np.int32)
    cnt_u[inv] = cnt_face
    frames_u = (uniq // (n_polys + 1)).astype(np.int64)
    n_f = B * N * T
    cnt_by_frame = _np.bincount(frames_u, weights=(cnt_u >= 1).astype(_np.float64), minlength=n_f)
    all4_cnt = _np.bincount(frames_u, weights=(cnt_u >= 4).astype(_np.float64), minlength=n_f)
    multi = (cnt_by_frame > 1) & ~(all4_cnt > 0)
    return torch.from_numpy(multi.reshape(B, N, T)).to(traj.device)


def score_pdm_v1(traj: torch.Tensor, scene: NavsimSceneBatch) -> dict:
    """NAVSIM v1 打分。

    traj: (B,N,T,3) 后轴位姿 @0.1s（全局坐标，T=41），任意设备
    （内部统一到 scene.device）。
    返回 dict：nc (B,N)、dac (B,N)、progress (B,N)、final (B,N)。
    final = (NC×DAC) × Σw·s/Σw（w 对已实现项重归一；progress 权重 5，
    无其它加权项时退化为 progress 本身）。
    """
    B, N, T, _ = traj.shape
    assert T == 41, "NAVSIM proposal_sampling = 40 poses + 初帧"
    traj = traj.to(scene.device, dtype=torch.float64)

    # ---- ego 区域时间轴 ----
    # ego_area_axes 返回 (non_drivable, multiple_lanes)——之前丢弃 ml
    # 又在下面独立循环重算一遍（ml 是 v1 链最大头，重复计算 ×2）
    nd, ml = ego_area_axes(traj, scene.grids, scene.grid_origins, scene.grid_res,
                           scene.driv_geom, scene.lane_geom)
    dac = ~nd.any(dim=-1)  # (B,N) DAC=non_drivable 时间轴 any 的补

    # ---- NC（观测 = 逐帧插值 GT，devkit 打分帧轴） ----
    # Triton 路径不物化 (B,N,T,A) 中间张量（仅 3 个 bool 输出），
    # 旧分块（为 torch 路径内存）不再必要——整批一次调用
    nc = no_at_fault_collision(traj, scene.track_boxes, scene.track_vel,
                               scene.track_valid, scene.track_types, nd, ml,
                               scene_origin=scene.grid_origins)  # (B,N)

    # ---- TTC（二值违约：投影碰撞 + 定责门控，devkit L492-580） ----
    from gps.navsim.ttc import time_to_collision
    ttc_score, ttc_first_t = time_to_collision(
        traj, scene, nd, ml, scene_origin=scene.grid_origins)  # (B,N)

    # ---- TLC + DDC + lane_keeping（乘性/加权项） ----
    # isect_center（box 中心点 ∈ INTERSECTION）被 lane_keeping 与
    # DDC 共用（同一批点）——共享计算
    from gps.navsim.tlc_ddc import (traffic_light_compliance,
                                    driving_direction_compliance,
                                    isect_mask_centers)
    from gps.navsim.lane_keeping import lane_keeping_score
    isect_c = isect_mask_centers(traj, scene)               # (B,N,T)
    tlc = traffic_light_compliance(traj, scene)             # (B,N) {0,1}
    ddc = driving_direction_compliance(traj, scene, isect_center=isect_c)
    lane_keep = lane_keeping_score(traj, scene, isect_center=isect_c)

    # ---- history_comfort（savgol 6 指标束 + 历史 padding） ----
    from gps.navsim.comfort import history_comfort
    comfort = history_comfort(traj, scene)  # (B,N) {0,1}

    # ---- progress（门控归一） ----
    from gps.navsim.pdm_metrics import ego_progress_raw_batch
    prog_raw = ego_progress_raw_batch(traj.to(scene.centerline.dtype),
                                      scene.centerline, scene.cum_arclen,
                                      scene.cl_valid)
    # ---- 聚合（devkit _aggregate_pdm_scores 公式，四项齐） ----
    from gps.navsim.aggregate import aggregate_pdm_scores
    agg = aggregate_pdm_scores(nc, dac, tlc, ddc, prog_raw,
                               ttc_score, lane_keep, comfort)
    return {"nc": nc, "dac": dac, "tlc": tlc, "ddc": ddc,
            "mult": agg["mult"],
            "progress": agg["progress_norm"], "progress_raw": prog_raw,
            "ttc": ttc_score, "ttc_time_idx": ttc_first_t,
            "lane_keeping": lane_keep, "history_comfort": comfort,
            "final": agg["final"]}


def score_pdms_v1(traj: torch.Tensor, scene: NavsimSceneBatch) -> dict:
    """Standard NAVSIM PDMS used by the repository's CPU scorer.

    This entry point intentionally does not call the extended ``score_pdm_v1``
    aggregate: standard PDMS has only NC and DAC as multipliers and uses
    proposal comfort (not history comfort) with weights 5/5/2 over 12.
    """
    from gps.navsim.aggregate import aggregate_pdms_scores
    from gps.navsim.comfort import proposal_comfort
    from gps.navsim.pdm_metrics import ego_progress_raw_batch
    from gps.navsim.tlc_ddc import driving_direction_compliance, isect_mask_centers
    from gps.navsim.ttc import time_to_collision

    B, N, T, _ = traj.shape
    assert T == 41, "NAVSIM proposal_sampling = 40 poses + 初帧"
    traj = traj.to(scene.device, dtype=torch.float64)

    nd, ml = ego_area_axes(traj, scene.grids, scene.grid_origins, scene.grid_res,
                           scene.driv_geom, scene.lane_geom)
    dac = ~nd.any(dim=-1)
    nc = no_at_fault_collision(traj, scene.track_boxes, scene.track_vel,
                               scene.track_valid, scene.track_types, nd, ml,
                               scene_origin=scene.grid_origins)
    ttc, ttc_first_t = time_to_collision(
        traj, scene, nd, ml, scene_origin=scene.grid_origins)
    isect_center = isect_mask_centers(traj, scene)
    ddc = driving_direction_compliance(traj, scene, isect_center=isect_center)
    prog_raw = ego_progress_raw_batch(
        traj.to(scene.centerline.dtype), scene.centerline,
        scene.cum_arclen, scene.cl_valid)
    comfort = proposal_comfort(traj)
    agg = aggregate_pdms_scores(nc, dac, prog_raw, ttc, comfort)
    return {
        "nc": nc,
        "dac": dac,
        "progress": agg["progress_norm"],
        "progress_raw": prog_raw,
        "ttc": ttc,
        "ttc_time_idx": ttc_first_t,
        "comfort": comfort,
        "ddc": ddc,
        "mult": agg["mult"],
        "final": agg["final"],
    }

