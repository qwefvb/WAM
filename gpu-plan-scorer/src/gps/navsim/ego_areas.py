"""NAVSIM ego 区域时间轴（multiple_lanes / non_drivable）——GPU 查表
主路径 + 边界带精判。

数据来源：extract_navsim_cache.py 导出的三值栅格（0 outside /
1 inside / 2 band）与 flat polygon 顶点。非 band cell 整块同质
（band = 边界 buffer(0.4 m + 半对角 0.354 m) 覆盖），查表即精确
语义；band 点（占比 ~2-8%）走 SceneGeometry 精判，
与 shapely contains 逐位一致（2026-09-14 验证：真实场景 4646
非 band 采样 0 mismatch，396k 全对含 band 精判 0 mismatch）。
"""

import torch

CELL_OUTSIDE, CELL_INSIDE, CELL_BAND = 0, 1, 2


class SceneGeometry:
    """batch 场景的多边形几何：全局 flat 顶点 + 每场景 poly 段。

    把 B 个场景的 flat polygon concat 成全局数组，避免精判阶段
    的 per-scene 循环（256 次 launch + gather 带宽是预算杀手，
    2026-09-14 实测 246 ms）。torch 链精判按环长分四档桶
    （≤128/≤256/≤512/>512，桶内 V=档位上界，消除超长面 padding
    的带宽浪费）；生产 lane 层精判走 Triton 融合 kernel
    （triton_refine），本类 torch 链为回退与 fp64 贴边重判服务。"""

    SMALL_RING = 128  # 小面桶的顶点上界（覆盖 P99 的 lane/crossing 面）

    # fp32 局部坐标容差（局部化后坐标 <200 m，fp32 精度 ~1e-5 m；
    # 3090 fp64 吞吐 1:32，精判 gather 全 fp64 是耗时主因）
    BOUNDARY_EPS = 1e-6

    def __init__(self, vertices, offsets, bboxes, scene_poly_base, scene_poly_count, n_vertices):
        self.vertices = vertices          # (ΣV,2) 全局 flat
        self.offsets = offsets            # (ΣP+1,) 全局
        self.bboxes = bboxes              # (ΣP,4)
        self.scene_poly_base = scene_poly_base   # (B,) 场景首 poly 全局 id
        self.scene_poly_count = scene_poly_count # (B,) 场景 poly 数
        self.n_vertices = n_vertices      # host 常量
        # CPU 副本：prescreen 分块需要逐场景面数（避免每 chunk 的
        # int(.max()) GPU→CPU 同步）
        self._poly_count_cpu = None

    @property
    def poly_count_cpu(self):
        """逐场景面数（CPU numpy，构造后静态）——prescreen 分块
        的排序依据，避免每 chunk 的 int(.max()) 同步。"""
        if self._poly_count_cpu is None:
            self._poly_count_cpu = self.scene_poly_count.detach().cpu().numpy()
        return self._poly_count_cpu

    @classmethod
    def from_npz_list(cls, npz_list, device="cuda", grid_origins=None, dtype=torch.float32):
        """Build geometry from canonical polygon arrays.

        This is the compatibility path for older NPZ files. New scorer
        exports should use :meth:`from_prepared_npz_list`, which avoids
        rebuilding semantic polygon subsets in the training process.
        """
        return cls._from_array_list(
            [
                {
                    "poly_vertices": d["poly_vertices"],
                    "poly_offsets": d["poly_offsets"],
                    "poly_bbox": d["poly_bbox"],
                }
                for d in npz_list
            ],
            device=device,
            grid_origins=grid_origins,
            dtype=dtype,
        )

    @classmethod
    def from_prepared_npz_list(cls, npz_list, prefix: str, device="cuda",
                               grid_origins=None, dtype=torch.float32,
                               edge_key=None):
        """Build geometry from exporter-produced, semantic layer arrays.

        The polygon layer has already been split and (for lanes) simplified
        offline.  Only local-coordinate conversion, batch concatenation and
        the device copy remain here.
        """
        arrays = [
            {
                "poly_vertices": d[f"{prefix}_vertices"],
                "poly_offsets": d[f"{prefix}_offsets"],
                "poly_bbox": d[f"{prefix}_bbox"],
                **({"edge_table": d[edge_key]} if edge_key is not None else {}),
            }
            for d in npz_list
        ]
        return cls._from_array_list(
            arrays,
            device=device,
            grid_origins=grid_origins,
            dtype=dtype,
        )

    @classmethod
    def _from_array_list(cls, npz_list, device="cuda", grid_origins=None,
                         dtype=torch.float32):
        # grid_origins: (B,2) 各场景栅格原点；顶点预减 origin 转
        # 局部坐标（数值 <200）。dtype=float32：精判 gather 算术走
        # fp32（3090 fp64 1:32）；dtype=float64：用于角点贴 lane 边界
        # 线的判定（fp32 1e-5 误差会在亚毫米边界上翻转 even-odd）——
        # lane 层精判对数少（帧级预筛后数百），fp64 成本可忽略
        vs, vs64, offs, bbs, edge_tables = [], [], [0], [], []
        base, count = [], []
        for si, d in enumerate(npz_list):
            n_v = int(d["poly_offsets"][-1])
            v = torch.as_tensor(d["poly_vertices"][:n_v])
            if grid_origins is not None:
                v = v - torch.as_tensor(grid_origins[si])
            vs64.append(v.to(device=device, dtype=torch.float64))
            vs.append(v.to(device=device, dtype=dtype))
            seg = d["poly_offsets"][1:] - d["poly_offsets"][:-1]
            base.append(len(offs) - 1)
            count.append(len(seg))
            for s in seg:
                offs.append(offs[-1] + int(s))
            bb = torch.as_tensor(d["poly_bbox"])
            if grid_origins is not None:
                bb = bb - torch.as_tensor(grid_origins[si]).repeat(2)
            bbs.append(bb.to(device=device, dtype=dtype))
            if "edge_table" in d:
                edge = torch.as_tensor(d["edge_table"])
                if grid_origins is not None and edge.numel():
                    edge = edge.clone()
                    edge[[0, 2]] -= float(grid_origins[si][0])
                    edge[[1, 3]] -= float(grid_origins[si][1])
                edge_tables.append(edge.to(device=device, dtype=dtype))
        obj = cls(
            torch.cat(vs), torch.tensor(offs, dtype=torch.long, device=device), torch.cat(bbs),
            torch.tensor(base, dtype=torch.long, device=device),
            torch.tensor(count, dtype=torch.long, device=device),
            sum(int(d["poly_offsets"][-1]) for d in npz_list),
        )
        if dtype == torch.float32:
            # 保留局部化 fp64 顶点（~12MB/256 场景）：贴边带 fp64 重判
            # 的真精度源——.double() 类型提升救不回 fp32 量化
            obj._vertices64 = torch.cat(vs64)
        if edge_tables:
            obj._edges_cache = torch.cat(edge_tables, dim=1)
        return obj

    def _edge_table(self) -> torch.Tensor:
        """边表 (n_vertices, 6)：[x1,y1,x2,y2,dx_over_dy,inv_L2]。

        预计算目的：精判热路径消去除法（消费级 GPU fp32 div 吞吐
        ~1/8，xint/t 各一次 div 是 even-odd/dist 的主要算力开销）
        并把 pv/pv_next 双 gather 合并为单次边表 gather。
        dy==0 时 dx_over_dy=0（straddle 必假，值不参与判定）；
        L2==0 时 inv_L2=0（退化边，dist 退化为点到端点）。"""
        if getattr(self, '_edges_cache', None) is None:
            x1 = self.vertices[:, 0]
            y1 = self.vertices[:, 1]
            # 每顶点的下一边起点 = 同面下一顶点（末顶点绕回首顶点）
            offs = self.offsets
            nxt = torch.arange(len(x1), device=x1.device) + 1
            # 面末顶点的 next = 面首顶点
            face_id = torch.bucketize(torch.arange(len(x1), device=x1.device), offs[1:], right=True)
            face_start = offs[:-1][face_id]
            face_end = offs[1:][face_id] - 1
            nxt = torch.where(nxt > face_end, face_start, nxt)
            x2 = x1[nxt]
            y2 = y1[nxt]
            dx = x2 - x1
            dy = y2 - y1
            dod = torch.where(dy != 0, dx / torch.where(dy != 0, dy, torch.ones_like(dy)), torch.zeros_like(dx))
            L2 = dx * dx + dy * dy
            inv_L2 = torch.where(L2 > 0, 1.0 / torch.where(L2 > 0, L2, torch.ones_like(L2)), torch.zeros_like(L2))
            # channel-major (6, n_vertices)：精判按通道 gather 得到
            # 连续 (M,V) 输出——(M,V,6) interleaved 的 e[...,k] 是
            # stride-6 访问，后续全部 elementwise kernel 非合并
            self._edges_cache = torch.stack([x1, y1, x2, y2, dod, inv_L2], dim=0)
        return self._edges_cache

    def contains_pairs(self, points_local: torch.Tensor, poly_idx: torch.Tensor) -> torch.Tensor:
        """点 vs 指定全局 poly 的 contains（分桶精判）。

        points_local: (M,2) fp32 局部坐标；poly_idx: (M,) 全局 poly。
        返回 (M,) bool（even-odd，边界 False）。"""
        pl = self.offsets[1:] - self.offsets[:-1]
        lens = pl[poly_idx]
        result = torch.zeros(points_local.shape[0], dtype=torch.bool, device=points_local.device)
        # 桶分档：大面（V 数百）的对若与小面同桶，V=max(lens) 会把
        # (M,V) gather 张量撑大一个数量级（实测 V_max=959 时 212ms
        # 全在 gather 流量）——按 lens 分档后各桶 V 贴近实际面长
        for bucket, mask_fn in (
            (self.SMALL_RING, lens <= self.SMALL_RING),
            (256, (lens > self.SMALL_RING) & (lens <= 256)),
            (512, (lens > 256) & (lens <= 512)),
            (None, lens > 512),
        ):
            sel = mask_fn.nonzero(as_tuple=False)[:, 0]
            if sel.numel() == 0:
                continue
            V = bucket if bucket is not None else int(lens[sel].max())
            result[sel] = self._bucket_pair_mask_with_v(points_local[sel], poly_idx[sel], lens[sel], V)
        return result

    BOUNDARY_BAND = 0.05  # 角点距面边界 <5cm 的对 → fp64 重判
    # 阈值依据：输入侧 fp64 局部化后顶点/角点 ulp ~3e-5 m，τ=0.05m
    # 为其保守倍数（护栏角色——上游若改进可形式化收紧；τ 必须覆盖
    # 全链最坏量化噪声，见 mixed 精判正确性论证）

    def contains_pairs_mixed(self, points_local: torch.Tensor, poly_idx: torch.Tensor) -> torch.Tensor:
        """fp32 预判 + 贴边角点（<BOUNDARY_BAND）fp64 重判。

        判定依据（对拍分析）：fp32 与 fp64 的分歧仅发生在角点贴面
        边界 ≤0.0135m 的帧（fp32 全局量化 ulp=0.0625m 吞贴边判定）；
        非贴边点 even-odd 对 dtype 不敏感。贴边判定按**角点级**：
        仅贴边角点 fp64 重判（pair 级重判会浪费 4× fp64 量）。
        """
        pl = self.offsets[1:] - self.offsets[:-1]
        lens = pl[poly_idx]
        M = points_local.shape[0]
        result = torch.zeros(M, dtype=torch.bool, device=points_local.device)
        dist = torch.full((M,), float('inf'), dtype=torch.float32, device=points_local.device)
        for bucket, mask_fn in (
            (self.SMALL_RING, lens <= self.SMALL_RING),
            (256, (lens > self.SMALL_RING) & (lens <= 256)),
            (512, (lens > 256) & (lens <= 512)),
            (None, lens > 512),
        ):
            sel = mask_fn.nonzero(as_tuple=False)[:, 0]
            if sel.numel() == 0:
                continue
            V = bucket if bucket is not None else int(lens[sel].max())
            r, d2 = self._bucket_pair_mask_with_v(points_local[sel], poly_idx[sel], lens[sel], V,
                                                  return_dist=True, skip_on_seg=True)
            result[sel] = r
            dist[sel] = d2  # 注意：这里是距离²
        adj = dist < self.BOUNDARY_BAND ** 2
        if not bool(adj.any()):
            return result
        fp64_geom = self._fp64_geom()
        sel2 = adj.nonzero(as_tuple=False)[:, 0]
        result[sel2] = fp64_geom.contains_pairs(points_local[sel2].double(), poly_idx[sel2])
        return result

    def _fp64_geom(self):
        """fp64 顶点的同结构 SceneGeometry（惰性缓存）。"""
        if getattr(self, '_fp64_cache', None) is None:
            import dataclasses
            g = SceneGeometry.__new__(SceneGeometry)
            g.__dict__.update(self.__dict__)
            if getattr(self, '_vertices64', None) is not None:
                g.vertices = self._vertices64  # 真精度源（未量化）
            else:
                g.vertices = self.vertices.double()  # 退化：仅类型提升
            g.bboxes = self.bboxes.double()
            # __dict__ 复制会把 fp32 边表缓存带过来——fp64 重判若用
            # fp32 边表，顶点被量化回 fp32（贴边带内判定可能翻转），
            # 必须删除让其以 fp64 顶点重建
            g.__dict__.pop('_edges_cache', None)
            self._fp64_cache = g
        return self._fp64_cache

    def _bucket_pair_mask(self, pts, poly, lens, bucket, return_dist=False):
        V = self.SMALL_RING if bucket is not None else int(lens.max())
        return self._bucket_pair_mask_with_v(pts, poly, lens, V, return_dist=return_dist)

    def _bucket_pair_mask_with_v(self, pts, poly, lens, V, return_dist=False, skip_on_seg=False):
        E = self._edge_table()
        base = self.offsets[poly][:, None]
        ar = torch.arange(V, device=self.vertices.device)[None, :]
        idx = (base + ar).clamp_max(self.n_vertices - 1)
        valid_v = ar < lens[:, None]
        # 按通道 gather（channel-major 表）——输出连续 (M,V)，后续
        # elementwise 全合并；比单次 (M,V,6) gather + stride-6 读快
        x1 = E[0][idx]
        y1 = E[1][idx]
        x2 = E[2][idx]
        y2 = E[3][idx]
        px, py = pts[:, 0][:, None], pts[:, 1][:, None]
        if return_dist:
            # 点到段距离²（比较用 dist²<band²，免去 sqrt）——t 的
            # 除法由预计算 inv_L2 消除
            dx, dy = x2 - x1, y2 - y1
            t = ((px - x1) * dx + (py - y1) * dy) * E[5][idx]
            t = t.clamp(0.0, 1.0)
            qx = x1 + t * dx
            qy = y1 + t * dy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            d2 = torch.where(valid_v, d2, torch.full_like(d2, float('inf')))
            min_d2 = d2.amin(dim=1)
        straddle = (y1 > py) != (y2 > py)
        # xint 的除法由预计算 dx/dy 消除
        xint = x1 + (py - y1) * E[4][idx]
        crossing = straddle & (px < xint) & valid_v
        inside = (crossing.sum(dim=1) % 2) == 1
        if skip_on_seg:
            # 贴边带重判路径：on-seg（eps=1e-6）点距边界 << band，
            # 必被贴边带捕获走 fp64 重判（含 on-seg 语义）——fp32
            # 预判跳过省 ~40% 张量
            result = inside
        else:
            eps = self.BOUNDARY_EPS
            cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
            on_seg = (
                (cross.abs() <= eps)
                & (px >= torch.minimum(x1, x2) - eps)
                & (px <= torch.maximum(x1, x2) + eps)
                & (py >= torch.minimum(y1, y2) - eps)
                & (py <= torch.maximum(y1, y2) + eps)
                & valid_v
            )
            result = inside & ~on_seg.any(dim=1)
        if return_dist:
            return result, min_d2
        return result

    def _bucket_gather_contains(self, pair_pt, pair_poly, points_local, out):
        """对 (batch_idx, pt_idx, poly_idx 全局) 命中对做分桶精判并回写
        out (B,Pt)：points_local fp32 局部坐标。"""
        # Triton 融合优先（fp32 even-odd 预判 + 贴边带 fp64 重判，
        # 语义与 contains_pairs_mixed 一致——docstring 承诺的
        # shapely 边界语义由此保证，而非仅靠 cell 值对拍）
        try:
            from gps.navsim.triton_refine import triton_refine
            if points_local.is_cuda and self.vertices.dtype == torch.float32:
                inside, d2 = triton_refine(points_local, pair_poly, self._edge_table(), self.offsets)
                adj = d2 < self.BOUNDARY_BAND ** 2
                if bool(adj.any()):
                    sel = adj.nonzero(as_tuple=False)[:, 0]
                    inside[sel] = self._fp64_geom().contains_pairs(
                        points_local[sel].double(), pair_poly[sel])
            else:
                raise RuntimeError('triton unavailable')
        except Exception:
            inside = self.contains_pairs(points_local, pair_poly)
        res = inside
        # 同一 (b,pt) 多 poly 命中 → any：重复索引上 |= 不安全（False
        # 覆盖 True），只写 True 幂等
        flat = (pair_pt[:, 0] * out.shape[1] + pair_pt[:, 1])[res]
        out.view(-1)[flat] = True

def contains_grid_raster(
    points: torch.Tensor,
    grids: torch.Tensor,
    grid_origins: torch.Tensor,
    grid_res: float,
    geom: SceneGeometry,
) -> torch.Tensor:
    """点是否落在任一 drivable polygon 内（shapely contains 语义，
    边界 False）。边界语义由精判的贴边带 fp64 重判保证（on-seg
    点距边界 << 带宽，必被捕获）。

    points: (B, Pt, 2)；grids: (B,G,G) uint8；grid_origins: (B,2)
    （栅格中心 = 场景 ego 初始位姿）；scene_vertices/scene_offsets:
    每场景 flat polygon。返回 (B, Pt) bool。

    实现：查表主路径全批向量化；band 点 nonzero 后逐场景精判
    （band 点占比小，循环 launch 开销可忽略）。"""
    B, Pt, _ = points.shape
    G = grids.shape[-1]
    # cell 索引
    rel = points - grid_origins[:, None, :]  # (B,Pt,2)
    # 导出约定：grid[row, col]，row 沿 y、col 沿 x（meshgrid(xs, ys)）
    col = torch.floor(rel[..., 0] / grid_res + G / 2).long()
    row = torch.floor(rel[..., 1] / grid_res + G / 2).long()
    in_grid = (col >= 0) & (col < G) & (row >= 0) & (row < G)
    col = col.clamp(0, G - 1)
    row = row.clamp(0, G - 1)
    cell = torch.gather(grids.reshape(B, -1), 1, row * G + col)  # (B,Pt) uint8

    out = torch.zeros(B, Pt, dtype=torch.bool, device=points.device)
    out |= (cell == CELL_INSIDE) & in_grid

    # band 点与出界点均精判（出界 = 栅格覆盖外，静默 False 是
    # 正确性缺口——真实打分链的 4s 轨迹点不越 ±100m，此路径
    # 是防御性兜底）。跨场景批化：band/出界点 (b,pt) 展平 →
    # 场景 poly 段 bbox 预筛（pad 到 P_max）→ 分桶 gather 精判。
    need = (cell == CELL_BAND) | ~in_grid  # (B,Pt)
    bp_all = need.nonzero(as_tuple=False)  # (M,2) [b, pt]
    # 精判中间张量随命中量平方级膨胀（B=256 随机点可达 60 万
    # band 点 × 全场景面 bbox）——分批限内存
    CHUNK = 100_000
    for chunk_start in range(0, len(bp_all), CHUNK):
        bp = bp_all[chunk_start:chunk_start + CHUNK]
        if bp.shape[0] == 0:
            continue
        sel_pts = (points[bp[:, 0], bp[:, 1]] - grid_origins[bp[:, 0]]).float()  # (M,2) 局部 fp32
        # 每点 vs 所在场景 poly 段 bbox（pad 到 P_max）
        P_max = int(geom.poly_count_cpu.max())
        base = geom.scene_poly_base[bp[:, 0]][:, None]  # (M,1)
        ar = torch.arange(P_max, device=points.device)[None, :]
        poly_idx = base + ar  # 越界 clamp 后 mask
        cnt = geom.scene_poly_count[bp[:, 0]][:, None]
        valid_poly = ar < cnt
        poly_idx = poly_idx.clamp_max(len(geom.offsets) - 2)
        bb = geom.bboxes[poly_idx]  # (M,P_max,4)
        hit = (
            (sel_pts[:, None, 0] >= bb[..., 0]) & (sel_pts[:, None, 1] >= bb[..., 1])
            & (sel_pts[:, None, 0] <= bb[..., 2]) & (sel_pts[:, None, 1] <= bb[..., 3])
            & valid_poly
        )
        pair = hit.nonzero(as_tuple=False)  # (M',2) [row into bp, poly_slot]
        if pair.shape[0]:
            pair_poly = poly_idx[pair[:, 0], pair[:, 1]]
            geom._bucket_gather_contains(bp[pair[:, 0]], pair_poly, sel_pts[pair[:, 0]], out)
    return out


def _pair_based_contains(points_local, point_scene, geom, n_faces):
    """旧两段式（bbox 预筛 + 逐对精判 + 每对贴边重判）→ (F,) bool。
    CPU 路径与 triton 贴边点子集共用（逐对语义：非贴边对 fp32、
    贴边对 fp64——mixed 精判的原始粒度）。"""
    F = points_local.shape[0]
    device = points_local.device
    acc = torch.zeros(F, dtype=torch.int8, device=device)
    P_max = int(geom.poly_count_cpu.max())
    if P_max == 0 or F == 0:
        return acc > 0
    base = geom.scene_poly_base[point_scene][:, None]
    ar = torch.arange(P_max, device=device)[None, :]
    cnt = geom.scene_poly_count[point_scene][:, None]
    poly_idx = (base + ar).clamp_max(n_faces - 1)
    bb = geom.bboxes[poly_idx]
    px = points_local[:, 0:1]
    py = points_local[:, 1:2]
    hit = ((px >= bb[..., 0]) & (py >= bb[..., 1])
           & (px <= bb[..., 2]) & (py <= bb[..., 3])) & (ar < cnt)
    pair = hit.nonzero(as_tuple=False)
    if pair.shape[0] == 0:
        return acc > 0
    pts = points_local[pair[:, 0]]
    faces = poly_idx[pair[:, 0], pair[:, 1]]
    if not (points_local.is_cuda and geom.vertices.dtype == torch.float32):
        inside = geom.contains_pairs(pts, faces)  # CPU 直走 torch（非回退）
    else:
        try:
            from gps.navsim.triton_refine import triton_refine
            inside, d2 = triton_refine(pts.float(), faces,
                                       geom._edge_table(), geom.offsets)
            adj = d2 < geom.BOUNDARY_BAND ** 2
            if bool(adj.any()):
                sel = adj.nonzero(as_tuple=False)[:, 0]
                inside[sel] = geom._fp64_geom().contains_pairs(
                    pts[sel].double(), faces[sel])
        except Exception as e:
            from gps.navsim._fallback import fallback_log
            fallback_log('isect-contains', e)
            inside = geom.contains_pairs(pts, faces)
    acc.index_add_(0, pair[:, 0], inside.to(torch.int8))
    return acc > 0


def contains_points_any(points_local: torch.Tensor, point_scene: torch.Tensor,
                        geom) -> torch.Tensor:
    """(F,2) 点 → (F,) bool：任一 face 含点（shapely contains 语义，
    边界 False——贴边带 fp64 重判保证）。points_local=场景局部坐标；
    point_scene=(F,) 每点所属场景索引。用途：TTC 的 INTERSECTION
    gate、lane_keeping/DDC 的中心点判定。

    CUDA 路径 = triton_contains 融合 kernel（标量面循环 bbox 早退 +
    逐面 even-odd + min-d²，零 pair 物化）；**贴边点**（min-d²
    <band²，量 ~0.3%）回落逐对 mixed 精判（每对粒度的 fp64 重判
    ——整点全场景面重判会放大重判量，2026-09-25 实测教训）。"""
    F = points_local.shape[0]
    device = points_local.device
    n_faces = len(geom.offsets) - 1
    if n_faces <= 0 or F == 0:
        return torch.zeros(F, dtype=torch.bool, device=device)

    if points_local.is_cuda and geom.vertices.dtype == torch.float32:
        try:
            from gps.navsim.triton_contains import triton_contains_any
            inside, d2 = triton_contains_any(
                points_local.contiguous(), point_scene.contiguous(),
                geom.scene_poly_base, geom.scene_poly_count,
                geom.bboxes, geom.offsets, geom._edge_table())
            adj = d2 < geom.BOUNDARY_BAND ** 2
            sel = adj.nonzero(as_tuple=False)[:, 0]
            if sel.numel() > 0:
                # 贴边点：逐对 mixed 重判（fp32 预判 + 每对 fp64 重判）
                inside[sel] = _pair_based_contains(
                    points_local[sel].float(), point_scene[sel], geom, n_faces)
            return inside
        except Exception as e:
            from gps.navsim._fallback import fallback_log
            fallback_log('contains-any', e)

    return _pair_based_contains(points_local, point_scene, geom, n_faces)
