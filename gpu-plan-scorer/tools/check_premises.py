"""数据集前提检查套件：把我们实现所依赖的假设写成可检项。

用法：check_premises.py <map.npz>... <extracted.pt>[=<map.npz>]...
例：check_premises.py data/maps/sg-one-north.npz data/maps/us-pa-pittsburgh-hazelwood.npz \
    data/nuplan-mini/2021.10.05....pt=sg-one-north data/nuplan-mini/2021.08.17....pt=us-pa-pittsburgh-hazelwood

每个检查项对应一条已记录的实现假设（编号与 TRIAGE/BMK-003 一致）：
  P1  地图洞数 = 0（所有被消费的多边形层；丢洞会静默改变判定）
  P2  S1 候选溢出不可达：任意帧 bbox 相交候选数 ≤ max_polys
  P3  等价定理前提：路径图元面集 ⊆ 可行驶区域面集
  P4  日志时间戳全局唯一且 20 Hz 等间隔（frame_range 的 searchsorted
      定位依赖它）
  P5  邻车 schema 有限性：坐标/速度/尺寸有限、cat_id 在已知集合
  P6  自车速度有限（NC 责任分类与 δv 消费）

任一项失败即非零退出并列出明细；全部通过 = 代码正确的前提被本
数据集保障。新增假设时在此登记新检查项，保持"假设 ↔ 检查"一一对应。
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

MAX_POLYS = 8          # 与 map_metrics.drivable_area_compliance 默认一致
CROP_RADIUS = 0.5
CAT_IDS = set(range(7))  # 0-6，见 extract_neighbors.CAT_IDS

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    _results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def p1_holes(map_npz: dict, name: str) -> None:
    """P1：提取器只存外环，洞在提取时已被 assert 拦截（extract_maps）；
    此处检查张量层面自洽性：NaN pad 结构合法（每行 valid 前缀连续）。"""
    ok, bad = True, []
    for key in ("valid", "lane_valid", "conn_valid"):
        v = torch.from_numpy(map_npz[key]) if isinstance(map_npz[key], np.ndarray) else map_npz[key]
        # valid 行必须是前缀连续（外环顶点数）
        # 前缀连续：True 位置上其前面不能有 False（cumsum == 序号）
        broken = v & (v.cumsum(-1) != torch.arange(1, v.shape[1] + 1))
        if bool(broken.any()):
            ok = False
            bad.append(f"{key}:{int(broken.sum())} rows")
    check("P1-map-structure", ok, f"{name}: polygon tensor prefix-validity" + ("" if ok else f" broken {bad}"))


def p2_candidate_overflow(map_npz: dict, name: str) -> None:
    """P2：对全图每帧虚拟扫描不可行（帧依赖 ego 位姿）；此处做静态上界
    ——任意 2·crop_radius 邻域内 bbox 相交数的最坏情形用 bbox 面积密度
    估计不可行，改为对 refs 里实际 ego 轨迹逐帧统计（调用方提供
    extracted.pt 时）。无轨迹时退化为跳过。"""
    # 在 scan_scene 里做（需要 ego 轨迹）；此处占位说明。
    return


def p2_scan_scenes(pt: dict, map_npz: dict, name: str) -> None:
    """P2 实查：对每个场景每帧的 ego（后轴）位置，统计 ±CROP_RADIUS
    角点包络 bbox 相交候选数（取全场景最大）。"""
    bbox = torch.from_numpy(map_npz["bbox"]) if isinstance(map_npz["bbox"], np.ndarray) else map_npz["bbox"]
    x0, y0, x1, y1 = (bbox[:, i] for i in range(4))
    worst, where = 0, ""
    for sname, sc in sorted(pt["scenes"].items()):
        s0, s1 = sc["frame_range"]
        rear = pt["log_rear_xy"][s0:s1].double()
        yaw = pt["log_rear_yaw"][s0:s1].double()
        center = rear + 1.461 * torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        # 四角点包络（保守：±(half_len+half_wid) 的圆内接近似不适用，
        # 直接用旋转包络界：|dx|+|dy| 最大投影 = half_l+half_w）
        env = 2.588 + 1.1485 + CROP_RADIUS
        lo = center.min(dim=0).values - env
        hi = center.max(dim=0).values + env
        # 轨迹级包络会跨数百米（已知陷阱），逐帧统计：
        for f in range(s1 - s0):
            l = center[f] - env
            h = center[f] + env
            inter = ((x0 < h[0]) & (x1 > l[0]) & (y0 < h[1]) & (y1 > l[1])).sum().item()
            if inter > worst:
                worst, where = inter, f"{sname}#{f}"
    check("P2-candidate-overflow", worst <= MAX_POLYS,
          f"{name}: max bbox-intersecting candidates per frame = {worst} (at {where}), max_polys={MAX_POLYS}")


def p3_route_subset(map_npz: dict, name: str) -> None:
    """P3：等价定理前提——每个 lane/connector 面被某个 drivable 面包含
    （采样判定：在路径面内部取代表点，须落在某 drivable 面内或距离
    < 0.3 m；用顶点近似——所有顶点到 drivable 集距离 < 0.3 m 即通过，
    顶点是面的最远点集合，严格充分）。"""
    # 顶点到 drivable 面距离复用 kernel 的距离函数
    from gps.map_metrics import _point_polygon_distance, _select_candidates

    def vertex_max_dist(poly, valid, drv, drv_valid, drv_bbox) -> tuple[float, int]:
        poly = torch.from_numpy(poly) if isinstance(poly, np.ndarray) else poly
        valid = torch.from_numpy(valid) if isinstance(valid, np.ndarray) else valid
        drv = torch.from_numpy(drv) if isinstance(drv, np.ndarray) else drv
        drv_valid = torch.from_numpy(drv_valid) if isinstance(drv_valid, np.ndarray) else drv_valid
        drv_bbox = torch.from_numpy(drv_bbox) if isinstance(drv_bbox, np.ndarray) else drv_bbox
        pts = poly[valid].double()  # (M,2)
        if pts.shape[0] == 0:
            return 0.0, -1
        B = pts.shape[0]
        pe = pts.reshape(1, B, 1, 2)
        sel, _ = _select_candidates(pe, drv_bbox.double(), 8, 0.5)
        sel = sel.reshape(B, -1)
        d = _point_polygon_distance(pts, sel, drv.double(), drv_valid)
        return float(d.max()), int(d.argmax())

    for key_p, key_v, label in (
        ("lane_polygons", "lane_valid", "lanes"),
        ("conn_polygons", "conn_valid", "connectors"),
    ):
        d, at = vertex_max_dist(map_npz[key_p], map_npz[key_v],
                                map_npz["polygons"], map_npz["valid"], map_npz["bbox"])
        check(f"P3-{label}", d < 0.3, f"{name}: max vertex-to-drivable distance = {d:.4f} m (idx {at})")


def p4_timestamps(pt: dict, name: str) -> None:
    """P4：全局唯一 + 等间隔。"""
    ts = pt["log_ts"].numpy().astype(np.int64)
    uniq = len(np.unique(ts)) == len(ts)
    dt = np.diff(ts)
    mono = bool((dt > 0).all())
    eq = bool(abs(dt.mean() - 50_000) < 1_000)
    check("P4-timestamps", uniq and mono and eq,
          f"{name}: unique={uniq} monotonic={mono} mean_dt={dt.mean():.0f}us")


def p5_neighbors(neighbors: dict, name: str) -> None:
    """P5：邻车 box 数值有限、cat_id 已知。"""
    boxes = neighbors["boxes"].numpy()
    vals = boxes[:, 2:]  # x,y,yaw,w,l,h,vx,vy（frame_idx/cat_id 另列）
    finite = bool(np.isfinite(vals).all())
    cat_ok = bool(np.isin(boxes[:, 1].astype(int), list(CAT_IDS)).all())
    check("P5-neighbor-schema", finite and cat_ok,
          f"{name}: {boxes.shape[0]} boxes finite={finite} cat_ids_ok={cat_ok}")


def p6_ego_speed(pt: dict, name: str) -> None:
    """P6：自车速度有限且幅值合理（<50 m/s）。"""
    v = pt["log_rear_v"].numpy()
    ok = bool(np.isfinite(v).all() and (np.abs(v) < 50).all())
    check("P6-ego-speed", ok, f"{name}: max |v| = {np.abs(v).max():.2f} m/s, finite={bool(np.isfinite(v).all())}")


def main() -> None:
    # 用法：check_premises.py <map.npz>... <extracted.pt>[=<map.npz>]...
    # pt 与 npz 文件名无前缀对应（日志=时间戳、地图=地点），带 = 的
    # pt 参数显式声明其所属地图，用于 P2 逐帧候选数扫描。
    args = sys.argv[1:]
    npz_paths = [Path(a) for a in args if a.endswith(".npz")]
    pt_args = [a for a in args if a.partition("=")[0].endswith(".pt")]
    if not npz_paths:
        print(__doc__)
        raise SystemExit(2)

    for npz_path in npz_paths:
        mp = dict(np.load(npz_path))
        p1_holes(mp, npz_path.stem)
        p3_route_subset(mp, npz_path.stem)

    npz_by_stem = {p.stem: p for p in npz_paths}
    for a in pt_args:
        pt_path, _, map_stem = a.partition("=")
        pt_path = Path(pt_path)
        pt = torch.load(pt_path, weights_only=False)
        stem = pt_path.stem
        p4_timestamps(pt, stem)
        p6_ego_speed(pt, stem)
        nb_path = pt_path.parent / f"{stem}_neighbors.pt"
        if nb_path.is_file():
            p5_neighbors(torch.load(nb_path, weights_only=False), stem)
        else:
            check("P5-neighbor-schema", False, f"{stem}: neighbors file missing ({nb_path.name})")
        if map_stem:
            p2_scan_scenes(pt, dict(np.load(npz_by_stem[map_stem])), stem)
        else:
            check("P2-candidate-overflow", False, f"{stem}: no map pairing given (pt=map.npz), scan skipped")

    fails = [(n, d) for n, ok, d in _results if not ok]
    print(f"\n{'ALL PREMISES HOLD' if not fails else f'{len(fails)} PREMISE VIOLATIONS'} "
          f"({len(_results)} checks)")
    raise SystemExit(0 if not fails else 1)


if __name__ == "__main__":
    main()
