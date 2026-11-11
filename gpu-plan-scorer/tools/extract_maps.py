"""地图提取：gpkg → DAC 用 drivable area 多边形张量（M2 输入）
+ 碰撞侧碰门控用的车道路径层（lane/lane-connector 面 + 图邻接）。

复刻 devkit NuPlanMap._initialize_drivable_area 的语义：drivable_area
矢量层 = road_segments ∪ intersections ∪ generic_drivable_areas ∪
carpark_areas（pd.concat，不合并几何，逐行独立）。坐标经 to_crs 转到
meta 层声明的 UTM 带（与 ego_pose 的 UTM 坐标同系），与
GPKGMapsDB.load_vector_layer 同义。

输出 per location：polygons (P, V, 2) NaN-padded + valid (P, V) bool
+ bbox (P, 4)（minx/miny/maxx/maxy，供空间裁剪）。MultiPolygon 展开
为单 Polygon（devkit 逐行距离语义等价：Point.distance 对 MultiPolygon
= 到其子多边形的最小距离）。

**警告（洞/interiors 未支持）**：本脚本只提取多边形外环
（`exterior`），内环（洞）被丢弃。devkit 的 shapely 几何会自动尊重
洞（点到带洞多边形的距离包含洞边界）；若地图数据中存在带洞多边形
（如可行驶区域中央挖掉非驶区域），本提取会静默高估可行驶范围、
GPU 判据与 devkit 分歧。使用前必须核对洞数（两张 mini 图实测为 0）；
换图或复用到其它项目时先跑核数，不为 0 则需扩展张量格式支持内环。
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np

LAYERS = ["road_segments", "intersections", "generic_drivable_areas", "carpark_areas"]


def extract_location(gpkg_path: Path, out_path: Path) -> None:
    map_meta = gpd.read_file(gpkg_path, layer="meta", engine="pyogrio")
    crs = map_meta[map_meta["key"] == "projectedCoordSystem"]["value"].iloc[0]

    polys = []
    for layer in LAYERS:
        gdf = gpd.read_file(gpkg_path, layer=layer, engine="pyogrio").to_crs(crs)
        for geom in gdf.geometry:
            polys += [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    # S2（独立审查 2026-09-08）：洞数断言必须覆盖 DAC 消费的 drivable
    # 四层——丢洞会静默高估可行驶范围 → 漏报 far → 分数错误打 1。
    holes = sum(len(q.interiors) for q in polys)
    assert holes == 0, f"drivable layers contain {holes} interiors — extractor drops holes, see module warning" 

    n = len(polys)
    vmax = max(len(p.exterior.coords) for p in polys)
    xy = np.full((n, vmax, 2), np.nan)
    valid = np.zeros((n, vmax), dtype=bool)
    for i, p in enumerate(polys):
        c = np.asarray(p.exterior.coords)
        xy[i, : len(c)] = c
        valid[i, : len(c)] = True
    bbox = np.column_stack(
        [
            np.nanmin(xy[:, :, 0], axis=1),
            np.nanmin(xy[:, :, 1], axis=1),
            np.nanmax(xy[:, :, 0], axis=1),
            np.nanmax(xy[:, :, 1], axis=1),
        ]
    )
    # ---- 车道路径层（侧碰门控输入）----
    # lanes_polygons：普通车道面（fid 即 devkit Lane.id = str(fid)）；
    # gen_lane_connectors_scaled_width_polygons：路口连接段面（devkit
    # LaneConnector 的 polygon 属性即此层，nuplan_map.py L80）；
    # lane_connectors 表的 entry/exit_lane_fid 给图邻接。注意 devkit
    # 命名：连接段的 exit_lane_fid 是其入边车道（车流驶出的车道）、
    # entry_lane_fid 是其出边车道。
    def pack_layer(gdf, fid_col):
        ps = []
        fids = []
        for fid, geom in zip(gdf[fid_col], gdf.geometry):
            ps += [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
            fids += [fid] * (1 if geom.geom_type == "Polygon" else len(geom.geoms))
        holes = sum(len(q.interiors) for q in ps)
        assert holes == 0, f"unexpected {holes} interiors — extractor drops holes, see module warning"
        m = len(ps)
        vm = max((len(q.exterior.coords) for q in ps), default=1)
        xy = np.full((m, vm, 2), np.nan)
        valid = np.zeros((m, vm), dtype=bool)
        for i, q in enumerate(ps):
            c = np.asarray(q.exterior.coords)
            xy[i, : len(c)] = c
            valid[i, : len(c)] = True
        bb = np.column_stack([np.nanmin(xy[:, :, 0], axis=1), np.nanmin(xy[:, :, 1], axis=1),
                              np.nanmax(xy[:, :, 0], axis=1), np.nanmax(xy[:, :, 1], axis=1)]) if m else np.zeros((0, 4))
        return xy, valid, bb, np.asarray(fids, dtype=np.int64)

    lanes = gpd.read_file(gpkg_path, layer="lanes_polygons", engine="pyogrio").to_crs(crs)
    conn_poly = gpd.read_file(gpkg_path, layer="gen_lane_connectors_scaled_width_polygons", engine="pyogrio").to_crs(crs)
    import sqlite3
    con = sqlite3.connect(gpkg_path)
    # lane_connectors.fid（GPKG 主键）= poly 层 lane_connector_fid 引用
    # 的 id 空间；devkit 用 DataFrame 行索引（=fid）查表，同义。
    adj = con.execute("SELECT fid, entry_lane_fid, exit_lane_fid FROM lane_connectors ORDER BY fid").fetchall()
    con.close()
    lane_xy, lane_valid, lane_bbox, lane_fids = pack_layer(lanes, "lane_fid")
    conn_xy, conn_valid, conn_bbox, conn_fids = pack_layer(conn_poly, "lane_connector_fid")
    fid_to_idx = {int(f): i for i, f in enumerate(conn_fids)}
    # 邻接按 fid 字典直查（poly 层行序 ≠ sqlite 主键序，任何按行
    # 序对齐的写法都会错位——曾两次踩坑，最终由 route_chain parity
    # 对拍暴露）
    adj_by_fid = {int(r[0]): (int(r[1]), int(r[2])) for r in adj}
    conn_entry_lane = np.array([adj_by_fid[int(f)][0] for f in conn_fids], dtype=np.int64)
    conn_exit_lane = np.array([adj_by_fid[int(f)][1] for f in conn_fids], dtype=np.int64)

    np.savez_compressed(
        out_path, polygons=xy, valid=valid, bbox=bbox, crs=crs,
        lane_polygons=lane_xy, lane_valid=lane_valid, lane_bbox=lane_bbox, lane_fids=lane_fids,
        conn_polygons=conn_xy, conn_valid=conn_valid, conn_bbox=conn_bbox, conn_fids=conn_fids,
        conn_entry_lane_fid=conn_entry_lane, conn_exit_lane_fid=conn_exit_lane,
    )
    print(f"{gpkg_path.parent.name}: {n} drivable polys, {len(lane_fids)} lanes, "
          f"{len(conn_fids)} connectors, Vmax={vmax}, crs={crs} -> {out_path}")


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: extract_maps.py <maps_root> <location> <out.npz>")
        raise SystemExit(1)
    maps_root, location, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    gpkg = next((maps_root / location).glob("*/map.gpkg"))
    extract_location(gpkg, out)


if __name__ == "__main__":
    main()
