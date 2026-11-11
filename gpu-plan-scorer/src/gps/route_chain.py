"""devkit route 链的 CPU 复刻（M3 前置：侧碰门控的 in_route 时间轴）。

对照 nuplan/planning/metrics/utils/route_extractor.py + ego_lane_change.py
逐行核对（2026-09-09）。判定目标：每帧 in_route (F,) bool = 自车四角点
处于共同或连通的车道路径对象中（truthy 的 common/connecting 集合）。

复刻的行为面（与 devkit 语义同源，几何用 shapely——devkit 依赖本身，
contains = 边界不算）：

1. 逐帧逐角点（顺序 FL,RL,RR,FR）：
   - 若候选集非空：先查候选含点（`contains_point`，边界不算）；
     若全不中**且候选恰一个**，查其出边含点；
   - 未命中则查图：lane 优先（devkit `get_one_map_object`：多个 lane
     含同一抛错——真实数据 lane 不重叠），否则全部含点的连接段；
   - ind==1 帧把结果并入候选（devkit 首帧特例，ind=0 不并入）；
   - 每角点结果按 id 去重并入下帧候选集。
2. common/connecting 判定（`extract_common_or_connecting_route_objs`）：
   - 四角点全无对象 → set()（falsy：全出可行驶结构）；
   - 任一角点无对象 → None（falsy：角点分属不同对象）；
   - common = 四集合交集，非空即真；
   - connecting = rear 互∪出边 交叉 ∩ (front_left∪入边 ∩ rear_right∪出边)
     ∩ (front_right∪入边 ∩ rear_left∪出边)，非空即真；
   - 否则 None。
3. devkit 的"相邻帧相同则复用结果"优化不影响 truthy 值，不复制。
4. devkit `remove_extra_lane_connectors` / get_route 只服务
   ego_progress 指标，不在本链上，不复刻。

输入：extract_maps.py 的地图 npz（lane/connectors 面张量 + 邻接），
shapely Polygon 对象按 location 构造一次缓存。
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
from shapely import STRtree
from shapely.geometry import Point, Polygon


class RouteMap:
    """从 extract_maps npz 构造的 route 对象图（id 空间 = GPKG fid）。"""

    def __init__(self, map_npz: dict):
        def polys(key_p, key_v, key_f):
            P = map_npz[key_p]
            V = map_npz[key_v]
            out = {}
            for i in range(P.shape[0]):
                v = V[i]
                ring = P[i][v]
                out[int(map_npz[key_f][i])] = Polygon(ring)
            return out

        self.lanes = polys("lane_polygons", "lane_valid", "lane_fids")
        self.conns = polys("conn_polygons", "conn_valid", "conn_fids")
        # 空间索引（audit 2026-09-10 性能项：候选 miss 帧的全表 contains
        # 是 5.1ms/帧 热点；STRtree bbox 预过滤 + 精确判定，50-100x）。
        # 注意 lane_id 空间与 conn_id 空间可数值撞号，索引各自独立。
        self._lane_tree = STRtree(list(self.lanes.values()))
        self._lane_ids = list(self.lanes.keys())
        self._conn_tree = STRtree(list(self.conns.values()))
        self._conn_ids = list(self.conns.keys())
        # devkit 命名反向：connector.exit_lane_fid 是其入边（驶出）车道、
        # entry_lane_fid 是其出边（驶入）车道（lane_connector.py L61/L81）
        self.out_edges = {}  # id -> list[id]（GraphEdgeMapObject.outgoing_edges）
        self.in_edges = {}
        for i, conn_id in enumerate(map_npz["conn_fids"]):
            conn_id = int(conn_id)
            exit_lane = int(map_npz["conn_exit_lane_fid"][i])  # 连接段的入边车道
            entry_lane = int(map_npz["conn_entry_lane_fid"][i])  # 连接段的出边车道
            self.in_edges.setdefault(conn_id, []).append(exit_lane)
            self.out_edges.setdefault(conn_id, []).append(entry_lane)
        # lane 的出边 = 以其为 exit（入边车道）的连接段；入边同理
        self.lane_out, self.lane_in = {}, {}
        for i, conn_id in enumerate(map_npz["conn_fids"]):
            conn_id = int(conn_id)
            self.lane_out.setdefault(int(map_npz["conn_exit_lane_fid"][i]), []).append(conn_id)
            self.lane_in.setdefault(int(map_npz["conn_entry_lane_fid"][i]), []).append(conn_id)
        self._edge_cache = {}

    def outgoing_edges(self, obj_id: int, is_lane: bool) -> list[int]:
        key = (obj_id, "out", is_lane)
        if key not in self._edge_cache:
            ids = self.lane_out.get(obj_id, []) if is_lane else self.out_edges.get(obj_id, [])
            self._edge_cache[key] = ids
        return self._edge_cache[key]

    def incoming_edges(self, obj_id: int, is_lane: bool) -> list[int]:
        key = (obj_id, "in", is_lane)
        if key not in self._edge_cache:
            ids = self.lane_in.get(obj_id, []) if is_lane else self.in_edges.get(obj_id, [])
            self._edge_cache[key] = ids
        return self._edge_cache[key]


def _contains(polygon: Polygon, x: float, y: float) -> bool:
    # shapely contains：边界点不算（与 devkit contains_point 同语义）
    return bool(polygon.contains(Point(x, y)))


def _get_current_route_objects(rm: RouteMap, x: float, y: float) -> list[tuple[int, bool]]:
    """devkit get_current_route_objects：lane 优先（唯一），否则全部含点
    连接段。返回 (id, is_lane) 列表。"""
    pt = Point(x, y)
    lane_hits = [rm._lane_ids[i] for i in rm._lane_tree.query(pt) if rm.lanes[rm._lane_ids[i]].contains(pt)]
    if lane_hits:
        if len(lane_hits) > 1:
            raise AssertionError(f"{len(lane_hits)} lanes contain point ({x},{y}) — devkit raises")
        return [(lane_hits[0], True)]
    return [
        (rm._conn_ids[i], False)
        for i in rm._conn_tree.query(pt)
        if rm.conns[rm._conn_ids[i]].contains(pt)
    ]


def _route_obj_with_candidates(
    rm: RouteMap, x: float, y: float, candidates: list[tuple[int, bool]]
) -> list[tuple[int, bool]]:
    """devkit get_route_obj_with_candidates。图交替：lane 的出边是
    connector、connector 的出边是 lane（同为入边方向的反向）。"""
    hits = [(oid, il) for oid, il in candidates if _contains(rm.lanes[oid] if il else rm.conns[oid], x, y)]
    if not hits and len(candidates) == 1:
        oid, il = candidates[0]
        hits = [(eid, not il) for eid in rm.outgoing_edges(oid, il)
                if _contains(rm.lanes[eid] if not il else rm.conns[eid], x, y)]
    return hits


def in_route_common_or_connected(rm: RouteMap, ego_center_xy: np.ndarray, ego_yaw: np.ndarray, debug: bool = False):
    """(F,2) 中心位姿 + (F,) 朝向 → (F,) bool（debug=True 时另返回
    逐帧角点对象用于对拍）。

    角点 = 几何中心 ± (half_length, half_width)（Pacifica，与 devkit
    OrientedBox.all_corners 顺序 FL,RL,RR,FR 一致）。"""
    HALF_LENGTH, HALF_WIDTH = 2.588, 1.1485
    F = ego_center_xy.shape[0]
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    corners = np.stack(
        [
            np.stack([ego_center_xy[:, 0] + HALF_LENGTH * c - HALF_WIDTH * s,
                      ego_center_xy[:, 1] + HALF_LENGTH * s + HALF_WIDTH * c], axis=-1),
            np.stack([ego_center_xy[:, 0] - HALF_LENGTH * c - HALF_WIDTH * s,
                      ego_center_xy[:, 1] - HALF_LENGTH * s + HALF_WIDTH * c], axis=-1),
            np.stack([ego_center_xy[:, 0] - HALF_LENGTH * c + HALF_WIDTH * s,
                      ego_center_xy[:, 1] - HALF_LENGTH * s - HALF_WIDTH * c], axis=-1),
            np.stack([ego_center_xy[:, 0] + HALF_LENGTH * c + HALF_WIDTH * s,
                      ego_center_xy[:, 1] + HALF_LENGTH * s - HALF_WIDTH * c], axis=-1),
        ],
        axis=1,
    )  # (F,4,2) FL,RL,RR,FR

    out = np.zeros(F, dtype=bool)
    dbg: list[dict] = []
    candid: list[tuple[int, bool]] = []
    for f in range(F):
        corner_objs: list[list[tuple[int, bool]]] = []
        next_candid: list[tuple[int, bool]] = []
        for ci in range(4):
            x, y = corners[f, ci]
            if candid:
                route = _route_obj_with_candidates(rm, x, y, candid)
            else:
                route = []
            if not route:
                route = _get_current_route_objects(rm, x, y)
                if f == 1:  # devkit 首帧（ind==1）特例：并入候选
                    for obj in route:
                        if obj not in candid:
                            candid.append(obj)
            corner_objs.append(route)
            for obj in route:
                if obj not in next_candid:
                    next_candid.append(obj)
        candid = next_candid
        dbg.append({"candid": list(candid), "corners": [list(r) for r in corner_objs]})

        # extract_common_or_connecting_route_objs 的 truthy 判定
        if any(len(r) == 0 for r in corner_objs):
            out[f] = False  # set()（全空）与 None（部分空）皆 falsy
            continue
        ids = [{oid for oid, _ in r} for r in corner_objs]
        common = ids[0] & ids[1] & ids[2] & ids[3]
        if common:
            out[f] = True
            continue
        # 与 devkit get_connecting_route_object 同构：先验 rear 互连
        # 非空，再取 front/rear 交叉交集
        fl, rl, rr, fr = ids
        fl_in = {e for oid in fl for e in rm.incoming_edges(oid, _is_lane(corner_objs[0], oid))}
        rr_out = {e for oid in rr for e in rm.outgoing_edges(oid, _is_lane(corner_objs[2], oid))}
        fr_in = {e for oid in fr for e in rm.incoming_edges(oid, _is_lane(corner_objs[3], oid))}
        rl_out = {e for oid in rl for e in rm.outgoing_edges(oid, _is_lane(corner_objs[1], oid))}
        rr_or_out = rr | rr_out
        rl_or_out = rl | rl_out
        rear_conn = (rl & rr_or_out) | (rr & rl_or_out)
        if not rear_conn:
            out[f] = False
            continue
        connecting = ((fl | fl_in) & rr_or_out) & ((fr | fr_in) & rl_or_out)
        out[f] = bool(connecting)
    return (out, dbg) if debug else out


def _is_lane(corner_objs: list[tuple[int, bool]], oid: int) -> bool:
    return dict(corner_objs)[oid]
