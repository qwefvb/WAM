"""NAVSIM MetricCache → 列式张量导出（NAVSIM v1 数据层）。

devkit 的 metric cache 已烘焙好打分器全部地图输入（六层 polygon、
centerline、route_lane_ids、10Hz 邻车、human 轨迹、初始 ego 状态），
本脚本只做反序列化导出，不重算任何语义（2026-09-10 侦察结论：
此前"需自扩 extract_maps 四层联合"的计划作废，cache 与 devkit
打分器字节同源）。

输出：每场景一个 npz + 全局 metadata json（token→路径）。
契约（消费方 kernel 见 docs/benchmarks.md）：

- drivable: flat 顶点 `poly_vertices (ΣV,2)` + `poly_offsets
  (P+1,)`（含末端哨兵）+ `poly_tokens (P,) str` +
  `poly_types (P,) int8`（SemanticMapLayer 值，LANE=0 /
  LANE_CONNECTOR=1 / ROADBLOCK=11 / CARPARK=16 / DRIVABLE_AREA=15 /
  INTERSECTION=17；MultiPolygon 展开为多个面，token 保留供聚合）
- centerline: `centerline (M,2)` 离散折线 + `cum_arclen (M,)`
- tracks（v4，逐帧 = devkit TTC 帧轴 t=0..5.0）：
  `track_boxes (51,A,5)` [x,y,heading,length,width] +
  `track_vel (51,A,2)` [vx,vy] 逐帧（2Hz GT 插值 10Hz）+
  `track_types (A,) int8`（TrackedObjectType 枚举）+
  `track_tokens (A,) str` + `track_valid (F,A)`——track_token 列
  索引跨帧共享（豁免表键）；类型取该 token 全帧众数
- human: `human_poses (40,3)` 后轴 @0.1s
- v2 增补（DDC/TLC/comfort 用）：`poly_route (P,) bool`（面 token
  ∈ route_lane_ids——oncoming 判定的 on-route lane 集）+
  `tl_verts/tl_offsets/tl_frames`（红灯 lane-connector 面逐帧激活（v3），devkit
  _get_traffic_light_geometries 同源）+ `history_states (H,K)`
  （过去人类状态数组，devkit ego_states_to_state_array 布局——
  comfort 的 padding 输入）
- ego: `ego_rear (3,)` + `ego_velocity (2,)`
- 栅格三值图 `grid (G,G) uint8`（0=outside / 1=inside / 2=band 需
  精判）+ `grid_origin (2,)` + `grid_res (1,)`——ego 初始位姿
  ±100 m、0.5 m cell；band = 边界 buffer(0.4 m) 覆盖的 cell
  （>半对角 0.354 m，保证非 band cell 整块同质）。运行时查表为
  GPU 主路径，band 点走 geometry.py 精判（2026-09-14 裁决：
  polygon 消费 GPU-first，栅格粗判+边界带精判保精确语义）。
- prepared scorer layers：`driv_*`、`isect_*`、`route_*`、`lane_*`、
  `tl_*`。这些是按消费方语义拆好的 polygon 表；lane 额外保存
  Douglas-Peucker 后的 edge table。训练进程直接消费这些数组，不再
  每个 batch 重建 polygon、简化 lane 或创建 Shapely/STRtree。
"""

from __future__ import annotations

import json
import gc
import lzma
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import ray
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.vectorized import contains as vcontains
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
for _source in (
    REPO_ROOT / "cache/sources/navsim",
    REPO_ROOT,
    REPO_ROOT / "cache/sources/nuplan-devkit",
    REPO_ROOT / "nuplan-devkit",
):
    if _source.is_dir():
        sys.path.insert(0, str(_source))



def load_cache(pkl_path: Path):
    return pickle.loads(lzma.decompress(pkl_path.read_bytes()))


def export_polygon_arrays(drivable_map):
    """PDMDrivableMap → padded 顶点数组。"""
    geoms = list(drivable_map._geometries)
    tokens = list(drivable_map.tokens)
    types = [int(t.value) if hasattr(t, "value") else int(t) for t in drivable_map.map_types]
    # MultiPolygon 展开为多个 Polygon（token 保留，消费方按 token 聚合）
    flat = []
    for tok, g, map_type in zip(tokens, geoms, types):
        parts = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        for part in parts:
            flat.append((tok, np.asarray(part.exterior.coords)[:, :2], map_type))
    n = len(flat)
    offsets = np.zeros(n + 1, dtype=np.int64)
    out_tokens = []
    chunks = []
    out_types = []
    for i, (tok, ring, map_type) in enumerate(flat):
        chunks.append(ring)
        offsets[i + 1] = offsets[i] + len(ring)
        out_tokens.append(tok)
        out_types.append(map_type)
    vertices = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2))
    return vertices, offsets, np.array(out_tokens), np.asarray(out_types, dtype=np.int8)


def export_tracks(cache) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """current+future tracked_objects（51 帧 10Hz，t=0..5.0）→
    (boxes (F,A,5), types, tokens, valid (F,A), vel (F,A,2))。

    帧轴 = devkit 打分帧轴：metric cache 的
    `future_tracked_objects = interpolated_detection_tracks[1:]`（2Hz
    GT 插值 10Hz 的第 1..40 帧），t=0 帧在 `current_tracked_objects`
    ——2026-09-25 e2e 对拍教训：旧版只导 future（帧 0 错位一帧）且
    消费侧坍缩为 vel0 匀速外推，与 devkit 的逐帧插值表示不符。
    逐帧速度取 o.velocity（插值帧自带速度分量）。"""
    if hasattr(cache, "current_tracked_objects"):
        frames = list(cache.current_tracked_objects) + list(cache.future_tracked_objects)
    else:
        # Older repository MetricCache objects retain the already-built PDM
        # occupancy maps instead of raw tracked-object frames.  Reconstruct
        # the same 10 Hz box contract from their stored scorer-frame maps.  This fallback is
        # only for cache migration; new caches should use the raw-frame path.
        obs = cache.observation
        objects = obs.unique_objects
        tokens = list(objects)
        maps = obs._occupancy_maps
        # PDMObservation stores 41 proposal frames plus the 1 s TTC
        # lookahead. Use its global-to-local map explicitly so this also
        # works with legacy caches built at observation_sample_res=2.
        frame_to_map = list(getattr(obs, "_global_to_local_idcs", range(len(maps))))
        F = len(frame_to_map)
        A = len(tokens)
        boxes = np.zeros((F, A, 5), dtype=np.float64)
        valid = np.zeros((F, A), dtype=bool)
        vel = np.zeros((F, A, 2), dtype=np.float64)
        types = np.zeros(A, dtype=np.int8)
        for a, token in enumerate(tokens):
            obj = objects[token]
            box = obj.box
            boxes[:, a, 2] = box.center.heading
            boxes[:, a, 3] = box.length
            boxes[:, a, 4] = box.width
            vel[:, a] = [obj.velocity.x, obj.velocity.y]
            types[a] = int(obj.tracked_object_type.value)
        for f, map_idx in enumerate(frame_to_map):
            # Legacy caches in this repository already contain one map per
            # 10 Hz scorer frame (observation_sample_res=1).  Do not
            # interpolate these centroids: doing so changes collision-contact
            # geometry relative to PDMObservation.__getitem__.
            left = min(map_idx, len(maps) - 1)
            for a, token in enumerate(tokens):
                if token not in maps[left].token_to_idx:
                    continue
                # The CPU scorer queries the frame-specific occupancy
                # polygon.  Legacy caches do not retain raw tracked-object
                # boxes, so recovering only ``unique_objects[token].box``
                # makes heading/size stale as the object moves or turns.
                # Recover the oriented footprint from the exact polygon used
                # by the CPU query; the fallback below is only for malformed
                # or degenerate polygons.
                geom = maps[left][token]
                rect = geom.minimum_rotated_rectangle
                coords = np.asarray(rect.exterior.coords, dtype=np.float64)[:-1]
                if coords.shape[0] >= 4:
                    edges = np.roll(coords, -1, axis=0) - coords
                    lengths = np.linalg.norm(edges, axis=1)
                    long_idx = int(np.argmax(lengths))
                    long_edge = edges[long_idx]
                    short_len = float(np.min(lengths))
                    long_len = float(np.max(lengths))
                    c = rect.centroid
                    boxes[f, a, 0] = c.x
                    boxes[f, a, 1] = c.y
                    boxes[f, a, 2] = np.arctan2(long_edge[1], long_edge[0])
                    boxes[f, a, 3] = long_len
                    boxes[f, a, 4] = short_len
                else:
                    p0 = geom.centroid
                    boxes[f, a, 0] = p0.x
                    boxes[f, a, 1] = p0.y
                valid[f, a] = True
        return boxes, types, np.asarray(tokens), valid, vel
    per_frame = [list(f.tracked_objects) for f in frames]
    F = len(per_frame)
    token_order: dict[str, int] = {}
    for objs in per_frame:
        for o in objs:
            token_order.setdefault(o.track_token, len(token_order))
    A = len(token_order)
    boxes = np.zeros((F, A, 5), dtype=np.float64)
    valid = np.zeros((F, A), dtype=bool)
    vel = np.zeros((F, A, 2), dtype=np.float64)
    type_votes: dict[str, Counter] = {}
    for f, objs in enumerate(per_frame):
        for o in objs:
            a = token_order[o.track_token]
            b = o.box
            boxes[f, a] = [b.center.x, b.center.y, b.center.heading, b.length, b.width]
            valid[f, a] = True
            vel[f, a] = [o.velocity.x, o.velocity.y]
            type_votes.setdefault(o.track_token, Counter())[int(o.tracked_object_type.value)] += 1
    tokens = np.array(list(token_order.keys()))
    types = np.array(
        [type_votes[t].most_common(1)[0][0] for t in token_order], dtype=np.int8
    )
    return boxes, types, tokens, valid, vel


GRID_RES, GRID_HALF = 0.5, 100.0

# Keep these semantic partitions identical to the online scorer.  They are
# exported once so the training process does not rebuild them for every batch.
DRIVABLE_POLYGON_TYPES = (1, 17, 5, 15)
INTERSECTION_POLYGON_TYPES = (1,)
LANE_POLYGON_TYPES = (0, 11)
LANE_SIMPLIFY_EPS = 0.01


def _polygon_subset(vertices: np.ndarray, offsets: np.ndarray,
                    bboxes: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Extract a compact polygon table for one scorer geometry layer."""
    selected = np.flatnonzero(mask)
    rings = [vertices[offsets[i]:offsets[i + 1]] for i in selected]
    if not rings:
        return {
            "vertices": np.zeros((0, 2), dtype=np.float64),
            "offsets": np.zeros(1, dtype=np.int64),
            "bbox": np.zeros((0, 4), dtype=np.float64),
        }
    return {
        "vertices": np.concatenate(rings, axis=0).astype(np.float64, copy=False),
        "offsets": np.asarray(
            np.cumsum([0] + [len(ring) for ring in rings]), dtype=np.int64
        ),
        "bbox": np.asarray(bboxes[selected], dtype=np.float64),
    }


def _prepare_lane_geometry(vertices: np.ndarray, offsets: np.ndarray,
                           bboxes: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Build the simplified lane geometry and its reusable edge table."""
    from shapely.geometry import Polygon

    rings = []
    for index in np.flatnonzero(mask):
        ring = np.asarray(vertices[offsets[index]:offsets[index + 1]], dtype=np.float64)
        if len(ring) > 8:
            simplified = np.asarray(
                Polygon(ring).simplify(
                    LANE_SIMPLIFY_EPS, preserve_topology=True
                ).exterior.coords,
                dtype=np.float64,
            )[:-1]
            if len(simplified) >= 3 and len(simplified) < len(ring):
                ring = simplified
        rings.append(ring)

    if not rings:
        return {
            "vertices": np.zeros((0, 2), dtype=np.float64),
            "offsets": np.zeros(1, dtype=np.int64),
            "bbox": np.zeros((0, 4), dtype=np.float64),
            "edge_table": np.zeros((6, 0), dtype=np.float64),
        }

    lane_vertices = np.concatenate(rings, axis=0).astype(np.float64, copy=False)
    lane_offsets = np.asarray(
        np.cumsum([0] + [len(ring) for ring in rings]), dtype=np.int64
    )
    lane_bbox = np.stack([
        np.concatenate([ring.min(axis=0), ring.max(axis=0)]) for ring in rings
    ]).astype(np.float64, copy=False)

    # This matches SceneGeometry._edge_table(), but is computed once during
    # export.  The first four rows are translated to local coordinates by the
    # consumer; dx/dy and inverse lengths are translation invariant.
    next_index = np.arange(len(lane_vertices), dtype=np.int64) + 1
    for start, end in zip(lane_offsets[:-1], lane_offsets[1:]):
        next_index[end - 1] = start
    x1, y1 = lane_vertices[:, 0], lane_vertices[:, 1]
    x2, y2 = lane_vertices[next_index, 0], lane_vertices[next_index, 1]
    dx, dy = x2 - x1, y2 - y1
    edge_table = np.stack([
        x1, y1, x2, y2,
        np.divide(dx, dy, out=np.zeros_like(dx), where=dy != 0),
        np.divide(
            1.0, dx * dx + dy * dy,
            out=np.zeros_like(dx),
            where=(dx * dx + dy * dy) > 0,
        ),
    ], axis=0)
    return {
        "vertices": lane_vertices,
        "offsets": lane_offsets,
        "bbox": lane_bbox,
        "edge_table": edge_table,
    }


def export_grid(cache) -> tuple[np.ndarray, np.ndarray, float]:
    """drivable_area_map → 三值栅格（0 outside / 1 inside / 2 band）。"""
    # 四层 drivable 集合（non_drivable/DAC 判据）——全层含
    # LANE_CONNECTOR 而 connector 不在 ROADBLOCK 面内（实测反例
    # 2026-09-14），全层栅格会系统性误判 drivable
    from nuplan.common.maps.abstract_map import SemanticMapLayer
    drivable_layers = (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                       SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA)
    geoms = [g for g, t in zip(cache.drivable_area_map._geometries, cache.drivable_area_map.map_types)
             if t in drivable_layers]
    ego = getattr(cache.ego_state, "rear_axle", cache.ego_state)
    n = int(2 * GRID_HALF / GRID_RES)
    xs = ego.x + (np.arange(n) + 0.5 - n / 2) * GRID_RES
    ys = ego.y + (np.arange(n) + 0.5 - n / 2) * GRID_RES
    gx, gy = np.meshgrid(xs, ys)
    px, py = gx.ravel(), gy.ravel()
    inside = np.zeros(px.shape, dtype=bool)
    for g in geoms:
        inside |= vcontains(g, px, py)
    boundary = unary_union([g.boundary for g in geoms])
    # 0.4 m 精判带 + 0.354 m 中心对角余量 ⇒ 非 band cell 整块同质
    band = boundary.buffer(0.4 + GRID_RES * 0.354 * 2)
    band_mask = vcontains(band, px, py)
    grid = np.zeros(px.shape, dtype=np.uint8)
    grid[inside] = 1
    grid[band_mask] = 2  # band 覆盖 inside/ outside 标记，运行时精判
    return grid.reshape(n, n), np.array([ego.x, ego.y]), GRID_RES


def export_human(cache) -> np.ndarray:
    # navsim Trajectory dataclass：poses (N,3) 后轴相对/绝对位姿，
    # 原样导出（human 在打分管线仅用于 human_penalty_filter 等辅助
    # 用途，v1 默认关闭）
    if hasattr(cache, "human_trajectory"):
        return np.asarray(cache.human_trajectory.poses, dtype=np.float64)
    # Old MetricCache snapshots predate the expert-trajectory field.  Keep a
    # shape-valid placeholder so their scene context remains usable for
    # scorer parity/migration; current caches take the branch above.
    return np.zeros((40, 3), dtype=np.float64)


def metric_cache_to_arrays(cache) -> dict[str, np.ndarray]:
    """Build the in-memory scorer context from one raw MetricCache.

    This is deliberately separate from the exporter: the online WAM scorer
    reads ``metric_cache.pkl`` directly and uses these arrays only in memory.
    No intermediate ``npz`` or metadata file is required in that path.
    """
    vertices, offsets, ptokens, ptypes = export_polygon_arrays(cache.drivable_area_map)
    if hasattr(cache.centerline, "coords"):
        cl = np.asarray(cache.centerline.coords, dtype=np.float64)[:, :2]
    else:
        cl = np.asarray([[pt.x, pt.y] for pt in cache.centerline.discrete_path],
                        dtype=np.float64)
    seg = np.linalg.norm(np.diff(cl, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    boxes, types, ttokens, valid, vel = export_tracks(cache)
    grid, grid_origin, grid_res = export_grid(cache)
    route_set = set(str(x) for x in cache.route_lane_ids)
    poly_route = np.array([str(tk) in route_set for tk in ptokens], dtype=bool)

    tl_verts_l, tl_offs_l, tl_frames_l = [np.zeros((0, 2))], [0], []
    try:
        obs = cache.observation
        assert obs._initialized
        for f_idx, occ in enumerate(obs._occupancy_maps):
            for tk in occ.tokens:
                if not str(tk).startswith(obs.red_light_token):
                    continue
                poly = occ[tk]
                ring = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
                tl_verts_l.append(ring)
                tl_offs_l.append(tl_offs_l[-1] + len(ring))
                tl_frames_l.append(f_idx)
    except Exception as e:
        print(f"  [{getattr(cache.ego_state, 'scene_token', 'unknown')}] TL extract failed: {e!r}")
    tl_verts = np.concatenate(tl_verts_l)
    tl_offsets = np.asarray(tl_offs_l, dtype=np.int64)
    tl_frames = np.asarray(tl_frames_l, dtype=np.int16)

    history_states = np.zeros((0, 11), dtype=np.float64)
    try:
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
            ego_states_to_state_array,
        )
        from nuplan.common.actor_state.state_representation import TimePoint
        # Some NAVSIM MetricCache versions do not serialize the optional
        # past-human trajectory.  Missing history is valid for the standard
        # PDMS path, which uses proposal comfort rather than history comfort.
        hpt = getattr(cache, "past_human_trajectory", None)
        if hpt is not None:
            h0, h1 = hpt.start_time.time_us, hpt.end_time.time_us
            hus = np.arange(h0, h1, int(0.1 * 1e6), dtype=np.int64)
            hus = np.clip(hus, h0, h1)
            tps = [TimePoint(int(t)) for t in hus[:-1]]
            if len(tps) > 0:
                history_states = ego_states_to_state_array(
                    hpt.get_state_at_times(tps)).astype(np.float64)
    except Exception as e:
        print(f"  [{getattr(cache.ego_state, 'scene_token', 'unknown')}] history extract failed: {e!r}")

    n_v = int(offsets[-1])
    pv = vertices[:n_v]
    seg = np.diff(offsets)
    rep = np.repeat(np.arange(len(seg)), seg)
    mins = np.full((len(seg), 2), np.inf)
    maxs = np.full((len(seg), 2), -np.inf)
    np.minimum.at(mins, rep, pv)
    np.maximum.at(maxs, rep, pv)
    poly_bbox = np.concatenate([mins, maxs], axis=-1)
    prepared_driv = _polygon_subset(
        vertices, offsets, poly_bbox,
        np.isin(ptypes, DRIVABLE_POLYGON_TYPES),
    )
    prepared_isect = _polygon_subset(
        vertices, offsets, poly_bbox,
        np.isin(ptypes, INTERSECTION_POLYGON_TYPES),
    )
    prepared_route = _polygon_subset(
        vertices, offsets, poly_bbox,
        np.isin(ptypes, LANE_POLYGON_TYPES) & poly_route,
    )
    prepared_lane = _prepare_lane_geometry(
        vertices, offsets, poly_bbox, np.isin(ptypes, LANE_POLYGON_TYPES)
    )

    tl_bbox = np.zeros((len(tl_offsets) - 1, 4), dtype=np.float64)
    if len(tl_bbox):
        tl_seg = np.diff(tl_offsets)
        tl_rep = np.repeat(np.arange(len(tl_seg)), tl_seg)
        tl_vertices_flat = tl_verts[:int(tl_offsets[-1])]
        tl_min = np.full((len(tl_seg), 2), np.inf)
        tl_max = np.full((len(tl_seg), 2), -np.inf)
        np.minimum.at(tl_min, tl_rep, tl_vertices_flat)
        np.maximum.at(tl_max, tl_rep, tl_vertices_flat)
        tl_bbox = np.concatenate([tl_min, tl_max], axis=-1)
    rear = getattr(cache.ego_state, "rear_axle", cache.ego_state)
    velocity = getattr(cache.ego_state, "dynamic_car_state", None)
    if velocity is None:
        ego_velocity = np.zeros(2, dtype=np.float64)
    else:
        ego_velocity = np.asarray(velocity.rear_axle_velocity_2d.array, dtype=np.float64)

    return {
        "poly_route": poly_route,
        "tl_verts": tl_verts,
        # Alias with the prepared-geometry naming convention.  Keep
        # tl_verts above for compatibility with existing consumers.
        "tl_vertices": tl_verts,
        "tl_frames": tl_frames,
        "tl_offsets": tl_offsets,
        "tl_bbox": tl_bbox,
        "history_states": history_states,
        "poly_vertices": vertices,
        "poly_offsets": offsets,
        "poly_bbox": poly_bbox,
        "poly_tokens": ptokens,
        "poly_types": ptypes,
        "centerline": cl,
        "cum_arclen": cum,
        "route_lane_ids": np.array(list(cache.route_lane_ids)),
        "track_boxes": boxes,
        "track_types": types,
        "track_vel": vel,
        "track_tokens": ttokens,
        "track_valid": valid,
        "human_poses": export_human(cache),
        "ego_rear": np.array([rear.x, rear.y, rear.heading]),
        "ego_velocity": ego_velocity,
        "grid": grid,
        "grid_origin": grid_origin,
        "grid_res": np.array(grid_res),
        # Precompiled static geometry consumed by NavsimSceneBatch.  The
        # canonical poly_* arrays above remain for parity/debug consumers.
        "driv_vertices": prepared_driv["vertices"],
        "driv_offsets": prepared_driv["offsets"],
        "driv_bbox": prepared_driv["bbox"],
        "isect_vertices": prepared_isect["vertices"],
        "isect_offsets": prepared_isect["offsets"],
        "isect_bbox": prepared_isect["bbox"],
        "route_vertices": prepared_route["vertices"],
        "route_offsets": prepared_route["offsets"],
        "route_bbox": prepared_route["bbox"],
        "lane_vertices": prepared_lane["vertices"],
        "lane_offsets": prepared_lane["offsets"],
        "lane_bbox": prepared_lane["bbox"],
        "lane_edge_table": prepared_lane["edge_table"],
    }


_worker_scene_count = 0


@ray.remote(num_cpus=1, max_retries=0)
def convert_one_scene(pkl_path_str: str, out_root_str: str) -> dict[str, object]:
    """Convert one scene in a Ray worker and atomically publish its NPZ."""
    global _worker_scene_count
    _worker_scene_count += 1

    pkl_path = Path(pkl_path_str)
    out_root = Path(out_root_str)
    scene_token = pkl_path.parent.name
    out_path = out_root / f"{scene_token}.npz"
    tmp_path = out_root / f".{scene_token}.{os.getpid()}.tmp"

    cache = load_cache(pkl_path)
    try:
        arrays = metric_cache_to_arrays(cache)
        # Write through a file handle so np.savez does not append another
        # suffix, then atomically rename the completed file.
        with tmp_path.open("wb") as file:
            np.savez(file, **arrays)
        tmp_path.replace(out_path)

        result: dict[str, object] = {
            "token": scene_token,
            "log_name": getattr(cache, "log_name", "unknown"),
            "npz": str(out_path),
            "n_track_frames": int(arrays["track_boxes"].shape[0]),
            "centerline_len_m": float(arrays["cum_arclen"][-1]),
        }
        del arrays
        return result
    finally:
        del cache
        if tmp_path.exists():
            tmp_path.unlink()
        # Shapely/nuPlan objects can form cycles. Collect periodically rather
        # than once per scene, which otherwise adds substantial overhead.
        if _worker_scene_count % 16 == 0:
            gc.collect()


def main(cache_root: str, out_root: str, limit: int | None = None,
         offset: int = 0, workers: int = 16) -> None:
    if workers <= 0:
        raise ValueError("workers must be positive")
    cache_root = Path(cache_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    meta = {}
    pkls = sorted(cache_root.rglob("metric_cache.pkl"))[offset:]
    if limit is not None:
        pkls = pkls[:limit]
    print(f"found {len(pkls)} caches")
    if not pkls:
        (out_root / "metadata.json").write_text(json.dumps(meta, indent=1))
        print(f"exported 0 scenes to {out_root}")
        return

    print(f"starting Ray with {workers} workers")
    ray.init(
        num_cpus=workers,
        include_dashboard=False,
        log_to_driver=False,
        ignore_reinit_error=True,
    )
    pending: dict[object, Path] = {}
    paths = iter(pkls)
    max_in_flight = max(workers * 2, workers)

    def submit_next() -> bool:
        try:
            path = next(paths)
        except StopIteration:
            return False
        ref = convert_one_scene.remote(str(path), str(out_root))
        pending[ref] = path
        return True

    try:
        for _ in range(min(max_in_flight, len(pkls))):
            submit_next()

        with tqdm(total=len(pkls), desc="Converting metric caches",
                  unit="scene") as progress:
            while pending:
                ready, _ = ray.wait(list(pending), num_returns=1)
                ref = ready[0]
                pending.pop(ref)
                result = ray.get(ref)
                token = str(result["token"])
                meta[token] = {
                    "log_name": result["log_name"],
                    "npz": result["npz"],
                    "n_track_frames": result["n_track_frames"],
                    "centerline_len_m": result["centerline_len_m"],
                }
                progress.update(1)
                submit_next()
    finally:
        ray.shutdown()

    (out_root / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {len(meta)} scenes to {out_root}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cache_root")
    ap.add_argument(
        "out_root",
        nargs="?",
        default="/mnt/ssd/home/liyucheng/wam/train_metric_cache_npz",
        help="output directory (default: /mnt/ssd/home/liyucheng/wam/train_metric_cache_npz)",
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="export only the first N caches (useful for parity smoke tests)")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip this many sorted caches (for bounded chunk exports)")
    ap.add_argument("--workers", type=int, default=16,
                    help="number of Ray workers (default: 16)")
    a = ap.parse_args()
    main(a.cache_root, a.out_root, a.limit, a.offset, a.workers)
