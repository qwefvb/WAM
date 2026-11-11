"""devkit 无责任碰撞参考值生成（NC parity 管线）。

与 make_refs_dac 同构：伪 ego 历史（专家位姿 + 横向扰动，施加于
后轴）+ devkit 真实指标代码。差异点：
1. observation 为从 _neighbors.pt 回放的 DetectionsTracks（lidar_box
   全量提取，devkit TracksObservation 同口径：逐帧回放，无过滤）。
2. 侧碰门控时间轴（timestamps_in_common_or_connected_route_objs）
   由 devkit EgoLaneChangeStatistics 计算（含 route_extractor 的
   逐帧行程依赖缓存，GPU 不可复现、由本脚本 devkit 侧权威给出），
   与逐帧布尔一并导出供 GPU kernel 消费。
3. 扰动幅度取 [0, 0.5, 1.5, 3.0]：大侧移用于制造碰撞样本。

输出 refs_nc/<log>.npz / .json（per scene-amp）：
- ego_rear_xy/yaw/speed (F,)：扰动后自车（kernel 输入）
- gate (F,) uint8：帧在共同/连通路径对象中（True=门控豁免侧碰）
- counts (3,)：[vru, vehicle, object] 有责次数（devkit statistics）
- at_fault_score: bool（number_of_at_fault_collisions == 0）
- n_collisions: 全部碰撞 track 数（无责 + 有责）
"""

import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO.parent.parent / "cache" / "sources" / "nuplan-devkit"))

import numpy as np
import torch

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
    EgoAtFaultCollisionStatistics,
)
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

from make_refs import DB_INTERVAL, StubScenario, SimulationHistory, make_ego_state

MAP_ROOT = str(REPO / "cache" / "data" / "maps")
MAP_VERSION = "nuplan-maps-v1.0"
LANE_CHANGE_MAX_FAIL_RATE = 0.3
PERTURB_AMPS = [0.0, 0.5, 1.5, 3.0]

# extract_neighbors.CAT_IDS（自定编号）→ devkit TrackedObjectType
CAT_TO_TYPE = {
    0: TrackedObjectType.VEHICLE,
    1: TrackedObjectType.BICYCLE,
    2: TrackedObjectType.PEDESTRIAN,
    3: TrackedObjectType.TRAFFIC_CONE,
    4: TrackedObjectType.BARRIER,
    5: TrackedObjectType.CZONE_SIGN,
    6: TrackedObjectType.GENERIC_OBJECT,
}
AGENT_CATS = {0, 1, 2}


def read_location(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        (loc,) = conn.execute("SELECT location FROM log").fetchone()
        return loc
    finally:
        conn.close()


def build_observation(nb: dict, frame: int, ts_us: int) -> DetectionsTracks:
    """单帧 CSR box 列表 → DetectionsTracks（Agent/StaticObject 划分同
    devkit：cat 0-2 Agent 带速度，3-6 StaticObject 恒静止）。"""
    lo, hi = int(nb["box_offsets"][frame]), int(nb["box_offsets"][frame + 1])
    rows = nb["boxes"][lo:hi].numpy()
    tids = nb["track_ids"][lo:hi].numpy()
    tokens = nb["track_tokens"]
    objs = []
    for row, tid in zip(rows, tids):
        frame_idx, cat, x, y, yaw, w, l, h, vx, vy = row
        cat = int(cat)
        box = OrientedBox(StateSE2(x, y, yaw), width=float(w), length=float(l), height=float(h))
        meta = SceneObjectMetadata(
            timestamp_us=ts_us, token=tokens[int(tid)], track_id=int(tid), track_token=tokens[int(tid)]
        )
        if cat in AGENT_CATS:
            objs.append(Agent(
                tracked_object_type=CAT_TO_TYPE[cat], oriented_box=box,
                velocity=StateVector2D(float(vx), float(vy)), metadata=meta,
            ))
        else:
            objs.append(StaticObject(tracked_object_type=CAT_TO_TYPE[cat], oriented_box=box, metadata=meta))
    return DetectionsTracks(tracked_objects=objs)


def run_scene(log_payload: dict, nb: dict, map_api, scene_payload: dict, amp: float) -> dict:
    log_rear_xy = log_payload["log_rear_xy"].numpy()
    log_yaw = log_payload["log_rear_yaw"].numpy()
    log_v = log_payload["log_rear_v"].numpy()
    log_ts = log_payload["log_ts"].numpy()
    s0, s1 = scene_payload["frame_range"]

    from nuplan.planning.simulation.history.simulation_history import SimulationHistorySample
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    scene_states, observations = [], []
    for f in range(s0, s1):
        st = make_ego_state(log_rear_xy[f, 0], log_rear_xy[f, 1], log_yaw[f], int(log_ts[f]), log_v[f, 0], log_v[f, 1])
        if amp:
            yaw = st.rear_axle.heading
            off = amp * np.sin(2.0 * np.pi * (f - s0) / 20.0)
            x = st.rear_axle.x - np.sin(yaw) * off
            y = st.rear_axle.y + np.cos(yaw) * off
            st = make_ego_state(x, y, yaw, int(log_ts[f]), log_v[f, 0], log_v[f, 1])
        scene_states.append(st)
        observations.append(build_observation(nb, f, int(log_ts[f])))

    samples = [
        SimulationHistorySample(
            iteration=SimulationIteration(TimePoint(int(log_ts[s0 + f])), f),
            ego_state=st,
            trajectory=InterpolatedTrajectory([scene_states[max(0, f - 1)], st]),
            observation=obs,
            traffic_light_status=[],
        )
        for f, (st, obs) in enumerate(zip(scene_states, observations))
    ]
    history = SimulationHistory(map_api=map_api, mission_goal=None, data=samples)
    scenario = StubScenario(db_interval=DB_INTERVAL, scene_states=scene_states, state_at=None, n_log=s1)

    lane_change = EgoLaneChangeStatistics(
        name="ego_lane_change_statistics", category="planning", max_fail_rate=LANE_CHANGE_MAX_FAIL_RATE
    )
    lane_change.compute(history, scenario)
    gate_ts = set(lane_change.timestamps_in_common_or_connected_route_objs)

    col = EgoAtFaultCollisionStatistics(
        name="no_ego_at_fault_collisions", category="planning", ego_lane_change_metric=lane_change
    )
    col.compute(history, scenario)

    stats = {s.name: s.value for s in col.results[0].statistics}
    counts = np.array(
        [stats["number_of_at_fault_collisions_with_VRUs"],
         stats["number_of_at_fault_collisions_with_vehicles"],
         stats["number_of_at_fault_collisions_with_objects"]], dtype=np.int64
    )
    gate = np.zeros(s1 - s0, dtype=np.uint8)
    for f in range(s1 - s0):
        gate[f] = int(log_ts[s0 + f]) in gate_ts
    return {
        "ego_rear_xy": np.array([[st.rear_axle.x, st.rear_axle.y] for st in scene_states]),
        "ego_yaw": np.array([st.rear_axle.heading for st in scene_states]),
        "ego_speed": np.array([st.dynamic_car_state.speed for st in scene_states]),
        "gate": gate,
        "counts": counts,
        "at_fault_score": bool(stats["no_ego_at_fault_collisions"]),
        "n_collisions": int(stats["number_of_all_at_fault_collisions"]),
    }


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: make_refs_nc.py <extracted.pt> <neighbors.pt> <out.npz>")
        raise SystemExit(1)
    pt_path, nb_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = torch.load(pt_path, weights_only=False)
    nb = torch.load(nb_path, weights_only=False)

    db_path = pt_path.with_suffix(".db")
    assert db_path.exists(), f"companion db not found: {db_path}"
    location = read_location(db_path)
    print(f"location: {location}")
    map_api = get_maps_api(MAP_ROOT, MAP_VERSION, location)

    arrays, meta = {}, {}
    for name, sc in sorted(payload["scenes"].items()):
        for amp in PERTURB_AMPS:
            key = f"{name}-amp{amp:g}"
            r = run_scene(payload, nb, map_api, sc, amp)
            arrays[f"{key}/ego_rear_xy"] = r["ego_rear_xy"]
            arrays[f"{key}/ego_yaw"] = r["ego_yaw"]
            arrays[f"{key}/ego_speed"] = r["ego_speed"]
            arrays[f"{key}/gate"] = r["gate"]
            arrays[f"{key}/counts"] = r["counts"]
            meta[key] = {
                "at_fault_score": r["at_fault_score"],
                "n_collisions": r["n_collisions"],
                "amp": amp,
            }
            if r["n_collisions"] or amp == 0.0:
                print(f"{key}: collisions={r['n_collisions']} counts={r['counts'].tolist()}")
    np.savez_compressed(out_path, **arrays)
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
