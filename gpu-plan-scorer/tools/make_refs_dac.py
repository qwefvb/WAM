"""devkit DAC 参考值生成（M2 parity 管线，碰撞同法后补）。

对每个 scene 构造与 M1 相同的伪历史 —— DAC 与 EgoLaneChange
只消费 history 的 ego_state（center 位姿），与 planner 轨迹无关，
故开环下 DAC 参考值对 planner 扰动不敏感，直接用专家位姿即可。

地图走 devkit 真 map api（GPKG）：NuPlanMapFactory 语义（is_in_layer
= shapely polygon.contains，边界点不算；get_distance_to_nearest_map_object
= 逐 polygon Point.distance 取最小）。route 判定（corners_route 的
候选集缓存、outgoing_edges 扩展）全部由 devkit 代码执行，本脚本
不复刻，只做数据与调用的编排。

输出（refs_dac/<log>.npz / .json）：
- dac_score: bool = not far_from_drivable_area（最终布尔分）
- far_from_drivable_area: bool
- corners_in_drivable_area: 逐帧布尔时序（not_in_drivable_area）
口径常数取官方 config 默认：DAC max_violation_threshold=0.3 m，
lane_change max_fail_rate=0.3。
"""

import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO.parent.parent / "cache" / "sources" / "nuplan-devkit"))

import numpy as np
import torch

from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import (
    DrivableAreaComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics

from make_refs import DB_INTERVAL, StubScenario, SimulationHistory, make_ego_state

MAP_ROOT = str(REPO / "cache" / "data" / "maps")
MAP_VERSION = "nuplan-maps-v1.0"
DAC_THRESHOLD = 0.3
LANE_CHANGE_MAX_FAIL_RATE = 0.3
# 伪 ego 横向扰动幅度轮换：DAC 评的是 history 里的 ego_state，专家位姿
# 永不出界（参考值全 1 无判别力），故对 ego 加横向偏移造三态样本：
# 守规 / 0.3m 容差内 / 出界 >0.3m 触发 far。GPU 端复现同一扰动即可。
PERTURB_AMPS = [0.0, 0.15, 0.5, 1.0, 2.0]


def read_location(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        (loc,) = conn.execute("SELECT location FROM log").fetchone()
        return loc
    finally:
        conn.close()


def run_scene(log_payload: dict, scene_payload: dict, map_api, amp: float) -> dict:
    log_rear_xy = log_payload["log_rear_xy"].numpy()
    log_yaw = log_payload["log_rear_yaw"].numpy()
    log_v = log_payload["log_rear_v"].numpy()
    log_ts = log_payload["log_ts"].numpy()
    s0, s1 = scene_payload["frame_range"]

    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.history.simulation_history import SimulationHistorySample
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    scene_states = []
    for f in range(s0, s1):
        st = make_ego_state(log_rear_xy[f, 0], log_rear_xy[f, 1], log_yaw[f], int(log_ts[f]), log_v[f, 0], log_v[f, 1])
        if amp:
            # 沿轨迹前进方向正弦变化的横向偏移（周期 20 帧 = 1 s），
            # 施加在后轴位姿上（make_ego_state 消费后轴语义，避免
            # 中心→后轴二次偏移）。
            yaw = st.rear_axle.heading
            off = amp * np.sin(2.0 * np.pi * (f - s0) / 20.0)
            x = st.rear_axle.x - np.sin(yaw) * off
            y = st.rear_axle.y + np.cos(yaw) * off
            st = make_ego_state(x, y, yaw, int(log_ts[f]), log_v[f, 0], log_v[f, 1])
        scene_states.append(st)
    samples = [
        SimulationHistorySample(
            iteration=SimulationIteration(TimePoint(int(log_ts[s0 + f])), f),
            ego_state=st,
            trajectory=InterpolatedTrajectory([scene_states[max(0, f - 1)], st]),
            observation=None,
            traffic_light_status=[],
        )
        for f, st in zip(range(s1 - s0), scene_states)
    ]
    history = SimulationHistory(map_api=map_api, mission_goal=None, data=samples)
    scenario = StubScenario(
        db_interval=DB_INTERVAL, scene_states=scene_states, state_at=None, n_log=s1
    )

    lane_change = EgoLaneChangeStatistics(
        name="ego_lane_change_statistics",
        category="planning",
        max_fail_rate=LANE_CHANGE_MAX_FAIL_RATE,
    )
    lane_change.compute(history, scenario)

    dac = DrivableAreaComplianceStatistics(
        name="drivable_area_compliance",
        category="planning",
        lane_change_metric=lane_change,
        max_violation_threshold=DAC_THRESHOLD,
    )
    dac.compute(history, scenario)

    score = float(dac.results[0].statistics[0].value)
    corners = dac.extract_metric(history=history)[0]
    return {
        "dac_score": score,
        "far": 1.0 - score,
        "corners_in_drivable_area": np.array(corners, dtype=np.float32),
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: make_refs_dac.py <extracted.pt> <out.npz>")
        raise SystemExit(1)
    pt_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    db_path = pt_path.with_suffix(".db")
    assert db_path.exists(), f"companion db not found: {db_path}"
    location = read_location(db_path)
    print(f"location: {location}")
    map_api = get_maps_api(MAP_ROOT, MAP_VERSION, location)

    payload = torch.load(pt_path, weights_only=False)
    arrays, meta = {}, {}
    for si, (name, sc) in enumerate(sorted(payload["scenes"].items())):
        amp = PERTURB_AMPS[si % len(PERTURB_AMPS)]
        r = run_scene(payload, sc, map_api, amp)
        arrays[f"{name}/corners_in_drivable_area"] = r["corners_in_drivable_area"]
        meta[name] = {"dac_score": r["dac_score"], "far": r["far"], "perturb_amp": amp}
        print(f"{name}: dac_score={r['dac_score']} amp={amp}")
    meta["_location"] = location
    np.savez_compressed(out_path, **arrays)
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
