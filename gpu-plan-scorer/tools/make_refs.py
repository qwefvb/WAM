"""devkit 参考值生成（M1 parity 管线，宪法 §1.2）。

不跑仿真：为每个 scene 伪造 SimulationHistory —— ego_state 取专家
位姿，trajectory 取"专家未来轨迹 + 确定性横向正弦扰动"的
InterpolatedTrajectory。planner 轨迹节点与 devkit 输出（逐帧最大
位移误差、miss rate）一起存入 refs/ 的 .npz，供 parity 测试双端
消费：输入（专家采样位姿、planner 节点）+ 输出（devkit 结果）。

场景 = 日志连续帧上的窗口 [s0, s1)；future tail 与 planner 节点
允许越过 s1 读日志延续段（devkit get_ego_future_trajectory 同义：
ego_pose 全日志连续，场景只是 lidar_pc 窗口）。

口径常数为 BMK-003 指标计算节的 devkit 默认配置：
comparison_horizon [3,5,8] s、comparison_frequency 1 Hz、
ADE 阈值 8 m、miss 位移阈值 6/8/16 m、miss rate 阈值 0.3。
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO.parent.parent / "cache" / "sources" / "nuplan-devkit"))

import numpy as np
import torch

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.metrics.evaluation_metrics.common.planner_expert_average_l2_error_within_bound import (
    PlannerExpertAverageL2ErrorStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.planner_miss_rate_within_bound import (
    PlannerMissRateStatistics,
)
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

COMPARISON_HORIZON = [3, 5, 8]
COMPARISON_FREQUENCY = 1  # Hz
MAX_ADE_THRESHOLD = 8.0
MISS_THRESHOLDS = [6.0, 8.0, 16.0]
MAX_MISS_RATE = 0.3
DB_INTERVAL = 0.05  # s, 20Hz
N_NODES = COMPARISON_HORIZON[-1] + 1  # 9 = 0..8s @1s


# 后轴→几何中心前移量（devkit VehicleParameters.rear_axle_to_center
# = half_length − rear_length = 2.588 − 1.127）。kernel 侧同值
# （PACIFICA_REAR_TO_CENTER），两处必须一致。
REAR_AXLE_TO_CENTER = 2.588 - 1.127


def make_ego_state(x: float, y: float, yaw: float, ts_us: int, vx: float = 0.0, vy: float = 0.0) -> EgoState:
    """EgoState.build_from_rear_axle：给定位姿为后轴（与 devkit 从
    db 构建 ego 状态同语义；真实管线的 center = 后轴沿朝向前移
    REAR_AXLE_TO_CENTER）。速度为后轴速度（m/s，全局系）——OL 指标
    不消费；NC（碰撞）责任分类与 δv 公式消费。"""
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(x, y, yaw),
        rear_axle_velocity_2d=StateVector2D(vx, vy),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(ts_us),
        vehicle_parameters=get_pacifica_parameters(),
    )


class StubScenario:
    """最小 scenario 桩（测试替身，stub：仅实现被测代码实际消费的
    接口面，其余缺席即抛错）：只实现 OL 指标消费的三个面。

    state_at(frame) 由调用方注入（闭包持日志级数组），frame 为日志级
    帧号；get_ego_future_trajectory 的 iteration 参数是场景内采样帧号，
    与 sampled_indices 同基（devkit 语义）。"""

    def __init__(self, db_interval: float, scene_states: list, state_at, n_log: int):
        self.database_interval = db_interval
        self._scene = scene_states
        self._state_at = state_at
        self._n_log = n_log

    def get_expert_ego_trajectory(self):
        return self._scene

    def get_ego_future_trajectory(self, iteration: int, time_horizon: float, num_samples: int):
        # devkit 语义（get_sampled_ego_states_from_db 文档化行为）：越界
        # 不报错，静默返回实际能取到的状态（可能为空）。
        step = int(round(time_horizon / num_samples / self.database_interval))
        n_log = self._n_log
        for k in range(1, num_samples + 1):
            f = iteration + k * step
            if f >= n_log:
                return
            yield self._state_at(f)


def run_scene(log_payload: dict, scene_payload: dict, scene_idx: int, amp: float | None = None) -> dict:
    log_rear_xy = log_payload["log_rear_xy"].numpy()
    log_yaw = log_payload["log_rear_yaw"].numpy()
    log_v = log_payload["log_rear_v"].numpy()
    log_ts = log_payload["log_ts"].numpy()
    s0, s1 = scene_payload["frame_range"]
    n_scene = s1 - s0
    step_size = int((1.0 / DB_INTERVAL) / COMPARISON_FREQUENCY)  # 20

    def state_at(frame: int) -> EgoState:
        assert 0 <= frame < len(log_ts), f"frame {frame} out of log"
        return make_ego_state(log_rear_xy[frame, 0], log_rear_xy[frame, 1], log_yaw[frame], int(log_ts[frame]), log_v[frame, 0], log_v[frame, 1])

    scene_states = [state_at(f) for f in range(s0, s1)]
    sampled = list(range(0, n_scene, step_size))
    # 排除守卫（2026-09-08 实证依据）：末采样帧 + 8 s 超出日志末尾的
    # 场景，devkit OL 指标必崩——截断分支用规划器轨迹末端时刻插值
    # 专家轨迹，而专家真值到日志末尾即止，断言失败
    # （planner_expert_average_l2_error_within_bound.py L107；
    # 复现见本文件 StubScenario 截断语义 + 规划器线性外推）。
    # 即：devkit 有效定义域要求场景末端 ≥8 s 未来余量，此类场景
    # 无参考行为可对齐，显式排除并记录。
    last_needed = s0 + sampled[-1] + COMPARISON_HORIZON[-1] * step_size
    if last_needed >= len(log_ts):
        return None
    tail = [state_at(s0 + sampled[-1] + (k + 1) * step_size) for k in range(COMPARISON_HORIZON[-1])]
    expert_states_full = scene_states[::step_size] + tail

    # history.data = 每仿真帧一条（20Hz 全量，devkit 同义）；
    # 指标只消费 sampled_indices 处的 trajectory，其余帧 trajectory=None。
    # 采样帧的 planner 轨迹：未来 9 节点（0..8s @1s），横向正弦扰动；
    # 振幅按 scene 轮换（1/4/8 m）保证 miss 阈值 6/8/16 两侧都有样本。
    # devkit 规划器轨迹状态 = ego 几何中心位姿（Trajectory 约定），
    # 故节点基准取 st.center（= 后轴沿朝向前移 REAR_AXLE_TO_CENTER）。
    amp = [1.0, 4.0, 8.0][scene_idx % 3] if amp is None else amp
    planner_trajs = {}
    last_vx = last_vy = 0.0
    for f in sampled:
        nodes = []
        last_xy = None
        for k in range(N_NODES):
            frame = s0 + f + k * step_size
            if frame < len(log_ts):
                st = state_at(frame)
                # 扰动施加在后轴位姿上（与 make_refs_dac 一致），
                # 节点取扰动后状态的 center（= 后轴 + 1.461 m，devkit
                # 规划器轨迹状态的约定锚点）。此前取 st.center 扰动后
                # 又当后轴喂入，实际语义是"前移 1.461 m + 横偏"复合
                # （独立审查轻微-1；parity 不受影响，幅度轴语义修正）。
                rx, ry, yaw, ts = st.rear_axle.x, st.rear_axle.y, st.rear_axle.heading, int(st.time_point.time_us)
            else:
                # 真实规划器不知道日志终点，永远提议完整 8 s 轨迹；
                # 超出日志的节点沿最后可用段的速度线性外推。
                x, y, yaw, ts = last_xy
                x += last_vx
                y += last_vy
                ts += step_size * int(DB_INTERVAL * 1e6)
                nodes.append(make_ego_state(x - REAR_AXLE_TO_CENTER * np.cos(yaw), y - REAR_AXLE_TO_CENTER * np.sin(yaw), yaw, ts))
                continue
            off = amp * np.sin(2.0 * np.pi * f / 30.0 * k / 8.0)
            dx = -np.sin(yaw) * off
            dy = np.cos(yaw) * off
            st_p = make_ego_state(rx + dx, ry + dy, yaw, ts)
            nodes.append(st_p)
            if frame < len(log_ts):
                if last_xy is not None:
                    last_vx = st_p.center.x - last_xy[0]
                    last_vy = st_p.center.y - last_xy[1]
                last_xy = (st_p.center.x, st_p.center.y, yaw, ts)
        planner_trajs[f] = InterpolatedTrajectory(nodes)

    samples = []
    for f in range(n_scene):
        # 非采样帧的 trajectory 字段不被任何 OL 指标消费，传 None
        # （仿真历史结构要求该字段存在，但内容只在 sampled_indices 处
        # 被读取）；不留伪造轨迹。
        traj = planner_trajs.get(f)
        samples.append(
            SimulationHistorySample(
                iteration=SimulationIteration(TimePoint(int(log_ts[s0 + f])), f),
                ego_state=scene_states[f],
                trajectory=traj,
                observation=None,
                traffic_light_status=[],
            )
        )
    history = SimulationHistory(map_api=None, mission_goal=None, data=samples)

    scenario = StubScenario(
        db_interval=DB_INTERVAL,
        scene_states=scene_states,
        state_at=lambda it: state_at(s0 + it),
        n_log=len(log_ts) - s0,
    )

    l2 = PlannerExpertAverageL2ErrorStatistics(
        name="planner_expert_average_l2_error_within_bound",
        category="planner_expert",
        comparison_horizon=COMPARISON_HORIZON,
        comparison_frequency=COMPARISON_FREQUENCY,
        max_average_l2_error_threshold=MAX_ADE_THRESHOLD,
    )
    l2.compute(history, scenario)

    mr = PlannerMissRateStatistics(
        name="planner_miss_rate_within_bound",
        category="planner_expert",
        planner_expert_average_l2_error_within_bound_metric=l2,
        max_displacement_threshold=MISS_THRESHOLDS,
        max_miss_rate_threshold=MAX_MISS_RATE,
    )
    mr.compute(history, scenario)

    return {
        "expert_sampled_xy": np.array([[s.center.x, s.center.y] for s in expert_states_full]),
        "planner_nodes_xy": np.array(
            [[[t.center.x, t.center.y] for t in planner_trajs[f].get_sampled_trajectory()] for f in sampled]
        ),
        "max_disp": l2.maximum_displacement_errors,
        "miss_rates": [
            float(np.mean(l2.maximum_displacement_errors[i] > MISS_THRESHOLDS[i])) for i in range(3)
        ],
        "n_sampled": len(sampled),
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: make_refs.py <extracted.pt> <out.npz>")
        raise SystemExit(1)
    payload = torch.load(sys.argv[1], weights_only=False)
    out_path = Path(sys.argv[2])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays, meta = {}, {}
    skipped = []
    for si, (name, sc) in enumerate(sorted(payload["scenes"].items())):
        r = run_scene(payload, sc, si)
        if r is None:
            skipped.append(name)
            continue
        assert r["planner_nodes_xy"].shape == (r["n_sampled"], N_NODES, 2), r["planner_nodes_xy"].shape
        arrays[f"{name}/expert_sampled_xy"] = r["expert_sampled_xy"]
        arrays[f"{name}/planner_nodes_xy"] = r["planner_nodes_xy"]
        arrays[f"{name}/max_disp"] = r["max_disp"]
        meta[name] = {"miss_rates": r["miss_rates"], "n_sampled": r["n_sampled"]}
        print(f"{name}: miss_rates={r['miss_rates']}")
    # 可追溯性（独立审查轻微-14）：parity 逐位结论依赖数值环境，记录指纹
    meta["_env_fingerprint"] = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    meta["_skipped_no_full_future"] = skipped
    if skipped:
        print("skipped (future exceeds log end):", skipped)
    np.savez_compressed(out_path, **arrays)
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
