"""nuPlan .db → 列式张量抽取（M1 数据层）。

从 nuPlan v1.1 日志 .db 抽取每个 scene 的 ego 中心轨迹（20Hz 原始
采样，不做插值），输出 .pt：{log_name, scene 列表}，每个 scene 含
timestamps_us (F,)、rear_xy (F,2)（后轴）、yaw (F,)。

场景边界按 lidar_pc.scene_token 分组（devkit NuPlanScenario 同一
口径）；ego_pose 四元数 → yaw 走 ZYX 分解（全局坐标）。
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

# ego_pose x,y = 后轴位姿（devkit get_ego_state_for_lidarpc_token_from_db
# 用 EgoState.build_from_rear_axle 消费，车辆领域惯例：运动量以后轴为
# 参考点）；vx,vy = 后轴速度（m/s，全局系分量）。
SCENE_SQL = """
SELECT lp.scene_token, ep.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz,
       ep.vx, ep.vy
FROM lidar_pc lp JOIN ego_pose ep ON lp.ego_pose_token = ep.token
WHERE lp.scene_token IS NOT NULL
ORDER BY lp.timestamp
"""


def quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    """四元数 → 偏航角（世界系 Z 轴）。"""
    return float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))


def extract_log(db_path: Path) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    scenes: dict[bytes, dict] = {}
    log_rows = []
    cur = db.execute(SCENE_SQL)
    # 行按 timestamp 有序；同 scene_token 顺序追加
    for stoken, ts, x, y, qw, qx, qy, qz, vx, vy in cur:
        log_rows.append((int(ts), x, y, qw, qx, qy, qz, vx, vy))
        s = scenes.get(stoken)
        if s is None:
            s = {"ts": [], "rear_xy": [], "yaw": []}
            scenes[stoken] = s
        s["ts"].append(int(ts))
        s["rear_xy"].append((x, y))
        s["yaw"].append(quat_to_yaw(qw, qx, qy, qz))
    db.close()

    log_arr = np.asarray(log_rows)
    all_ts = log_arr[:, 0].astype(np.int64)
    log_rear_xy = log_arr[:, 1:3]
    log_rear_yaw = np.array([quat_to_yaw(*log_arr[j, 3:7]) for j in range(len(log_arr))])
    log_rear_v = log_arr[:, 7:9]

    out = {}
    for i, (stoken, s) in enumerate(sorted(scenes.items(), key=lambda kv: kv[1]["ts"][0])):
        # 完整性断言：20Hz 等间隔（±1ms 容差），无重复/倒退
        ts = np.asarray(s["ts"], dtype=np.int64)
        dt = np.diff(ts)
        assert (dt > 0).all(), "non-monotonic timestamps"
        assert abs(dt.mean() - 50_000) < 1_000, f"unexpected mean dt {dt.mean()}"
        out[f"scene-{i:04d}"] = {
            "scene_token": stoken.hex(),
            "frame_range": (int(np.searchsorted(all_ts, ts[0])), int(np.searchsorted(all_ts, ts[-1])) + 1),
            "timestamps_us": torch.from_numpy(ts),
            "rear_xy": torch.tensor(np.asarray(s["rear_xy"]), dtype=torch.float64),
            "yaw": torch.tensor(np.asarray(s["yaw"]), dtype=torch.float64),
        }
    # 日志级连续数组：future tail 允许越场景读日志延续段（devkit 同义）
    log_arrays = {
        "log_rear_xy": torch.tensor(log_rear_xy, dtype=torch.float64),
        "log_rear_yaw": torch.tensor(log_rear_yaw, dtype=torch.float64),
        "log_rear_v": torch.tensor(log_rear_v, dtype=torch.float64),
        "log_ts": torch.tensor(all_ts, dtype=torch.int64),
    }
    return out, log_arrays


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: extract_nuplan.py <log.db> <out.pt>")
        raise SystemExit(1)
    db_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    scenes, log_arrays = extract_log(db_path)
    payload = {"log_name": db_path.stem, "scenes": scenes, **log_arrays}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    n = len(scenes)
    frames = sum(v["rear_xy"].shape[0] for v in scenes.values())
    print(f"{db_path.stem}: {n} scenes, {frames} frames -> {out_path}")


if __name__ == "__main__":
    main()
