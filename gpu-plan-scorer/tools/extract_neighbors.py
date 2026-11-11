"""nuPlan .db → 邻车轨迹抽取（碰撞指标数据层）。

从 lidar_box 全量提取每个 lidar_pc 帧的邻车框（devkit
get_tracked_objects_for_lidarpc_token_from_db 同口径：join track+
category，无过滤、无置信度阈值）。帧序与 extract_nuplan.py 的
log_ts 对齐（同一 lidar_pc ORDER BY timestamp）。

输出 .pt：
- boxes: flat (N_total, 10) float64 = [frame_idx, cat_id, x, y, yaw,
  width, length, height, vx, vy]（frame_idx 为日志帧序，对齐 log_ts；
  frame_idx/cat_id 以 float64 编码——当前量级精度无损，整型语义由
  本注释与 track_ids 列声明）
- box_offsets: (F+1,) 每帧在 flat 中的起止（CSR 风格，变长序列）
- track_ids: flat (N_total,) int64——track_token 的整数编号
  （track_tokens 列表给出 hex 对照；碰撞去重按 track_id，与
  devkit collided_track_ids 集合同义）
- track_tokens: (U,) hex str
- cat_id 划分（与 devkit AGENT_TYPES/静态划分同口径）：
  0=vehicle 1=bicycle 2=pedestrian（Agent，速度参与能量公式）
  3=traffic_cone 4=barrier 5=czone_sign 6=generic_object（静态，
  is_track_stopped 恒真）
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

CAT_IDS = {
    "vehicle": 0, "bicycle": 1, "pedestrian": 2,
    "traffic_cone": 3, "barrier": 4, "czone_sign": 5, "generic_object": 6,
}

BOX_SQL = """
SELECT lp.timestamp, lb.track_token, c.name, lb.x, lb.y, lb.yaw,
       lb.width, lb.length, lb.height, lb.vx, lb.vy
FROM lidar_pc lp
JOIN lidar_box lb ON lb.lidar_pc_token = lp.token
JOIN track t ON t.token = lb.track_token
JOIN category c ON c.token = t.category_token
WHERE lp.scene_token IS NOT NULL
ORDER BY lp.timestamp
"""


def extract_log(db_path: Path) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    # 帧序对齐：与 extract_nuplan 同一 WHERE/ORDER（lidar_pc 按时间）
    frames = [r[0] for r in db.execute(
        "SELECT timestamp FROM lidar_pc WHERE scene_token IS NOT NULL ORDER BY timestamp")]
    assert all(b > a for a, b in zip(frames, frames[1:])), "non-monotonic lidar_pc timestamps"

    track_index: dict[bytes, int] = {}
    flat_rows: list[tuple] = []
    offsets = np.zeros(len(frames) + 1, dtype=np.int64)
    frame_pos = {ts: i for i, ts in enumerate(frames)}

    for ts, ttoken, cat, x, y, yaw, w, l, h, vx, vy in db.execute(BOX_SQL):
        tid = track_index.setdefault(ttoken, len(track_index))
        flat_rows.append((frame_pos[ts], CAT_IDS[cat], x, y, yaw, w, l, h, vx, vy, tid))
    db.close()

    offsets[1:] = np.searchsorted([r[0] for r in flat_rows], np.arange(1, len(frames) + 1))
    arr = np.asarray(flat_rows, dtype=np.float64) if flat_rows else np.zeros((0, 11))
    boxes = torch.from_numpy(np.ascontiguousarray(arr[:, :10]))
    track_ids = torch.from_numpy(np.ascontiguousarray(arr[:, 10].astype(np.int64)))
    track_tokens = [t.hex() for t, _ in sorted(track_index.items(), key=lambda kv: kv[1])]
    return {"boxes": boxes, "box_offsets": torch.from_numpy(offsets),
            "track_ids": track_ids, "track_tokens": track_tokens}


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: extract_neighbors.py <log.db> <out.pt>")
        raise SystemExit(1)
    db_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    data = extract_log(db_path)
    torch.save(data, out_path)
    n = data["boxes"].shape[0]
    per_frame = (data["box_offsets"].diff().float())
    print(f"-> {out_path}: {n} boxes over {len(data['box_offsets']) - 1} frames, "
          f"{len(data['track_tokens'])} tracks, max/frame {int(per_frame.max())}, mean/frame {per_frame.mean():.2f}")


if __name__ == "__main__":
    main()
