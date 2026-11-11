"""NC（无责任碰撞）parity 测试：GPU kernel vs devkit 参考值。

参考值由 make_refs_nc.py 用 devkit 真实指标代码生成
（EgoLaneChangeStatistics 门控 + EgoAtFaultCollisionStatistics，
邻车从 _neighbors.pt 回放）。判定：三类有责计数 |Δ| = 0、布尔分
|Δ| = 0（整型/布尔量，宪法 §1.2）。

邻车张量在测试端从 CSR（boxes/box_offsets）填充为稠密 (B,F,A)：
A 取场景内逐帧最大 box 数，无效槽位 nb_valid=False。
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gps.collision_metrics import at_fault_collisions  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "nuplan-mini"
REFS = Path(__file__).resolve().parent.parent / "refs" / "nuplan-mini"

LOGS = [
    "2021.10.05.07.10.04_veh-52_01442_01802",
    "2021.08.17.16.57.11_veh-08_01200_01636",
]


@pytest.mark.parametrize("stem", LOGS)
def test_parity_nc(stem):
    pt = torch.load(DATA / f"{stem}.pt", weights_only=False)
    nb = torch.load(DATA / f"{stem}_neighbors.pt", weights_only=False)
    refs = np.load(REFS / f"{stem}-nc.npz")
    meta = __import__("json").loads((REFS / f"{stem}-nc.json").read_text())

    boxes = nb["boxes"].numpy()
    offsets = nb["box_offsets"].numpy()
    tids = nb["track_ids"].numpy()
    n_checked = 0
    for key in sorted(meta):
        if key.startswith("_"):
            continue
        scene, amp = key.rsplit("-amp", 1)
        sc = pt["scenes"][scene]
        s0, s1 = sc["frame_range"]
        F = s1 - s0

        # 邻车 CSR → 稠密 (1,F,A)
        rows_per_frame = [
            (boxes[offsets[f]:offsets[f + 1]], tids[offsets[f]:offsets[f + 1]]) for f in range(s0, s1)
        ]
        A = max(len(r) for r, _ in rows_per_frame)
        assert A > 0, f"{key}: no neighbor boxes in scene"
        nb_xy = np.zeros((1, F, A, 2))
        nb_yaw = np.zeros((1, F, A))
        nb_len = np.full((1, F, A), 4.0)  # 无效槽位尺寸任意（valid=False）
        nb_wid = np.full((1, F, A), 2.0)
        nb_speed = np.zeros((1, F, A))
        nb_valid = np.zeros((1, F, A), dtype=bool)
        nb_cat = np.zeros((1, F, A), dtype=np.int64)
        nb_track = np.full((1, F, A), -1, dtype=np.int64)
        for f, (rows, trow) in enumerate(rows_per_frame):
            if len(rows) == 0:
                continue
            nb_xy[0, f, : len(rows)] = rows[:, 2:4]
            nb_yaw[0, f, : len(rows)] = rows[:, 4]
            nb_wid[0, f, : len(rows)] = rows[:, 5]
            nb_len[0, f, : len(rows)] = rows[:, 6]
            nb_speed[0, f, : len(rows)] = np.hypot(rows[:, 8], rows[:, 9])
            nb_valid[0, f, : len(rows)] = True
            nb_cat[0, f, : len(rows)] = rows[:, 1].astype(np.int64)
            nb_track[0, f, : len(rows)] = trow.astype(np.int64)

        out = at_fault_collisions(
            torch.tensor(refs[f"{key}/ego_rear_xy"]).unsqueeze(0),
            torch.tensor(refs[f"{key}/ego_yaw"]).unsqueeze(0),
            torch.tensor(refs[f"{key}/ego_speed"]).unsqueeze(0),
            torch.tensor(nb_xy), torch.tensor(nb_yaw), torch.tensor(nb_len), torch.tensor(nb_wid),
            torch.tensor(nb_speed), torch.tensor(nb_valid), torch.tensor(nb_cat),
            torch.tensor(nb_track),
            torch.tensor(refs[f"{key}/gate"]).bool().unsqueeze(0),
        )
        gpu_counts = out["counts"][0].long().numpy()
        dev_counts = refs[f"{key}/counts"]
        assert (gpu_counts == dev_counts).all(), (
            f"{key}: gpu counts {gpu_counts.tolist()} vs devkit {dev_counts.tolist()}"
        )
        gpu_score = bool(out["score"][0] == 1.0)
        assert gpu_score == meta[key]["at_fault_score"], (
            f"{key}: gpu score {gpu_score} vs devkit {meta[key]['at_fault_score']}"
        )
        n_checked += 1
    print(f"{stem}: {n_checked} scene-amp cases bitwise-equal")
