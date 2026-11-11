"""M2 parity：GPU DAC vs devkit（refs/nuplan-mini/*-dac.npz）。

同时机器验证等价定理（map_metrics.py 模块 docstring）：若 GPU 判据
与 devkit 完整 route 链逐位一致，则"统一距离判据 ≡ devkit 判定链"
在真实地图上成立。
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO.parent.parent / "cache" / "sources" / "nuplan-devkit"))

from gps.map_metrics import drivable_area_compliance  # noqa: E402

HALF_LENGTH = 2.588  # (4.049 + 1.127) / 2，devkit car_footprint 语义
HALF_WIDTH = 2.297 / 2


def load_case(stem: str):
    pt = torch.load(REPO / "data" / "nuplan-mini" / f"{stem}.pt", weights_only=False)
    dac = np.load(REPO / "refs" / "nuplan-mini" / f"{stem}-dac.npz")
    meta = __import__("json").loads((REPO / "refs" / "nuplan-mini" / f"{stem}-dac.json").read_text())
    loc = meta["_location"]
    mp = np.load(REPO / "data" / "maps" / f"{loc}.npz")
    return pt, dac, meta, mp


CASES = [
    "2021.10.05.07.10.04_veh-52_01442_01802",
    "2021.08.17.16.57.11_veh-08_01200_01636",
]


@pytest.mark.parametrize("stem", CASES)
def test_parity_dac(stem):
    pt, dac, meta, mp = load_case(stem)
    polygons = torch.from_numpy(np.nan_to_num(mp["polygons"], nan=0.0))
    poly_valid = torch.from_numpy(mp["valid"])
    poly_bbox = torch.from_numpy(mp["bbox"])

    xy = pt["log_rear_xy"]  # 后轴坐标（kernel 输入契约）
    yaw = pt["log_rear_yaw"]
    ts = pt["log_ts"]

    for name in sorted(meta):
        if name.startswith("_"):
            continue
        sc = pt["scenes"][name]
        s0, s1 = sc["frame_range"]
        amp = meta[name]["perturb_amp"]

        # 复现 make_refs_dac 的伪 ego 轨迹（专家 + 横向正弦扰动）
        exy, eyw = [], []
        for f in range(s0, s1):
            x, y, h = float(xy[f, 0]), float(xy[f, 1]), float(yaw[f])
            if amp:
                off = amp * np.sin(2.0 * np.pi * (f - s0) / 20.0)
                x -= np.sin(h) * off
                y += np.cos(h) * off
            exy.append((x, y))
            eyw.append(h)
        exy_t = torch.tensor(exy).unsqueeze(0)  # (1,T,2)
        eyw_t = torch.tensor(eyw).unsqueeze(0)

        score = drivable_area_compliance(
            exy_t, eyw_t, polygons, poly_valid, poly_bbox, HALF_LENGTH, HALF_WIDTH
        )
        assert bool(score[0]) == bool(meta[name]["dac_score"]), (
            f"{stem}/{name}: gpu={bool(score[0])} devkit={bool(meta[name]['dac_score'])}"
        )
