"""route 链复刻 parity：gps.route_chain vs devkit 权威时间轴。

devkit 侧真值来自 make_refs_nc.py 执行 EgoLaneChangeStatistics 时
导出的 gate（timestamps_in_common_or_connected_route_objs）。判定：
逐帧布尔 |Δ| = 0（宪法 §1.2）。覆盖两 mini 日志全部 scene-amp
（含扰动轨迹的候选缓存行程依赖行为）共 63680 帧。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gps.route_chain import RouteMap, in_route_common_or_connected  # noqa: E402

REFS = Path(__file__).resolve().parent.parent / "refs" / "nuplan-mini"
MAPS = Path(__file__).resolve().parent.parent / "data" / "maps"

LOGS = [
    ("2021.10.05.07.10.04_veh-52_01442_01802", "sg-one-north"),
    ("2021.08.17.16.57.11_veh-08_01200_01636", "us-pa-pittsburgh-hazelwood"),
]


@pytest.mark.parametrize("stem,location", LOGS)
def test_parity_route_chain(stem, location):
    rm = RouteMap(dict(np.load(MAPS / f"{location}.npz")))
    refs = np.load(REFS / f"{stem}-nc.npz")
    meta = json.loads((REFS / f"{stem}-nc.json").read_text())
    for key in sorted(k for k in meta if not k.startswith("_")):
        rear = refs[f"{key}/ego_rear_xy"]
        yaw = refs[f"{key}/ego_yaw"]
        center = rear + 1.461 * np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
        mine = in_route_common_or_connected(rm, center, yaw)
        gate = refs[f"{key}/gate"].astype(bool)
        assert (mine == gate).all(), f"{key}: {int((mine != gate).sum())}/{len(gate)} frame mismatches"
