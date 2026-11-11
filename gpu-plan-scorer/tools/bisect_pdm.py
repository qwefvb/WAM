"""PDM 打分链 GPU 故障 bisect：逐级规模 + 逐阶段 sync 定位崩溃算子。

用法：CUDA_LAUNCH_BLOCKING=1 python tools/bisect_pdm.py [B ...]

背景（2026-09-24）：B=256 全链 bench 报 unspecified launch failure
（毒化上下文，报错点≠肇事点）；B≤7 的测试全绿 = 规模触发。本工具
按阶段（ego_area → NC → TTC → TLC → DDC → lane_keeping → comfort
→ 聚合）逐段 torch.cuda.synchronize()，故障段即肇事者；规模从
argv 或默认 [8, 16, 32, 64, 128, 256] 递增。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/navsim"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/nuplan-devkit"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gps.navsim.pdm_scorer import NavsimSceneBatch, score_pdm_v1  # noqa: E402
from gps.navsim.ego_area_nc import ego_area_axes, no_at_fault_collision, ego_polygons_corners  # noqa: E402
from gps.navsim.ttc import time_to_collision  # noqa: E402
from gps.navsim.tlc_ddc import traffic_light_compliance, driving_direction_compliance  # noqa: E402
from gps.navsim.lane_keeping import lane_keeping_score  # noqa: E402
from gps.navsim.comfort import history_comfort  # noqa: E402

TENSOR_ROOT = Path("/mnt/data/navsim/exp/navsim-mini-tensors")
CACHE_ROOT = Path("/mnt/data/navsim/exp/metric_cache")


def stage(name, fn):
    print(f'  [{name}] ...', end='', flush=True)
    out = fn()
    torch.cuda.synchronize()
    print(' ok', flush=True)
    return out


def run_b(B, N=8, T=41):
    paths = sorted(CACHE_ROOT.rglob('*/metric_cache.pkl'))[:B]
    npzs = [dict(np.load(TENSOR_ROOT / f'{cp.parent.name}.npz', allow_pickle=True))
            for cp in paths]
    scene = NavsimSceneBatch(npzs)
    gen = torch.Generator().manual_seed(0)
    trajs = torch.rand(B, N, T, 3, dtype=torch.float64, generator=gen) * 40 - 20
    trajs[..., :2] += scene.grid_origins[:, None, None, :].cpu()
    trajs = trajs.to('cuda')

    print(f'B={B}:')
    nd, ml = stage('ego_area_axes', lambda: ego_area_axes(
        trajs, scene.grids, scene.grid_origins, scene.grid_res,
        scene.driv_geom, scene.lane_geom))
    nc = stage('NC', lambda: no_at_fault_collision(
        trajs, scene.track_boxes, scene.track_vel, scene.track_valid,
        scene.track_types, nd, ml, scene_origin=scene.grid_origins))
    ttc = stage('TTC', lambda: time_to_collision(
        trajs, scene, nd, ml, scene_origin=scene.grid_origins))
    tlc = stage('TLC', lambda: traffic_light_compliance(trajs, scene))
    ddc = stage('DDC', lambda: driving_direction_compliance(trajs, scene))
    lk = stage('lane_keeping', lambda: lane_keeping_score(trajs, scene))
    hc = stage('comfort', lambda: history_comfort(trajs, scene))
    out = stage('aggregate+total', lambda: score_pdm_v1(trajs, scene))
    print(f'  final mean={out["final"].mean().item():.4f}')


if __name__ == '__main__':
    bs = [int(x) for x in sys.argv[1:]] or [8, 16, 32, 64, 128, 256]
    for B in bs:
        run_b(B)
    print('ALL OK')
