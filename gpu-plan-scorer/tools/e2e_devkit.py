"""devkit PDMScorer 端到端对拍：真场景 × 同一份 states。

- devkit 侧：MetricCache（xz+pickle）→ score_proposals（官方入口，
  simulated_agent_detections_tracks=None = 记录未来观测，与我们导出
  口径一致）。
- 我们侧：states 的 (x,y,heading) → score_pdm_v1 链（导出 npz 几何）。
- 对齐约定：两侧消费同一份 states 数组（perfect-tracking 状态约定，
  v/a/ω/α 由 devkit get_trajectory_as_array 的轨迹自身字段给出，
  我们侧 fd 派生——comfort 的约定偏差在此显式化比较）。
"""
import lzma
import pickle
import sys
from pathlib import Path

sys.path.insert(0, 'src')
import numpy as np
import torch

from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
    PDMScorer, PDMScorerConfig)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    StateIndex, WeightedMetricIndex, MultiMetricIndex)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array

from gps.navsim.pdm_scorer import NavsimSceneBatch, score_pdm_v1
from gps.navsim.ego_area_nc import ego_area_axes, no_at_fault_collision
from gps.navsim.ttc import time_to_collision
from gps.navsim.tlc_ddc import traffic_light_compliance, driving_direction_compliance, isect_mask_centers
from gps.navsim.lane_keeping import lane_keeping_score
from gps.navsim.comfort import history_comfort
from gps.navsim.pdm_metrics import progress_score_from_raw, ego_progress_raw_batch

FUTURE_SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)


def devkit_subscores(mc):
    """devkit score_proposals 对 human 轨迹 → (dict 子分, states (T,17))。"""
    initial_ego_state = mc.ego_state
    human_global = transform_trajectory(mc.human_trajectory, initial_ego_state)
    states = get_trajectory_as_array(human_global, FUTURE_SAMPLING,
                                     initial_ego_state.time_point)  # (T,17)
    scorer = PDMScorer(proposal_sampling=FUTURE_SAMPLING,
                       config=PDMScorerConfig())
    res = scorer.score_proposals(
        states[None], mc.observation, mc.centerline, mc.route_lane_ids,
        mc.drivable_area_map, mc.map_parameters, None,
        mc.past_human_trajectory)[0]
    row = res.iloc[0]
    out = {
        'nc': float(row['no_at_fault_collisions']),
        'dac': float(row['drivable_area_compliance']),
        'tlc': float(row['traffic_light_compliance']),
        'ddc': float(row['driving_direction_compliance']),
        'progress': float(row['ego_progress']),
        'ttc': float(row['time_to_collision_within_bound']),
        'lane_keeping': float(row['lane_keeping']),
        'history_comfort': float(row['history_comfort']),
        'final': float(row['pdm_score']),
    }
    return out, states


def devkit_from_states(mc, states):
    """devkit 侧直接消费给定 states（扰动+fd 重填）。"""
    scorer = PDMScorer(proposal_sampling=FUTURE_SAMPLING,
                       config=PDMScorerConfig())
    res = scorer.score_proposals(
        states[None], mc.observation, mc.centerline, mc.route_lane_ids,
        mc.drivable_area_map, mc.map_parameters, None,
        mc.past_human_trajectory)[0]
    row = res.iloc[0]
    return {
        'nc': float(row['no_at_fault_collisions']),
        'dac': float(row['drivable_area_compliance']),
        'tlc': float(row['traffic_light_compliance']),
        'ddc': float(row['driving_direction_compliance']),
        'progress': float(row['ego_progress']),
        'ttc': float(row['time_to_collision_within_bound']),
        'lane_keeping': float(row['lane_keeping']),
        'history_comfort': float(row['history_comfort']),
        'final': float(row['pdm_score']),
    }, states


def our_subscores(states, npz_path):
    """同一 states（x,y,heading）→ 我们链各子分。"""
    traj = np.zeros((1, 1, states.shape[0], 3), dtype=np.float64)
    traj[0, 0, :, 0] = states[:, int(StateIndex.X)]
    traj[0, 0, :, 1] = states[:, int(StateIndex.Y)]
    traj[0, 0, :, 2] = states[:, int(StateIndex.HEADING)]
    traj_t = torch.tensor(traj, dtype=torch.float64, device='cuda')
    scene = NavsimSceneBatch([dict(np.load(npz_path, allow_pickle=True))])
    nd, ml = ego_area_axes(traj_t, scene.grids, scene.grid_origins,
                           scene.grid_res, scene.driv_geom, scene.lane_geom)
    nc = no_at_fault_collision(traj_t, scene.track_boxes, scene.track_vel,
                               scene.track_valid, scene.track_types, nd, ml,
                               scene_origin=scene.grid_origins)
    ttc = time_to_collision(traj_t, scene, nd, ml,
                            scene_origin=scene.grid_origins)
    if isinstance(ttc, tuple):
        ttc = ttc[0]
    tlc = traffic_light_compliance(traj_t, scene)
    isc = isect_mask_centers(traj_t, scene)
    ddc = driving_direction_compliance(traj_t, scene, isect_center=isc)
    lk = lane_keeping_score(traj_t, scene, isect_center=isc)
    comf = history_comfort(traj_t, scene)
    raw = ego_progress_raw_batch(traj_t.to(scene.centerline.dtype),
                              scene.centerline, scene.cum_arclen, scene.cl_valid)
    mult = nc * (~nd).float() * tlc * ddc
    prog = progress_score_from_raw(raw, mult)
    def f1(t):
        return float(t.reshape(-1)[0])
    out = {
        'nc': f1(nc), 'dac': f1((~nd).float()), 'tlc': f1(tlc), 'ddc': f1(ddc),
        'progress': f1(prog), 'ttc': f1(ttc), 'lane_keeping': f1(lk),
        'history_comfort': f1(comf),
    }
    out['final'] = (out['nc'] * out['dac'] * out['tlc'] * out['ddc']
                    * (5 * out['progress'] + 5 * out['ttc']
                       + 2 * out['lane_keeping'] + 2 * out['history_comfort']) / 14)
    return out


def refit_states(pos_h):
    """(T,3) pos+heading → (T,11) devkit 状态数组（派生场 = 我们
    states_from_poses 的 fd 约定——两侧输入逐位一致）。"""
    from gps.navsim.comfort import states_from_poses
    s11 = states_from_poses(pos_h[None, None])[0, 0]     # (T,11)
    out = np.zeros((pos_h.shape[0], 11), dtype=np.float64)
    out[:, 0:3] = pos_h
    out[:, 3:7] = s11[:, 3:7]
    out[:, 9:11] = s11[:, 9:11]
    return out


def perturb(pos_h, mode):
    """human (T,3) → 扰动轨迹（违规侧压测）。"""
    p = pos_h.copy()
    T = p.shape[0]
    t = np.arange(T) * 0.1
    h = p[:, 2]
    fwd = np.stack([np.cos(h), np.sin(h)], axis=1)
    left = np.stack([-np.sin(h), np.cos(h)], axis=1)
    if mode == 'lat2':          # 持续 2m 横向漂移（压 lane_keeping）
        off = np.clip((t - 1.0) / 1.5, 0, 1) * 2.0
        p[:, :2] += left * off[:, None]
    elif mode == 'brake':       # 急刹（压 comfort + 追尾 NC）
        s = np.where(t < 2.0, t, 2.0 + (t - 2.0) * 0.15)
        base = pos_h[0, :2]
        p[:, :2] = base + fwd * 0  # 用沿原路径的弧长重参数化
        d = np.linalg.norm(np.diff(pos_h[:, :2], axis=0), axis=1).cumsum()
        d = np.concatenate([[0], d])
        d_new = np.interp(s, t, d)
        for k in range(2):
            p[:, k] = np.interp(d_new, d, pos_h[:, k])
        p[:, 2] = np.interp(d_new, d, pos_h[:, 2])
    elif mode == 'speed2':      # 2 倍时程（压 progress/NC/TTC）
        s = t * 2.0
        d = np.concatenate([[0], np.linalg.norm(np.diff(pos_h[:, :2], axis=0), axis=1).cumsum()])
        d_new = np.interp(s, t, d)
        for k in range(2):
            p[:, k] = np.interp(d_new, d, pos_h[:, k])
        p[:, 2] = np.interp(d_new, d, pos_h[:, 2])
    elif mode == 'oncoming':    # 掉头逆行（压 DDC + NC 对撞）
        mid = T // 2
        p[mid:, 2] = p[mid, 2] + np.pi
        back = p[mid, :2] - fwd[mid][None, :] * np.linspace(0, 8.0, T - mid)[:, None]
        p[mid:, :2] = back
    elif mode == 'wobble':      # 正弦蛇行 ±0.8m（压 lane_keeping）
        off = 0.8 * np.sin(t * 2 * np.pi)
        p[:, :2] += left * off[:, None]
    return p


MODES = ['lat2', 'brake', 'speed2', 'oncoming', 'wobble']


def main():
    root = Path('/mnt/data/navsim/exp')
    caches = sorted((root / 'metric_cache').rglob('*/metric_cache.pkl'))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    keys = ['nc', 'dac', 'tlc', 'ddc', 'progress', 'ttc',
            'lane_keeping', 'history_comfort', 'final']
    n_exact = 0
    n_rows = 0
    n_diff = 0
    for cp in caches[:n]:
        token = cp.parent.name
        npz = root / 'navsim-mini-tensors' / f'{token}.npz'
        if not npz.exists():
            print(f'-- {token}: 无导出，跳过')
            continue
        mc = pickle.load(lzma.open(cp, 'rb'))
        try:
            _, states = devkit_subscores(mc)
        except Exception as e:
            print(f'-- {token}: devkit 失败 {type(e).__name__}: {e}')
            continue
        pos_h = np.stack([states[:, 0], states[:, 1], states[:, 2]], axis=1)
        for mode in ['human'] + MODES:
            pp = pos_h if mode == 'human' else perturb(pos_h, mode)
            st2 = refit_states(pp)
            try:
                dv, _ = devkit_from_states(mc, st2)
            except Exception as e:
                print(f'-- {token}/{mode}: devkit 失败 {type(e).__name__}: {e}')
                continue
            ov = our_subscores(st2, npz)
            diffs = {k: round(ov[k] - dv[k], 6) for k in keys}
            exact = all(abs(v) == 0 for v in diffs.values())
            n_exact += int(exact)
            n_rows += 1
            if not exact:
                n_diff += 1
                print(f'!! {token}/{mode}: ' + ' '.join(
                    f'{k}={dv[k]:.3f}/{ov[k]:.3f}({diffs[k]:+.3f})'
                    for k in keys if diffs[k] != 0))
    print(f'== 完全一致 {n_exact}/{n_rows}（差异 {n_diff}）')


if __name__ == '__main__':
    main()
