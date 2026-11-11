"""NAVSIM history_comfort——GPU batch 实现。

devkit 语义锚（pdm_scorer.py `_calculate_history_comfort` L656-700
+ pdm_comfort_metrics.py `ego_is_comfortable` L351+ 及其 6 指标）：

- padded states = history_states（日志真实状态场，(H,11) StateIndex
  布局）⊕ proposal states；time_point_s = arange(H+T)·0.1；
- 6 指标全过（.all(axis=-1)）才 comfortable：
  1. lon_acceleration：**后轴**加速度 x → savgol 平滑（window n）
     → within (-4.05, 2.40)
  2. lat_acceleration：后轴加速度 y → 同平滑 →
     within (±4.89)
  3. jerk（幅值）：**后轴** hypot(a_x,a_y) → window 8 平滑 →
     savgol 一阶导（window n、poly 2、delta 0.1）→ within (±8.37)
  4. lon_jerk：后轴 ax → window 8 平滑 → 一阶导（window n）→ within (±4.13)
  5. yaw_accel：unwrap(headings) → savgol 二阶导（**window 5**、
     poly 3）→ within (±1.93)。注意 devkit quirks：_extract_ego_
     yaw_rate 调 _approximate_derivatives 时未传 window_length →
     默认 5（形参 15 是死参数）；
  6. yaw_rate：unwrap(headings) → 一阶导（window 5、poly 2）→
     within (±0.95)；
- _within_bound：**严格不等式**、逐时步，全部时步通过才算过；
- savgol 后 np.round(8 位小数)（半偶舍入）。

**状态场派生约定（perfect-tracking，文档化偏差）**：devkit 打分消费
PDMSimulator（LQR+bicycle）模拟出的速度/加速度/角速度场（pdm_score
.py L145 `simulate_proposals`）；本库无模拟器，proposal states 的
11 个字段从位姿**前向有限差分**派生（v/a/ω/α 链，与 ego_speeds_fd
同约定）——history 部分仍是日志真实场。
"""
import numpy as np
import torch
from scipy.signal import savgol_filter

FRAME_INTERVAL = 0.1
MIN_LON_ACCEL, MAX_LON_ACCEL = -4.05, 2.40
MAX_ABS_LAT_ACCEL = 4.89
MAX_ABS_MAG_JERK = 8.37
MAX_ABS_LON_JERK = 4.13
MAX_ABS_YAW_ACCEL = 1.93
MAX_ABS_YAW_RATE = 0.95


def _phase_unwrap(headings: np.ndarray) -> np.ndarray:
    """devkit `_phase_unwrap`（L157-174）逐式：cumsum(round(diff/2π))
    调整（np.unwrap 同构，round 为半偶舍入——边界值可能与部分
    unwrap 实现差 ±2π 的一次调整）。"""
    two_pi = 2.0 * np.pi
    adjustments = np.zeros_like(headings)
    adjustments[..., 1:] = np.cumsum(np.round(np.diff(headings, axis=-1) / two_pi), axis=-1)
    return headings - two_pi * adjustments


def _savgol(x, window, poly, deriv=0, delta=None):
    n = x.shape[-1]
    w = min(window, n)
    if poly >= w:  # devkit 断言 poly < window；n 过小时退化
        w = poly + 1
    kw = dict(polyorder=poly, window_length=w, deriv=deriv, axis=-1)
    if delta is not None:
        kw["delta"] = delta
    return np.round(savgol_filter(x, **kw), decimals=8)


def _approx_deriv(y, deriv_order=1, poly_order=2, window=15):
    """devkit `_approximate_derivatives`（L178-215）：delta = 0.1。"""
    return _savgol(y, window, poly_order, deriv=deriv_order, delta=FRAME_INTERVAL)


def _within(metric, lo, hi):
    """devkit `_within_bound`（L222-239）：严格不等式、全时步通过。"""
    return np.all((metric > lo) & (metric < hi), axis=-1)


def states_from_poses(traj_np: np.ndarray) -> np.ndarray:
    """(T,3) 位姿 → (T,11) StateIndex 状态场（fd 派生约定）。批量：
    (B,N,T,3) → (B,N,T,11)。"""
    B, N, T, _ = traj_np.shape
    out = np.zeros((B, N, T, 11), dtype=np.float64)
    out[..., 0] = traj_np[..., 0]
    out[..., 1] = traj_np[..., 1]
    h_un = _phase_unwrap(traj_np[..., 2])
    out[..., 2] = traj_np[..., 2]
    # 前向差分（末帧重复上一帧值）——v/a/ω/α 链
    def fd(x):
        d = np.empty_like(x)
        d[..., :-1] = (x[..., 1:] - x[..., :-1]) / FRAME_INTERVAL
        d[..., -1] = d[..., -2]
        return d
    v = np.stack([fd(traj_np[..., 0]), fd(traj_np[..., 1])], axis=-1)  # (B,N,T,2)
    out[..., 3] = v[..., 0]
    out[..., 4] = v[..., 1]
    a = np.stack([fd(v[..., 0]), fd(v[..., 1])], axis=-1)
    out[..., 5] = a[..., 0]
    out[..., 6] = a[..., 1]
    out[..., 9] = fd(h_un)                       # ANGULAR_VELOCITY
    out[..., 10] = fd(out[..., 9])               # ANGULAR_ACCELERATION
    # STEERING_ANGLE/RATE（7/8）置 0：6 指标不消费
    return out


def ego_is_comfortable_np(states: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """devkit `ego_is_comfortable`（L351-380）逐式：(B,6) → all。"""
    acc = states[..., 5:7]                       # 后轴加速度 (…,2)
    ax, ay = acc[..., 0], acc[..., 1]
    n_time = states.shape[-2]

    # Match navsim/.../pdm_comfort_metrics.py: CPU consumes the state
    # acceleration fields directly, with a full-length smoothing window.
    lon_ok = _within(_savgol(ax, n_time, 2), MIN_LON_ACCEL, MAX_LON_ACCEL)
    lat_ok = _within(_savgol(ay, n_time, 2), -MAX_ABS_LAT_ACCEL, MAX_ABS_LAT_ACCEL)

    mag = np.hypot(acc[..., 0], acc[..., 1])
    jerk_ok = _within(_approx_deriv(_savgol(mag, 8, 2), 1, 2, n_time),
                      -MAX_ABS_MAG_JERK, MAX_ABS_MAG_JERK)
    lon_jerk_ok = _within(_approx_deriv(_savgol(ax, 8, 2), 1, 2, n_time),
                          -MAX_ABS_LON_JERK, MAX_ABS_LON_JERK)

    h_un = _phase_unwrap(states[..., 2])
    # devkit quirk：window_length 未传 → _approximate_derivatives 默认 5
    yaw_accel_ok = _within(_approx_deriv(h_un, 2, 3, 5),
                           -MAX_ABS_YAW_ACCEL, MAX_ABS_YAW_ACCEL)
    yaw_rate_ok = _within(_approx_deriv(h_un, 1, 2, 5),
                          -MAX_ABS_YAW_RATE, MAX_ABS_YAW_RATE)

    return np.stack([lon_ok, lat_ok, jerk_ok, lon_jerk_ok,
                     yaw_accel_ok, yaw_rate_ok], axis=-1)


def history_comfort(traj: torch.Tensor, scene) -> torch.Tensor:
    """history_comfort 打分：(B,N) float32 ∈ {0,1}。

    traj: (B,N,T,3) fp64 **全局**后轴位姿；scene.history_states_np:
    (B,H,11) 或 None（无历史 → 仅 proposal 部分；devkit
    human_past_trajectory=None 时全 1.0——但本库无模拟器输入时不
    免检，仍评 proposal 段，见模块 docstring 派生约定）。
    """
    if traj.is_cuda:
        return history_comfort_gpu(traj, scene)
    B, N, T, _ = traj.shape
    traj_np = traj.detach().cpu().numpy().astype(np.float64)
    prop = states_from_poses(traj_np)                    # (B,N,T,11)
    hist_list = getattr(scene, "history_list", None) or [np.zeros((0, 11))] * B
    out = np.zeros((B, N), dtype=np.float32)
    # 各场景 history 长度不同（ragged）→ 按 H 分组批量评，n_time=H+T
    # 精确等于 devkit num_padded_poses（不做 padding 变形）
    Hs = np.array([h.shape[0] for h in hist_list])
    for h in np.unique(Hs):
        rows = np.nonzero(Hs == h)[0]
        if h > 0:
            hist = np.stack([hist_list[i] for i in rows])         # (R,h,11)
            states = np.concatenate(
                [np.broadcast_to(hist[:, None], (len(rows), N, h, 11)),
                 prop[rows]], axis=2)
        else:
            states = prop[rows]
        n_time = states.shape[2]
        time_s = np.arange(n_time, dtype=np.float64) * FRAME_INTERVAL
        ok6 = ego_is_comfortable_np(
            states.reshape(len(rows) * N, n_time, 11), time_s)
        out[rows] = ok6.all(axis=-1).reshape(len(rows), N).astype(np.float32)
    return torch.tensor(out, device=traj.device)


def _states_from_poses_torch(traj: torch.Tensor) -> torch.Tensor:
    """Build proposal state fields consumed by standard CPU PDMS comfort."""
    B, N, T, _ = traj.shape
    x, y, heading = traj.unbind(dim=-1)

    def fd(value: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(value)
        out[..., :-1] = (value[..., 1:] - value[..., :-1]) / FRAME_INTERVAL
        out[..., -1] = out[..., -2]
        return out

    heading_unwrapped = _unwrap_torch(heading)
    vx, vy = fd(x), fd(y)
    ax, ay = fd(vx), fd(vy)
    states = torch.zeros(B, N, T, 11, dtype=torch.float64, device=traj.device)
    states[..., 0] = x
    states[..., 1] = y
    states[..., 2] = heading
    states[..., 3] = vx
    states[..., 4] = vy
    states[..., 5] = ax
    states[..., 6] = ay
    states[..., 9] = fd(heading_unwrapped)
    states[..., 10] = fd(states[..., 9])
    return states


def proposal_comfort(traj: torch.Tensor) -> torch.Tensor:
    """Standard PDMS proposal comfort, without an extended history prefix."""
    B, N, T, _ = traj.shape
    if traj.is_cuda:
        states = _states_from_poses_torch(traj)
        ok = ego_is_comfortable_torch(states.reshape(B * N, T, 11))
        return ok.reshape(B, N).to(dtype=torch.float32)

    states = states_from_poses(traj.detach().cpu().numpy().astype(np.float64))
    time_s = np.arange(T, dtype=np.float64) * FRAME_INTERVAL
    ok = ego_is_comfortable_np(states.reshape(B * N, T, 11), time_s)
    return torch.from_numpy(ok.all(axis=-1).reshape(B, N).astype(np.float32)).to(traj.device)


# ============== GPU 路径（savgol 线性算子化） ==============
# savgol_filter 是线性算子 y = A·x：以 scipy 对单位阵探针提取 A
# （fp64，一次性缓存），此后 GPU matmul——scipy 只出现在算子提取，
# 数值与 devkit 调用序差 ~1e-15（round(8) 量化后几乎必然一致）。
_OP_CACHE = {}


def _savgol_op(n, window, poly, deriv, delta):
    key = (n, window, poly, deriv, round(delta, 12))
    if key not in _OP_CACHE:
        from scipy.signal import savgol_filter
        w = min(window, n)
        A = savgol_filter(np.eye(n), polyorder=poly, window_length=w,
                          deriv=deriv, delta=delta, axis=-1)
        _OP_CACHE[key] = torch.tensor(A, dtype=torch.float64)
    return _OP_CACHE[key]


def _torch_round8(x):
    return torch.round(x * 1e8) / 1e8


def _unwrap_torch(h):
    two_pi = 2.0 * np.pi
    adj = torch.zeros_like(h)
    adj[..., 1:] = torch.cumsum(torch.round((h[..., 1:] - h[..., :-1]) / two_pi), dim=-1)
    return h - two_pi * adj


def ego_is_comfortable_torch(states: torch.Tensor) -> torch.Tensor:
    """GPU 版 6 指标束（与 ego_is_comfortable_np 同语义）→ (B,) bool。
    states: (B, n_time, 11) fp64 GPU。"""
    n = states.shape[1]
    acc = states[..., 5:7]
    ax, ay = acc[..., 0], acc[..., 1]

    def apply(x, op):
        # 算子提取约定：savgol_filter(eye, axis=-1) = A 本身 → y = x@A
        return _torch_round8(x @ op.to(x.device))

    def smooth8(x):
        return apply(x, _savgol_op(n, 8, 2, 0, FRAME_INTERVAL))

    def smooth_full(x):
        return apply(x, _savgol_op(n, n, 2, 0, FRAME_INTERVAL))

    def deriv(x, dv, poly, win):
        return apply(x, _savgol_op(n, win, poly, dv, FRAME_INTERVAL))

    def within(x, lo, hi):
        return ((x > lo) & (x < hi)).all(dim=-1)

    h_un = _unwrap_torch(states[..., 2])
    lon_ok = within(smooth_full(ax), MIN_LON_ACCEL, MAX_LON_ACCEL)
    lat_ok = within(smooth_full(ay), -MAX_ABS_LAT_ACCEL, MAX_ABS_LAT_ACCEL)
    mag = torch.hypot(acc[..., 0], acc[..., 1])
    jerk_ok = within(deriv(smooth8(mag), 1, 2, n), -MAX_ABS_MAG_JERK, MAX_ABS_MAG_JERK)
    lon_jerk_ok = within(deriv(smooth8(ax), 1, 2, n), -MAX_ABS_LON_JERK, MAX_ABS_LON_JERK)
    yaw_accel_ok = within(deriv(h_un, 2, 3, 5), -MAX_ABS_YAW_ACCEL, MAX_ABS_YAW_ACCEL)
    yaw_rate_ok = within(deriv(h_un, 1, 2, 5), -MAX_ABS_YAW_RATE, MAX_ABS_YAW_RATE)
    return lon_ok & lat_ok & jerk_ok & lon_jerk_ok & yaw_accel_ok & yaw_rate_ok


def history_comfort_gpu(traj: torch.Tensor, scene) -> torch.Tensor:
    """GPU 全链（fd 状态派生 torch 化 + 算子 matmul）→ (B,N) float32。"""
    B, N, T, _ = traj.shape
    device = traj.device
    # fd 状态派生（torch，与 states_from_poses 同约定）
    x = traj[..., 0]
    y = traj[..., 1]
    h = traj[..., 2]

    def fd(v):
        d = torch.empty_like(v)
        d[..., :-1] = (v[..., 1:] - v[..., :-1]) / FRAME_INTERVAL
        d[..., -1] = d[..., -2]
        return d

    vx, vy = fd(x), fd(y)
    ax, ay = fd(vx), fd(vy)
    h_un = _unwrap_torch(h)
    omega = fd(h_un)
    alpha = fd(omega)
    prop = torch.zeros(B, N, T, 11, dtype=torch.float64, device=device)
    prop[..., 0] = x
    prop[..., 1] = y
    prop[..., 2] = h
    prop[..., 3] = vx
    prop[..., 4] = vy
    prop[..., 5] = ax
    prop[..., 6] = ay
    prop[..., 9] = omega
    prop[..., 10] = alpha

    hist_list = getattr(scene, "history_list", None) or [np.zeros((0, 11))] * B
    Hs = np.array([hh.shape[0] for hh in hist_list])
    out = torch.zeros(B, N, dtype=torch.float32, device=device)
    for hcnt in np.unique(Hs):
        rows = np.nonzero(Hs == hcnt)[0]
        rows_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        pr = prop[rows_t]
        if hcnt > 0:
            hist = torch.tensor(np.stack([hist_list[i] for i in rows]),
                                dtype=torch.float64, device=device)
            states = torch.cat(
                [hist[:, None].expand(-1, N, -1, -1), pr], dim=2)
        else:
            states = pr
        R, _, n_time, _ = states.shape
        ok = ego_is_comfortable_torch(states.reshape(R * N, n_time, 11))
        out[rows_t] = ok.reshape(R, N).float()
    return out
