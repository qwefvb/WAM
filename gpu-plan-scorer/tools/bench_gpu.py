"""GPU 打分管线 benchmark harness（性能预算的测量基建）。

预算（宪法 §1.6 / docs/benchmarks.md，2026-09-14 裁决）：
B=256、N=8、T=41 的完整 PDM 打分 < 50 ms/步（数据已在 GPU）。

两种口径：
1. 合成最坏规模——nuPlan NC / DAC / OL kernel 的 (B, F, A) 上界；
2. 真实 mini 场景——NAVSIM progress（centerline 投影，M≈2k 段）。

计时协议：CUDA events，10 次 warmup + 50 次统计（中位数与 p95）。
结果附显存峰值。用法：uv run python tools/bench_gpu.py [--device cuda]
"""

import argparse
import json
import statistics
import time

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from gps.collision_metrics import at_fault_collisions
from gps.map_metrics import drivable_area_compliance
from gps.navsim.pdm_metrics import ego_progress_raw
from gps.ol_metrics import miss_rate


def bench(fn, warmup: int = 10, iters: int = 50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        times.append(t0.elapsed_time(t1))
    return statistics.median(times), sorted(times)[int(len(times) * 0.95)], max(times)


def bench_nc(B=256, F=41, A=64, device="cuda"):
    gen = torch.Generator().manual_seed(0)
    ego_rear = torch.rand(B, F, 2, generator=gen).to(device) * 100
    ego_yaw = torch.rand(B, F, generator=gen).to(device) * 6.28
    ego_speed = torch.rand(B, F, generator=gen).to(device) * 15
    nb_xy = torch.rand(B, F, A, 2, generator=gen).to(device) * 100
    nb_yaw = torch.rand(B, F, A, generator=gen).to(device) * 6.28
    nb_len = torch.full((B, F, A), 4.5, device=device)
    nb_wid = torch.full((B, F, A), 2.0, device=device)
    nb_speed = torch.rand(B, F, A, generator=gen).to(device) * 10
    nb_valid = torch.rand(B, F, A, generator=gen).to(device) > 0.5
    nb_cat = torch.randint(0, 7, (B, F, A), generator=gen).to(device)
    nb_track = torch.randint(0, 256, (B, F, A), generator=gen).to(device)
    in_route = torch.rand(B, F, generator=gen).to(device) > 0.5
    args = (ego_rear, ego_yaw, ego_speed, nb_xy, nb_yaw, nb_len, nb_wid, nb_speed, nb_valid, nb_cat, nb_track, in_route)
    fn = lambda: at_fault_collisions(*args, n_tracks=256)
    med, p95, mx = bench(fn)
    mem = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    return med, p95, mx, mem


def bench_progress(B=256, N=8, T=41, M=2000, device="cuda"):
    gen = torch.Generator().manual_seed(0)
    traj = torch.rand(B, N, T, 3, generator=gen).to(device) * torch.tensor([50.0, 50.0, 0.1], device=device)
    cl = torch.cumsum(torch.randn(M, 2, generator=gen).to(device) * 0.5, dim=0)
    cum = torch.cat([torch.zeros(1, device=device), torch.cumsum(torch.linalg.norm(cl[1:] - cl[:-1], dim=-1), dim=0)])
    med, p95, mx = bench(lambda: ego_progress_raw(traj, cl, cum))
    mem = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    return med, p95, mx, mem


def bench_ol(B=256, F=9, device="cuda"):
    # 1Hz 采样契约：planner (B, F, N, ≥h+1, 2)，expert (B, F+8, 2)
    gen = torch.Generator().manual_seed(0)
    expert = torch.rand(B, F + 8, 2, generator=gen, dtype=torch.float64).to(device) * 50
    planner = expert[:, :F].unsqueeze(2) + torch.randn(B, F, 9, 2, generator=gen, dtype=torch.float64).to(device) * 2
    frame_valid = torch.ones(B, F, dtype=torch.bool, device=device)
    med, p95, mx = bench(lambda: miss_rate(expert, planner, frame_valid)["score"])
    mem = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    return med, p95, mx, mem


def bench_dac(B=256, T=41, P=256, V=64, device="cuda"):
    gen = torch.Generator().manual_seed(0)
    import math
    side = math.ceil(math.sqrt(P))
    xs = torch.arange(side, device=device, dtype=torch.float64) * 20.0
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    origins = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:P]  # (P,2)
    ang = torch.linspace(0, 2 * 3.14159265, V, device=device)[:-1]
    poly = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * 10.0 + origins[:, None, :]
    polygons = poly
    poly_valid = torch.ones(polygons.shape[:2], dtype=torch.bool, device=device)
    poly_bbox = torch.cat([polygons.amin(dim=1), polygons.amax(dim=1)], dim=-1)
    ego_xy = origins[:B].unsqueeze(1).expand(B, T, 2).contiguous() + torch.randn(B, T, 2, generator=gen).to(device) * 2
    ego_yaw = torch.rand(B, T, generator=gen).to(device) * 6.28
    med, p95, mx = bench(lambda: drivable_area_compliance(ego_xy, ego_yaw, polygons, poly_valid, poly_bbox, 2.588, 1.1485))
    mem = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    return med, p95, mx, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.device == "cuda":
        assert torch.cuda.is_available(), "no CUDA device"
    results = {}
    print(f"device: {torch.cuda.get_device_name(0) if args.device == 'cuda' else args.device}")
    print(f"{'kernel':<28}{'median ms':>10}{'p95 ms':>10}{'max ms':>10}{'peak MiB':>10}")
    for name, fn in [
        ("nc B=256 F=41 A=64", bench_nc),
        ("progress B=256 N=8 M=2k", bench_progress),
        ("ol miss_rate B=256 F=9 h=8", bench_ol),
        ("dac B=256 T=41 P=256 grid", bench_dac),
    ]:
        try:
            med, p95, mx, mem = fn()
            results[name] = {"median_ms": med, "p95_ms": p95, "max_ms": mx, "peak_mib": mem}
            print(f"{name:<28}{med:>10.2f}{p95:>10.2f}{mx:>10.2f}{mem:>10.0f}")
        except Exception as e:
            print(f"{name:<28} FAILED: {type(e).__name__}: {str(e)[:120]}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
