"""PDM 聚合器公式级 parity——devkit `_aggregate_pdm_scores`（L223-253）
的独立 numpy 转写 vs GPU 实现。"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gps.navsim.aggregate import aggregate_pdm_scores  # noqa: E402


def _ref_aggregate(nc, dac, tlc, ddc, prog_raw, ttc, lk, comfort):
    """devkit L223-253 逐行 numpy 转写（每场景 = 一行 proposals）。"""
    B, N = prog_raw.shape
    final = np.zeros((B, N))
    mult = nc * dac * tlc * ddc  # _multi_metrics.prod(axis=0)
    for b in range(B):
        masked_progress = prog_raw[b] * mult[b]
        norm = np.max(masked_progress)
        if norm > 5.0:
            normed = np.clip(prog_raw[b] / norm, 0.0, 1.0)
        else:
            normed = np.ones(N)
        # 加权（two_frame_extended_comfort 排除）
        w = np.array([5.0, 5.0, 2.0, 2.0])
        vals = np.stack([normed, ttc[b], lk[b], comfort[b]])
        weighted = (vals * w[:, None]).sum(axis=0) / w.sum()
        final[b] = mult[b] * weighted
    return final, mult


def test_aggregate_formula_parity():
    rng = np.random.default_rng(7)
    B, N = 64, 8
    choices = np.array([0.0, 0.5, 1.0])
    nc = rng.choice(choices, (B, N))
    dac = rng.choice(choices, (B, N))
    tlc = rng.choice(choices, (B, N))
    ddc = rng.choice(choices, (B, N))
    prog_raw = rng.uniform(0, 30, (B, N))
    ttc = rng.integers(0, 2, (B, N)).astype(np.float64)
    lk = rng.integers(0, 2, (B, N)).astype(np.float64)
    comfort = rng.integers(0, 2, (B, N)).astype(np.float64)

    final_ref, mult_ref = _ref_aggregate(nc, dac, tlc, ddc, prog_raw, ttc, lk, comfort)
    out = aggregate_pdm_scores(*(torch.tensor(x, dtype=torch.float32) for x in
                                 (nc, dac, tlc, ddc, prog_raw, ttc, lk, comfort)))
    assert np.allclose(out["final"].numpy(), final_ref, atol=1e-6), (
        f"aggregation parity broken\n gpu={out['final'].numpy()}\n ref={final_ref}")
    assert np.allclose(out["mult"].numpy(), mult_ref, atol=1e-6)


def test_aggregate_progress_edge():
    # norm ≤ 5.0 → normalized 全 1（devkit else 分支）
    B, N = 2, 4
    ones = np.ones((B, N))
    prog_raw = np.full((B, N), 3.0)  # masked max = 3 ≤ 5
    out = aggregate_pdm_scores(*(torch.tensor(x, dtype=torch.float32) for x in
                                 (ones, ones, ones, ones, prog_raw,
                                  np.ones((B, N)), np.ones((B, N)), np.ones((B, N)))))
    assert np.allclose(out["progress_norm"].numpy(), 1.0)
    assert np.allclose(out["final"].numpy(), 1.0)
