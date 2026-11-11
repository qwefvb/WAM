"""miss rate / ADE 的 devkit parity 测试（宪法 §1.2）。

参考值由 tools/make_refs.py 从真 devkit 管线生成（伪造
SimulationHistory，planner = 专家 + 确定性扰动）；本测试把同一份
输入喂给 torch kernel，逐场景对齐：
- 整型/布尔量（miss rate、score）：|Δ| = 0
- 浮点量（max displacement）：rtol/atol 1e-9（宪法 §1.2；若归约
  次序差异导致超限，按宪法修订流程记录后放宽）
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from gps.ol_metrics import H_MAX, miss_rate  # noqa: E402

REFS = REPO / "refs" / "nuplan-mini" / "2021.10.05.07.10.04_veh-52_01442_01802.npz"


@pytest.fixture(scope="module")
def refs():
    if not REFS.is_file():
        pytest.skip("refs not generated; run tools/make_refs.py first")
    return np.load(REFS)


def _to_batch(refs):
    """把单场景 refs 堆成 batch（F 不同的场景 NaN pad 到 F_max）。"""
    names = sorted({k.split("/")[0] for k in refs.files})
    F_max = max(refs[f"{n}/planner_nodes_xy"].shape[0] for n in names)
    B = len(names)
    expert = torch.full((B, F_max + H_MAX, 2), float("nan"), dtype=torch.float64)
    planner = torch.full((B, F_max, H_MAX + 1, 2), float("nan"), dtype=torch.float64)
    valid = torch.zeros(B, F_max, dtype=torch.bool)
    meta = {}
    for b, n in enumerate(names):
        e = torch.from_numpy(refs[f"{n}/expert_sampled_xy"])
        p = torch.from_numpy(refs[f"{n}/planner_nodes_xy"])
        F = p.shape[0]
        expert[b, : e.shape[0]] = e
        planner[b, :F] = p
        valid[b, :F] = True
        meta[n] = {"F": F, "max_disp": refs[f"{n}/max_disp"], "miss": None}
    return names, expert, planner, valid, meta


def test_miss_rate_parity(refs):
    names, expert, planner, valid, meta = _to_batch(refs)
    out = miss_rate(expert, planner, valid)

    for b, n in enumerate(names):
        F = meta[n]["F"]
        ref_max = torch.from_numpy(meta[n]["max_disp"])  # (3, F) devkit float64
        ours = out["max"][b, :, :F]  # (3, F)
        torch.testing.assert_close(
            ours, ref_max, rtol=1e-9, atol=1e-9,
            msg=lambda m, n=n: f"{n} max displacement mismatch:\n{m}",
        )
    # miss rate 与 score：|Δ| = 0（整型/布尔量，宪法 §1.2）。
    # 注：refs json 的 miss_rates 是 make_refs 在 devkit max_disp 上按
    # 公式重算的（devkit 的 MissRate 输出未存 npz），miss 是 max_disp
    # 的平凡函数——kernel 的 max_disp parity 已覆盖 miss 的一致性，
    # 此处断言公式与 json 记录一致即足够（独立审查轻微-9/12）。
    import json

    meta_json = json.loads(REFS.with_suffix(".json").read_text())
    for b, n in enumerate(names):
        if n.startswith("_"):
            continue
        F = meta[n]["F"]
        thr = (6.0, 8.0, 16.0)
        ref_max = torch.from_numpy(meta[n]["max_disp"])
        for i in range(3):
            ref_mr = float((ref_max[i] > thr[i]).double().mean())
            assert ref_mr == pytest.approx(meta_json[n]["miss_rates"][i], abs=0.0)
            assert out["miss_rate"][b, i].item() == pytest.approx(ref_mr, abs=0.0), (n, i)


def test_score_gate(refs):
    """score = all(miss_rate <= 0.3)；amp=8 的场景应被打 0，
    amp=1/4 的场景打 1——门控行为本身也是 parity 对象。"""
    names, expert, planner, valid, meta = _to_batch(refs)
    out = miss_rate(expert, planner, valid)
    import json

    meta_json = json.loads(REFS.with_suffix(".json").read_text())
    for b, n in enumerate(names):
        if n.startswith("_"):
            continue
        thr = (6.0, 8.0, 16.0)
        ref_max = torch.from_numpy(meta[n]["max_disp"])
        ref_miss = [float((ref_max[i] > thr[i]).double().mean()) for i in range(3)]
        ref_score = float(np.all(np.array(ref_miss) <= 0.3))
        assert out["score"][b].item() == ref_score
        # amp 轮换 sanity：scene 序号 %3 → 1/4/8 m
        si = int(n.split("-")[1])
        assert (ref_score == 1.0) == (si % 3 != 2), (n, ref_miss)


def test_input_contract():
    """按视界分计算 + 输入契约：余量不足 h 的场景调含 h 的 horizons
    时契约违约抛错（列出全部违约 batch 索引）；horizons 避开 h 则
    合法——"余量 5 s 测 (3,5)" 是一等公民而非降级。"""
    F = 10
    expert = torch.randn(2, F + 5, 2, dtype=torch.float64)  # 余量 5 s
    nodes = torch.randn(2, F, 6, 2, dtype=torch.float64)
    valid = torch.ones(2, F, dtype=torch.bool)
    out = miss_rate(expert, nodes, valid, horizons=(3, 5))
    assert out["score"].shape == (2,)
    # 契约违约：请求 h=8 而余量只有 5 s → 报两个违约 batch
    nodes8 = torch.randn(2, F, 9, 2, dtype=torch.float64)
    expert8 = torch.full((2, F + 8, 2), float("nan"), dtype=torch.float64)
    expert8[:, : F + 5] = expert
    with pytest.raises(ValueError, match=r"batch indices \[0, 1\]"):
        miss_rate(expert8, nodes8, valid, horizons=(3, 5, 8))
