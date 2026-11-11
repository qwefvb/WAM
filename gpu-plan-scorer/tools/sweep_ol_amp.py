"""扰动幅度扫描（第 2 项）：验证 OL 得分的翻转点与 devkit 逐位一致。

对单个内部场景，令横向扰动幅度从 0 细步进扫到 1 m；每个幅度下分别
取 devkit 参考分数与 GPU kernel 分数，要求：①两序列逐位相同；
②翻转点（分数由 1 变 0 的幅度）相同。这比单点 parity 更强——它
验证的是 0.3 m 容差与 6/8/16 m 位移阈值的边界行为在幅度轴上的
连续一致性。

用法：sweep_ol_amp.py <extracted.pt> <scene-name> [amp_max]
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO.parent.parent / "cache" / "sources" / "nuplan-devkit"))

import numpy as np
import torch

from make_refs import run_scene
from gps.ol_metrics import miss_rate


def main() -> None:
    pt_path, scene = sys.argv[1], sys.argv[2]
    amp_max = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    payload = torch.load(pt_path, weights_only=False)
    step = 0.05 if amp_max <= 1.0 else 0.25
    amps = np.arange(0.0, amp_max + 1e-9, step)

    devkit_scores, gpu_scores = [], []
    for amp in amps:
        r = run_scene(payload, payload["scenes"][scene], scene_idx=0, amp=float(amp))
        devkit_score = float(all(mr <= 0.3 for mr in r["miss_rates"]))
        expert = torch.from_numpy(r["expert_sampled_xy"]).double().unsqueeze(0)
        nodes = torch.from_numpy(r["planner_nodes_xy"]).double().unsqueeze(0)
        frame_valid = torch.ones(1, r["expert_sampled_xy"].shape[0] - 8, dtype=torch.bool)
        gpu = miss_rate(expert, nodes, frame_valid)
        gpu_score = float(gpu["score"][0])
        devkit_scores.append(devkit_score)
        gpu_scores.append(gpu_score)
        flag = "" if devkit_score == gpu_score else "  <-- MISMATCH"
        print(f"amp={amp:.2f} devkit={devkit_score:.0f} gpu={gpu_score:.0f}{flag}")

    dk, gp = np.array(devkit_scores), np.array(gpu_scores)
    assert (dk == gp).all(), "score sequences diverge"
    flips = np.nonzero(np.diff(dk) < 0)[0]
    print(f"flip points at amp={amps[flips].tolist() if len(flips) else 'none within range'}")
    print("OK: bitwise-equal score sequences over sweep")


if __name__ == "__main__":
    main()
