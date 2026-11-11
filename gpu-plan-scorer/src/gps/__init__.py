"""gpu-plan-scorer: GPU batch-parallel nuPlan/NAVSIM metric kernels.

宪法见仓库根 AGENTS.md：指标纯函数、parity-first、torch-only、
精确向量几何。签名约定 metric(traj (B,T,3), ctx) -> (B,) scores。
"""
