# gpu-plan-scorer — 项目宪法

GPU batch 化重写 nuPlan/NAVSIM 评测指标，供在线训练循环使用
（reward / eval）。本文件是本仓库的最高约定：与任何代码注释、
临时实现冲突时，以本文件为准；修订须显式改本文件并说明理由。

## 0. 定位与不做什么

**做**：把知识仓库 `sources/benchmarks/BMK-003`（nuPlan 闭环）与
`BMK-006`（NAVSIM/PDMS）所定义的评测协议，实现为 PyTorch 上的
batch 向量算子。本层是**纯"轨迹→分数"函数库**：喂入 (B, N, T)
ego 轨迹张量与场景上下文 ctx，吐出 (B, N) 分数；不产生轨迹、不
假设轨迹来源（2026-09-10 裁决）——自车轨迹的生成（开环消费规划
器输出，或闭环经跟踪器推进）与训练循环本身属训练侧；责任边界与
双 benchmark 实施方案见 `docs/benchmarks.md`（易变状态与验收
进度的唯一事实源），口径权威在 KB 卡，本文件不重复。N = 每场景候选轨迹数（多模态 / best-of-N 训练用），
N=1 退化为 devkit 原生语义——**parity 义务仅限 N=1 子域**（devkit
无多候选接口，N>1 不存在可对齐参照物；其正确性由逐轨迹可评性
论证担保：每个 (b, n) 与 N=1 走同一数值路径）；逐轨迹可评——全部门控
与加权项都是"单条 ego 轨迹 + 场景上下文 → 标量"的函数，NR 下同一
场景的 N 条候选 = N 次共享初始态的独立闭环评估，故 (B, N) 是精确
语义而非近似；**库不做跨 N 聚合**（best-of-N / reward 加权是训练侧
决策），输出保持 (B, N)。**ctx 显式包含动态目标**：邻车的带航向框序列
`(A, T, 3)` + 类型/尺寸属性（NR 下邻车为日志重放，rollout 开始前
全部已知，属场景上下文而非仿真产物）——碰撞门控与 TTC 加权项
（5.0 权重）都消费它，签名单靠 ego + 静态地图装不下。共享量（专家轨迹、
邻车框、地图）沿 N 维广播不物化，ragged N 沿用 NaN padding + mask
惯例；§1.6 显存预算中 N 只乘 ego 轨迹与中间量。

**不做**（防scope蔓延，开工前写死）：

- 不做 R 模式（IDM 邻车重规划）——第二阶段再议；首版锁定 NR。
- 不做传感器/占据栅格类评测——轨迹类指标（含消费邻车框序列的
  碰撞与 TTC）已覆盖 nuPlan 闭环总分与 NAVSIM v1 PDMS 的全部
  项。核实记录（2026-09-08）：nuPlan devkit 与 NAVSIM v1 检出
  均无消费传感器/占据栅格的指标（navsim 的 pdm_occupancy_map
  是邻车几何集合，非栅格）；NAVSIM v2 两段式（navhard，
  pkl 的 occ_gt/flow_gt 字段）存在占据栅格评测层，属 v2 范围，
  本仓库不做，其语义未经 KB 核实（D14：unverified）。
- 不做训练循环本身——本库是被训练代码消费的库，不管理训练。
- 不做 自车轨迹的生成与推进（含控制器运动学仿真）——NAVSIM 侧
  采用 perfect tracking（agent 轨迹直接插值消费，2026-09-10 裁决，
  口径差见 docs/benchmarks.md）；官方 PDMSimulator（BatchLQR +
  运动学自行车）如需官方可比口径再由训练侧/后续引入。
- 不重定义指标语义——口径权威在知识仓库的 BMK/COD 卡，本仓库
  只实现与引用；发现口径歧义回 KB 建卡讨论，不在代码里私改。

## 1. 铁律（违反即 bug，无论测试是否通过）

1. **指标是纯函数**：签名统一为
   `metric(traj: (B,T,3), ctx: MetricCtx) -> scores: (B,)`。
   无内部状态、无全局缓存、不读文件、不查数据库；所有一次性
   预计算（地图边表、专家路线弧长表）归入 `ctx`，由数据层构造。
2. **Parity-first**：任何指标合入前必须与 devkit 参考实现对齐，
   逐场景断言——整型/布尔/门控量 |Δ| = 0，浮点量相对误差 < 1e-9
   （同公式同输入应为同浮点序列；达不到先怀疑实现次序而非放宽
   阈值）。参考值由 `tools/make_refs.py` 从 devkit 生成、入库
   `refs/`，对齐测试可复现。
3. **单一实现**：每个指标只有一份实现。不写 CPU 备胎、不做
   "快速版/精确版"双轨——性能不够就优化这一份，语义分歧回宪法
   修订。
4. **torch-only kernel**：不手写 CUDA/Triton。不规则结构
   （地图边数不齐）用 padding + mask 的规则张量处理；只有当该
   手法被实测证明不可行（显存或延迟超标且无 torch 层优化空间）
   才允许提案修订本条。
5. **地图走精确向量几何**：point-to-segment 距离 + 射线法含点
   判定 + 折线弧长投影，batch 广播实现，与 shapely 逐场景对齐。
   预栅格化 SDF 是记录在案的 fallback（精度有界，阈值 0.3 m 级
   判定有翻转风险），未启用。
6. **显存有界 + 延迟预算**：任何算子的峰值显存须可由
   `B × T × E_max × 4B` 量级公式预估；设计目标 B=256、T=400、
   E_max=2000 时峰值 < 8 GB（3090 24 GB 的 1/3，给训练侧留
   余量）。新增指标须报告实测峰值。**延迟预算（2026-09-14
   裁决）：打分不得给训练带来可感知 overhead——量化为
   B=256、N=8、T=41 的完整 PDM 打分 < 50 ms/步（数据已在
   GPU 的前提下）**；测量协议 = `tools/bench_gpu.py`（CUDA
   events、10 warmup + 50 统计、中位数/p95/峰值显存），实测
   结果入档 `docs/bench_gpu_3090.json`；新算子合入须附 bench
   数字，接近或超预算须先优化再合入。NAVSIM v1 链的专用协议 =
   `tools/bench_navsim.py`（真实候选分布——随机点分布是分布
   假象，2026-09-24 增补）。
7. **数据层离线化**：`.db`/`.pkl` 永不在线查询。一次性抽成
   列式张量（`.pt` 或内存映射），token 语义保留作对齐侧表；
   原始数据不入本仓库（`data/` gitignored，逐机再生）。
8. **场景裁剪前置**：地图边按 ego 100 m 半径裁剪（与 devkit
   IDM agents 的邻车半径同一口径），离线建均匀 grid 的
   cell→edge 索引；运行时 gather，不做全图广播。

## 2. 里程碑与验收

当前状态与逐项验收进度是易变信息，**唯一事实源在
`docs/benchmarks.md`**；此处只留稳定结论：

- **nuPlan 侧（BMK-003 口径）已完成**：NC / DAC / OL 算子、
  route 链复刻、前提检查，全部逐位 parity（两 mini 日志 76 用例
  + 63680 帧）。
- **NAVSIM 侧（BMK-006 口径）进行中**：perfect tracking 方案、
  v1 子项分别验收（progress → NC → DAC → TTC → comfort →
  聚合器），parity 风险清单与验收顺序见 docs/benchmarks.md。

## 3. 工程约定

- **环境**：uv 管理；本地 CPU（`pytorch-cpu` index，见
  pyproject），3090-C 上安装 CUDA 版：删 `tool.uv.sources` 的
  torch 条目后 `uv sync`（PyPI Linux wheel 自带 CUDA runtime），
  或显式 `--index https://download.pytorch.org/whl/cu126`。
  Python 3.12 pin 于 `.python-version`。
- **布局**：`src/gps/`（包名 `gps`，仓库目录名与 import 名解耦）、
  `tests/`、`refs/`（devkit 参考值，入库）、`tools/`（参考值生成、
  数据抽取脚本）、`data/`（gitignored）。
- **commit**：一次 commit 一个逻辑变更；message 前缀
  `metric:` / `map:` / `sim:` / `data:` / `tools:` / `constitution:`。
- **测试**：每个指标一个 parity 测试文件，名 `test_parity_<m>.py`；
  铁律相关的结构断言（纯函数性、显存预估）用 lint 式脚本
  `tools/check_law.py` 承载，CI 意义上本地跑。

## 4. 与知识仓库的关系

本仓库独立 git 维护（位于知识仓库 `private/` 下，外层整体
gitignore），**不双向引用文件**。知识流向单一：KB 卡（BMK-003/
BMK-006/COD-001/COD-002）定义口径 → 本仓库实现；实现过程中
发现的口径歧义、devkit 行为新事实 → 回 KB 建卡（对话内提出，
由知识仓库的流程落卡），本仓库 commit hash 可作为 KB 卡的
实现侧 provenance 锚点引用。

## 5. 术语表（注释/文档中出现的缩写以本表为准）

| 缩写 | 全称 | 含义 |
|------|------|------|
| OL | open-loop | 开环指标族：planner 轨迹与专家轨迹的位形比对（ADE/FDE/miss rate），无仿真交互 |
| CL | closed-loop | 闭环：规划输出经控制器真实推进车辆，分数反映交互后果 |
| NR / R | non-reactive / reactive | 闭环下邻车是否响应 ego：NR 按日志重演，R 由规划模型驱动（首版只做 NR） |
| ADE / FDE | average / final displacement error | 平均/终点位移误差（planner vs 专家） |
| MR | miss rate | 位移误差超阈值的帧比率；max displacement 判定，阈值 6/8/16 m |
| DAC | drivable area compliance | 可行驶区域合规（ego 是否出多边形，M2 地图算子） |
| TTC | time to collision | 碰撞时间（within-bound 判定） |
| SDF | signed distance field | 符号距离场；栅格化地图查询的 fallback 方案，未启用 |
| ctx | context | 纯函数签名的地图/场景上下文参数（预计算的边表、弧长表等） |
| F | frames | 1 Hz 采样帧数（OL 指标的比对帧） |
| N | candidates | 每场景候选轨迹数；(B, N, T) → (B, N)，N=1 退化为 devkit 语义 |
| H_MAX | max horizon | 最大比对视界 8 s（OL 误差序列长度） |
| ragged | ragged structure | 长度不齐的嵌套结构（各场景 F/A/E/N 不同）；统一以 NaN padding + 布尔 mask 处理，padding 位置对结果零贡献；长尾严重时正规出路是分桶而非自定义 kernel（§1.4/§1.8） |
| 控制器运动学仿真 | controller simulation | nuPlan devkit `controller/` 的 tracker（LQR）+ motion model（kinematic bicycle）组合，即官方 ego_controller 的默认实现 TwoStageController；NAVSIM 侧为 PDMSimulator（batch 版同构）。**2026-09-10 裁决：本库不做轨迹推进**，NAVSIM 采用 perfect tracking；官方口径如需再引入 |
| 保真度 | fidelity | ①实现保真度 = 同输入下与 devkit 的 rollout 偏差范数——随"不做轨迹推进"裁决出列（NAVSIM 打分管线内的重演以 perfect tracking 替代，口径差记录于 docs/benchmarks.md）；②模型保真度（对真实车辆/日志）明确不在范围 |
| mask | validity mask | 与张量同形的布尔量，标记真实数据位置；配对 padded 占位使用 |
| M1–M3 | milestone | 历史里程碑编号：M1 指标库 / M2 地图算子（均已完成）/ M3 原 NR 批仿真（2026-09-10 重定义，见 §2 与 docs/benchmarks.md） |
| KB | knowledge base | 知识仓库（theme-autonomous-vehicle）；BMK/COD/CPT 为其卡片 ID 前缀 |
| refs | reference values | devkit 生成的参考值（refs/，parity 测试的 ground truth） |

## 6. 修订记录

- 2026-09-08 初建（LJH-001）：宪法五节；M1 启动。
- 2026-09-08：§0 最终形态签名补动态目标（邻车框序列入 ctx）——原描述漏列，碰撞门控与 TTC 无法装下；由用户审出。
- 2026-09-08：§0 签名升为 (B, N, T) → (B, N)（N=每场景候选数，N=1 退化 devkit 语义）；库不聚合跨 N；共享量沿 N 广播。
- 2026-09-14：§1.6 增延迟预算 <50 ms/步 + bench 协议（用户
  裁决"效率极致、无感知 overhead"）；harness 首轮实测暴露
  ol_metrics 两个 CUDA-only bug（torch.where 标量设备、
  torch.full 缺 device）已修——GPU 路径从此纳入验收。
- 2026-09-10：责任边界定稿——本层为纯"轨迹→分数"函数库，不产生
  轨迹；M3 仿真循环移出（轨迹生成归训练侧）；NAVSIM 采用
  perfect tracking（PDMSimulator 不移植）；里程碑状态移至
  docs/benchmarks.md（唯一事实源），本文件去易变化。

- 2026-09-24：延迟预算条款增补 NAVSIM v1 链测量协议
  `tools/bench_navsim.py`（真实候选分布；随机点分布为分布假象）。
  当前实测 v1 总 37.9 ms @ B=256（预算内，docs/benchmarks.md §3.7）。
