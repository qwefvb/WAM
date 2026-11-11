# 双 benchmark 支持方案（nuPlan + NAVSIM）

状态：方案定稿（2026-09-10，用户裁决）。本文档是 nuPlan 与 NAVSIM
两个 benchmark 支持的统一方案记录；指标张量契约见
`ctx_tensors.md`，nuPlan 侧实现细节见各算子 docstring。

## 1. 责任边界（总纲）

指标层是纯函数：**给定自车轨迹 (B,N,T,3) 与上下文张量 → 给定分
数**。不产生轨迹、不假设轨迹来源（2026-09-10 裁决）。自车轨迹
的生成——开环直接消费规划器输出，或闭环经跟踪器推进——属于训
练侧（环境/rollout）；邻车行为由各 benchmark 的评测定义锁定
（nuPlan closed-loop 与 NAVSIM 均为 non-reactive 日志回放）。

由此，2026-09-10 第二轮审计的缺口定性为：G1（in_route 门控）
以"轨迹预知、事后批量计算"消解；G2（邻车行为模型）、G3（自车
推进）出列。

## 2. nuPlan 侧（已完成，BMK-003 口径）

已实现并逐位 parity：NC（`collision_metrics.py`）、DAC
（`map_metrics.py`，含等价定理与 route_chain 门控）、OL
（`ol_metrics.py`）、route 链复刻（`route_chain.py`，63680 帧逐
位一致）。前提检查 `tools/check_premises.py`，测试 9/9。

关键语义锚点（与 NAVSIM 差异对照的基准）：

- NC：SAT 有向框相交（**含**半径预检：devkit `in_collision` 默认
  两框外接圆半径之和、严格 `<`——恰外切判无碰撞）；elif 分类链
  （自车静止 ≤0.05 m/s 无责 / track 静止有责 / 后方 arccos>150°
  无责 / 前保险杠边相交有责 / 侧碰受 in_route 门控）；每 track
  首帧去重；δv 等质量能量公式；三类计数连乘分数。
- DAC：可行驶区域距离判据（等价定理消掉 route 链），0.3 m 容差。
- OL：ego progress 与 expert 对比（1 Hz 重合契约）。
- 全链路后轴锚点（rear_axle_to_center = 1.461 m，Pacifica）。

## 3. NAVSIM 侧（规划中，perfect tracking 方案）

### 3.1 语义差异（vs nuPlan，2026-09-10 调研）

- **重演**：官方 PDM score 在打分前固定经 `PDMSimulator`
  （BatchLQRTracker + BatchKinematicBicycleModel）重演 agent 轨迹。
  **我方裁决（2026-09-10）：简化为 perfect tracking**——自车状态
  直接从 agent 轨迹（相对位姿 → 绝对、插值 0.1s）构造，不移植
  LQR；代价是与官方重演轨迹存在口径差（主要影响 comfort 的加速
  度/jerk 数值与 NC 的碰撞帧位姿），训练奖励用途下可接受，口径
  差在验收文档标注。
- **NC**：无半径预检；分类链同构（阈值 5e-2 相同）；lateral 门控
  用地图区域（MULTIPLE_LANES / NON_DRIVABLE_AREA）而非路线对象
  链；计分 agent 类 0 / 静态 object 0.5（无三类连乘、无 δv）；
  去重为"无责豁免表"且**与 TTC 共享**。
- **DAC**：ROADBLOCK∪INTERSECTION∪DRIVABLE_AREA∪CARPARK 四层
  polygon，四角点逐帧 contains（无 0.3 m 容差）；shapely contains
  不含边界——边界点归属需显式定义（头号 parity 风险）。
- **Ego progress**：沿 centerline 弧长投影 + 批内归一化
  （raw 最大 <5 m 全置 1），与 nuPlan 的 expert 对比语义不同族。
- **TTC**：前左角点替代中心，沿速度方向外推，[0,3,6,9] 步
  （0.3 s 分辨率）相交判定；ahead 门控；ego 速度阈值 5e-3
  （注意与 NC 的 5e-2 不同）；二值。
- **位姿锚点**：全链路后轴，与我方一致（0 工作量）。
- **地图**：同为 nuPlan GPKG，无自有图层；差异在 metric cache 期
  的 polygon 烘焙。

### 3.2 版本分叉

- **标准 v1**：PDM score = NC × DAC × (5·progress + 5·TTC +
  2·comfort)/12。
- **EPDMS / hydra-MDP++ 扩展**（v2）：增加 TLC（红灯）、DDC
  （driving direction compliance，三档）、lane_keeping、
  history_comfort 等子项，权重集不同，含 `human_penalty_filter`
  等非默认选项。
- **当前先做 v1**（2026-09-10 裁决）；聚合器配置化，扩展子项
  后续按需追加。

### 3.3 v1 子项工作量与验收顺序

各子项**分别验收**（独立 parity、独立 commit），最终合成
perfect tracking 方案。parity 口径：devkit 侧同样跳过
PDMSimulator、以同一插值轨迹喂 scorer，两侧同口径对齐。

| 顺序 | 子项 | 工作量 | 要点 |
|---|---|---|---|
| 1 | 数据层导出 | 中 | metric cache 解析：四层 polygon、centerline、10Hz 邻车轨迹 |
| 2 | progress | 小 | 弧长投影 kernel + 批内归一化 + <5 m 置 1 |
| 3 | NC | 小-中 | SAT/分类链复用（去半径预检、0/0.5 计分、无责豁免表）；ego_areas 共享件先行 |
| 4 | DAC | 中 | 角点 contains kernel + 边界归属语义 + 贴边 parity 用例 |
| 5 | TTC | 中 | 新写；与 NC 共享豁免表 |
| 6 | comfort | 中-大 | extended comfort 跨场景两帧拼接；Savitzky-Golay GPU 卷积 + `np.round` 舍入复刻（浮点 parity 硬点） |
| 7 | 聚合器 | 小 | ∏×Σ 加权 + 掩码归一化 |

### 3.4 Parity 风险清单（验收必做用例）

1. DAC 边界点归属：shapely contains 不含边界 vs 我方内点 d=0
   判据——贴边场景系统性偏差；
2. NC lateral 门控语义差异（地图区域 vs 路线对象链）边缘场景；
3. 半径预检：nuPlan 侧"严格 <"预检在 NAVSIM 侧不存在（参数化）；
4. 阈值混用：NC/track 5e-2 vs TTC ego 5e-3；
5. comfort savgol 浮点一致性与 `np.round` 舍入；
6. 扩展子项（TLC/DDC/lane_keeping）仅 EPDMS 需要，v1 不导出红灯
   多边形等 cache 项。

### 3.5 性能预算与实施约束（2026-09-14 裁决）

延迟预算：B=256、N=8、T=41 完整 PDM 打分 **< 50 ms/步**（数据
已在 GPU；测量协议 tools/bench_gpu.py，实测入档
docs/bench_gpu_3090.json）。由此确定：

- **polygon 包含判定（ego_areas / DAC / TTC / DDC 共用）必须
  从设计起点 GPU 化**——ego_areas 是每条候选轨迹的函数（非场景
  属性），CPU shapely 路径在 B×N=2048 时约 2.5 s/步，即为
  "可感知 overhead"本身；不设 CPU 备胎。
- NC kernel 需广播 N 维（B×N=2048）——2026-09-24 已达成：Triton
  SAT 单 pass 3.6 ms（见 §3.7）。
- DAC 现实现峰值 2.5 GiB（B=256），预算内但新 kernel 须控制
  中间量（空间裁剪 + 分块）。

### 3.7 v1 打分链实测（2026-09-24 更新，tools/bench_navsim.py）

真实候选分布（human + 横移/伸缩扰动，B=256、N=8、T=41，3090）：

| 阶段 | 耗时 |
|------|------|
| ego_area_axes（raster + lane Triton 融合 + prescreen 面数分块） | 36.1 ms |
| NC（Triton SAT 单 pass fp32，整批一次调用） | 4.0 ms |
| TTC（Triton first-hit 融合 kernel，2026-09-24） | ~6 ms |
| progress（批量 centerline 投影） | ~4 ms |
| **v1 总计** | **49.5 ms（预算 50ms，含 TTC 子项）** |

注（2026-09-24 复核）：曾报告 37.9 ms——bench 的"前向伸缩扰动"
直接缩放 UTM 全局坐标（候选被送到 100km 外，精判命中量被低估），
被 NC 入口坐标系断言抓出；修正为绕 ego 起点缩放局部位移后为
43.1 ms。**断言机制的一次实弹命中**（评审 #10 加固后当场回报）。

优化史（5466 → 49.7 ms，110×，parity 全程锚定）：
ml 分歧根因 = fp32 全局量化吞贴边判定；mixed 精判（fp32 预判 +
贴边 <5cm fp64 重判）+ 边表消除法 + lane 面 DP 简化 1cm + 桶分档 +
bincount 聚合 + centerline 批量投影 + NC A 维压缩分块 + Triton
融合（lane 精判 even-odd+min-d² 单 pass、NC SAT+behind+front_hit
单 pass fp32、driv 栅格 band 精判同 kernel 复用）。

NC Triton 的两个教训（2026-09-17/24）：①SAT 半长错用全长（agent
投影范围 ×2 → 假碰撞）——中间量逐项 dump+diff 定位；②fp64 化
是误诊产物（58/192 错实为 hl bug + 测试脚本喂 fp32 全局轨迹的
输入污染），fp32 几何 + 正确输入类型即与 fp64 锚 0/192 一致；
③try/except 回退会吞分支内 NameError（变量定义于函数后文 =
Python 作用域整函数生效）——bench 数字不变才暴露，回退路径应
留痕（GPS_NC_DEBUG 环境变量）。

### 3.6 复用评估

几何核心（SAT 相交、后方判定、前杠边、角点生成、后轴↔中心换
算、点到线段距离、后轴锚点契约）约 60% 直接复用；按总代码量
（数据层、TTC、comfort、progress、聚合器）约 30–40% 需新写；
PDMSimulator 经 perfect tracking 裁决出列。


### 3.8 TTC 子项（2026-09-24，39180a6）

devkit 语义锚（pdm_scorer `_calculate_ttc` L492-580 + PDMObservation
帧映射/消耗规则）固化于 `tests/test_parity_navsim_ttc.py` 模块
docstring + fp64 shapely 参考。要点：事件 = ego box 沿航向×速度
投影 {0,0.3,0.6,0.9}s vs **5Hz 量化**观测外推帧（0.2s 时钟与 ego
0.1s 时钟刻意不同步）；每 token 首个合格事件（相交 ∧ 速度 ≥5e-3
∧ ∉S_init）定责（ahead<30° OR (ml|nd|isect ∧ ¬behind>150°)），
无责事件消耗 token、有责不消耗；S_init = t=0 已接触 token（与
NC 的局部 collided 集无关）；分数二值。

实现：Triton 单 kernel first-hit 状态机（grid B·N，BLOCK_A 分块
agent，33×4 事件循环携带 first_e/fault_first 寄存器向量），零中间
事件张量（torch 链版 rel fp32 瞬时 2.8GB）。配套新增
`_sat.py`（事件导向 SAT 原语）、`contains_points_any`（点∈面，
贴边带 fp64 重判）、`NavsimSceneBatch.isect_geom`（INTERSECTION
面，poly_types==1，无需重导出）。

**测试路径可见性（系统性教训）**：parity 测试无法区分生产/回退
哪条路径在跑，pytest 又捕获回退 stderr——triton 解包笔误与
constexpr 全局编译错误静默回退 torch 两轮、测试全绿。修复 =
`GPS_FALLBACK_STRICT=1`（tests/conftest.py 全局）：测试中任何
回退即失败。


### 3.9 全链（7 子项 + 聚合）性能现状（2026-09-25，GPU 1）

真实候选分布 B=256/N=8/T=41（GPU 1）：ego_area 22.1 + NC 4.0
+ TTC ~7 + TLC ~5 + isect ~2 + DDC ~7 + lane_keeping ~8.5
+ comfort ~3 + 聚合 ≈ **54.8 ms 总**（预算 50ms 的 1.10×）。

优化轮记录（295 → 54.8，5.4×，2026-09-25）：
- lane_keeping 点-线距 triton 融合（triton_cl，零 (B,P,CH,2)
  临时张量）132→8.5；
- TLC 事件空间化（triton_tlc：(面,n,t) 全事件进 kernel、bbox
  内部早退——零 python 收集循环/零 nonzero 同步）90→5；
- comfort savgol 线性算子 GPU matmul（scipy 探针提取算子一次，
  x@A 定向已验证 1e-15）24→3.2；
- any-face contains 融合 kernel（triton_contains：标量面循环
  bbox 早退 + 逐面奇偶，零 pair 物化）——isect/DDC 共用 + isect
  计算在 lane_keeping/DDC 间共享；贴边点（<0.3%）回落逐对 mixed
  重判（整点全场景面重判会放大重判量——实测教训）；
- **回退记录**：triton_ml 融合 kernel（标量面循环 + 4 角展开）
  实测 122ms 反而更慢——寄存器压力 + 12.2% 帧级贴边回落（min-d²
  是帧粒度，密集 lane 网下几乎全帧有角贴边）；续做需事件空间
  设计（(帧,面) 并行 + 逐对贴边粒度）。按"优化未达即回退"纪律
  撤销，pair 链保持。

GPU 故障记录（2026-09-24）：bench 报 unspecified launch failure →
上下文毒化 → cuInit 999 全局失败（GPU 0 硬件故障，病卡；GPU 1 健康）。
bisect（8→256 全链）在 GPU 1 全绿——软件无罪。后续 GPU 作业固定
CUDA_VISIBLE_DEVICES=1（健康卡）。


## E2E 对拍收官（2026-09-25 晚，f92eb5c）

**240/240 完全一致**（40 场景 × 6 扰动模式，全子分逐位）——三个根因修复：
1. **agent 未来表示**：逐帧消费插值 GT（41 帧 devkit 打分帧轴，
   t=0 自 current_tracked_objects；track_vel 逐帧速度已重导），
   替代帧 0+vel0 匀速外推（一帧错位 + 约定差异）；TTC 事件帧
   t+fut 精确（"5Hz 双时钟"quirk 是 closed-loop res=2 误读）。
2. **S_init 评测路径为空**（update_detections_tracks L349 重置
   _collided_track_ids；t=0 预置集是 closed-loop update() 语义）。
3. **ego 速度 fd 方向内部不一致**（states_from_poses 前向 vs
   NC/TTC gate 后向）→ stopped_ego 与 devkit 读的 state 场劈叉
   ——统一为前向差分单源（末帧重复）。
另：fp64 SAT 贴边重判（_sat.contact_rejudge_fp64，双向，5cm 带 +
保守半径预筛）消灭 fp32 近贴翻转（wobble 压测实证每周期 2 帧）。

**正确性代价**：全链 54.8 → 83.3ms @ B=256（NC 4→14.8：重判预筛
的 (B,N,T,A) 流量 + 逐帧张量访存；peak 876→2253 MiB）。

**性能回收轮（2026-09-25 深夜，98ad4ab）：83.2 → 61.1ms**，正确性
不退（30 tests + e2e 72/72 全绿）：
- TTC 拆分架构：triton mask kernel（三态接触掩码）→ fp64 事件
  重判（与 NC 同级贴边对称修正）→ torch first-hit 聚合。融合
  状态机无法在消费前修正，故拆；in-kernel tl.cos/sin 轴（1-ulp
  噪声落带内由重判兜正，"轴必须预计算"旧约束作废）。
- TTC 车道级 span 预筛（agent 全程 span±半径 vs ego 路径 bbox
  +投影余量）——扫描流量是 mask kernel 主成本。
- NC kernel 出 band（gap≤τ）标记，重判预筛张量消失。
- ml 预筛 kernel（triton_prescreen_hit：每 program 一帧、面 bbox
  L2 缓存）替代 (frames,P_max,4) gather（~175MB、15ms → 1.5ms）。
- 聚合层 argmax（消 int16 广播物化）。
重写中被 parity 测试抓出的两个真 bug：TTC gap 的 agent 轴投影误用
未平移中心（si>0 事件 gap 系统性抬高 → 全零掩码）；span 预筛半径
漏 1.461 后轴-中心距（剪掉贴边车道）。
**现状 61.1ms vs 预算 50ms（1.22×）**；余量路径：TTC 聚合入 kernel
（~3ms）、重判机制合并（~3-4ms）、raster 5.3 与 refine 细化。

## devkit PDMScorer 端到端对拍（tools/e2e_devkit.py，2026-09-25）

真场景 × 同 states（fd 重填派生场，两侧输入逐位一致）× 6 扰动模式
（human/lat2/brake/speed2/oncoming/wobble）× 12 场景 = 72 例（首轮）：
**64/72 完全一致**，8 例 NC/TTC 二值翻转（→ 修复后 240/240）。

**根因（已钉死）**：agent 未来表示约定差异——
- devkit（metric cache 路径）：`_interpolate_gt_observation` 把 2Hz
  GT 插值到 10Hz，observation 以 res=1 构建（逐帧精确、无量化）；
- 我们消费侧：坍缩为"帧 0 box + vel0 匀速外推 + 5Hz 量化时钟"
  （closed-loop `update()` + res=2 的约定——语义锚误读来源）。
- npz 导出**已含逐帧数据**（`track_boxes (40,A,5)` + `track_valid
  (40,A)`）——修复=纯消费侧改造（NC/TTC kernel 逐帧取 box），但
  逐帧速度（stopped 判定 <5e-2）导出缺失（仅存 vel0），需增量
  重导 `track_vel (40,A,2)`。

连带修正（语义锚误读）：TTC 的"5Hz 量化双时钟"quirk 是 res=2 误读
（metric cache res=1 下事件帧=10Hz 精确）；NC 的 stopped 判定应
用逐帧速度而非 vel0。


## 收官评审发现与处置（2026-09-25，多模型评审 + 独立复核）

评审（fusion 三候选 + 评估会聚，14 组发现）后终审处置：

**修复（high）**：
- G1 NC 定责链序：front_hit 未被 ¬behind 门控（devkit elif 链
  behind→ACTIVE_REAR 无责短路在前杠之前）——长车深重叠侧刮误判
  有责。已修（at_fault = ¬se ∧ (st ∨ (¬behind ∧ (front_hit ∨ gate)))），
  测试参照同步改为 devkit `get_collision_type` 函数本体锚（G3）。
- G2 DDC 滑窗：实现 10 帧 vs devkit [t-10,t] 11 帧——阈值边缘档位
  翻转。已修（win[t]=c[t]-c[t-11]）。
- G7 TLC 逐帧红灯：devkit 红灯集合逐帧构建，旧导出 t=0 快照全程
  静态复用 = 未声明乘性项偏差。已修（导出 tl_frames 逐帧激活、
  消费层事件=(面,候选)×激活帧、fp64 向量化三段式），npz 重导 v3。

**修复（minor）**：G4 comfort 边界等值用例（_within 级确定性 +
devkit `_within_bound` 本体双锚）、G5 文档旧约定残留与分层写反、
G6 DRIV 枚举逐名对齐 devkit 四层、G8 前杠 slab 退化哨兵（平行穿盒
段恒判不相交）、G11 AGENT_TYPE_IDS 补 EGO(7)（0.0/0.5 分层）、
G14 死代码与陈旧 docstring。

**口径收敛（G10）**：e2e 判据为 round(diff,6)==0（离散子分实际逐值
相等；连续子分 progress 容差 1e-6），devkit 侧异常行跳过——此前
"240/240 逐位一致/无水分"表述过强，以此为准。

**偏差清单（已声明，G12/G13 补全）**：
1. comfort 的 proposal 状态场约定（perfect-tracking 位姿 fd 派生 vs
   devkit 消费模拟器 bicycle 模型场）；
2. comfort 的无历史路径（devkit human_past_trajectory=None 时免检
   置 1.0，本库仍评 proposal 段）；
3. LogReplay 策略的 t=0 接触 agent 剔除（真实评测配置在打分前移除
   初始帧重叠 agent；本库消费原始记录，e2e 两侧同此口径）；
4. 定责/速度门阈值比较在 fp32（30°/150°/5e-2/5e-3 边界 ~1e-7 级
   翻转概率，G9——fp64 重判只覆盖接触判定）。


## 评审修复后现状（2026-09-25 收官，164b907）

**99.1ms @ B=256**（正确性修复的代价：TLC 逐帧语义 = 事件 85k×
环均值 498 的 fp64 三段式，~35ms）。回本路径：TLC 三段式融合
kernel + band fp64 重判（同 NC/TTC 模式，预期 ~5ms）+ V 分桶
（padding 浪费 1.7×）；随后 NC/TTC 内部细化可回到 61 一线、
目标 50 预算。分块实验（256/1024/2048）已探明逐元素过收益结构性
受限。详见 docs/technical-report.md。
