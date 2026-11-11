# NAVSIM v1 PDM GPU 打分链 — 技术报告

版本：v1.0（2026-09-25 收官，2026-09-26 修订） · 仓库：`private/gpu-plan-scorer` ·
验证状态：①30 项单元测试全绿 ②e2e 240/240 ③三路收官评审完成（§4.4）
④性能 99.1ms（**50ms 预算 v1 未达**，结算与回本路径见 §5.1）

---

## 1. 目标与范围

**目标**：把 NAVSIM 的 PDM score（Predictive Driver Model 评分，
八个子项：4 乘性门控 + 4 加权项，加聚合器）复刻为 GPU batch 函数库，
服务训练侧的轨迹评分/reward：纯"轨迹 → 分数"函数 `(B,N,T,3) →
(B,N)`；B=256 场景 / N=8 候选轨迹每场景 / T=41 帧（10Hz × 4s）
为基准负载。

**范围边界**：指标层打分链（自车轨迹与场景几何 → 子分 + final）；
自车轨迹生成、邻车模拟、训练循环归训练侧。v1 采用 perfect-tracking
简化（候选轨迹即自车实际轨迹），EPDMS 等扩展留 v2。

**验收基准**：语义对 devkit 逐式忠实（照抄含 quirk，不"修正"）；
性能预算 <50 ms/步（B=256 完整 PDM 打分）。v1 结算：前者达成
（§4），后者未达（§5.1 有显式结算）。

**环境**：本机双 RTX 3090（GPU 0 为病卡——硬件故障史，cuInit 999，
见 §7——不碰，全部数据出 GPU 1）；
torch 2.14 + triton 3.8；devkit 真源 `cache/sources/navsim` +
`cache/sources/nuplan-devkit`。

---

## 2. 方法论

### 2.1 验证纪律（本项目的骨架）

每个子项按四级推进，前级不过不进后级：

1. **devkit 语义锚**：逐行读 devkit 源码（`pdm_scorer.py` /
   `pdm_observation.py` / `pdm_scorer_utils.py` / nuplan `idm/utils.py`），
   把语义（含边界：接触=相交、严格/非严格不等式、消耗不对称、
   双时钟、quirk）写成锚注释；
2. **fp64 shapely 参照**：把锚转写为 fp64 逐式实现，固化为 pytest
   fixture（真场景 + 扰动候选）；能直接 import devkit 函数本体的
   （comfort 的 `ego_is_comfortable`、progress 的 PDMPath.project、
   NC 的 `get_collision_type`）直接调本体做双锚；
3. **GPU 实现**：torch/triton，fp32 快路径 + 贴边 fp64 重判（§3.3）；
4. **parity + e2e**：单元 parity（分数为 {0,0.5,1} 离散值，判等）+
   devkit `PDMScorer.score_proposals` 端到端对拍（同一 states 输入）。

**关键习惯**（多次事故换来的）：中间量逐项 dump 定位几何 kernel bug；
bench 用真实候选分布（human+扰动，随机点分布会给出假象）；
`GPS_FALLBACK_STRICT=1` 测试模式（triton 回退即失败——parity 测试
分不出两条路径在跑；`GPS_` 是本包名 `gps`（gpu-plan-scorer）的
前缀，与定位系统无关）；数值对拍前先审两侧输入是否同一语义空间。

### 2.2 语义空间对齐（e2e 的核心技巧）

devkit 评分消费**状态数组**（模拟器在上游），我们把同一份 states
反喂两侧：派生场（v/a/ω/α）用本库 `states_from_poses` 的前向差分
约定重填——两侧输入逐位一致后，任何输出差异都指向装配或语义层。
e2e 压测不止 human 轨迹（全 1.0 的平凡匹配无信息量），加五种扰动
（lat2 横漂 / brake 急刹 / speed2 倍速 / oncoming 掉头 / wobble 蛇行）
把违规侧压出来：40 真场景 × 6 模式 = 240 例。

---

## 3. 架构

### 3.1 数据管线

```
metric_cache（xz+pickle，navsim-mini 预计算）
  → tools/extract_navsim_cache.py（v3 导出）
  → npz 逐场景（navsim-mini-tensors，3615 场景）
  → NavsimSceneBatch（GPU 张量批，strict loader）
```

导出契约（v3，2026-09-25）：
- `track_boxes/track_vel/track_valid (41,A,*)`：agent 逐帧几何与速度
  （2Hz GT 插值 10Hz，**devkit 打分帧轴**含 t=0；旧帧0+vel0 外推已废）；
- `tl_verts/tl_offsets/tl_frames`：红灯 lane-connector 面**逐帧激活**
  （每 (帧,面) 激活一条目；旧 t=0 快照已废）；
- 栅格三件套（drivable 三值栅格 + poly 表 + bbox）、poly_route、
  centerline/cum_arclen、history_states（comfort padding）。

### 3.2 子项与聚合（八个子项：4 乘性门控 + 4 加权）

注：下表的 band/fp64 重判/三态掩码等术语见 §3.3 精度分层；
NC 的"token"指 track 标识——devkit 语义下某 track 首次无责接触后
被消耗（加入已碰集合），该 track 的后续事件不再计分。

| 子项 | 语义要点（devkit 锚） | 实现 |
|------|----------------------|------|
| NC 无责碰撞 | 定责链 stopped_ego → stopped_track → behind(REAR **无责短路**) → 前杠(FRONT) → lateral∧gate；无责接触消耗 token（该 track 后续不再计）、有责 0.0(agent)/0.5(非 agent) | triton SAT kernel + band 标记 + fp64 重判 + first-hit 聚合 |
| DAC 可行驶区域 | 4 角点全在 drivable 内 | 栅格粗判 + band 精判（contains 机器） |
| TLC 红灯 | 逐帧红灯面 ∩ ego box → 0/1 | 事件=(面,候选)×激活帧，fp64 向量化三段式 |
| DDC 行驶方向 | oncoming 判定=中心点不在 on-route lane 面；滑窗 [t-10,t] **11 帧**位移和 × 2.0/6.0m 三值 | 逐帧 contains + cumsum 滑窗 |
| progress | masked-progress 归一（乘性门控=四项积，denom≤5m 全 1） | centerline 投影 batch |
| TTC 碰撞时距 | 事件 (t, t+{0,3,6,9})、ego 速度门 5e-3 严格、消耗不对称、定责角 30°/150° | mask kernel（三态）→ fp64 事件重判 → first-hit 聚合 |
| lane_keeping | 0.5m/20 帧/交口透明跳过 | 批量点-线距（triton_cl）+ 计数扫描 |
| history_comfort | 6 指标束（savgol 链、window=5 死参数、严格边界） | savgol 线性算子 GPU matmul（双锚 devkit 本体） |

聚合：`(NC×DAC×TLC×DDC) × (5·progress+5·ttc+2·lane_keeping+
2·history_comfort)/14`（two_frame 按 devkit mask 显式排除）。

### 3.3 精度分层（mixed 精度纪律）

- **输入侧**：全局坐标（UTM ~6.6e5）一律 fp64 局部化后才转 fp32
  （fp32 全局 ulp=0.0625m 会吞掉厘米级碰撞间隙）；
- **fp32 快路径**：SAT/even-odd/滑窗等主计算；
- **fp64 贴边双向重判**：接触判定带宽 τ=0.05m（fp32 局部 ulp
  ~3e-5m 的保守倍数）。NC kernel 输出 band（gap≤τ）标记、TTC 输出
  三态掩码（miss/contact/near），带内对 fp64 SAT 定裁、带外判定必
  一致；TLC 全程 fp64（事件量小）；
- **已接受偏差**：|dot|>1 的 1-ulp 噪声边（clamp 0/π vs devkit
  NaN→不成立）；阈值比较（30°/150°/5e-2/5e-3）留在 fp32——只在
  真值恰落边界 ~1e-7 内才可能劈叉。

### 3.4 kernel 清单

`triton_refine`（lane/driv 精判融合）、`triton_contains`（any-face
contains + 帧-面预筛 + ml 判定的预筛 kernel）、`triton_nc`（NC
SAT+behind+front_hit+band）、
`triton_ttc`（TTC 三态 mask + span 车道预筛）、`triton_cl`（点-线距）、
`triton_tlc`（历史，TLC 改 fp64 后退役待清）。回退纪律：triton 异常
回退 torch 链 + `_fallback` 留痕 + 测试 strict。

---

## 4. 正确性论证链

### 4.1 单元测试（30 项，全绿）

- **双锚**（devkit 函数本体直接调用）：comfort 6 指标束（逐位一致）、
  progress（PDMPath.project）、NC 定责（`get_collision_type` +
  duck-typing shim，收官评审 G3 后升级）；
- **fp64 shapely 参照**：NC/TTC/TLC/DDC/ego_area 各自的几何与消耗
  语义；`_within` 边界等值用例（G4）；退化场景（无 lane 面）、CPU
  回退路径、聚合器公式级 parity。

### 4.2 e2e 对拍（tools/e2e_devkit.py）

devkit `PDMScorer.score_proposals` 官方入口 × 同 states × 6 扰动
× 40 真场景 = 240 例：**全部一致**。判据：子分为 {0,0.5,1} 离散值
逐值相等，progress 连续子分 round-6 容差（|Δ|<5e-7）；对拍行若
devkit 侧异常则跳过并单独打印（不入分母）——40 场景轮的 240 例
全部完成比对，无跳过。

e2e 的历史战绩本身就是发现工具：首轮（12 场景 × 6 模式）64/72，
暴露三个根因（§4.3）；修复后扩至 40 场景，240/240。

### 4.3 e2e 三根因（修复前 8 例翻转）

背景：devkit 的 agent 未来表示在两条路径下约定不同——closed-loop
仿真接口（`update()`，观测时钟 res=2 即 5Hz 量化、含 t=0 接触集
预置）与日志重演的打分路径（`update_detections_tracks`，res=1
逐帧几何、消耗种子清空）——我们误按前者的约定实现：

1. **agent 未来表示**：打分路径的观测是 2Hz GT 插值 10Hz 的逐帧
   几何；旧消费侧却是帧0+vel0 匀速外推 + 5Hz 量化时钟（closed-loop
   `update()`/res=2 约定），且旧导出缺 t=0 帧（metric cache 的
   `future_tracked_objects` 字段不含首帧）；
2. **S_init 评测路径为空**：打分路径（`update_detections_tracks`）
   显式重置 `_collided_track_ids`；t=0 预置集是 closed-loop
   `update()` 的语义；
3. **ego 速度 fd 方向内部不一致**：`states_from_poses` 前向 vs
   NC/TTC gate 后向——stopped 判定与 devkit 读的 state 场劈叉；
   统一前向差分单源。

### 4.4 收官评审（三路：多模型融合评审 + 独立单模型评审 + 源码终审）

评审通道的独立发现称"票"。融合评审（多模型分头审查再合并）
给出 14 组发现（3 high），独立单模型评审、源码逐行终审复核后
全部处置：

**high（已修）**：
- **G1 NC 定责链序**：`front_hit` 未被 `¬behind` 门控——devkit
  `get_collision_type` 是 elif 链，behind(ACTIVE_REAR，无责短路) 先于
  前杠判定；长车深重叠侧刮（中心>150° 且车体前伸触前杠）被误判有责。
  测试参照与实现曾共享同一公式（镜像盲区），已改为 devkit 本体锚；
- **G2 DDC 滑窗**：实现 `c[t]-c[t-10]`（10 帧）vs devkit `[t-10,t]`
  含两端 **11 帧**——阈值边缘档位翻转；
- **G7 TLC 逐帧红灯**：devkit 红灯集合逐帧构建（逐 idx 调
  `_get_traffic_light_geometries`、2Hz 状态插值），旧 t=0 快照全程
  静态复用 = 未声明的乘性项偏差（与根因 1 同类：closed-loop 误读）。

**minor（已修）**：G4 边界测试空转、G5 文档旧约定残留与分层写反、
G6 DRIV 枚举（16=PUDO 缺 5）逐名对齐、G8 前杠 slab 退化哨兵（平行
穿盒段恒判不相交）、G11 AGENT_TYPE_IDS 补 EGO(7)（0.0/0.5 分层）、
G14 死代码与陈旧契约文档。其余三组的处置：**G3**（NC 参照镜像）
并入 G1 一并修——测试参照升级为 devkit 本体锚（§4.1）；**G9**
（阈值比较留在 fp64 重判的保守域外）→ 定性为已声明偏差
（§6 第 4 条）；**G10**（e2e 判据表述过强）→ 判据表述收敛重写
（§4.2）。至此 14/14 有账。**已声明偏差（G12/G13 补全）**见 §6。

两个模型评审通道独立会聚到同样的三个 high，源码终审逐行复核
确认（三路互证）；评审修复后 30 测试 + e2e 240/240 复核通过
（v3 npz 重导）。

---

## 5. 性能

### 5.1 账面（B=256/N=8/T=41，真实候选分布，GPU 1）

| 阶段 | 全链耗时 | 说明 |
|------|---------|------|
| 初版（子项各自成链） | 295 ms | TLC 逐面循环曾 17.9s（面属单场景却对全批做几何） |
| 优化轮 1 | **54.8 ms** | triton_cl、TLC 事件空间、comfort 算子化、any-face contains |
| 正确性轮（e2e 三根因） | 83.3 ms | fp64 重判 + 逐帧张量的代价 |
| 优化轮 2 | **61.1 ms** | TTC mask 拆分 + span 预筛、NC band 输出、ml 预筛 kernel |
| 评审修复后（当前） | **99.1 ms** | TLC 逐帧语义（事件 85k、面顶点环均值 498）的 fp64 向量化代价 |

**预算 50ms 的显式结算**：当前 99.1ms = **v1 未达**。回本账：
TLC 融合 kernel（三段式并入 triton + band fp64 重判，同 NC/TTC
已验证模式）预期把 TLC 从 ~35ms 压回 ~5ms → 全链回到 ~62ms；
再补三刀（TTC 聚合入 kernel ~3ms、三处重判机制合并 ~3-4ms、
ego_area 细化若干）预期落 55-58ms；到 50ms 需再挤出 5-8ms，
路径已探明但未排期——列入 v1.1。使用侧定性：评分每步调用一次
时 62-99ms 的差异对训练吞吐的影响需在训练集成时实测评估（本报告
不替使用侧做预算仲裁）。

**当前大头**：TLC 逐帧语义（事件 85k = 面激活条目×候选数，
“环均值 498”即面顶点环平均顶点数）的 fp64 向量化三段式 ~35ms
——分块实验（256/1024/2048）已探明收益结构性受限：(K,V) 布尔/
浮点张量（K=事件数、V=顶点环长）在 ~60 次逐元素过里重复访存。
回本路径除融合 kernel 外还有 V 分桶（按环长分组处理，消除 padding
浪费 1.7×）。NC/TTC/ego_area 的细化路径见 docs/benchmarks.md。

### 5.2 工程教训（性能类）

- 算法级病态与正确性无关：TLC 17.9s 活到 bench 才暴露——正确性
  测试与性能验收缺一不可；
- 融合 kernel 的 fallback 粒度必须与精度护栏粒度一致（逐对 vs
  逐帧——triton_ml 曾因 12.2% 帧级回落 + 寄存器压力反慢）；
- 预筛的保守域必须覆盖"参考点到几何最远点"（span 曾漏 1.461
  后轴距，剪掉贴边车道）；
- 平移后的量必须参与投影轴运算（TTC gap 曾误用未平移中心，
  si>0（future step 序号 1..3 的投影事件）全零）。

---

## 6. 已声明偏差与遗留风险

1. **comfort proposal 状态场约定**：perfect-tracking 位姿前向差分派生
   （v/a/ω/α）vs devkit 消费 PDMSimulator bicycle 模型场——输入
   约定差，逐指标计算本体逐位忠实；
2. **comfort 无历史路径**：devkit `human_past_trajectory=None` 时免检
   置 1.0，本库仍评 proposal 段；
3. **LogReplay t=0 接触 agent 剔除**：真实评测配置在打分前移除初始帧
   与 ego 重叠的 agent；本库消费原始记录（e2e 两侧同此口径）；
4. **阈值比较 fp32**：定责角/速度门在 1e-7 边界带内的翻转概率
   （fp64 重判只覆盖接触判定）；
5. e2e 判据 round-6（见 §4.2 准确表述）。

遗留：TLC 融合 kernel（性能）、`triton_tlc`/`_tlc_hit_torch` 退役清理、
devkit PDMScorer 在真实评测配置（LogReplay 过滤）下的补拍、EPDMS v2。

---

## 7. 时间线（根因与评审发现）

| # | 类别 | 发现 | 定位方式 | 影响面 |
|---|------|------|---------|--------|
| 1 | 性能 | TLC 逐面循环对全批做几何 | bench | TLC 单项 17.9s→90ms |
| 2 | 环境 | GPU 0 病卡（cuInit 999） | bisect_pdm 隔离 | 固定 GPU 1 |
| 3 | 正确性根因 | agent 外推 vs 逐帧（e2e） | 输入/中间量/判定三联对照 | 乘性/加权项 8 例翻转 |
| 4 | 正确性根因 | S_init 两路径语义 | devkit 源码核对 | NC/TTC 消耗链 |
| 5 | 正确性根因 | fd 方向内部不一致 | e2e 输入同语义空间审查 | stopped 判定劈叉 |
| 6 | 重写回归 | TTC gap 未平移中心 | parity 测试拦下 | si>0 全零掩码 |
| 7 | 重写回归 | span 预筛漏 1.461 | parity 测试拦下 | 贴边车道被剪 |
| 8 | 评审发现 | G1 定责链序 | 两模型评审 3 票会聚 | 长车深重叠误判有责 |
| 9 | 评审发现 | G2 滑窗 10 vs 11 帧 | 评审单票 + 源码终审 | DDC 阈值边缘翻转 |
| 10 | 评审发现 | G7 TLC t=0 快照 | 评审单票 + 源码终审 | 变灯+压面双向失真 |

模式：**"照抄不修正"的前提是读对了源**——三个 closed-loop 误读
（res=2、update()、TL 快照）同源；**同名语义多处实现=劈叉温床**；
**镜像参照测不出链序误读**（须锚函数本体）。

---

## 8. 复现

```bash
cd private/gpu-plan-scorer
# 单元测试（strict：triton 回退即失败）
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:../../cache/sources/navsim:\
../../cache/sources/nuplan-devkit uv run pytest tests/ -q
# e2e 对拍（240 例）
uv run python tools/e2e_devkit.py 40
# 性能（真实候选分布）
uv run python tools/bench_navsim.py 256
```

数据前提：`/mnt/data/navsim/exp/metric_cache` + v3 npz
（`tools/extract_navsim_cache.py` 重导）。
