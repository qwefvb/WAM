# ctx 张量规格（MetricCtx，M3 前置任务定稿）

纯函数签名 `metric(traj: (B,T,3), ctx: MetricCtx) -> scores: (B,)`
的上下文参数在此成文。凡**已实现**的数据结构（extract_*.py 产物）
本文件照录 schema；凡**未实现**的（标注 TODO-M3）只定语义，字段
构造随 M3 数据层落地。本文件是 kernel 输入契约的单一事实源；
代码内 docstring 与此处冲突时以本文件为准并修代码。

坐标语义全局约定（2026-09-08 锚点重构，commit 7feef65）：

- 自车位姿一律为**后轴**（rear axle）：位置 db `ego_pose.x,y`，
  朝向四元数 ZYX 偏航。几何中心 = 后轴沿朝向前移
  `PACIFICA_REAR_TO_CENTER = 2.588 − 1.127 = 1.461` m，由 kernel
  内部计算（map_metrics / collision_metrics 各自持有同值常数）。
- 规划器轨迹 `traj` 为**中心**位姿序列（devkit Trajectory 约定）；
  与后轴换算经同一常数。
- 速度为后轴速度（m/s，全局系分量或幅值，按字段注明）。
- 精度：全部 float64（kernel 内统一下转）；整型/布尔判定逐位相等。

## 1. 自车时序（extract_nuplan.py → data/nuplan-mini/<log>.pt）

| 字段 | 形状 | 语义 |
|---|---|---|
| `log_rear_xy` | (F_log, 2) | 后轴位置，日志帧序（lidar_pc ORDER BY timestamp） |
| `log_rear_yaw` | (F_log,) | 朝向 |
| `log_rear_v` | (F_log, 2) | 后轴速度 vx,vy（ego_pose 表） |
| `log_ts` | (F_log,) | 时间戳 μs（全局唯一、20 Hz 等间隔，P4 检查） |
| `scenes[name].frame_range` | (2,) | 场景帧区间 [s0, s1)（searchsorted 定位） |
| `scenes[name].timestamps_us` | (F,) | 场景内时间戳 |

## 2. 邻车时序（extract_neighbors.py → <log>_neighbors.pt）

CSR 变长序列，帧序与 log_ts 对齐：

| 字段 | 形状 | 语义 |
|---|---|---|
| `boxes` | (N_total, 10) | [frame_idx, cat_id, x, y, yaw, width, length, height, vx, vy]；x,y,yaw 为邻车框**中心**位姿 |
| `box_offsets` | (F_log+1,) | CSR 起止 |
| `track_ids` | (N_total,) | int64 去重键（同日志内跨帧恒定） |
| `track_tokens` | (U,) | hex 对照 |

cat_id 编码（extract_neighbors.CAT_IDS）：0=vehicle 1=bicycle
2=pedestrian（Agent，速度参与 δv 与静止判定）；3=traffic_cone
4=barrier 5=czone_sign 6=generic_object（静态对象，恒静止）。
kernel 消费稠密 (B,F,A) 布局（padding + `nb_valid` 掩码），由
数据层/M3 装配；`nb_track_id` 在 (b) 内须跨帧恒定（去重键）。

## 3. 地图（extract_maps.py → data/maps/<location>.npz）

| 字段 | 形状 | 语义 |
|---|---|---|
| `polygons/valid/bbox` | (P,V,2)/(P,V)/(P,4) | DAC 可行驶区四层外环（NaN pad 前缀连续） |
| `lane_polygons/lane_valid/lane_bbox/lane_fids` | 同上 | 普通车道面（fid = devkit id） |
| `conn_polygons/conn_valid/conn_bbox/conn_fids` | 同上 | 连接段面（缩放宽度层，devkit LaneConnector.polygon） |
| `conn_entry_lane_fid` / `conn_exit_lane_fid` | (C,) | 图邻接（fid 空间 = GPKG 主键；devkit 命名反向：exit 是入边车道） |

**警告**：只提取外环；洞数 = 0 由 extract_maps 断言强制（P1）。

## 4. 侧碰门控时间轴（已实现：src/gps/route_chain.py，0c93a7a）

`in_route: (B,F) bool`——每帧自车四角点是否处于共同或连通的
车道路径对象中（devkit `EgoLaneChangeStatistics.
timestamps_in_common_or_connected_route_objs`）。计算依赖逐帧
行程依赖缓存（route_extractor 候选集机制），不可化简为纯几何
判据；`gps.route_chain.in_route_common_or_connected` 按 devkit
算法 CPU 逐帧复刻（per-scene 顺序执行，STRtree 空间索引加速），
与 devkit gate 在两 mini 日志 63680 帧逐位一致
（tests/test_parity_route.py）。开环轨迹预知，整条轨迹事后批量
计算即可，无需在线逐帧。

## 5. 责任边界（2026-09-10 用户裁决定稿）

本系统是纯函数式指标层：**"给定自车轨迹 (B,N,T,3) → 给定分数"**，
不假设轨迹来源，也不产生轨迹。自车轨迹的生成——开环直接消费
规划器输出，或闭环经 LQR+运动学自行车推进（devkit 默认
two_stage_controller 配置）——是训练代码（环境/rollout）的职责；
邻车行为同理由 NR（non-reactive）定义锁定为日志回放，指标层
不实现反应式行为模型。因此 2026-09-10 审计提出的 G2/G3 不属
本层工作项，G1 以"轨迹预知、事后批量计算"消解。

训练循环调用成本参考：NC/DAC/OL kernel 单次 <1–15 ms
（GPU，B=32,F=40–80）；in_route 事后计算经 STRtree 后
63680 帧 ≈ 数秒 CPU，B 条 rollout 线性叠加；NC 侧 n_tracks
由调用方传入以消除 GPU→CPU 同步（§2 契约）。

## 5. 指标输出契约

- OL（ol_metrics.py）：ade/max/final (B,len(horizons),F)、
  miss_rate (B,len)、score (B,)；输入契约见其 docstring
  （per-h 输入余量、1 Hz 重合、宽度精确）。
- DAC（map_metrics.py）：布尔 (B,)；后轴输入、NaN pad。
- NC（collision_metrics.py）：counts (B,3) [vru,vehicle,object]、
  score (B,)、at_fault/collision_type/delta_v (B,F,A)；
  track_id/cat/valid 必须 (B,F,A) 显式断言。
- 打分聚合（BMK-003）：门控乘积 + 加权平均，M3 聚合层实现。
