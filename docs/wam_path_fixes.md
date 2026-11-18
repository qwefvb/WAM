# WAM 路径修正记录

## 已修正

- `scripts/training/run_wam_training.sh`：已定位到本机 SSD 上的 WAM 缓存和 GPU PDMS NPZ，因此默认值改为实际存在的 SSD 路径；实验输出、stage 1 checkpoint 默认留在项目 `exp` 下。可分别用 `CACHE_PATH`、`NPZ_CONTEXT_ROOT`、`WAM_EXP_ROOT` 和 `WORLD_CHECKPOINT` 覆盖。
- `navsim/planning/script/config/training/wam_training.yaml`：默认训练缓存设为本机已有的 `/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_navtrain`，也可通过 `WAM_CACHE_ROOT` 覆盖。
- `scripts/cache_wam_navtrain.sh`：仓库根目录由脚本位置计算；默认使用实际数据目录 `/mnt/sda1/datasets/navsim`，WAM cache 与缓存日志默认使用 SSD 上现有位置。原有环境变量覆盖方式保留。
- `scripts/training/start_wam_training_scheduled.sh`：项目根目录由脚本位置计算，Conda 根目录由 `CONDA_ROOT` 或当前 `CONDA_PREFIX` 提供，不再假定旧机器的 Conda 安装位置。
- `tools/profile_wam_step.py`：默认 cache、metric cache、深度标签及 checkpoint 均改为项目相对路径。
- `scripts/preprocess_navsim_depth_da3.py`：DA3 模型位置可由 `DA3_MODEL_PATH` 指定；默认使用模型名称，不再引用旧机器的绝对路径。

## 当前数据与模型状态

- 项目中 `exp/wam/wam_stage1_world/lightning_logs/version_0/checkpoints/last.ckpt` 存在，可作为 joint 阶段的默认 world checkpoint。
- NAVSIM 数据位于 `/mnt/sda1/datasets/navsim`，包含 `navsim_logs/trainval`、`sensor_blobs/trainval` 和 `maps`。仓库原 `dataset` 链接指向不存在的 `/mnt/hdd/dataset/navsim`，现已改为正确位置。
- WAM cache 位于 `/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_navtrain`；已确认存在 `wam_target.gz`。GPU PDMS NPZ 位于 `/mnt/ssd/nuscenes/liyucheng/wam/train_metric_cache_npz`，文件数超过 100,000。
- 旧机器路径下的 `depth_labels_da3` 不存在于当前 NAVSIM 数据根目录。已有缓存包含 WAM targets，可直接训练；若要重新生成或补齐 cache，则必须设置 `WAM_DEPTH_ROOT` 指向现成深度标签，或先运行 DA3 预处理生成标签。
- Conda 环境名沿用脚本现有要求 `drivoR`；定时启动脚本还需要 `CONDA_ROOT` 或有效的 `CONDA_PREFIX`。

## 运行方式

```bash
conda activate drivoR
export OPENSCENE_DATA_ROOT=/mnt/sda1/datasets/navsim
STAGE=world bash scripts/training/run_wam_training.sh
```

world 阶段完成后，可用默认 `WORLD_CHECKPOINT` 开始 joint 阶段。默认 cache 与 NPZ context 已指向 SSD 上找到的目录。若要重新运行缓存脚本，先确认 `WAM_DEPTH_ROOT` 指向有效深度标签目录。
