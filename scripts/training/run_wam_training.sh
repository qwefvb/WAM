#!/usr/bin/env bash
# Launch WAM stage-one or stage-two training. Configure with environment
# variables; append arbitrary Hydra overrides after the command if needed.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage: scripts/training/run_wam_training.sh [Hydra overrides ...]

Frequently adjusted environment variables (defaults in parentheses):
  STAGE                 world | joint (world)
  CUDA_VISIBLE_DEVICES  GPUs visible to the run (0,1,2,3)
  NUM_GPUS              Number of visible GPUs used by DDP (4)
  BATCH_SIZE            Per-GPU batch size (4)
  ACCUMULATE_GRAD_BATCHES  Gradient accumulation steps (4)
  MAX_EPOCHS            Number of epochs (20)
  LR                    AdamW base learning rate before batch-size scaling (5e-4)
  BASE_BATCH_SIZE        Reference batch size for WAM LR scaling (64)
  NUM_WORKERS           DataLoader workers per process (16)
  PRECISION             Lightning precision setting (16-mixed)
  CACHE_PATH            WAM cache directory (/mnt/ssd/home/liyucheng/wam/wam_cache_navtrain)
  DEPTH_ROOT            DA3 depth-label root ($PROJECT_ROOT/dataset/depth_labels_da3)
  OPENSCENE_DATA_ROOT   NAVSIM dataset root ($PROJECT_ROOT/dataset)
  NAVSIM_EXP_ROOT       Experiment root (/mnt/ssd/home/liyucheng)
  EXPERIMENT            Run name (wam_stage1_world or wam_stage2_joint)
  OUTPUT_DIR            Output/checkpoint directory (derived from EXPERIMENT)
  TRAIN_CKPT_PATH       Lightning checkpoint to resume (empty: train from scratch)
  WORLD_CHECKPOINT      Required world-stage checkpoint when STAGE=joint

Examples:
  # Stage one, four GPUs (default)
  scripts/training/run_wam_training.sh

  # Change learning rate, batch size, and run name
  LR=0.0002 BATCH_SIZE=2 EXPERIMENT=wam_world_bs2 scripts/training/run_wam_training.sh

  # Stage two
  STAGE=joint WORLD_CHECKPOINT=/path/to/world/last.ckpt \
    EXPERIMENT=wam_joint scripts/training/run_wam_training.sh
EOF
    exit 0
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "drivoR" ]]; then
    echo "Activate the project environment first: conda activate drivoR" >&2
    exit 1
fi

cd "$PROJECT_ROOT"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export HYDRA_FULL_ERROR=1
export NAVSIM_DEVKIT_ROOT="$PROJECT_ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/mnt/hdd/liyucheng/DrivoR/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$PROJECT_ROOT/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

STAGE="${STAGE:-world}"
NUM_GPUS="${NUM_GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
LR="${LR:-2e-4}"
BASE_BATCH_SIZE="${BASE_BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-16}"
PRECISION="${PRECISION:-16-mixed}"
CACHE_PATH="${CACHE_PATH:-/mnt/ssd/home/liyucheng/wam/wam_cache_navtrain}"
DEPTH_ROOT="${DEPTH_ROOT:-$PROJECT_ROOT/dataset/depth_labels_da3}"
EXPERIMENT="${EXPERIMENT:-wam_stage1_${STAGE}}"
OUTPUT_DIR="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/wam/$EXPERIMENT}"

if [[ "$STAGE" != "world" && "$STAGE" != "joint" ]]; then
    echo "STAGE must be 'world' or 'joint', got: $STAGE" >&2
    exit 1
fi
if [[ ! -d "$CACHE_PATH" ]]; then
    echo "WAM cache directory does not exist: $CACHE_PATH" >&2
    echo "Create it first with: bash scripts/cache_wam_navtrain.sh" >&2
    exit 1
fi
if [[ "$STAGE" == "joint" && -z "${WORLD_CHECKPOINT:-}" ]]; then
    echo "WORLD_CHECKPOINT is required when STAGE=joint" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

args=(
    --config-name wam_training
    "agent.stage=$STAGE"
    "agent.depth_root=$DEPTH_ROOT"
    "agent.depth_split=navtrain"
    "agent.num_gpus=$NUM_GPUS"
    "agent.lr_args.name=AdamW"
    "agent.lr_args.base_lr=$LR"
    "agent.lr_args.base_batch_size=$BASE_BATCH_SIZE"
    "experiment_name=$EXPERIMENT"
    "output_dir=$OUTPUT_DIR"
    "cache_path=$CACHE_PATH"
    "trainer.params.max_epochs=$MAX_EPOCHS"
    "trainer.params.precision=$PRECISION"
    "trainer.params.accumulate_grad_batches=$ACCUMULATE_GRAD_BATCHES"
    "dataloader.params.batch_size=$BATCH_SIZE"
    "dataloader.params.num_workers=$NUM_WORKERS"
)

if [[ -n "${TRAIN_CKPT_PATH:-}" ]]; then
    args+=("train_ckpt_path=$TRAIN_CKPT_PATH")
fi
if [[ "$STAGE" == "joint" ]]; then
    args+=("agent.world_checkpoint_path=$WORLD_CHECKPOINT")
fi

echo "Starting WAM $STAGE training: GPUs=$CUDA_VISIBLE_DEVICES, per-GPU batch=$BATCH_SIZE, accumulation=$ACCUMULATE_GRAD_BATCHES, base LR=$LR"
exec python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" "${args[@]}" "$@"
