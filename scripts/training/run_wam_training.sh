#!/usr/bin/env bash
# Launch WAM stage-one or stage-two training. Configure with environment
# variables; append arbitrary Hydra overrides after the command if needed.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage: scripts/training/run_wam_training.sh [Hydra overrides ...]

Frequently adjusted environment variables (defaults in parentheses):
  STAGE                 world | joint (joint)
  FREEZE_WORLD_MODEL    Freeze the pretrained world model in joint stage (false)
  WORLD_LR_SCALE        Joint world-model LR / planning LR (0.1)
  CUDA_VISIBLE_DEVICES  GPUs visible to the run (0,1,2,3)
  NUM_GPUS              Number of visible GPUs used by DDP (4)
  BATCH_SIZE            Per-GPU batch size (2)
  ACCUMULATE_GRAD_BATCHES  Gradient accumulation steps (8)
  MAX_EPOCHS            Number of epochs (25)
  LR                    AdamW base learning rate before batch-size scaling (2e-4)
  BASE_BATCH_SIZE        Reference batch size for WAM LR scaling (64)
  NUM_WORKERS           DataLoader workers per process (16)
  PRECISION             Lightning precision setting (16-mixed)
  CACHE_PATH            WAM cache directory (/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_navtrain)
  DEPTH_ROOT            DA3 depth-label root ($PROJECT_ROOT/dataset/depth_labels_da3)
  OPENSCENE_DATA_ROOT   NAVSIM dataset root ($PROJECT_ROOT/dataset)
  WAM_EXP_ROOT          WAM experiment root ($PROJECT_ROOT/exp)
  PDMS_SCORE            Use PDMS scoring; false uses imitation score (true)
  GPU_PDM_ENABLED       Enable online PDMS in joint stage (true)
  GPU_PDM_CONTEXT_ROOT  Prepared NPZ root (recommended), or raw metric-cache root
  NPZ_CONTEXT_ROOT      Default NPZ root (/mnt/ssd/nuscenes/liyucheng/wam/train_metric_cache_npz)
  EXPERIMENT            Run name (wam_stage1_world or wam_stage2_joint)
  OUTPUT_DIR            Output/checkpoint directory (derived from EXPERIMENT)
  TRAIN_CKPT_PATH       Lightning checkpoint to resume (empty: train from scratch)
  WORLD_CHECKPOINT      World-stage checkpoint (default: $PROJECT_ROOT/exp/wam/wam_stage1_world/lightning_logs/version_0/checkpoints/last.ckpt)

Examples:
  # Stage two, four GPUs (default)
  WORLD_CHECKPOINT=/path/to/world/last.ckpt scripts/training/run_wam_training.sh

  # Change learning rate, batch size, and run name
  WORLD_CHECKPOINT=/path/to/world/last.ckpt LR=0.0002 BATCH_SIZE=2 \
    EXPERIMENT=wam_joint_bs2 scripts/training/run_wam_training.sh

  # Stage one
  STAGE=world scripts/training/run_wam_training.sh

  # Resume at the original mixed precision; depth readout/loss stay FP32.
  TRAIN_CKPT_PATH=/path/to/latest/last.ckpt PRECISION=16-mixed \
    scripts/training/run_wam_training.sh
EOF
    exit 0
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "drivoR" ]]; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "Conda was not found; initialize Conda or activate the drivoR environment first." >&2
        exit 1
    fi
    CONDA_BASE="$(conda info --base)"
    # Conda activation scripts may reference unset variables.
    set +u
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate drivoR
    set -u
fi

cd "$PROJECT_ROOT"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export HYDRA_FULL_ERROR=1
export NAVSIM_DEVKIT_ROOT="$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_EXP_ROOT="${WAM_EXP_ROOT:-$PROJECT_ROOT/exp}"
if [[ -n "${WAM_DATA_ROOT:-}" ]]; then
    OPENSCENE_DATA_ROOT="$WAM_DATA_ROOT"
elif [[ -d "${OPENSCENE_DATA_ROOT:-$PROJECT_ROOT/dataset}/navsim_logs/trainval" && -d "${OPENSCENE_DATA_ROOT:-$PROJECT_ROOT/dataset}/sensor_blobs/trainval" ]]; then
    OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$PROJECT_ROOT/dataset}"
else
    OPENSCENE_DATA_ROOT="/mnt/sda1/datasets/navsim"
fi
export OPENSCENE_DATA_ROOT
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${WAM_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

STAGE="${STAGE:-joint}"
FREEZE_WORLD_MODEL="${FREEZE_WORLD_MODEL:-false}"
WORLD_LR_SCALE="${WORLD_LR_SCALE:-0.1}"
NUM_GPUS="${NUM_GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-25}"
LR="${LR:-2e-4}"
BASE_BATCH_SIZE="${BASE_BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-16}"
PRECISION="${PRECISION:-16-mixed}"
CACHE_PATH="${CACHE_PATH:-/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_navtrain}"
DEPTH_ROOT="${DEPTH_ROOT:-$PROJECT_ROOT/dataset/depth_labels_da3}"
PDMS_SCORE="${PDMS_SCORE:-false}"
GPU_PDM_ENABLED="${GPU_PDM_ENABLED:-true}"
if [[ -z "${GPU_PDM_CONTEXT_ROOT+x}" ]]; then
  GPU_PDM_CONTEXT_ROOT="$NAVSIM_EXP_ROOT/train_metric_cache"
  NPZ_CONTEXT_ROOT="${NPZ_CONTEXT_ROOT:-/mnt/ssd/nuscenes/liyucheng/wam/train_metric_cache_npz}"
  if compgen -G "$NPZ_CONTEXT_ROOT/*.npz" > /dev/null; then
    GPU_PDM_CONTEXT_ROOT="$NPZ_CONTEXT_ROOT"
    echo "Using preprocessed GPU PDMS contexts: $GPU_PDM_CONTEXT_ROOT"
  fi
fi
WORLD_CHECKPOINT="${WORLD_CHECKPOINT:-$PROJECT_ROOT/exp/wam/wam_stage1_world/lightning_logs/version_0/checkpoints/last.ckpt}"
DEFAULT_EXPERIMENT=wam_stage1_world
if [[ "$STAGE" == "joint" ]]; then
    DEFAULT_EXPERIMENT=wam_stage2_joint
fi
EXPERIMENT="${EXPERIMENT:-$DEFAULT_EXPERIMENT}"
OUTPUT_DIR="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/wam/$EXPERIMENT}"

# Do not resume an interrupted run by default. Joint training still loads the
# stage-one world weights below via agent.world_checkpoint_path, while the
# Lightning training state starts fresh unless TRAIN_CKPT_PATH is explicitly
# provided by the caller.

if [[ "$STAGE" != "world" && "$STAGE" != "joint" ]]; then
    echo "STAGE must be 'world' or 'joint', got: $STAGE" >&2
    exit 1
fi
if [[ "$FREEZE_WORLD_MODEL" != "true" && "$FREEZE_WORLD_MODEL" != "false" ]]; then
    echo "FREEZE_WORLD_MODEL must be true or false, got: $FREEZE_WORLD_MODEL" >&2
    exit 1
fi
if [[ ! -d "$CACHE_PATH" ]]; then
    echo "WAM cache directory does not exist: $CACHE_PATH" >&2
    echo "Create it first with: bash scripts/cache_wam_navtrain.sh" >&2
    exit 1
fi
if [[ "$STAGE" == "joint" && ! -f "$WORLD_CHECKPOINT" ]]; then
    echo "World checkpoint does not exist: $WORLD_CHECKPOINT" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

args=(
    --config-name wam_training
    "agent.stage=$STAGE"
    "agent.config.pdms_score=$PDMS_SCORE"
    "agent.config.freeze_world_model_in_joint=$FREEZE_WORLD_MODEL"
    "agent.config.world_model_lr_scale=$WORLD_LR_SCALE"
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

if [[ "$STAGE" == "joint" && "$PDMS_SCORE" == "true" && "$GPU_PDM_ENABLED" == "true" ]]; then
    args+=(
        "agent.gpu_pdm_enabled=true"
        "agent.gpu_pdm_context_root=$GPU_PDM_CONTEXT_ROOT"
    )
else
    # GPU PDMS is joint-only. Explicitly clear the path for world stage and
    # for an intentionally disabled joint run, because WAMAgent also accepts
    # a non-null context path as an enable signal.
    args+=(
        "agent.gpu_pdm_enabled=false"
        "agent.gpu_pdm_context_root=null"
    )
fi

if [[ -n "${TRAIN_CKPT_PATH:-}" ]]; then
    # Quote the value for Hydra because Lightning checkpoint filenames contain
    # '=' characters, e.g. epoch-epoch=13-step-step=18620.ckpt.
    args+=("train_ckpt_path=\"$TRAIN_CKPT_PATH\"")
fi
if [[ "$STAGE" == "joint" ]]; then
    args+=("agent.world_checkpoint_path=$WORLD_CHECKPOINT")
fi

echo "Starting WAM $STAGE training: precision=$PRECISION, GPUs=$CUDA_VISIBLE_DEVICES, per-GPU batch=$BATCH_SIZE, accumulation=$ACCUMULATE_GRAD_BATCHES, base LR=$LR, freeze-world-in-joint=$FREEZE_WORLD_MODEL"
exec python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" "${args[@]}" "$@"
