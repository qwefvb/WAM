#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Evaluate WAM trajectory output on NAVSIM navtest with GPU inference.

Usage:
  scripts/evaluation/run_wam_pdm_score_navtest.sh [Hydra overrides ...]

Environment overrides:
  CHECKPOINT             WAM joint checkpoint (defaults to exp/wam/.../last.ckpt)
  CUDA_VISIBLE_DEVICES   GPU IDs, e.g. 0 or 0,1
  NUM_GPUS               Number of GPUs used by Lightning (defaults to visible GPU count)
  BATCH_SIZE             Per-GPU inference batch size (default: 2)
  NUM_WORKERS            DataLoader workers per process (default: 4)
  PRECISION              Lightning precision (default: 16-mixed)
  DEPTH_ROOT             WAM depth-label root (default: dataset/depth_labels_da3)
  EXP_ROOT               Evaluation/experiment root (default: this project's exp)
  EXPERIMENT              Output experiment name (default: wam_navtest)

Examples:
  scripts/evaluation/run_wam_pdm_score_navtest.sh
  CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=1 \
    scripts/evaluation/run_wam_pdm_score_navtest.sh

The script evaluates the trajectory selected by WAM's learned scorer. It keeps
agent.gpu_pdm_enabled=false so the evaluator does not replace WAM's trajectory
with an online PDMS-selected candidate.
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
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$PROJECT_ROOT}"
export NAVSIM_EXP_ROOT="${EXP_ROOT:-$PROJECT_ROOT/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$PROJECT_ROOT/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export SUBSCORE_PATH="${SUBSCORE_PATH:-$NAVSIM_EXP_ROOT}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/drivor-matplotlib}"
mkdir -p "$MPLCONFIGDIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
GPU_COUNT="$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")"
NUM_GPUS="${NUM_GPUS:-$GPU_COUNT}"
BATCH_SIZE="${BATCH_SIZE:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PRECISION="${PRECISION:-16-mixed}"
DEPTH_ROOT="${DEPTH_ROOT:-$PROJECT_ROOT/dataset/depth_labels_da3}"
EXPERIMENT="${EXPERIMENT:-wam_navtest}"
CHECKPOINT="${CHECKPOINT:-$NAVSIM_EXP_ROOT/wam/wam_stage2_joint/lightning_logs/version_3/checkpoints/last.ckpt}"

if [[ ! -f "$CHECKPOINT" ]]; then
    echo "WAM checkpoint does not exist: $CHECKPOINT" >&2
    echo "Set CHECKPOINT=/path/to/wam_stage2.ckpt and retry." >&2
    exit 1
fi
if [[ ! -d "$OPENSCENE_DATA_ROOT/navsim_logs/test" ]]; then
    echo "Missing navtest log data: $OPENSCENE_DATA_ROOT/navsim_logs/test" >&2
    exit 1
fi
if [[ ! -d "$OPENSCENE_DATA_ROOT/sensor_blobs/test" ]]; then
    echo "Missing navtest sensor data: $OPENSCENE_DATA_ROOT/sensor_blobs/test" >&2
    exit 1
fi
if [[ ! -d "$DEPTH_ROOT/navtest" ]]; then
    echo "Missing WAM navtest depth labels: $DEPTH_ROOT/navtest" >&2
    exit 1
fi
if [[ ! -f "$NAVSIM_EXP_ROOT/metric_cache/metadata/metric_cache_metadata_node_0.csv" ]]; then
    echo "Missing PDMS metric cache metadata: $NAVSIM_EXP_ROOT/metric_cache/metadata/metric_cache_metadata_node_0.csv" >&2
    exit 1
fi

if (( NUM_GPUS > 1 )); then
    STRATEGY="${STRATEGY:-ddp}"
else
    STRATEGY="${STRATEGY:-auto}"
fi

echo "Running WAM navtest PDMS evaluation"
echo "  checkpoint: $CHECKPOINT"
echo "  GPUs:       $CUDA_VISIBLE_DEVICES (num=$NUM_GPUS)"
echo "  batch size: $BATCH_SIZE per GPU"
echo "  precision:  $PRECISION"
echo "  depth root: $DEPTH_ROOT"

args=(
    train_test_split=navtest
    # Navtest evaluation does not need the large synthetic training token list.
    train_test_split_synthetic/scene_filter=all_scenes
    agent=wam
    agent.stage=joint
    agent.checkpoint_path="$CHECKPOINT"
    agent.depth_root="$DEPTH_ROOT"
    agent.depth_split=navtest
    agent.gpu_pdm_enabled=false
    agent.gpu_pdm_context_root=null
    experiment_name="$EXPERIMENT"
    dataloader.params.batch_size="$BATCH_SIZE"
    dataloader.params.num_workers="$NUM_WORKERS"
    trainer.params.precision="$PRECISION"
    trainer.params.strategy="$STRATEGY"
    +trainer.params.devices="$NUM_GPUS"
)

exec python "$PROJECT_ROOT/navsim/planning/script/run_pdm_score_multi_gpu.py" "${args[@]}" "$@"
