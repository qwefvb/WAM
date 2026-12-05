#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVALUATOR="$PROJECT_ROOT/scripts/evaluation/run_wam_pdm_score_navtest.sh"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_ROOT/exp/wam/wam_stage2_joint/lightning_logs/version_6/checkpoints}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-wam_stage2_joint_v6_navtest}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Evaluate every .ckpt in the version_6 checkpoint directory on navtest,
sequentially from newest to oldest: last.ckpt, then epochs in descending order.

Usage: scripts/evaluation/run_wam_pdm_score_navtest_all.sh [Hydra overrides ...]

Environment overrides:
  CHECKPOINT_DIR     Directory containing checkpoints
  EXPERIMENT_PREFIX  Prefix for each checkpoint's separate experiment name
  CUDA_VISIBLE_DEVICES, NUM_GPUS, BATCH_SIZE, NUM_WORKERS, PRECISION,
  EXP_ROOT and other settings are passed to the evaluator.

Activate the drivoR conda environment before running. Evaluation stops on the
first failure. See run_wam_pdm_score_navtest.sh --help for more options.
EOF
    exit 0
fi

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Checkpoint directory does not exist: $CHECKPOINT_DIR" >&2
    exit 1
fi

# These overrides would defeat the per-checkpoint selection or result isolation.
for arg in "$@"; do
    case "$arg" in
        agent.checkpoint_path=*|experiment_name=*|output_dir=*)
            echo "Do not override $arg when evaluating multiple checkpoints." >&2
            exit 1
            ;;
    esac
done

# Reverse natural filename order puts last.ckpt first, then descending epochs.
mapfile -d '' checkpoints < <(find "$CHECKPOINT_DIR" -maxdepth 1 -type f -name '*.ckpt' -print0 | sort -zrV)
if (( ${#checkpoints[@]} == 0 )); then
    echo "No .ckpt files found in: $CHECKPOINT_DIR" >&2
    exit 1
fi

for checkpoint in "${checkpoints[@]}"; do
    name="$(basename "$checkpoint" .ckpt)"
    echo "Evaluating $checkpoint (${#checkpoints[@]} checkpoints total)"
    CHECKPOINT="$checkpoint" EXPERIMENT="${EXPERIMENT_PREFIX}_${name}" \
        bash "$EVALUATOR" "$@"
done

echo "Finished evaluating ${#checkpoints[@]} checkpoints."
