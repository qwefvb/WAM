#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

# Prefer conda's C++ runtime over older system/CUDA copies.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "drivoR" ]]; then
    echo "Activate the project environment first: conda activate drivoR" >&2
    exit 1
fi

required_paths=(
    "${OPENSCENE_DATA_ROOT:?OPENSCENE_DATA_ROOT is not set}/navsim_logs/trainval"
    "${OPENSCENE_DATA_ROOT:?OPENSCENE_DATA_ROOT is not set}/sensor_blobs/trainval"
    "${NUPLAN_MAPS_ROOT:?NUPLAN_MAPS_ROOT is not set}/nuplan-maps-v1.0.json"
    "$PROJECT_ROOT/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"
)

for path in "${required_paths[@]}"; do
    if [[ ! -e "$path" ]]; then
        echo "Required training data or weights are missing: $path" >&2
        exit 1
    fi
done

export HYDRA_FULL_ERROR=1
export NAVSIM_DEVKIT_ROOT="$PROJECT_ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PROJECT_ROOT/exp}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
mkdir -p "$NAVSIM_EXP_ROOT"

if ! compgen -G "$NAVSIM_EXP_ROOT/train_metric_cache/metadata/*.csv" > /dev/null; then
    echo "NAVSIM train metric cache is missing: $NAVSIM_EXP_ROOT/train_metric_cache/metadata/*.csv" >&2
    echo "Generate it first with: python navsim/planning/script/run_train_metric_caching.py" >&2
    exit 1
fi

exec python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_full.py" \
    agent=drivoR \
    experiment_name="${EXPERIMENT:-training_drivoR_Nav1_traj_long_25epochs}" \
    train_test_split=navtrain \
    cache_path=null \
    use_cache_without_dataset=false \
    trainer.params.max_epochs="${MAX_EPOCHS:-25}" \
    dataloader.params.prefetch_factor=1 \
    dataloader.params.batch_size="${BATCH_SIZE:-4}" \
    agent.lr_args.name=AdamW \
    agent.lr_args.base_lr=0.0002 \
    agent.num_gpus="${NUM_GPUS:-4}" \
    agent.progress_bar=false \
    agent.config.refiner_ls_values=0.0 \
    agent.config.image_backbone.focus_front_cam=false \
    agent.config.one_token_per_traj=true \
    agent.config.refiner_num_heads=1 \
    agent.config.tf_d_model=256 \
    agent.config.tf_d_ffn=1024 \
    agent.config.area_pred=false \
    agent.config.agent_pred=false \
    agent.config.ref_num=4 \
    agent.loss.prev_weight=0.0 \
    agent.config.long_trajectory_additional_poses=2 \
    seed=2
