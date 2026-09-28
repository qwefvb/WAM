#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ "${CONDA_DEFAULT_ENV:-}" != "drivoR" ]]; then
    echo "Activate the project environment first: conda activate drivoR" >&2
    exit 1
fi

# Prefer conda's C++ runtime over older system/CUDA copies.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NAVSIM_DEVKIT_ROOT="$PROJECT_ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PROJECT_ROOT/exp}"
mkdir -p "$NAVSIM_EXP_ROOT"

if [[ -z "${OPENSCENE_DATA_ROOT:-}" || ! -d "$OPENSCENE_DATA_ROOT/navsim_logs/trainval" ]]; then
    echo "OPENSCENE_DATA_ROOT/navsim_logs/trainval is missing; check the dataset setup." >&2
    exit 1
fi

export HYDRA_FULL_ERROR=1
exec python navsim/planning/script/run_train_metric_caching.py "$@"
