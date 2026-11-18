#!/usr/bin/env bash
# Cache all WAM features and targets for the NAVSIM trainval split.
# Override DATA_ROOT, DEPTH_ROOT, CACHE_ROOT, or WAM_CACHE_WORKERS when needed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${WAM_DATA_ROOT:-}" ]]; then
  DATA_ROOT="$WAM_DATA_ROOT"
elif [[ -d "${OPENSCENE_DATA_ROOT:-${REPO_ROOT}/dataset}/navsim_logs/trainval" && -d "${OPENSCENE_DATA_ROOT:-${REPO_ROOT}/dataset}/sensor_blobs/trainval" ]]; then
  DATA_ROOT="${OPENSCENE_DATA_ROOT:-${REPO_ROOT}/dataset}"
else
  DATA_ROOT="/mnt/sda1/datasets/navsim"
fi
DEPTH_ROOT="${WAM_DEPTH_ROOT:-${DATA_ROOT}/depth_labels_da3}"
CACHE_ROOT="${WAM_CACHE_ROOT:-/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_navtrain}"
LOG_ROOT="${WAM_CACHE_LOG_ROOT:-/mnt/ssd/nuscenes/liyucheng/wam/wam_cache_logs}"
WORKERS="${WAM_CACHE_WORKERS:-8}"

for path in \
  "${DATA_ROOT}/navsim_logs/trainval" \
  "${DATA_ROOT}/sensor_blobs/trainval" \
  "${DEPTH_ROOT}/navtrain"; do
  if [[ ! -d "${path}" ]]; then
    echo "Required data directory not found: ${path}" >&2
    echo "Set OPENSCENE_DATA_ROOT or WAM_DEPTH_ROOT to its real location and retry." >&2
    exit 1
  fi
done

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NAVSIM_DEVKIT_ROOT="${REPO_ROOT}"
export NAVSIM_EXP_ROOT="${WAM_EXP_ROOT:-${REPO_ROOT}/exp}"
export OPENSCENE_DATA_ROOT="${DATA_ROOT}"

mkdir -p "${CACHE_ROOT}" "${LOG_ROOT}"

python navsim/planning/script/run_dataset_caching.py \
  agent=wam \
  agent.stage=world \
  +agent.build_model=false \
  agent.depth_root="${DEPTH_ROOT}" \
  agent.depth_split=navtrain \
  train_test_split=navtrain \
  navsim_log_path="${DATA_ROOT}/navsim_logs/trainval" \
  sensor_blobs_path="${DATA_ROOT}/sensor_blobs/trainval" \
  cache_path="${CACHE_ROOT}" \
  force_cache_computation=false \
  worker=single_machine_thread_pool \
  worker.max_workers="${WORKERS}" \
  output_dir="${LOG_ROOT}"

feature_count="$(find "${CACHE_ROOT}" -type f -name wam_feature.gz | wc -l)"
target_count="$(find "${CACHE_ROOT}" -type f -name wam_target.gz | wc -l)"
echo "WAM cache complete: ${CACHE_ROOT}"
echo "wam_feature.gz: ${feature_count}"
echo "wam_target.gz:  ${target_count}"

if [[ "${feature_count}" != "${target_count}" ]]; then
  echo "Warning: feature/target cache counts differ." >&2
  exit 1
fi
