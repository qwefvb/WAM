#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/hdd/liyucheng/DrivoR"
CONDA_ROOT="/mnt/ssd/home/liyucheng/miniconda3"
SESSION_NAME="wam-training"
LOG_DIR="$PROJECT_ROOT/logs"

mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/wam-training-scheduler.log" 2>&1
echo "[$(date --iso-8601=seconds)] scheduled launch fired"

# Remove the one-shot cron entry so it cannot repeat next year.
if command -v crontab >/dev/null 2>&1; then
    crontab -l 2>/dev/null | grep -v '# DRIVOR_WAM_TRAINING_ONCE' | crontab - || true
fi

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate drivoR

cd "$PROJECT_ROOT"
exec tmux new-session -d -s "$SESSION_NAME" \
  "cd '$PROJECT_ROOT' && exec bash -lc 'source \"$CONDA_ROOT/etc/profile.d/conda.sh\" && conda activate drivoR && exec scripts/training/run_wam_training.sh'"
