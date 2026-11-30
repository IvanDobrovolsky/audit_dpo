#!/usr/bin/env bash
# Run Experiment 2 training inside tmux and optionally power off the GCP VM when finished to prevent idle GPU billing.
# Usage:
#   ./run_and_stop_gcp.sh qwen3-0.6b              # runs run_all.py for that model, leaves the GCP VM running
#   AUTO_STOP=1 ./run_and_stop_gcp.sh qwen3-0.6b  # then calls sudo shutdown -h now (even on error); GCP only
set -euo pipefail

cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

finish() {
  local rc=$?
  echo "[run_and_stop] exited with code ${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a out/run_all.log
  if [[ "${AUTO_STOP:-0}" == "1" ]]; then
    echo "[run_and_stop] AUTO_STOP=1 set; powering off VM in 30s (Ctrl-C to cancel)" | tee -a out/run_all.log
    sleep 30
    sudo shutdown -h now
  fi
  exit "${rc}"
}
trap finish EXIT

mkdir -p out
.venv/bin/python -u run_all.py "$@" 2>&1 | tee -a out/run_all.log
