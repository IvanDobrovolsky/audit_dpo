#!/usr/bin/env bash
# Set up and run the training on a Vast.ai instance in a detached tmux session, logging to out/run.log.
# Usage, in the unpacked training_bundle/ on the instance:
#   ./run_and_stop_vast.sh qwen3-1.7b              # set up if needed, start the run in tmux session "train", return
#   AUTO_STOP=1 ./run_and_stop_vast.sh qwen3-1.7b  # also stop the instance when the run ends (disk is kept)
#   ./run_and_stop_vast.sh qwen3-1.7b confirmed_dpo confirmedflipped_dpo  # only the arms named (config.ARM_STAGES)
#   ./run_and_stop_vast.sh qwen3-1.7b-arena-hard  # Arena-Hard-Auto only, for SFT and every DPO method, after the
#     # published replies; it uploads nothing, so no AUTO_STOP: copy them off first
# Then: tmux attach -t train (Ctrl-b d to leave it running), or tail -f out/run.log.
# W&B: copy the key file to /etc/secrets/forge first (scp); it is written to ~/.netrc, never printed.
set -euo pipefail

cd "$(dirname "$0")"
HERE="$(pwd)"
: "${1:?name the configuration: qwen3-0.6b, qwen3-1.7b or qwen3-1.7b-arena-hard (config.py MODELS)}"
WANDB_KEY_FILE="${WANDB_KEY_FILE:-/etc/secrets/forge}"

setup() {
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  df -h / | tail -n 1
  if [[ -f /etc/secrets/hf ]]; then
    echo "[run_and_stop_vast] /etc/secrets/hf found: checkpoints will publish to Hugging Face"
  else
    echo "[run_and_stop_vast] WARNING: /etc/secrets/hf not found; DPO checkpoints will stay on local disk only"
  fi
  python3 -c 'import sys; assert sys.version_info >= (3, 12), "use an image with Python 3.12 or newer"'
  if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
  fi
  if [[ -f "${WANDB_KEY_FILE}" ]] && ! grep -qs "api.wandb.ai" ~/.netrc; then
    .venv/bin/python - "${WANDB_KEY_FILE}" <<'EOF'
import sys
from pathlib import Path
key = Path(sys.argv[1]).read_text(encoding="utf-8").strip()
netrc = Path.home() / ".netrc"
netrc.touch(mode=0o600)
netrc.chmod(0o600)  # private before the key is written, also when the file already existed
with netrc.open("a", encoding="utf-8") as f:  # keep any other machine already in ~/.netrc
    f.write(f"machine api.wandb.ai\n  login user\n  password {key}\n")
EOF
  fi
  command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
  mkdir -p out
}

finish() {
  local rc=$?
  echo "[run_and_stop_vast] exited with code ${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a out/run.log
  if [[ "${AUTO_STOP:-0}" == "1" ]]; then
    if command -v vastai >/dev/null && [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]]; then
      echo "[run_and_stop_vast] AUTO_STOP=1: stopping instance ${CONTAINER_ID} in 30 s" | tee -a out/run.log
      sleep 30
      vastai stop instance "${CONTAINER_ID}" --api-key "${CONTAINER_API_KEY}"
    else
      echo "[run_and_stop_vast] no vastai or CONTAINER_API_KEY: stop it in the Vast console" | tee -a out/run.log
    fi
  fi
  exit "${rc}"
}

if [[ -z "${TRAIN_IN_TMUX:-}" ]]; then
  if tmux has-session -t train 2>/dev/null; then
    echo "a tmux session 'train' is already running: tmux attach -t train"
    exit 1
  fi
  setup
  tmux new-session -d -s train "TRAIN_IN_TMUX=1 AUTO_STOP=${AUTO_STOP:-0} ${HERE}/run_and_stop_vast.sh $*"
  echo "started $* in tmux session 'train': tmux attach -t train, or tail -f ${HERE}/out/run.log"
  exit 0
fi

trap finish EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
.venv/bin/python -u run_all.py "$@" 2>&1 | tee -a out/run.log
