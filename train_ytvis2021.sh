#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: bash train_ytvis2021.sh [--continue RUN_DIR_OR_CHECKPOINT] [key=value ...]"
  echo "Environment: CUDA_VISIBLE_DEVICES, PYTHON, MASTER_PORT, LOG_DIR, RESUME_FROM"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
nproc_per_node="${#gpu_ids[@]}"
python_bin="${PYTHON:-python}"
resume_from="${RESUME_FROM:-}"
overrides=()
while (($#)); do
  case "$1" in
    --continue)
      if (($# < 2)); then
        echo "--continue requires a run directory or checkpoint." >&2
        exit 2
      fi
      resume_from="$2"
      shift 2
      ;;
    --continue=*)
      resume_from="${1#*=}"
      shift
      ;;
    *)
      overrides+=("$1")
      shift
      ;;
  esac
done
resume_args=()
if [[ -n "$resume_from" ]]; then
  if [[ ! -e "$resume_from" ]]; then
    echo "Resume path not found: $resume_from" >&2
    exit 2
  fi
  resume_args=(--continue "$resume_from")
fi

ts="$(date +"%y%m%d-%H%M%S")"
log_dir="logs/train/ytvis2021"
log_file="$log_dir/train_ytvis2021_${ts}.log"
save_dir="${LOG_DIR:-logs/dynaproto/ytvis2021/ytvis2021_${ts}}"
if [[ -d "$resume_from" ]]; then
  save_dir="$resume_from"
fi
mkdir -p "$log_dir"

nohup "$python_bin" -m dynaproto.launch \
  --master-port "${MASTER_PORT:-29505}" \
  --nproc-per-node "$nproc_per_node" \
  --log-dir "$save_dir" \
  "${resume_args[@]}" \
  configs/dynaproto/ytvis2021.yaml \
  "${overrides[@]}" \
  >> "$log_file" 2>&1 &

pid=$!
echo "Started. PID: $pid"
echo "GPUs per node: $nproc_per_node"
echo "Log file: $log_file"
echo "Run directory: $save_dir"
