#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: bash eval_ytvis2021.sh RUN_DIR [--checkpoint CKPT_PATH] [key=value ...]"
  echo "Saved settings.yaml takes precedence over the fallback dataset config."
  echo "Environment: CUDA_VISIBLE_DEVICES, PYTHON, CKPT_PATH"
  exit 0
fi

run_dir="$1"
shift
checkpoint="${CKPT_PATH:-}"
overrides=()
while (($#)); do
  case "$1" in
    --checkpoint)
      if (($# < 2)); then
        echo "--checkpoint requires a checkpoint path." >&2
        exit 2
      fi
      checkpoint="$2"
      shift 2
      ;;
    --checkpoint=*)
      checkpoint="${1#*=}"
      shift
      ;;
    *)
      overrides+=("$1")
      shift
      ;;
  esac
done
if [[ ! -d "$run_dir" && -z "$checkpoint" ]]; then
  echo "Run directory not found: $run_dir" >&2
  exit 2
fi
if [[ -n "$checkpoint" && ! -f "$checkpoint" ]]; then
  echo "Checkpoint not found: $checkpoint" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python_bin="${PYTHON:-python}"
log_dir="logs/eval/ytvis2021"
run_name="$(basename -- "$run_dir")"
log_file="$log_dir/${run_name}_$(date +"%y%m%d-%H%M%S").log"
mkdir -p "$log_dir"
checkpoint_args=()
if [[ -n "$checkpoint" ]]; then
  checkpoint_args=(--checkpoint "$checkpoint")
fi

nohup "$python_bin" -m dynaproto.eval \
  --log-dir "$run_dir" \
  --config configs/dynaproto/ytvis2021.yaml \
  trainer.devices=1 \
  trainer.strategy=auto \
  "${checkpoint_args[@]}" \
  "${overrides[@]}" \
  >> "$log_file" 2>&1 &

pid=$!
echo "Evaluation started. PID: $pid"
echo "Log file: $log_file"
echo "Run directory: $run_dir"
