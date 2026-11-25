#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash set_prediction/train.sh MODEL_RUN_DIR [probe arguments ...]

Train a COCO property prediction probe on a frozen DynaProto model.
Defaults follow the August rerun: 15,000 steps, global batch 64, seed 123,
FP32 slot extraction without microbatches, and all objects participating in
Hungarian matching. Use 10,000 train2017 images to train the probe, another
1,000 to select its checkpoint, and all val2017 images for final evaluation.
MODEL_RUN_DIR supplies final_settings.yaml (or settings.yaml) and
checkpoints/final.ckpt. Set CHECKPOINT_PATH to select another checkpoint.
Alternatively, provide SETTINGS_PATH and CHECKPOINT_PATH without MODEL_RUN_DIR.

Environment:
  PYTHON                 Python interpreter from the active environment (default: python)
  CUDA_VISIBLE_DEVICES   GPU IDs (default: 0)
  NPROC_PER_NODE         Process count (default: number of visible GPUs)
  DATA_PATH              COCO root (default: data/COCO2017)
  SETTINGS_PATH          Pretrained model settings
  CHECKPOINT_PATH        Pretrained model checkpoint
  RUN_DIR                Probe output directory
  RUN_TAG                Probe output name prefix (default: coco_property)
  FOREGROUND=1           Run in the foreground (default: background)

Extra arguments override probe defaults, including --settings, --ckpt,
--coco_root and --out. For all probe options, run:
  python -m set_prediction.set_prediction_coco --help
USAGE
}

for argument in "$@"; do
  if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
    usage
    exit 0
  fi
done

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CALLER_DIR=$PWD
absolute_path() {
  if [[ "$1" == /* ]]; then
    printf '%s\n' "$1"
  else
    printf '%s/%s\n' "$CALLER_DIR" "$1"
  fi
}

MODEL_RUN_DIR=""
if (( $# > 0 )) && [[ "$1" != -* ]]; then
  MODEL_RUN_DIR=$(absolute_path "$1")
  shift
fi

SETTINGS_PATH="${SETTINGS_PATH:-}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/data/COCO2017}"
OUTPUT_PATH=""
PROBE_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --settings|--ckpt|--coco_root|--out)
      if (( $# < 2 )) || [[ "$2" == --* ]]; then
        echo "[error] $1 requires a path." >&2
        exit 2
      fi
      case "$1" in
        --settings) SETTINGS_PATH="$2" ;;
        --ckpt) CHECKPOINT_PATH="$2" ;;
        --coco_root) DATA_PATH="$2" ;;
        --out) OUTPUT_PATH="$2" ;;
      esac
      shift 2
      ;;
    --settings=*) SETTINGS_PATH="${1#*=}"; shift ;;
    --ckpt=*) CHECKPOINT_PATH="${1#*=}"; shift ;;
    --coco_root=*) DATA_PATH="${1#*=}"; shift ;;
    --out=*) OUTPUT_PATH="${1#*=}"; shift ;;
    *) PROBE_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$SETTINGS_PATH" && -n "$MODEL_RUN_DIR" ]]; then
  if [[ -f "$MODEL_RUN_DIR/final_settings.yaml" ]]; then
    SETTINGS_PATH="$MODEL_RUN_DIR/final_settings.yaml"
  else
    SETTINGS_PATH="$MODEL_RUN_DIR/settings.yaml"
  fi
fi
if [[ -z "$CHECKPOINT_PATH" && -n "$MODEL_RUN_DIR" ]]; then
  CHECKPOINT_PATH="$MODEL_RUN_DIR/checkpoints/final.ckpt"
fi
if [[ -z "$SETTINGS_PATH" || -z "$CHECKPOINT_PATH" ]]; then
  echo "[error] Provide MODEL_RUN_DIR or both SETTINGS_PATH and CHECKPOINT_PATH." >&2
  exit 2
fi

SETTINGS_PATH=$(absolute_path "$SETTINGS_PATH")
CHECKPOINT_PATH=$(absolute_path "$CHECKPOINT_PATH")
DATA_PATH=$(absolute_path "$DATA_PATH")
PYTHON_BIN="${PYTHON:-${PYTHON_BIN:-python}}"
if [[ "$PYTHON_BIN" == */* ]]; then
  PYTHON_BIN=$(absolute_path "$PYTHON_BIN")
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[error] Python interpreter not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$SETTINGS_PATH" ]]; then
  echo "[error] Settings not found: $SETTINGS_PATH" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT_PATH" ]]; then
  echo "[error] Checkpoint not found: $CHECKPOINT_PATH. Set CHECKPOINT_PATH explicitly if final.ckpt is unavailable." >&2
  exit 2
fi
if [[ ! -d "$DATA_PATH/annotations" ]]; then
  echo "[error] COCO annotations directory not found: $DATA_PATH/annotations" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  IFS=',' read -r -a VISIBLE_GPUS <<< "$CUDA_VISIBLE_DEVICES"
  NPROC_PER_NODE=${#VISIBLE_GPUS[@]}
fi
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
  echo "[error] NPROC_PER_NODE must be a positive integer." >&2
  exit 2
fi

RUN_TAG="${RUN_TAG:-coco_property}"
RUN_DIR=$(absolute_path "${RUN_DIR:-$PROJECT_ROOT/logs/dynaproto/set_prediction/${RUN_TAG}_$(date +%y%m%d-%H%M%S)}")
OUTPUT_PATH=$(absolute_path "${OUTPUT_PATH:-$RUN_DIR/probe_best.pth}")
LOG_FILE="$RUN_DIR/train.log"
PID_FILE="$RUN_DIR/train.pid"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_ROOT/.cache/matplotlib}"
MPLCONFIGDIR=$(absolute_path "$MPLCONFIGDIR")
mkdir -p "$RUN_DIR" "$(dirname "$OUTPUT_PATH")" "$MPLCONFIGDIR"
cd "$PROJECT_ROOT"

ARGS=(
  --settings "$SETTINGS_PATH"
  --ckpt "$CHECKPOINT_PATH"
  --coco_root "$DATA_PATH"
  --year 2017
  --image_size 518
  --seed 123
  --train_split train
  --val_split train
  --test_split val
  --train_size 10000
  --val_size 1000
  --test_size 0
  --batch_size 64
  --slot_microbatch 0
  --num_workers 4
  --probe_type mlp
  --probe_hidden 256
  --max_steps 15000
  --learning_rate 0.001
  --log_every 50
  --val_every 200
  --val_batches 0
  --test_batches 0
  --ignore_overlaps 1
  --min_area 1
  --allobj
  --cap_to_K 0
  --out "$OUTPUT_PATH"
  "${PROBE_ARGS[@]}"
)

if (( NPROC_PER_NODE > 1 )); then
  LAUNCH_CMD=(
    "$PYTHON_BIN" -m torch.distributed.run
    --standalone
    --nproc_per_node="$NPROC_PER_NODE"
    -m set_prediction.set_prediction_coco
    "${ARGS[@]}"
  )
else
  LAUNCH_CMD=("$PYTHON_BIN" -m set_prediction.set_prediction_coco "${ARGS[@]}")
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  echo "$$" >"$PID_FILE"
  echo "Property prediction running: pid=$$ gpu=$CUDA_VISIBLE_DEVICES processes=$NPROC_PER_NODE"
  echo "Log: $LOG_FILE"
  echo "Best probe: $OUTPUT_PATH"
  exec "${LAUNCH_CMD[@]}" >>"$LOG_FILE" 2>&1
fi

nohup "${LAUNCH_CMD[@]}" >"$LOG_FILE" 2>&1 &
pid=$!
echo "$pid" >"$PID_FILE"

echo "Property prediction started: pid=$pid gpu=$CUDA_VISIBLE_DEVICES processes=$NPROC_PER_NODE"
echo "Log: $LOG_FILE"
echo "Best probe: $OUTPUT_PATH"
