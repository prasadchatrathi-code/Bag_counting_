#!/usr/bin/env bash
# Run SAM 3 local labeling on either a video file or a folder of images.
# Usage:
#   ./data_prep/run_sam3_local.sh INPUT [OUTPUT_FOLDER] [extra sam3_autolabel.py args...]
# Examples:
#   ./data_prep/run_sam3_local.sh clips/tiny.mp4 data_prep/out_video --fps 1 --preview
#   ./data_prep/run_sam3_local.sh data_prep/work/demo_frames data_prep/out_frames --preview
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 INPUT [OUTPUT_FOLDER] [extra args...]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="$1"
if [[ $# -ge 2 ]]; then
  OUT="$2"
  shift 2
else
  OUT="$ROOT/data_prep/dataset"
  shift 1
fi

# Resolve relative paths against the repository root.
[[ "$INPUT" = /* ]] || INPUT="$ROOT/$INPUT"
[[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"

mkdir -p "$OUT"

if [[ ! -e "$INPUT" ]]; then
  echo "error: input does not exist: $INPUT" >&2
  exit 2
fi

if [[ -d "$INPUT" ]]; then
  echo "Input type: folder of images -> $INPUT"
else
  case "${INPUT,,}" in
    *.mp4|*.avi|*.mov|*.mkv|*.m4v|*.webm)
      echo "Input type: video -> $INPUT"
      ;;
    *)
      echo "error: file input must be a video (mp4/avi/mov/mkv/m4v/webm): $INPUT" >&2
      exit 2
      ;;
  esac
fi

PY="$ROOT/.venv/bin/python"
DEVICE="$($PY -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
if [[ "$DEVICE" == "cuda" ]]; then
  IMAGE_SIZE="${SAM3_IMAGE_SIZE:-1008}"
  BATCH_SIZE="${SAM3_BATCH_SIZE:-2}"
else
  echo "warning: no CUDA GPU detected; using CPU with reduced resolution" >&2
  IMAGE_SIZE="${SAM3_IMAGE_SIZE:-560}"
  BATCH_SIZE="${SAM3_BATCH_SIZE:-1}"
fi

echo "Output folder: $OUT"
echo "Device: $DEVICE | image size: $IMAGE_SIZE | batch size: $BATCH_SIZE"

exec "$PY" "$ROOT/data_prep/sam3_autolabel.py" "$INPUT" \
  --out "$OUT" \
  --device "$DEVICE" \
  --image-size "$IMAGE_SIZE" \
  --batch-size "$BATCH_SIZE" \
  "$@"
