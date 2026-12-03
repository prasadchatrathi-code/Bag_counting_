#!/usr/bin/env bash
# CPU-only SAM 3 labeling. Slower, but works without a GPU.
# By default the prompts/hard negatives come from data_prep/prompt.md.
# Usage:
#   ./data_prep/run_sam3_cpu.sh INPUT [OUTPUT_FOLDER] [extra sam3_autolabel.py args...]
# Examples:
#   ./data_prep/run_sam3_cpu.sh data_prep/work/demo_frames data_prep/out_cpu --limit 2 --preview
#   ./data_prep/run_sam3_cpu.sh clips/tiny.mp4 data_prep/out_cpu --fps 1 --limit 2 --preview
#
# Optional speed switches:
#   SAM3_PROMPT="bag"             override prompt.md positives with one prompt
#   SAM3_NO_HARD_NEGATIVES=1      skip the negative prompt pass
#   SAM3_IMAGE_SIZE=320           default 392; smaller = faster, less accurate
#   SAM3_THREADS=4                default: nproc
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
  OUT="$ROOT/data_prep/out_cpu"
  shift 1
fi

export SAM3_IMAGE_SIZE="${SAM3_IMAGE_SIZE:-392}"
export SAM3_BATCH_SIZE=1
export OMP_NUM_THREADS="${SAM3_THREADS:-$(nproc)}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

EXTRA_ARGS=()
if [[ -n "${SAM3_PROMPT:-}" ]]; then
  EXTRA_ARGS+=(--prompt "$SAM3_PROMPT")
fi
if [[ "${SAM3_NO_HARD_NEGATIVES:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-hard-negatives)
fi

echo "CPU mode: image size $SAM3_IMAGE_SIZE, threads $OMP_NUM_THREADS"
echo "Prompt source: ${SAM3_PROMPT:-data_prep/prompt.md}"

exec "$ROOT/data_prep/run_sam3_local.sh" "$INPUT" "$OUT" \
  --device cpu \
  "${EXTRA_ARGS[@]}" \
  "$@"
