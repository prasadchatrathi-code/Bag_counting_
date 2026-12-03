# Run commands

Every command to run this project, copied from `mise.toml` and the scripts.
Run from the repository root. Replace the sample paths below.

```bash
VIDEO="/path/to/video.mp4"
OUT="/path/to/output"
YOLO_PT="seg_model/best.pt"                          # YOLO11-seg checkpoint
RF_SEG="seg_model/checkpoint_best_total.pth"          # RF-DETR segmentation checkpoint
RF_DET="seg_model/rfdetr_detect_best.pth"             # RF-DETR detection checkpoint
YOLO_DET="models/pt_files/bag_counting_v11_v1.pt"     # YOLO11 detection checkpoint
ONNX="exports/yolo11n/bag_counting_v11_v1.onnx"
CONFIG="configs/config_strict.json"
```

Use `mise run <task> -- <args>`; `--` separates mise options from script args.
Show help for any task with `mise run <task> -- --help`.

## Setup and checks

```bash
mise install
mise run install
mise run verify
mise run verify -- --smoke
mise run check
mise run test
```

## ROI: truck/dock zones and count line

```bash
# Standalone interactive picker (writes normalized zones JSON)
mise run seg-zones -- --source "$VIDEO" --out configs/zones.json --frame 0
mise run seg-zones -- --source "$VIDEO" --out configs/zones.json --frame 9600
mise run seg-zones -- --source "$VIDEO" --out configs/zones.json --force

# Same picker without the mise task
mise exec -- python -m bagcount.zone_select \
  --source "$VIDEO" --out configs/zones.json --frame 0
```

## Count bags (box detector: YOLO `.pt` or ONNX)

```bash
# Basic
mise run count -- "$VIDEO" --weights "$YOLO_DET" \
  --backend yolo --out "$OUT" --conf 0.50 --device cpu --video

# ONNX backend
mise run count -- "$VIDEO" --weights "$ONNX" \
  --backend onnx --out "$OUT" --conf 0.70 --device cpu --video

# Time window with start and absolute end
mise run count -- "$VIDEO" --weights "$YOLO_DET" \
  --backend yolo --out "$OUT" \
  --start 16m --end 33m --conf 0.50 --device cpu --video

# Time window with duration instead of end
mise run count -- "$VIDEO" --weights "$YOLO_DET" \
  --backend yolo --out "$OUT" \
  --start 16m --duration 17m --conf 0.50 --device cpu --video

# Pick truck/dock zones and count line before counting
mise run count -- "$VIDEO" --weights "$YOLO_DET" \
  --backend yolo --out "$OUT" --select-coordinates \
  --conf 0.40 --device cpu --video

# Reuse saved zones
mise run count -- "$VIDEO" --weights "$YOLO_DET" --backend yolo \
  --config configs/zones.json --out "$OUT" --device cpu --video

# Explicit count line (normalized x1,y1,x2,y2)
mise run count -- "$VIDEO" --weights "$YOLO_DET" --backend yolo \
  --line 0.80,0.68,0.30,0.68 --out "$OUT" --device cpu --video

# Confidence sweep (one numbered run per threshold)
mise run count -- "$VIDEO" --weights "$YOLO_DET" --backend yolo \
  --conf-series 0.25 0.35 0.50 0.65 --out "$OUT" --device cpu

# Debug log
mise run count -- "$VIDEO" --weights "$YOLO_DET" --backend yolo \
  --out "$OUT" --device cpu --video --debug

# Images directory instead of video (no tracking or counts)
mise run count -- path/to/images --images --weights "$ONNX" \
  --backend onnx --out "$OUT" --conf 0.70 --device cpu
```

## Count bags (segmentation / RF-DETR)

```bash
# YOLO11-seg checkpoint
mise run count-seg -- "$VIDEO" --weights "$YOLO_PT" \
  --out "$OUT" --start 16m --end 33m --conf 0.60 --device cpu --video

# RF-DETR segmentation checkpoint (auto-detected from .pth)
mise run count-seg -- "$VIDEO" --weights "$RF_SEG" \
  --config "$CONFIG" --out "$OUT" \
  --start 16m --end 33m --conf 0.40 --device cpu --video

# RF-DETR detection checkpoint (box extents, no masks)
mise run count-seg -- "$VIDEO" --weights "$RF_DET" \
  --config "$CONFIG" --out "$OUT" \
  --start 16m --end 33m --conf 0.50 --device cpu --video

# Force the backend (auto | yolo | rfdetr)
mise run count-seg -- "$VIDEO" --weights "$RF_SEG" --backend rfdetr \
  --out "$OUT" --device cpu --video

# Pick ROI inline, then reuse the saved selected_zones.json
mise run count-seg -- "$VIDEO" --weights "$YOLO_PT" \
  --out "$OUT" --select-coordinates \
  --start 16m --end 33m --conf 0.60 --device cpu --video
mise run count-seg -- "$VIDEO" --weights "$YOLO_PT" \
  --config "$OUT/run_001/selected_zones.json" --out "$OUT" --device cpu --video

# Use zones picked with the standalone picker
mise run count-seg -- "$VIDEO" --weights "$RF_SEG" \
  --config configs/zones.json --out "$OUT" --device cpu --video

# Tune the destination confirmation, motion guard, and tracking-tail length
mise run count-seg -- "$VIDEO" --weights "$RF_SEG" \
  --config configs/zones.json --out "$OUT" --start 960 --duration 60 \
  --confirm-frames 5 --min-cross-travel 0.02 --tail-frames 30 \
  --device cpu --video
```

Counting uses the **local tracker id only** (no global-ID stitching). An event
needs a finite count-line crossing, entry into the destination zone, 5
consecutive frames there (`--confirm-frames`), and `--min-cross-travel` movement
after the crossing. `--video` draws a colour-coded tracking tail behind each
live id; `events.csv` has only `track_id`, not `global_id`.

## Plain inference (no zones, tracking or counting)

```bash
# YOLO11 detection checkpoint
mise run yolo-infer -- "$VIDEO" --weights "$YOLO_DET" \
  --out-root "$OUT" --start 16m --end 33m --conf 0.35 --device cpu

# YOLO11-seg checkpoint: mask PNGs + annotated video
mise run yolo-infer -- "$VIDEO" --weights "$YOLO_PT" \
  --out-root "$OUT" --start 16m --end 33m --conf 0.60 --device cpu --imgsz 640

# Skip mask PNGs or the annotated video
mise run yolo-infer -- "$VIDEO" --weights "$YOLO_PT" --no-masks
mise run yolo-infer -- "$VIDEO" --weights "$YOLO_PT" --no-video

# RF-DETR segmentation checkpoint: mask PNGs + annotated video
mise run rfdetr-infer -- "$VIDEO" --weights "$RF_SEG" \
  --out-root "$OUT" --start 16m --end 33m --conf 0.40 --device cpu

# RF-DETR detection checkpoint: no mask PNGs
mise run rfdetr-infer -- "$VIDEO" --weights "$RF_DET" \
  --out-root "$OUT" --start 16m --end 33m --conf 0.50 --device cpu

# RF-DETR seg without mask PNGs, with a fixed run name
mise run rfdetr-infer -- "$VIDEO" --weights "$RF_SEG" \
  --out-root "$OUT" --name my_run --no-masks

# Limit frames, override FPS, use a GPU
mise run rfdetr-infer -- "$VIDEO" --weights "$RF_SEG" \
  --start 16m --max-frames 100 --fps 20 --device cuda
```

## Data preparation and YOLO training

```bash
mise run data -- --help
mise run data-prepare -- --help
mise run data-review -- --help
mise run data-split -- --help
mise run data-augment -- --help
mise run data-train -- --help

# Prepare a dataset from video/images/ZIP
mise run data-prepare -- "$VIDEO" --root datasets/workflow \
  --fps 1 --confidence 0.30 --device cpu

# Sample every 30th frame, several sources
mise run data-prepare -- video_a.mp4 photo.jpg dataset.zip \
  --root datasets/bags --interval 30 --device cpu

# Small smoke sample and a time window
mise run data-prepare -- "$VIDEO" --root datasets/smoke \
  --max-samples 20 --start 120 --duration 300

# Review statistics and render contact sheets
mise run data-review -- --root datasets/workflow \
  --preview out/review/bags.jpg --limit 60 --per-sheet 9

# Split into train and validation
mise run data-split -- --root datasets/workflow \
  --train-ratio 0.8 --val-ratio 0.2 --seed 42

# Augment only the training split
mise run data-augment -- --root datasets/workflow \
  --config configs/augmentations.json \
  --preview out/review/augmentation.jpg

# Train YOLO11
mise run data-train -- --root datasets/workflow \
  --variant nano --epochs 40 --resolution 640 --batch 4 \
  --lr 0.002 --device cpu --name bags_workflow

# Train with an explicit data.yaml
mise run data-train -- --data datasets/workflow/dataset/data.yaml \
  --variant small --epochs 100 --device cuda --name bags_v2

# Combined entry point
mise run data -- prepare "$VIDEO" --root datasets/workflow --fps 1
```

## Evaluate counts and make review sheets

```bash
# Compare events.csv with ground truth
mise run eval -- out/bags_run/events.csv data/truth/clip.csv --tolerance 5
mise run eval -- out/bags_run/events.csv data/truth/clip.csv --window 960 1020

# Score all hand-counted windows
mise run eval-all -- runs/detect/bags_workflow/weights/best.pt bags_workflow

# Manual-count contact sheets
mise run sheets -- "$VIDEO" out/sheets --start 0 --duration 180 \
  --fps 2 --cols 6 --rows 4
mise run sheets -- "$VIDEO" out/sheets --crop 0.22 0.80
```

## Export and serve

```bash
# Export YOLO11 to ONNX
mise run export -- --weights runs/detect/bags_workflow/weights/best.pt \
  --out exports/yolo11n --resolution 640 --device cpu

# Demo / operator web UI
mise run serve
mise run serve -- --host 0.0.0.0 --port 8008
```

## Clip utility

```bash
mise run clip -- 60 30 sample --fps 8 --width 1280 \
  --source "$VIDEO"
```

## Standalone scripts

```bash
# YOLO counter without the mise task
mise exec -- python inference/run_yolo_count.py "$VIDEO" \
  --weights "$YOLO_PT" --out out/yolo_run \
  --conf 0.65 --start 16m --end 33m --device cpu --video

# Segmentation counter
mise exec -- python -m inference.count_seg "$VIDEO" --weights "$RF_SEG" \
  --out out/seg --device cpu --video

# Plain YOLO inference / RF-DETR inference
mise exec -- python inference/run_yolo_inference.py "$VIDEO" \
  --weights "$YOLO_PT" --start 16m --end 33m --conf 0.60
mise exec -- python inference/run_rfdetr_inference.py "$VIDEO" \
  --weights "$RF_SEG" --start 16m --end 33m --conf 0.40

# ROI picker
mise exec -- python -m bagcount.zone_select \
  --source "$VIDEO" --out configs/zones.json --frame 0
```

## Legacy labeling and training tools

```bash
mise run label -- "$VIDEO" datasets/bags --every 20 --device cpu
mise run propagate -- "$VIDEO" datasets/bags --weights "$YOLO_DET"
mise run merge -- datasets/bags_v5 --src datasets/bags_v3
mise run review -- datasets/bags train out/review --per-sheet 12
mise run review-all -- datasets/bags out/review --per-sheet 12
mise run check-labels -- datasets/bags_full train
mise run check-balance -- datasets/bags_full --class bag
mise run train -- --data datasets/bags/data.yaml --variant nano --epochs 40 --device cpu
```

## Google Colab standalone counter

```python
%pip install -q ultralytics
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!python /content/colab_yolo_count.py \
  --source "/content/drive/MyDrive/input.mp4" \
  --weights "/content/drive/MyDrive/best.pt" \
  --out "/content/drive/MyDrive/bags_yolo_colab" \
  --conf 0.30 --imgsz 640 --device 0 \
  --start 5280 --end 5368
```
