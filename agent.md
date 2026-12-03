# Change record

- Added an 11-step data preparation and RF-DETR training workflow to the existing FastAPI UI.
- Added streamed image/video/ZIP uploads, optional clip output, sequential FPS/frame-interval sampling, bag-only YOLO label generation, empty-frame filtering, and dataset previews/statistics.
- Added Albumentations configuration with YOLO bounding-box transforms, reproducible train/validation/test splitting, and train-only augmentation.
- Added RF-DETR training and held-out test precision, recall, F1, and AP50 reporting.
- Added `albumentations` and `python-multipart` dependencies and refreshed `uv.lock`.
- Python syntax compilation passed. Tests and model training were not run.
- Fixed workflow polling so it updates status without rebuilding forms and clearing selected files; added file selection feedback, upload progress, and visible upload errors. Removed duplicate dataset-stat updates.
- Removed data/training controls and APIs from the web UI, added `mise run data-*` preparation/review/split/augment/train commands, documented setup through inference in `COMMANDS.md`, and added an augmentation JSON example under `configs/`.
- Added `inference/run_yolo_inference.py` (mise task `yolo-infer`) for plain YOLO11 inference over a `--start`/`--end` or `--duration` window into an auto-created, time-labelled output folder with collision suffixes. Requires only the video and `--weights`; YOLO-seg checkpoints write colour-coded per-frame instance masks, a mask-overlaid `preview.jpg` and `annotated.mp4`, with no zones/tracker/counting.
- Added RF-DETR (detection and segmentation) support: `inference/rfdetr_seg_detector.py` adapts RF-DETR checkpoints (`.pth`/`.ckpt`) to the counting pipeline (mask-tight boxes for seg, box extents for detection), `count-seg` gained `--backend auto|yolo|rfdetr`, and `inference/run_rfdetr_inference.py` (mise task `rfdetr-infer`) provides plain windowed inference with optional mask PNGs, annotated video, CSV and summary. Added the `rfdetr` dependency, restored ONNX runtime dependencies, and documented both commands.
- Reorganised the repository into purpose-named top-level folders: `data_prep/` (pipeline, Grounding DINO / SAM 3 labelling, review, dataset builds), `training/` (YOLO fine-tuning, ONNX export), `inference/` (YOLO / RF-DETR counting and plain inference), `utils/` (clip extraction, verification) and `evaluation/`. Moved the ROI picker into `bagcount.zone_select`, updated all imports, `mise.toml` task paths and docs.
