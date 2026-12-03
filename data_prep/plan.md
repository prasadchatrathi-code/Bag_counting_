# Automatic Segmentation Labeling with SAM 3 (Local) — Plan & Final Workflow

This file is the single source of truth for adding SAM 3 powered pre-labeling to the
bag-counting project. It captures the final workflow agreed at the end of the planning
conversation, including commands, formats, review loop, and open decisions with their
current defaults.

---

## 1. Goal and scope

**Goal:** generate bag instance *masks* automatically with SAM 3 running locally, convert
them into reviewable annotations, let a human correct them in a GUI, and export clean
training data for the bag-counting detector/segmenter.

**In scope (phase 1):**
- Single-class bag labeling (`0: bag`), matching the current `data-*` workflow in
  `data_prep/pipeline.py` and `src/bagcount/workflow.py`.
- Image folders and video input (sampled frames) — same input modes as `dino_labeling.py`.
- Text-prompted SAM 3 inference on a local CUDA GPU (CPU only for smoke tests).
- Mask → polygon → YOLO-segmentation labels, plus derived 5-column YOLO boxes for
  compatibility with all existing repo scripts.
- GUI review/correction and QA reports.

**Out of scope (phase 2, noted below):** SAM 3 video tracking / identity propagation for
counting, multi-class (`person`, `bag`) segmentation, and SAM 3 fine-tuning.

---

## 2. Findings that drive the design

| Finding | Consequence for this plan |
|---|---|
| All existing labels are **YOLO boxes**: `class cx cy w h` (5 tokens). No segmentation labels exist. | Introduce YOLO-seg as a *parallel* output; keep 5-column boxes derivable from masks so existing tools keep working. |
| `dino_labeling.py` and `src/bagcount/workflow.py` use one class `0: bag` (aka `sack`); `data_prep/*` use `0: person, 1: bag`. | Default new tool to `0: bag`; support a second prompt/class only via config. |
| **LabelImg only draws rectangles** — it cannot edit polygons/masks. | Polygon corrections need **LabelMe** (or CVAT/Label Studio). LabelImg is offered as a *box-only* review path. This is the key interpretation of "LabelImg segmentation": auto masks → polygons → review tool; LabelImg if boxes are acceptable. |
| `transformers 5.20.0` is installed and exposes `Sam3Model`, `Sam3Processor`, `Sam3TrackerModel`, etc.; Python 3.12.16 and torch 2.14.1+cu130 are installed. | Use the Hugging Face Transformers SAM 3 API — no need to clone/build `facebookresearch/sam3` for image inference. |
| `facebook/sam3` is **gated** and now asks for personal details (name, DOB, country, employer). | Use the ungated `unsloth/sam3.1` mirror instead — same SAM 3.1 API, no form and no login needed. If you prefer only Meta-hosted weights, accept the terms in a browser; keep `facebook/sam3` as an optional override. |
| This host reports **no usable GPU** (`nvidia-smi` unavailable, `torch.cuda.is_available() == False`) despite CUDA wheels being installed. | Bulk labeling must run on a CUDA host (recommended ≥12 GB VRAM); this host is limited to small CPU smoke tests at reduced resolution. |
| `dino_labeling.py` writes flat `images/`, `labels/` but `data.yaml` points to `images/train`, `images/val` — no split is performed. | The new tool must create explicit `train/`/`val/` directories and a correct `data.yaml`. |
| `data_prep/review_labels.py`, `check_labels.py`, `label_check.verify_labels()`, and Albumentations augmentation assume 5-token boxes. | Do not silently replace those datasets. Keep box outputs compatible; add segment-aware readers only in the new `data_prep/` tool. |
| Scene semantics: bags are the bags **being carried/handled**; stacked/static bags are deliberately excluded; truck/dock polygons and a count line drive counting. | Prompts should target carried bags (e.g. `"bag"`, `"white sack being carried"`); reuse ROI/filters conceptually but do not couple SAM 3 to counting geometry in phase 1. |

---

## 3. Final decisions (defaults) — "after conversation"

1. **Model:** `unsloth/sam3.1` via `transformers` (`Sam3Model` + `Sam3Processor`), local inference only — an ungated SAM 3.1 checkpoint that avoids the personal-details form. Verified working on CPU: ~7 s/image at 320 px. Optional: switch `model_id` to `facebook/sam3` only if you have accepted Meta's gated terms.
2. **Class map:** `0: bag` only. Prompt set (configurable): `["bag", "white sack", "sack being carried"]`; default `threshold=0.50`, `mask_threshold=0.50`.
3. **Annotation output:** dual —
   - primary: YOLO-seg polygons (`data_seg.yaml`) for segmentation training;
   - compatibility: derived 5-column YOLO boxes (`data.yaml`, `0: bag`) for the existing detection pipeline.
4. **Human review:** **LabelMe** for polygon correction (recommended). **LabelImg** remains available as a box-only correction path via Pascal VOC XML conversion. This resolves the naming: "automatic LabelImg-style pre-labeling", polygon-true review in LabelMe.
5. **Dataset layout:** mirror the existing `<root>/dataset/{images,labels}/{train,val}` convention, under `data_prep/dataset/`.
6. **Hardware:** CUDA host for the real run; this checkout's machine is for smoke tests/authoring only (`--device cpu --image-size 560 --limit 5`).
7. **Auth:** none required for the default `unsloth/sam3.1` checkpoint. Only the optional `facebook/*` gated models require `hf auth login` and accepting Meta's terms.
8. **Reproducibility:** every run writes `run_config.json` (model id, prompts, thresholds, image size, device, code version) and `labels_meta.json` (per-mask scores).

Open items to confirm with the user (defaults above are used if unchanged): review tool preference (LabelMe vs CVAT vs LabelImg-only), whether to also label `person`, and which CUDA machine will run the bulk pass.

**Fully permissive fallback (no third-party mirror):** if `unsloth/sam3.1` is not acceptable,
use the already-cached ungated `IDEA-Research/grounding-dino-base` to get text-conditioned
boxes, then `facebook/sam-vit-base` (Apache 2.0, ungated, 93 M params) with those boxes as
prompts to generate masks. This is lighter on CPU and needs no personal details, but it is a
two-stage pipeline and generally less accurate than native SAM 3 text prompting.

---

## 4. Directory layout to create under `data_prep/`

```
data_prep/
├── plan.md                      # this file
├── prompt.md                    # source of truth: positives, hard negatives, filters
├── config/
│   └── prompts.yaml             # model/device/resolution/fps/split; prompt fallbacks
├── sam3_autolabel.py            # main batch labeler (folder/video → masks → labels)
├── run_sam3_local.sh            # one-command wrapper: video OR image folder → OUT folder
├── export_for_review.py         # YOLO-seg → LabelMe JSON / LabelImg XML + previews
├── import_review.py             # reviewed LabelMe JSON / LabelImg XML → YOLO-seg + boxes
├── qa_report.py                 # counts, empty rate, score/area stats, preview sheets
├── dataset/                     # generated, git-ignored
│   ├── data_seg.yaml            # names: 0: bag; YOLO-seg labels
│   ├── data.yaml                # same split, 5-column box labels (compatibility)
│   ├── images/{train,val}/
│   ├── labels/{train,val}/      # segment .txt files (primary)
│   ├── labels_box/{train,val}/  # 5-column .txt files (derived)
│   ├── masks/{train,val}/       # optional .npz raw masks (for re-export)
│   ├── previews/                # overlay JPEGs with mask ids/scores
│   ├── labels_meta.json         # per-image scores, config, source frame index
│   └── run_config.json
├── review/
│   ├── labelme/                 # per-image .json for polygon correction
│   └── labelimg/                # per-image .xml + classes.txt (box-only path)
└── work/                        # scratch: smoke tests, manifests
```

Add to `.gitignore`: `data_prep/dataset/`, `data_prep/review/`, `data_prep/work/`, `data_prep/**/previews/`.

---

## 5. Implementation steps

### T0 — Prerequisites (one time)

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/bag_counting_v11

# 1. Verify the environment (SAM3 classes exist in installed transformers 5.20.0):
.venv/bin/python -c \
  "import torch; from transformers import Sam3Model, Sam3Processor; \
   print(torch.__version__, torch.cuda.is_available())"

# 2. Optional GUI reviewer for polygon corrections:
.venv/bin/python -m pip install labelme

# 3. Warm the weight cache once (ungated unsloth/sam3.1, ~1.68 GB BF16 weights):
.venv/bin/python -c \
  "from transformers import Sam3Model, Sam3Processor; \
   Sam3Processor.from_pretrained('unsloth/sam3.1'); \
   Sam3Model.from_pretrained('unsloth/sam3.1', torch_dtype=__import__('torch').float32)"
```

No Hugging Face login is needed for `unsloth/sam3.1`. Only if you switch `model_id` to
`facebook/sam3` do you need to accept Meta's gated terms and run `hf auth login`.

On a CPU-only machine, use `run_sam3_cpu.sh` (392 px default, ~7 s/image at 320 px).
Full 1008 px inference should be reserved for CUDA.

### T1 — Configuration

**`data_prep/prompt.md` is the runtime source of truth** for what to segment. Its marked YAML
block supplies positive prompts, hard-negative prompts, and filters. Precedence is
`CLI > prompt.md > config/prompts.yaml`. `config/prompts.yaml` keeps model/hardware/split
settings and acts as a fallback only.

```yaml
# data_prep/config/prompts.yaml
model_id: unsloth/sam3.1  # ungated; no personal-details form
image_size: 1008          # native resolution; use 320/392 on CPU
dtype: bfloat16           # cuda: bfloat16 / float16; cpu: float32
batch_size: 2
device: cuda

classes:
  0:
    name: bag
    prompts: ["bag", "white sack", "sack being carried"]
    threshold: 0.50       # detection score threshold
    mask_threshold: 0.50  # mask binarization threshold
    min_area_frac: 0.0005 # drop tiny masks
    max_area_frac: 0.25   # drop huge/background masks
    polygon_epsilon: 0.002 # cv2.approxPolyDP relative to perimeter

input:
  fps: 1.0                # video sampling; 0 = every frame
  start_s: 0
  duration_s: null
  dedupe: true            # skip duplicate frames by SHA1 (as src/bagcount/workflow.py does)

split:
  train_ratio: 0.8
  seed: 42
```

The active `prompt.md` block looks like this:

```yaml
positive_prompts: ["bag", "white sack", "sack being carried"]
negative_prompts: ["pile of sacks", "stack of white sacks", "cardboard box",
                   "trolley", "truck tailgate", "yellow tarp", "CCTV timestamp overlay"]
hard_negative_iou: 0.30
threshold: 0.50
mask_threshold: 0.50
min_area_frac: 0.0005
max_area_frac: 0.25
nms_iou: 0.65
```

SAM 3 runs once per positive and negative prompt, but the vision encoder is computed once and
reused. A positive mask is rejected when its mask IoU with any negative mask exceeds
`hard_negative_iou`; rejections are recorded in `labels_meta.json`.

Keep the config with the dataset: copy it to `data_prep/dataset/run_config.json` on every run.

### T2 — Input manifest

- Accept a folder of images or a video (same suffixes and recursion rules as `dino_labeling.py`).
- For video, use OpenCV with `stride = round(source_fps / fps)`; name frames
  `<stem>_<frame_index:08d>.jpg` (same convention as `dino_labeling.py`).
- Skip duplicate frames by SHA1; write `data_prep/work/manifest.csv` with
  `image_id, source_path, frame_index, sha1, split`.
- Assign `train`/`val` by seeded shuffle **after dedupe** to avoid near-duplicate leakage.

### T3 — SAM 3 inference (core of `sam3_autolabel.py`)

Use the Transformers API (verified against the installed `transformers 5.20.0`):

```python
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Sam3Model.from_pretrained("unsloth/sam3.1").to(device).eval()
processor = Sam3Processor.from_pretrained("unsloth/sam3.1")

image = Image.open(path).convert("RGB")
prompt = "bag"  # from config
inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    outputs = model(**inputs)
results = processor.post_process_instance_segmentation(
    outputs,
    threshold=cfg.threshold,
    mask_threshold=cfg.mask_threshold,
    target_sizes=inputs["original_sizes"].tolist(),
)[0]
# results: {"masks": [H,W] bool tensors, "boxes": [[x1,y1,x2,y2]] px, "scores": [...]}
```

Performance rules:
- Precompute text embeddings once per prompt for a whole folder:
  `text_inputs = processor(text=prompt, return_tensors="pt").to(device)`,
  `text_embeds = model.get_text_features(**text_inputs)`, then call
  `model(pixel_values=img_inputs.pixel_values, text_embeds=text_embeds,
  attention_mask=text_inputs.attention_mask)` — the attention mask **must** be passed.
- Batch 2–4 images on GPU; `batch_size=1` on CPU; use
  `torch.autocast("cuda", dtype=torch.bfloat16)` when supported.
- Merge detections from multiple prompts for the same class with mask IoU NMS (~0.65),
  matching the existing Grounding DINO workflow's NMS threshold.
- Save raw masks to `masks/<split>/<id>.npz` (optional, `--save-masks`) so polygons can be
  regenerated after threshold changes without re-running inference.

### T4 — Mask → polygon → labels

For each resulting mask (original image resolution):

```python
import cv2, numpy as np
u8 = (mask > 0).astype(np.uint8) * 255
contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for cnt in contours:
    area = cv2.contourArea(cnt)
    if not (min_area_px <= area <= max_area_px):
        continue
    poly = cv2.approxPolyDP(cnt, eps=epsilon * cv2.arcLength(cnt, True), closed=True)
    pts = poly.reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    line = "0 " + " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in pts)
```

- YOLO-seg line: `0 x1 y1 x2 y2 ... xn yn` (normalized `[0,1]`, one instance per line).
- Derived box line (mask bounds): `0 cx cy w h` — same 5-token format as the rest of the repo.
- Images with no detections still get an **empty `.txt`** file (same as `dino_labeling.py`).
- Store scores and prompt provenance in `labels_meta.json`, e.g.:
  `{"bag_000123": {"instances": [{"class": 0, "score": 0.71, "area_frac": 0.012}], "prompt": "bag"}}`.
- Flag for review: score < 0.6, area outside normal band, count > 6 per frame, or no detection
  in a frame where a person is visible (heuristic).

### T5 — Outputs and dataset configs

Write `data_prep/dataset/data_seg.yaml` (segmentation training):

```yaml
path: .
train: images/train
val: images/val
names:
  0: bag
```

Write `data_prep/dataset/data.yaml` (compatibility with existing detection workflow):

```yaml
path: .
train: images/train
val: images/val
names:
  0: bag
```

with `labels/<split>/` holding 5-column boxes instead of polygons. Existing scripts
(`check_labels.py`, `check_class_balance.py`, `review_labels.py`, Albumentations augmentation)
continue to work against `data.yaml`; use `data_seg.yaml` only with segment-aware training.

### T6 — CLI contract for `sam3_autolabel.py`

```
.venv/bin/python data_prep/sam3_autolabel.py INPUT --out data_prep/dataset [options]

INPUT                         video file or folder of images
--config PATH                 data_prep/config/prompts.yaml (default)
--prompt-file PATH            data_prep/prompt.md (default; source of prompts/negatives)
--prompt TEXT                 override positive prompt (repeatable)
--no-hard-negatives           skip the negative prompt pass (faster)
--hard-negative-iou FLOAT     reject positives overlapping negatives above this IoU
--confidence FLOAT            detection threshold (default from prompt.md)
--mask-threshold FLOAT        mask threshold (default 0.50)
--device {cpu,cuda}           inference device
--dtype {float32,float16,bfloat16}
--image-size INT              1008 native; 560 for smoke tests
--batch-size INT
--fps FLOAT                   video sampling rate; 0 = every frame
--min-area FLOAT --max-area FLOAT
--split TRAIN_RATIO           default 0.8; --seed INT (default 42)
--save-masks                  write .npz masks for re-export
--preview                     write overlay JPEGs to dataset/previews
--limit N                     process only N images (smoke tests)
--dry-run                     validate inputs/config, print manifest size, no model load
--overwrite                   replace existing outputs (default: skip completed ids)
```

Commands:

```bash
# Smoke test on this CPU-only host (5 frames, reduced resolution)
.venv/bin/python data_prep/sam3_autolabel.py clips/full_1fps.mp4 \
  --out data_prep/work/smoke --device cpu --image-size 560 --batch-size 1 \
  --limit 5 --confidence 0.5 --preview

# Real run on the CUDA machine
.venv/bin/python data_prep/sam3_autolabel.py clips/full_1fps.mp4 \
  --out data_prep/dataset --config data_prep/config/prompts.yaml \
  --device cuda --dtype bfloat16 --image-size 1008 --batch-size 2 \
  --fps 1.0 --save-masks --preview --split 0.8 --seed 42
```

Convenience wrapper (`INPUT` can be a video **or** an image folder; it creates `OUT` and
auto-selects CPU/GPU settings):

```bash
./data_prep/run_sam3_local.sh clips/full_1fps.mp4 data_prep/out_video --fps 1 --preview
./data_prep/run_sam3_local.sh data_prep/work/demo_frames data_prep/out_frames --preview
```

Extra arguments after `OUT` are passed straight to `sam3_autolabel.py` (e.g. `--limit 5`,
`--save-masks`, `--dry-run`). Demo frames for testing folder mode can be extracted from a
clip with OpenCV (`data_prep/work/demo_frames/`).

**CPU-only (no GPU):** use `run_sam3_cpu.sh`. It forces `float32`, batch 1, 392 px input,
and uses all CPU cores via `OMP_NUM_THREADS`. Prompts/hard negatives come from `prompt.md`
by default. It is much slower than CUDA, so start with `--limit 2`.

```bash
./data_prep/run_sam3_cpu.sh data_prep/work/demo_frames data_prep/out_cpu --limit 2 --preview
./data_prep/run_sam3_cpu.sh clips/tiny.mp4 data_prep/out_cpu --fps 1 --limit 2 --preview

# tune speed/accuracy: smaller image = faster, larger = more accurate
SAM3_IMAGE_SIZE=320 ./data_prep/run_sam3_cpu.sh \
  data_prep/work/demo_frames data_prep/out_cpu --limit 2

# fastest: one positive prompt, no hard-negative pass
SAM3_PROMPT="bag" SAM3_NO_HARD_NEGATIVES=1 ./data_prep/run_sam3_cpu.sh \
  data_prep/work/demo_frames data_prep/out_cpu --limit 2
```

### T7 — Human review and correction loop

**Recommended — polygons in LabelMe:**

```bash
# YOLO-seg → LabelMe JSON (one .json per image, class name "bag")
.venv/bin/python data_prep/export_for_review.py \
  --dataset data_prep/dataset --tool labelme --out data_prep/review/labelme

labelme data_prep/review/labelme --output data_prep/review/labelme   # edit polygons in GUI

# LabelMe JSON → YOLO-seg (+ derived boxes), with backup of originals
.venv/bin/python data_prep/import_review.py \
  --tool labelme --input data_prep/review/labelme --out data_prep/dataset
```

Conversion details: LabelMe `shapes[].points` are absolute pixel coordinates; normalize by
image `width`/`height` and write the same `0 x y ...` line. Drop shapes with <3 points or
tiny area. Keep a `reviewed` flag in `labels_meta.json` to track progress.

**Alternative — boxes in LabelImg (no polygon fidelity):**

```bash
.venv/bin/python data_prep/export_for_review.py \
  --dataset data_prep/dataset --tool labelimg --out data_prep/review/labelimg
# LabelImg uses Pascal VOC XML: <object><name>bag</name><bndbox>xmin..ymax</bndbox></object>
labelImg data_prep/review/labelimg data_prep/review/labelimg/classes.txt
.venv/bin/python data_prep/import_review.py \
  --tool labelimg --input data_prep/review/labelimg --out data_prep/dataset
```

When a polygon label is round-tripped through LabelImg, the polygon is replaced by its
bounding box; do this only for box-only training. Always keep the pre-review `masks/` as backup.

### T8 — QA and acceptance

`qa_report.py` writes `data_prep/dataset/qa_report.json` and a contact sheet in `previews/`:
- images processed; instances per image (mean/p95/min/max); empty-label rate;
- score histogram and area histogram; number flagged low-confidence;
- polygon validity (≥3 points, all coords in `[0,1]`, non-zero area);
- train/val counts and duplicate-frame check.

Acceptance targets for the first accepted dataset:
- Audit ≥100 random frames manually; recall of carried bags ≥95%, false positives ≤5%.
- ≥90% of corrected polygons have IoU ≥0.85 with the auto mask (measure after review).
- No invalid label lines; no duplicate frames across train/val; prompts/thresholds/config stored.
- Box dataset passes `mise run check-labels -- data_prep/dataset train` and
  `mise run check-balance -- data_prep/dataset --class bag`.

### T9 — Train / iterate

```bash
# Segmentation model (YOLO-seg; uses data_seg.yaml)
yolo seg train model=yolo11n-seg.pt data=data_prep/dataset/data_seg.yaml \
  epochs=40 imgsz=640 batch=4 device=cuda name=bag_seg_v1

# Detection model (unchanged repo path, uses derived boxes)
mise run data-train -- --data data_prep/dataset/data.yaml --epochs 40 \
  --batch 4 --device cuda --name bags_sam3_v1
```

Iteration loop: run inference → `qa_report.py` → review flagged frames → adjust prompts /
`threshold` / `mask_threshold` in `prompt.md` → regenerate from cached `.npz` masks
when only thresholds changed → retrain → compare against the current
`models/pt_files/bag_counting_v11_v1.pt` baseline on `mise run eval`.

### T10 — Phase 2 (only if needed)

SAM 3 video PCS can propagate identities across frames:

```python
from transformers import Sam3VideoModel, Sam3VideoProcessor
session = processor.init_video_session(video=frames, inference_device=device, ...)
session = processor.add_text_prompt(inference_session=session, text="bag")
for out in model.propagate_in_video_iterator(inference_session=session):
    ...
```

Use it to fill gaps between carries and to stabilize counts; keep it separate from phase 1
because tracking errors can create false continuity. Pre-loaded video inference is more
accurate than streaming. Only add this after the image labeler is accepted.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Gated Meta model asks for personal details | Default to ungated `unsloth/sam3.1`; no login/form. Optionally use `facebook/sam3` after accepting terms; never hardcode tokens. |
| No usable GPU on this host | Smoke tests with `--image-size 560 --limit 5`; run bulk labeling on a CUDA host; `--dry-run` for config checks. |
| LabelImg cannot edit polygons | LabelMe is the polygon reviewer; LabelImg remains box-only. State this in the tool's `--help`. |
| SAM 3 segments stacked/static bags | Prompts phrased as "being carried"; area/ROI heuristics; human review of flagged frames; compare with existing pseudo-label filters. |
| Overlapping sacks / occlusion | Multiple prompts + NMS; review frames with count > 6; keep masks `.npz` for re-export. |
| Format drift breaks existing scripts | Dual output: `data_seg.yaml` for polygons, `data.yaml` with 5-column boxes; never overwrite legacy datasets in place. |
| Train/val leakage from near-duplicate video frames | SHA1 dedupe + seeded split after sampling; verify in QA report. |
| License/terms of SAM 3 weights | User accepts terms on HF before download; record model id in `run_config.json`. |

---

## 7. Final end-to-end workflow (runbook)

1. **Set up:** no HF login needed for default `unsloth/sam3.1`; verify `Sam3Model` import,
   cache weights once, install `labelme` if polygon review is needed.
2. **Configure:** edit `data_prep/prompt.md` for positives/hard negatives/filters; keep
   model/device/resolution/fps/split in `data_prep/config/prompts.yaml`.
3. **Smoke test (this host):** run the 5-frame CPU command in T6; inspect `previews/` overlays;
   confirm masks are sane before spending GPU time.
4. **Bulk pre-label (CUDA host):** run the full command in T6; outputs go to `data_prep/dataset/`
   with `data_seg.yaml`, `data.yaml`, `labels_meta.json`, `run_config.json`, and previews.
5. **QA:** run `qa_report.py`; review flagged frames and contact sheets; fix
   `prompt.md` positives/negatives/thresholds if recall/precision is poor and re-run.
6. **Human correction:** export to LabelMe, correct polygons (or LabelImg for boxes only),
   import back; keep pre-review masks as backup.
7. **Validate:** run `qa_report.py` again plus `mise run check-labels` / `check-balance` on the
   derived box dataset; verify acceptance targets in T8.
8. **Train:** YOLO-seg on `data_seg.yaml` and/or the existing detection pipeline on
   `data.yaml` / `mise run data-train`.
9. **Evaluate:** compare against `models/pt_files/bag_counting_v11_v1.pt` using
   `mise run eval`; keep the best dataset/config versioned by `run_config.json`.
10. **Iterate:** target failure phases (walk-in, hand-pass, hand-up, 15:00–15:10) with new
    frames and prompts; only start SAM 3 video propagation (T10) once image labels are accepted.

---

## 8. Notes for future maintainers

- The existing Grounding DINO tools (`dino_labeling.py`, `data_prep/pseudo_label.py`,
  `src/bagcount/workflow.py`) remain untouched; this plan adds a parallel tool set.
- Everything generated under `data_prep/` is reproducible from: input video/folder,
  `prompts.yaml`, SAM 3 model revision, and the reviewed corrections in `data_prep/review/`.
- When converting formats, always preserve the original SAM 3 score and prompt in metadata —
  they are the basis for the next active-learning round.
