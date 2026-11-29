# Command reference

Run commands from the repository root. `mise.toml` selects Python 3.12.16 and
uv 0.13.0 and points Python at the project virtual environment. Install the
tools and project dependencies once:

```bash
mise install
mise run install
```

Use `mise run <task> -- <arguments>` to pass arguments through to a task. The
`--` separates Mise options from the script's arguments. Paths containing
spaces should be quoted. Run any Python entry point's help with
`mise run <task> -- --help`; for scripts without a task, use
`mise exec -- python <script> --help`.

## Setup and diagnostics

| Command | What it does |
|---|---|
| `mise install` | Installs the Python and uv versions declared in `mise.toml`. |
| `mise run install` | Runs `uv sync`, installing project and development dependencies in `.venv`. |
| `mise run verify` | Checks tools, imports, and expected model artifacts. Add `-- --smoke` to load available models and make a blank-frame prediction; `-- --device cuda` selects another device. |
| `mise run check` | Alias for `verify`. |
| `mise run test` | Runs the project's pytest suite. |

## Bag-only data workflow

The `data-*` tasks all use `scripts/workflow/data_pipeline.py`. By default,
the workflow root is `datasets/workflow`; generated data is under
`<root>/dataset/`. Use `--root DIR` to select another root, or use
`--project DIR --name NAME` together to use `DIR/NAME`. Do not combine
`--root` with `--project`/`--name`.

### Prepare images, videos, or ZIP datasets

```bash
mise run data-prepare -- path/to/video.mp4 --root datasets/workflow \
  --fps 1 --confidence 0.30 --device cpu
```

Pass one or more image, video, or ZIP paths after `--`. Videos are sampled at
`--fps` (default `1`); alternatively use `--interval N` to sample every Nth
frame. `--start SECONDS` and `--duration SECONDS` select a time window; a
duration of `0` processes to the end. `--max-samples N` limits a smoke run.
`--confidence` sets the Grounding DINO threshold, and `--device` selects the
inference device. `--extract-clip` also saves a sampled clip;
`--clip-fps` sets its frame rate (default `8`). The output contains sampled
images, YOLO labels, and a single-class `data.yaml` (`0: bag`).

```bash
# More than one source; sample every 30th video frame.
mise run data-prepare -- video_a.mp4 photo.jpg dataset.zip \
  --root datasets/bags --interval 30 --device cpu

# Quick sample and a selected time window.
mise run data-prepare -- video.mp4 --root datasets/smoke \
  --max-samples 20 --start 120 --duration 300

# Save a sampled preview clip as well as the images and labels.
mise run data-prepare -- video.mp4 --root datasets/sample \
  --fps 1 --extract-clip --clip-fps 8
```

Preparation starts a fresh generated dataset when rerun. Inspect labels before
training.

### Review labels and split the data

```bash
mise run data-review -- --root datasets/workflow \
  --preview out/review/bags.jpg --limit 60 --per-sheet 9
mise run data-split -- --root datasets/workflow --train-ratio 0.8 \
  --val-ratio 0.2 --seed 42
```

`data-review` prints dataset statistics and writes annotated contact sheets.
`--limit` caps the images reviewed; `--per-sheet N` makes numbered sheets of
N images each; `--cols N` sets columns. Without `--per-sheet`, one sheet is
written. Default preview: `out/workflow-review.jpg`.

`data-split` assigns each source image to exactly one `train` or `val` split.
Ratios must be positive and sum to 1. Run it after reviewing and before
augmentation.

### Augment the training split

```bash
mise run data-augment -- --root datasets/workflow \
  --config configs/augmentations.json \
  --preview out/review/augmentation.jpg
```

The config must exist and contain the selected Albumentations transforms.
Only training images are augmented; the default preview is
`out/review/augmentation.jpg`. The repository has
`configs/augmentations.json` and `configs/augmentations.example.json` as
starting points. Copy the example if you want a separate local configuration.

### Train YOLO11

```bash
mise run data-train -- --root datasets/workflow \
  --variant nano --epochs 40 --resolution 640 --batch 4 \
  --lr 0.002 --device cpu --name bags_workflow
```

Available variants: `nano`, `small`, `medium`, `large`. `--workers` sets data
loader workers (default `2`);
`--checkpoint PATH` resumes from a checkpoint. `--data PATH` selects an
explicit YOLO `data.yaml` for training and validation; otherwise the workflow
uses `<root>/dataset/data.yaml`. The best checkpoint is written below
`runs/detect/<name>/weights/best.pt`.

### Combined workflow entry point

`mise run data -- <subcommand> [options]` exposes the same five commands in a
single CLI: `prepare`, `review`, `split`, `augment`, and `train`. Example:

```bash
mise run data -- prepare video.mp4 --root datasets/workflow --fps 1
```

Use `mise run data -- --help` for top-level help, or
`mise run data -- <subcommand> --help` for subcommand options.

## Counting video with YOLO11

```bash
mise run count -- path/to/video.mp4 --out out/bags_run \
  --weights runs/detect/bags_workflow/weights/best.pt \
  --backend yolo --device cpu --video --debug
```

Weights can be a YOLO11 `.pt` checkpoint or an exported `.onnx` file/directory.
`--backend` is `auto`, `yolo`, or `onnx`; `auto` detects from the weights path.

Output folder options are either `--out DIR` or the pair `--project DIR
--name NAME`. The latter writes to `DIR/NAME`. The default output is
`out/run`. Key options:

| Option | Meaning |
|---|---|
| `--weights PATH` | Model checkpoint or ONNX file/directory. |
| `--config JSON` | Scene zones, detector, and counter configuration. |
| `--conf VALUE` | One detection confidence threshold. |
| `--conf-series A B ...` | Run multiple thresholds into successive `run_N` directories under the output root. Cannot combine with `--conf`. |
| `--device DEVICE` | `cpu`, `cuda`, `cuda:0`, or `mps`, depending on the runtime. |
| `--resolution N` | YOLO11 input resolution (default `640`). |
| `--start TIME` | Seek into the source. Accepts seconds, `2m`, `1hr26m30`, `MM:SS`, or `HH:MM:SS`. |
| `--duration TIME` / `--end TIME` | Process a length from `--start`, or stop at an absolute source time. Use one. Omit both to process to end. |
| `--max-frames N` | Cap frames; mutually exclusive with `--duration`. May be combined with `--start`. |
| `--fps N` | Override source FPS for timestamps. |
| `--video` | Write `annotated.mp4`. |
| `--debug` | Write track/debug information to `debug.log`. |
| `--iou VALUE` | IoU gate for tracker association (default `0.5`). |
| `--tracker-max-age N` | Frames to keep a missed track available for matching (default `30`). |
| `--line X1,Y1,X2,Y2` | Explicit normalized count line coordinates (each 0–1). |
| `--wall-start ISO-TIME` | Camera wall clock corresponding to source time zero. |

### Select counting coordinates during `count`

Add `--select-coordinates` to display the source's first frame before counting.
The preview scales to fit the monitor while keeping its aspect ratio; clicks
are mapped back to original-frame coordinates. Click the truck-zone polygon,
dock-zone polygon, and count-line endpoints.
Press Enter to finish each selection, `R` to reset, Backspace to undo the last
point, or Esc to cancel. The selected normalized coordinates are used for that
run and saved as `selected_zones.json` in its output folder.

```bash
mise run count -- path/to/video.mp4 --select-coordinates --out out/manual_zones \
  --weights exports/yolo11n/bag_counting_v11_v1.onnx \
  --backend onnx --conf 0.40 --device cpu --video
```

For confidence sweeps, the same selection is applied to every threshold and
saved in each numbered run folder. You can later reuse the saved coordinates
with `--config out/manual_zones/selected_zones.json`.

The counter uses configured truck and dock zones. A `loaded` event is a
dock-to-truck crossing; `unloaded` is truck-to-dock. The default line is
derived from the zones. Only observed movement across the finite line segment
can count; line extensions, zone-only transitions, and a track's initial
position do not count as crossings. `--line` or `zones.cross_line` can override it. Outputs
include `events.csv`, `summary.json`, `frame_times.csv`, event thumbnails in
`events/`, and `annotated.mp4` if requested.

`events.csv` contains the current `track_id` and a stable `global_id`. When the
tracker changes IDs for the same bag, fragments share the same global identity;
that identity's flow state prevents duplicate same-direction events.

To detect bags independently in each image in a directory (without temporal
tracking or load/unload counts), pass the directory as the source with
`--images`. Annotated copies, a box-coordinate CSV, and a summary are written
under the selected output directory:

```bash
mise run count -- path/to/images --images --out out/image_run \
  --weights exports/yolo11n/bag_counting_v11_v1.onnx \
  --backend onnx --conf 0.70 --device cpu
```

The source directory is processed in filename order. This mode does not accept
video time-window, frame-limit, FPS, or annotated-video options. Its artifacts
are `annotated/`, `detections.csv`, and `summary.json`.

### Output paths

Every CLI inference run writes into the exact folder selected by `--out` or
`--project`/`--name`. The default is `out/run`.

```text
<run>/
  events.csv
  summary.json
  frame_times.csv
  annotated.mp4       # only when --video is used
  events/
    0001_loaded_0012.3s.jpg
    ...
  debug.log           # only when --debug is used
```

A confidence sweep writes each threshold into a numbered child directory:

```text
<out>/
  run_1/
  run_2/
  ...
```

The standalone YOLO runner writes to `out/yolo_run/run1`, `run2`, and so on,
unless `--out` selects another base directory. The web UI discovers both
top-level runs and nested numbered run directories.

### Confidence sweep and time window examples

```bash
# Process 1:28:00 through 1:29:28 of the source.
mise run count -- video.mp4 --out out/bags_window \
  --weights runs/detect/bags_workflow/weights/best.pt \
  --backend yolo --device cpu --video --debug \
  --conf 0.65 --start 1hr28m00 --end 1hr29m28

# Compare confidence thresholds; each gets a numbered output subdirectory.
mise run count -- video.mp4 --out out/bags_sweep \
  --weights runs/detect/bags_workflow/weights/best.pt \
  --backend yolo --conf-series 0.25 0.35 0.50 0.65

# ONNX export directory or model file.
mise run count -- video.mp4 --out out/bags_onnx \
  --weights exports/yolo11n/best.onnx \
  --backend onnx --device cpu --video
```

### Export YOLO11 to ONNX

```bash
mise run export -- --weights runs/detect/bags_workflow/weights/best.pt \
  --out exports/yolo11n --resolution 640 --device cpu
```

`--weights` is required. `--out` defaults to `exports/bags_onnx`;
`--resolution` defaults to `640` and should match the intended inference
resolution; `--opset` defaults to `17`; `--device` defaults to `cpu`. Count
with the generated `.onnx` file using `--backend onnx`.

## Counting video with Ultralytics YOLO `.pt`

Use the separate YOLO runner for an Ultralytics YOLO checkpoint while retaining
the project's tracker, zones,
counter, and output format:

```bash
mise exec -- python scripts/run_yolo_count.py \
  "/path/to/video with spaces.mp4" \
  --weights /path/to/best.pt --out out/yolo_run \
  --conf 0.65 --start 1hr28m00 --end 1hr29m28 \
  --device cpu --video
```

Options: positional `source` is the video; required `--weights` is the
Ultralytics `.pt`; `--out` defaults to `out/yolo_run`; every invocation creates
the next unused child folder (`run1`, `run2`, …), preserving previous outputs.
`--config` optionally
loads the same zones/counter JSON as the YOLO11 counter; `--conf` defaults to
`0.25`; `--device` defaults to `cpu`; `--imgsz` sets YOLO inference size
(default `640`); `--start`, `--end`, and `--duration`
select a time window (times use the same formats as `count`); `--video` writes
the annotated video; `--max-frames` limits a run; and `--bag-class` selects
the model class name to count (default `bag`). Supply either `--end` or
`--duration`, not both. Run help with
`mise exec -- python scripts/run_yolo_count.py --help`.

### Run the standalone counter in Google Colab

The standalone `scripts/colab_yolo_count.py` does not import this repository's
Python package. In a Colab notebook, install Ultralytics and mount Drive if the
video and weights are stored there:

```python
%pip install -q ultralytics
from google.colab import drive
drive.mount('/content/drive')
```

Copy `scripts/colab_yolo_count.py` into the Colab session (for example, upload
it to `/content/`), then run:

```bash
!python /content/colab_yolo_count.py \
  --source "/content/drive/MyDrive/Paramesu Bags Loading video.mp4" \
  --weights "/content/drive/MyDrive/best.pt" \
  --out "/content/drive/MyDrive/bags_yolo_colab" \
  --conf 0.30 --imgsz 640 --device 0 \
  --start 5280 --end 5368
```

The event gate requires the same tracked bag to settle in a source zone, cross
the finite count-line segment, and settle in the other zone. Detection alone,
touching a zone, or crossing the infinite extension of the line does not
increment the count. Outputs are `events.csv`, `summary.json`, and
`annotated.mp4` under `--out`. Defaults use this project's truck/dock zones and
the line from the recent run. Override them with normalized JSON point arrays
using `--truck`, `--dock`, and `--line`. Other options include `--class-name`,
`--dwell`, `--crossing-max-frames`, and `--max-frames`; use `--help` for full
syntax.

## Evaluate counts and make hand-count sheets

### Compare event CSV with ground truth

```bash
mise run eval -- out/bags_run/events.csv data/truth/clip.csv --tolerance 5
```

The positional files are predicted events and hand-counted truth. Truth CSV
columns are `time_s,direction`, with direction `loaded` or `unloaded`.
`--tolerance SECONDS` sets the event matching window (default `4`);
`--window LO HI` restricts the evaluation to a time range.

`mise run eval-all -- [weights] [tag] [extra count options...]` runs the three
checked-in evaluation clips against their truth files. The default weights
are `runs/detect/bags11/weights/best.pt`; the default tag is
`eval`. It needs `clips/early_1140.mp4`, `clips/mid_1300.mp4`, and
`clips/late_1520.mp4` plus the repository truth CSVs. Example:

```bash
mise run eval-all -- runs/detect/bags_workflow/weights/best.pt bags_workflow
```

### Create contact sheets for manual counting

```bash
mise run sheets -- video.mp4 out/sheets --start 0 --duration 180 \
  --fps 2 --cols 6 --rows 4
```

The positional arguments are video and output directory. `--start` and
`--duration` are seconds (defaults `0` and `180`); `--fps` is tiles per video
second (default `2`); `--cols`/`--rows` set the sheet grid (defaults `6`/`4`);
`--crop X0 X1` crops horizontally as fractions of frame width (default
`0.22 0.80`). Each tile is stamped with source time.

## Demo web UI

```bash
mise run serve
```

Starts the local server on `127.0.0.1:8008`. Open
<http://127.0.0.1:8008>. Use `mise run serve -- --host 0.0.0.0 --port 8008`
to change the bind address or port. The UI can display recorded runs and
provide live mode; prepare data and train models through the CLI.

## Clip utility

```bash
mise run clip -- 60 30 sample --fps 8 --width 1280 \
  --source path/to/source.mp4
```

Extracts a downsampled clip to `clips/sample.mp4`. Positional values are start
seconds, duration seconds, and output name. `--fps` defaults to `8`, `--width`
to `1280`; `--source` defaults to `assets/bags-loading-clip-5min.mp4`.

## Legacy dataset and labeling tools

These tasks remain available for earlier multi-class datasets. They are not
part of the recommended bag-only workflow above.

| Task | Usage and purpose |
|---|---|
| `mise run label -- VIDEO OUT [options]` | Grounding DINO pseudo-labeling. Options include `--every N`, `--val-every N`, `--max-bag-area VALUE`, `--bag-thresh VALUE`, `--person-thresh VALUE`, `--config JSON`, `--device DEVICE`, `--limit N`, `--start-frame N`, `--end-frame N`, `--prefix TEXT`, `--motion`, `--motion-gap N`, `--motion-thresh VALUE`, `--require-person`, `--owl`, and `--yolo PATH`. Outputs a YOLO dataset; inspect labels before training. Run `mise run label -- --help` for details. |
| `mise run propagate -- VIDEO OUT [options]` | Propagates confident detected boxes across nearby frames. Supports `--weights PATH`, `--start SEC`, `--duration SEC`, `--seed-conf VALUE`, `--person-conf VALUE`, `--extend N`, `--motion-gap N`, `--motion-thresh VALUE`, `--every N`, `--val-every N`, `--prefix TEXT`, `--chunk N`, and `--device DEVICE`. |
| `mise run merge -- OUT [rules...]` | Merges one or more YOLO datasets. Add each `--src DIR`, followed by optional rules for that source: `--drop-prefix PREFIX`, `--drop-full-before FRAME`, `--keep-every N`. Later sources replace duplicate filenames. Images and labels are hard-linked. |
| `mise run review -- DATASET SPLIT OUT [options]` | Renders legacy dataset label sheets. `--per-sheet N` (default `12`), `--max-sheets N` (default `6`), `--only-with-bags`, `--tile PX` (default `640`), `--cols N` (default `3`). |
| `mise run review-all -- DATASET OUT [options]` | Renders sheets for train and validation. `--per-sheet N` defaults to `12`; `--cols N` defaults to `3`. |
| `mise run check-labels -- DATASET [SPLIT]` | Counts YOLO label boxes. Split defaults to `train`. |
| `mise run check-balance -- DATASET [options]` | Checks class and split balance before training. Supports `--data PATH`, `--class NAME_OR_ID`, `--min-train N`, `--min-val N`, `--min-class-fraction VALUE`, `--max-split-ratio VALUE`, and `--max-class-ratio VALUE`. |
| `mise run train -- [options]` | Legacy trainer. Supports `--data PATH`, `--model PATH`, `--variant`, `--epochs`, `--resolution`, `--batch`, `--grad-accum`, `--lr`, `--device`, `--workers`, `--name`, `--verify/--no-verify`, and validation thresholds. Use `mise run train -- --help` for exact defaults. |

The `mise run data-*` workflow is preferred for preparing, reviewing,
splitting, augmenting, and training a single-class bag detector.

## All Mise tasks

This list mirrors the tasks declared in `mise.toml`:

`install`, `clip`, `count`, `label`, `review`, `review-all`, `sheets`,
`propagate`, `merge`, `train`, `test`, `verify`, `check`, `check-labels`,
`check-balance`, `eval`, `eval-all`, `export`, `serve`, `data`,
`data-prepare`, `data-review`, `data-split`, `data-augment`, and `data-train`.
