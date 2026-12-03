#!/usr/bin/env python
"""Run plain RF-DETR inference over a video window (detection or segmentation).

No zones, tracker or bag-counting logic is used. Outputs go into a fresh,
time-labelled folder with an annotated video, a detection CSV and a summary;
segmentation checkpoints additionally write per-frame instance mask PNGs.
Example:

  mise run rfdetr-infer -- video.mp4 \
    --weights seg_model/checkpoint_best_total.pth --start 16m --end 33m --conf 0.4
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import signal
import time
from pathlib import Path

import cv2
import numpy as np

from bagcount.pipeline import parse_time


MASK_COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0),
]


def time_tag(seconds: float) -> str:
    """Format seconds as a folder-safe HHhMMmSSs label."""
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}h{minutes:02d}m{secs:02d}s"


def next_run_dir(root: Path, name: str) -> Path:
    """Create a fresh ``root/name`` folder, adding _run2, _run3, ... if needed."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "inference"
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / safe
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = root / f"{safe}_run{suffix}"
    candidate.mkdir()
    return candidate


def progress_line(done: int, total: int, elapsed: float, detections: int, masks: int) -> str:
    """Format one continuously-updated progress bar line."""
    width = 30
    filled = width if total <= 0 else int(round(width * min(done, total) / total))
    bar = "[" + ("#" * filled) + ("-" * (width - filled)) + "]"
    pct = 100.0 if total <= 0 else min(100.0, done * 100.0 / total)
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and total > done else 0.0
    return (f"\r{bar} {pct:5.1f}% {done}/{total} frames "
            f"{rate:4.1f}fps det={detections} masks={masks} eta={int(eta)}s")


def instance_mask(mask_data, shape: tuple[int, int]) -> np.ndarray | None:
    """Render RF-DETR masks as bright BGR instance colours on a black background."""
    if mask_data is None or len(mask_data) == 0:
        return None
    height, width = shape[:2]
    colored = np.zeros((height, width, 3), dtype=np.uint8)
    for instance_id, mask in enumerate(mask_data):
        binary = np.asarray(mask) > 0.5
        if binary.shape != (height, width):
            binary = cv2.resize(binary.astype(np.uint8), (width, height),
                                interpolation=cv2.INTER_NEAREST) > 0
        colored[binary] = MASK_COLORS[instance_id % len(MASK_COLORS)]
    return colored


def class_labels(detections, class_names: dict[int, str]) -> list[str]:
    """Human-readable labels for supervision detections."""
    names = detections.data.get("class_name") if getattr(detections, "data", None) else None
    labels = []
    for index, (box, confidence) in enumerate(zip(detections.xyxy, detections.confidence)):
        if names is not None and index < len(names):
            name = str(names[index])
        else:
            name = class_names.get(int(detections.class_id[index]), "object")
        labels.append(f"{name} {float(confidence):.2f}")
    return labels


def annotate(frame_rgb: np.ndarray, detections, class_names: dict[int, str]) -> np.ndarray:
    """Draw masks (when present), boxes and labels on an RGB frame."""
    if len(detections) == 0:
        return frame_rgb.copy()
    import supervision as sv

    annotated = frame_rgb.copy()
    if getattr(detections, "mask", None) is not None:
        annotated = sv.MaskAnnotator().annotate(annotated, detections)
    annotated = sv.BoxAnnotator().annotate(annotated, detections)
    annotated = sv.LabelAnnotator().annotate(annotated, detections,
                                             class_labels(detections, class_names))
    return annotated


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plain RF-DETR inference (detection or segmentation)"
    )
    ap.add_argument("source", type=Path, help="input video file")
    ap.add_argument("--weights", type=Path, required=True,
                    help="RF-DETR detection or segmentation checkpoint (.pth)")
    ap.add_argument("--out-root", type=Path, default=Path("out/rfdetr_inference"),
                    help="parent folder for generated runs (default: %(default)s)")
    ap.add_argument("--name", help="override the auto-generated run folder name")
    ap.add_argument("--start", type=parse_time, default=0.0, metavar="TIME",
                    help="window start: seconds, 1hr28m30, MM:SS or HH:MM:SS (default: 0)")
    ap.add_argument("--end", type=parse_time, metavar="TIME",
                    help="absolute window end in the source (alternative to --duration)")
    ap.add_argument("--duration", type=parse_time, default=0.0, metavar="TIME",
                    help="window length from --start; 0 processes to the end")
    ap.add_argument("--conf", type=float, default=0.5,
                    help="confidence (default: %(default)s)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 (default: %(default)s)")
    ap.add_argument("--fps", type=float, help="override source fps used for timestamps")
    ap.add_argument("--max-frames", type=int, default=0, help="optional frame cap (default: 0)")
    ap.add_argument("--no-masks", action="store_true", help="do not save per-frame mask PNGs")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    args = ap.parse_args()

    if not args.source.is_file():
        ap.error(f"video not found: {args.source}")
    if not args.weights.is_file():
        ap.error(f"weights not found: {args.weights}")
    if not 0 <= args.conf <= 1:
        ap.error("--conf must be between 0 and 1")
    if args.max_frames < 0:
        ap.error("--max-frames must be non-negative")
    if args.end is not None and args.duration:
        ap.error("use either --end or --duration, not both")
    if args.end is not None and args.end <= args.start:
        ap.error("--end must be greater than --start")

    if args.end is not None:
        duration = args.end - args.start
        window_tag = f"s{time_tag(args.start)}_e{time_tag(args.end)}"
    elif args.duration:
        duration = args.duration
        window_tag = f"s{time_tag(args.start)}_d{time_tag(args.duration)}"
    else:
        duration = 0.0
        window_tag = f"s{time_tag(args.start)}_etoend"

    run_dir = next_run_dir(args.out_root, args.name or f"{args.source.stem}_{window_tag}")
    (run_dir / "masks").mkdir(exist_ok=True)
    print(f"Inference output folder: {run_dir}", flush=True)

    try:
        from rfdetr import RFDETRInference
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise SystemExit(
            "RF-DETR inference requires the rfdetr package; "
            "run `uv sync` (or `uv pip install 'rfdetr>=1.12,<2'`)"
        ) from exc

    model = RFDETRInference(str(args.weights), device=args.device)
    class_names = model.class_names
    if not isinstance(class_names, dict):
        class_names = {index: str(name) for index, name in enumerate(class_names)}
    else:
        class_names = {int(key): str(value) for key, value in class_names.items()}

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {args.source}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first_frame = int(round(args.start * fps))
    last_frame = int(round(args.end * fps)) if args.end is not None else (total_frames or 0)
    if total_frames and first_frame >= total_frames:
        cap.release()
        raise RuntimeError(f"--start {args.start:g}s is beyond the source")

    writer = None
    if not args.no_video:
        video_path = run_dir / "annotated.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            writer.release()
            writer = None
            print("warning: cannot open annotated.mp4 writer; skipping video", flush=True)

    csv_file = (run_dir / "detections.csv").open("w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "time_s", "class", "confidence",
                         "x1", "y1", "x2", "y2", "mask"])

    processed = detections_total = masked_frames = 0
    is_seg: bool | None = None
    frame_number = first_frame
    stop = False
    total = args.max_frames or max(0, last_frame - first_frame) or max(0, total_frames - first_frame)
    started = time.perf_counter()

    def _request_stop(_signum, _frame) -> None:
        nonlocal stop
        print("\nStop requested; finishing current frame and closing files...", flush=True)
        stop = True

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, _request_stop)

    try:
        while not stop:
            if args.max_frames and processed >= args.max_frames:
                break
            if last_frame and frame_number >= last_frame:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            result = model.predict(frame_rgb, threshold=args.conf)
            if is_seg is None:
                is_seg = getattr(result, "mask", None) is not None
            annotated_rgb = annotate(frame_rgb, result, class_names)
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            if writer is not None:
                writer.write(annotated_bgr)
            if processed == 0:
                cv2.imwrite(str(run_dir / "preview.jpg"), annotated_bgr)

            has_mask = 0
            if is_seg and not args.no_masks:
                png = instance_mask(getattr(result, "mask", None), frame_bgr.shape)
                if png is not None:
                    cv2.imwrite(str(run_dir / "masks" / f"mask_{processed:06d}.png"), png)
                    has_mask = 1
                    masked_frames += 1

            names = result.data.get("class_name") if getattr(result, "data", None) else None
            for index, (box, confidence, class_id) in enumerate(
                zip(result.xyxy, result.confidence, result.class_id)
            ):
                x1, y1, x2, y2 = (float(value) for value in box)
                if names is not None and index < len(names):
                    class_name = str(names[index])
                else:
                    class_name = class_names.get(int(class_id), str(class_id))
                csv_writer.writerow([frame_number, round(frame_number / fps, 3),
                                     class_name, round(float(confidence), 4),
                                     round(x1, 2), round(y1, 2),
                                     round(x2, 2), round(y2, 2), has_mask])
                detections_total += 1

            frame_number += 1
            processed += 1
            print(progress_line(processed, total, time.perf_counter() - started,
                                detections_total, masked_frames), end="", flush=True)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        cap.release()
        if writer is not None:
            writer.release()
        csv_file.close()

    summary = {
        "source": str(args.source.expanduser().resolve()),
        "weights": str(args.weights.expanduser().resolve()),
        "task": "segment" if is_seg else "detect",
        "backend": "rfdetr",
        "start_s": args.start,
        "end_s": args.end,
        "duration_s": duration,
        "fps": fps,
        "frames": processed,
        "detections": detections_total,
        "masked_frames": masked_frames,
        "confidence": args.conf,
        "device": args.device,
        "annotated_video": None if writer is None else str(run_dir / "annotated.mp4"),
        "preview": str(run_dir / "preview.jpg") if processed else None,
        "masks_dir": str(run_dir / "masks") if is_seg and not args.no_masks else None,
    }
    (run_dir / "run_info.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if processed:
        print()
    print(f"frames={processed} detections={detections_total} masks={masked_frames}", flush=True)
    print(f"outputs: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
