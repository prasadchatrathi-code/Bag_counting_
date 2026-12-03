"""Count bags using YOLO segmentation masks and the shared transition counter.

Usage: ``mise run count-seg -- video.mp4 --weights models/bags-seg.pt``
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import cv2

from bagcount.config import Config, Zones
from bagcount.pipeline import Pipeline, parse_line, parse_time
from bagcount.zone_select import select_video_zones
from inference.rfdetr_seg_detector import RfDetrSegDetector, is_rfdetr_weights
from inference.yolo_seg_detector import YoloSegDetector


def _next_run_dir(root: Path) -> Path:
    """Create and return the next unused run_NNN directory under root."""
    root.mkdir(parents=True, exist_ok=True)
    used = []
    for candidate in root.glob("run_*"):
        suffix = candidate.name.removeprefix("run_")
        if candidate.is_dir() and suffix.isdigit():
            used.append(int(suffix))
    run_dir = root / f"run_{max(used, default=0) + 1:03d}"
    run_dir.mkdir()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count bags with a YOLO-seg or RF-DETR checkpoint"
    )
    parser.add_argument("source", help="video file or stream URL")
    parser.add_argument("--out", type=Path, default=Path("out/seg"),
                        help="output root; each run is saved in the next run_NNN subfolder")
    parser.add_argument("--config", help="JSON config for zones and counter")
    parser.add_argument("--weights", required=True,
                        help="YOLO-seg .pt or RF-DETR .pth checkpoint (detection or segmentation)")
    parser.add_argument("--backend", choices=("auto", "yolo", "rfdetr"), default="auto",
                        help="detector backend; auto uses rfdetr for .pth/.ckpt and "
                             "RF-DETR-exported .onnx (detected via metadata), else yolo")
    parser.add_argument("--device", default=None, help="cpu, cuda, cuda:0, or mps")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--tracker-max-age", type=int, default=None)
    parser.add_argument("--confirm-frames", type=int, default=None,
                        help="frames the bag must stay in the destination zone after crossing (default 5)")
    parser.add_argument("--min-cross-travel", type=float, default=None,
                        help="minimum normalised travel after crossing (default 0.02)")
    parser.add_argument("--tail-frames", type=int, default=None,
                        help="tracking-tail length in frames (default 30)")
    parser.add_argument("--line", type=parse_line, default=None, metavar="X1,Y1,X2,Y2")
    parser.add_argument("--select-coordinates", action="store_true",
                        help="select truck/dock zones and count line from the first frame at --start")
    parser.add_argument("--video", action="store_true", help="write annotated.mp4")
    parser.add_argument("--debug", action="store_true",
                        help="write crossings, blocks and revived ids to run debug.log")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--start", type=parse_time, default=0.0)
    parser.add_argument("--duration", type=parse_time, default=0.0)
    parser.add_argument("--end", type=parse_time, default=None)
    parser.add_argument("--fps", type=float, default=None, help="override source FPS for timestamps")
    parser.add_argument("--wall-start", help="camera clock at frame 0, e.g. 2026-06-10T11:35:00")
    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    if args.tracker_max_age is not None and args.tracker_max_age < 0:
        parser.error("--tracker-max-age must be non-negative")
    if args.confirm_frames is not None and args.confirm_frames < 1:
        parser.error("--confirm-frames must be at least 1")
    if args.min_cross_travel is not None and args.min_cross_travel < 0:
        parser.error("--min-cross-travel must be non-negative")
    if args.tail_frames is not None and args.tail_frames < 2:
        parser.error("--tail-frames must be at least 2")
    if args.duration and args.end is not None:
        parser.error("use either --duration or --end, not both")
    if args.end is not None:
        if args.end <= args.start:
            parser.error("--end must be greater than --start")
        duration = args.end - args.start
    else:
        duration = args.duration
    if args.max_frames and duration:
        parser.error("use either --max-frames or --duration, not both")
    if args.select_coordinates and args.line is not None:
        parser.error("do not combine --select-coordinates with --line")

    backend = args.backend
    if backend == "auto":
        backend = "rfdetr" if is_rfdetr_weights(args.weights) else "yolo"

    cfg = Config.load(args.config)
    cfg.detector.weights = args.weights
    cfg.detector.backend = backend
    if args.device is not None:
        cfg.detector.device = args.device
    if args.conf is not None:
        if not 0 <= args.conf <= 1:
            parser.error("--conf must be between 0 and 1")
        cfg.detector.conf = args.conf
    if args.resolution is not None:
        cfg.detector.resolution = args.resolution
    if args.iou is not None:
        cfg.detector.iou = args.iou
    if args.tracker_max_age is not None:
        cfg.detector.tracker_max_age = args.tracker_max_age
    if args.confirm_frames is not None:
        cfg.counter.confirm_frames = args.confirm_frames
    if args.min_cross_travel is not None:
        cfg.counter.min_cross_travel = args.min_cross_travel
    if args.tail_frames is not None:
        cfg.detector.tail_frames = args.tail_frames
    if args.line is not None:
        cfg.zones.cross_line = args.line
    if args.select_coordinates:
        capture = cv2.VideoCapture(args.source)
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video source: {args.source}")
        fps = args.fps or capture.get(cv2.CAP_PROP_FPS) or 8.0
        capture.release()
        selection_frame = round(args.start * fps)
        selected = select_video_zones(args.source, selection_frame)["zones"]
        cfg.zones = Zones(
            truck=[tuple(point) for point in selected["truck"]],
            dock=[tuple(point) for point in selected["dock"]],
            cross_line=selected["cross_line"],
        )

    if backend == "rfdetr":
        model = RfDetrSegDetector(cfg.detector.weights, cfg.detector.device)
    else:
        model = YoloSegDetector(cfg.detector.weights, cfg.detector.device, cfg.detector.resolution)
    run_out = _next_run_dir(args.out)
    if args.debug:
        logging.basicConfig(
            filename=run_out / "debug.log", filemode="w", level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    if args.select_coordinates:
        (run_out / "selected_zones.json").write_text(
            json.dumps({"zones": selected}, indent=2) + "\n"
        )
    print(f"Output directory: {run_out}", flush=True)
    pipeline = Pipeline(cfg, run_out, save_video=args.video,
                        wall_start=datetime.fromisoformat(args.wall_start) if args.wall_start else None,
                        source_fps=args.fps, model=model)
    summary = pipeline.run(args.source, max_frames=args.max_frames,
                           start_s=args.start, duration_s=duration)
    print(f"frames={summary.frames} loaded={summary.loaded} unloaded={summary.unloaded} "
          f"on_truck={summary.on_truck}")
    print(f"events: {summary.events_csv}")


if __name__ == "__main__":
    main()
