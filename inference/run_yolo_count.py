#!/usr/bin/env python
"""Run the bag-counting pipeline with an Ultralytics YOLO11 .pt or ONNX model.

Example:
  mise exec -- python inference/run_yolo_count.py \
    "/path/to/video.mp4" --weights "/path/to/best.pt" --out out/yolo_run \
    --conf 0.65 --start 1hr28m00 --end 1hr29m28 --device cpu --video
"""
from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass
import re

import cv2
import numpy as np
from ultralytics import YOLO

from bagcount.config import Config
from bagcount.pipeline import Pipeline, parse_time


@dataclass
class YoloDetections:
    xyxy: np.ndarray
    class_id: np.ndarray

    def __len__(self) -> int:
        return len(self.xyxy)


class YoloDetector:
    """Adapt Ultralytics results to the detector interface used by Pipeline."""

    def __init__(self, weights: str, device: str, imgsz: int):
        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz
        self.backend = "ultralytics-yolo"
        names = self.model.names
        self.class_names = names if isinstance(names, dict) else list(names)

    def predict(self, image_rgb: np.ndarray, threshold: float, shape=None):
        kwargs = {"source": cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                  "conf": threshold, "device": self.device,
                  "imgsz": self.imgsz, "verbose": False}
        result = self.model.predict(**kwargs)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return YoloDetections(np.empty((0, 4)), np.empty((0,), dtype=int))
        return YoloDetections(result.boxes.xyxy.cpu().numpy(),
                              result.boxes.cls.cpu().numpy().astype(int))


def next_run_dir(base: Path) -> Path:
    """Return the next unused runN child directory, preserving previous runs."""
    base.mkdir(parents=True, exist_ok=True)
    ids = [int(m.group(1)) for child in base.iterdir()
           if (m := re.fullmatch(r"run(\d+)", child.name)) and child.is_dir()]
    return base / f"run{max(ids, default=0) + 1}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Count bags with Ultralytics YOLO11")
    ap.add_argument("source", help="video file")
    ap.add_argument("--weights", required=True, help="YOLO11 .pt or .onnx weights")
    ap.add_argument("--out", type=Path, default=Path("out/yolo_run"))
    ap.add_argument("--config", help="JSON file containing the project's zones/counter settings")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu", help="cpu, 0, cuda:0, etc.")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="YOLO inference image size (default: 640)")
    ap.add_argument("--start", type=parse_time, default=0.0)
    ap.add_argument("--end", type=parse_time)
    ap.add_argument("--duration", type=parse_time, default=0.0)
    ap.add_argument("--video", action="store_true", help="save annotated.mp4")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--bag-class", default="bag", help="class name to count (default: bag)")
    args = ap.parse_args()
    if not 0 <= args.conf <= 1:
        ap.error("--conf must be between 0 and 1")
    if args.end is not None and args.duration:
        ap.error("use either --end or --duration")
    if args.end is not None:
        if args.end <= args.start:
            ap.error("--end must be greater than --start")
        duration = args.end - args.start
    else:
        duration = args.duration

    cfg = Config.load(args.config)
    cfg.detector.weights = str(Path(args.weights).expanduser())
    cfg.detector.backend = "yolo" if str(args.weights).lower().endswith(".pt") else "onnx"
    cfg.detector.device = args.device
    cfg.detector.conf = args.conf
    cfg.detector.bag_class = args.bag_class
    model = YoloDetector(cfg.detector.weights, args.device, args.imgsz)
    run_out = next_run_dir(args.out)
    pipeline = Pipeline(cfg, run_out, save_video=args.video, model=model)
    summary = pipeline.run(args.source, max_frames=args.max_frames,
                           start_s=args.start, duration_s=duration)
    print(f"YOLO counts: loaded={summary.loaded} unloaded={summary.unloaded} "
          f"on_truck={summary.on_truck}; outputs: {run_out}")


if __name__ == "__main__":
    main()
