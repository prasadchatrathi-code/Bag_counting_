"""Export a fine-tuned YOLO11 checkpoint (.pt) to ONNX.

Usage:
  mise run export -- --weights runs/detect/bags11/weights/best.pt \
                      --out exports/yolo11n --resolution 640 --device cpu

Run inference on the exported artifact with:
  mise run count -- clips/demo.mp4 \
    --weights exports/yolo11n/best.onnx --backend onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a YOLO11 checkpoint to ONNX")
    ap.add_argument("--weights", type=Path, required=True, help="YOLO11 .pt checkpoint")
    ap.add_argument("--out", type=Path, default=Path("exports/bags_onnx"))
    ap.add_argument("--resolution", type=int, default=640,
                    help="square export size")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.weights.suffix.lower() not in {".pt"}:
        raise SystemExit(f"expected a YOLO11 .pt checkpoint, got {a.weights}")
    if not a.weights.exists():
        raise SystemExit(f"checkpoint not found: {a.weights}")
    model = YOLO(str(a.weights))
    exported = model.export(
        format="onnx",
        imgsz=a.resolution,
        opset=a.opset,
        device=a.device,
    )
    out = Path(exported)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / out.name
    if out.resolve() != target.resolve():
        out.replace(target)
        out = target
    print(f"exported ONNX artifact: {out}")
    print(f"count with: mise run count -- <video> --weights {out} --backend onnx --device {a.device}")


if __name__ == "__main__":
    main()
