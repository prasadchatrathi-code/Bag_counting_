"""Create YOLO labels for white sack bags with Grounding DINO.

Examples:
    python data_prep/dino_labeling.py /path/to/video.mp4 --out datasets/v3
    python data_prep/dino_labeling.py /path/to/image_folder --out datasets/v3 --confidence 0.30

Outputs are written to ``OUT/images`` and ``OUT/labels`` with a one-class
``OUT/data.yaml`` (class 0: sack).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


MODEL_ID = "IDEA-Research/grounding-dino-base"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def label_image(image_path: Path, image_out: Path, label_out: Path,
                processor, model, device: str, prompt: str, confidence: float) -> int:
    """Run Grounding DINO and write one YOLO label file for an image."""
    image_out.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=confidence,
        text_threshold=min(0.25, confidence),
        target_sizes=[(height, width)],
    )[0]

    lines = []
    for box in result["boxes"].detach().cpu().tolist():
        x1, y1, x2, y2 = box
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    # Keep a self-contained dataset: copy the image and write a matching label,
    # including an empty label file when no sack is detected.
    image.save(image_out, quality=95)
    label_out.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounding DINO white-sack labeling")
    parser.add_argument("input", type=Path, help="video file or folder of images")
    parser.add_argument("--out", type=Path, default=Path("datasets/white_sacks"),
                        help="output dataset folder (default: datasets/white_sacks)")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="video sampling rate; use 0 to label every frame")
    parser.add_argument("--confidence", type=float, default=0.30,
                        help="detection confidence threshold")
    parser.add_argument("--device", default="cpu", help="inference device: cpu or cuda")
    parser.add_argument("--prompt", default="white sack.", help="Grounding DINO text prompt")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"input does not exist: {args.input}")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.fps < 0:
        parser.error("--fps must be non-negative")
    if not args.input.is_dir() and args.input.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}:
        parser.error("input must be a video file or a folder of images")

    image_root = args.out / "images"
    label_root = args.out / "labels"
    image_root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading Grounding DINO ({MODEL_ID}) on {args.device}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(args.device).eval()

    processed = detections = 0
    if args.input.is_dir():
        output_path = args.out.resolve()
        files = sorted(p for p in args.input.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                       and output_path not in p.resolve().parents)
        if not files:
            parser.error(f"no supported images found in {args.input}")
        for source in files:
            relative = source.relative_to(args.input)
            image_out = image_root / relative
            label_out = label_root / relative.with_suffix(".txt")
            detections += label_image(source, image_out, label_out, processor, model,
                                      args.device, args.prompt, args.confidence)
            processed += 1
            if processed % 25 == 0:
                print(f"Images labeled: {processed}/{len(files)}; sack boxes: {detections}", flush=True)
    else:
        cap = cv2.VideoCapture(str(args.input))
        if not cap.isOpened():
            parser.error(f"could not open video: {args.input}")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, round(source_fps / args.fps)) if args.fps > 0 and source_fps > 0 else 1
        stem = args.input.stem
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image_name = f"{stem}_{frame_index:08d}.jpg"
                staged = args.out / ".current_frame.jpg"
                image.save(staged, quality=95)
                detections += label_image(staged, image_root / image_name,
                                          label_root / f"{Path(image_name).stem}.txt",
                                          processor, model, args.device, args.prompt,
                                          args.confidence)
                staged.unlink(missing_ok=True)
                processed += 1
                if processed % 25 == 0:
                    total_samples = (total_frames + stride - 1) // stride if total_frames else "?"
                    print(f"Video frames labeled: {processed}/{total_samples}; sack boxes: {detections}", flush=True)
            frame_index += 1
        cap.release()

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: sack\n"
    )
    print(f"Done. Labeled {processed} images with {detections} sack boxes.")
    print(f"Images: {image_root}\nLabels: {label_root}\nDataset config: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
