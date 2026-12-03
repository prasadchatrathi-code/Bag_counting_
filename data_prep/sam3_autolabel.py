"""Auto-label bag masks with SAM 3 running locally.

Writes a YOLO-segmentation dataset (polygons) plus compatible 5-column YOLO
boxes derived from the same masks.

Examples:
    # smoke test on a CPU-only machine
    .venv/bin/python data_prep/sam3_autolabel.py clips/full_1fps.mp4 \
        --out data_prep/work/smoke --device cpu --image-size 560 --batch-size 1 \
        --limit 5 --preview

    # real run on a CUDA machine
    .venv/bin/python data_prep/sam3_autolabel.py clips/full_1fps.mp4 \
        --out data_prep/dataset --config data_prep/config/prompts.yaml \
        --device cuda --dtype bfloat16 --image-size 1008 --batch-size 2 \
        --fps 1.0 --save-masks --preview

Before the first run on a new machine:
    # No HF login needed for the default unsloth/sam3.1 checkpoint.
    # See data_prep/prompt.md for exactly what "bag" means in this dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from huggingface_hub.utils import GatedRepoError
from transformers import Sam3Config, Sam3Model, Sam3Processor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "prompts.yaml"
DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "prompt.md"
SPEC_START = "<!-- SAM3_SPEC_START -->"
SPEC_END = "<!-- SAM3_SPEC_END -->"


# --------------------------------------------------------------------------- config


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def class_cfg(cfg: dict) -> dict:
    classes = cfg.get("classes") or {0: {"name": "bag"}}
    return classes[0] if isinstance(classes, dict) and 0 in classes else next(iter(classes.values()))


def load_prompt_spec(path: Path) -> dict:
    """Read the marked YAML block from prompt.md. Missing file/block = empty spec."""
    if not path or not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    start, end = text.find(SPEC_START), text.find(SPEC_END)
    if start < 0 or end < 0 or end <= start:
        return {}
    match = re.search(r"```ya?ml\s*\n(.*?)```", text[start:end], re.S | re.I)
    if not match:
        return {}
    data = yaml.safe_load(match.group(1)) or {}
    if not isinstance(data, dict):
        raise ValueError(f"prompt spec must be a YAML mapping: {path}")
    return data


def spec_list(spec: dict, key: str) -> list[str]:
    value = spec.get(key) or []
    if isinstance(value, str):
        value = [value]
    return [str(item).strip() for item in value if str(item).strip()]


# --------------------------------------------------------------------------- inputs


def _sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def iter_inputs(source: Path, out_dir: Path, fps: float):
    """Yield dicts with id, PIL image, sha1 and frame index (memory-friendly)."""
    seen: set[str] = set()
    if source.is_dir():
        resolved_out = out_dir.resolve()
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and resolved_out not in p.resolve().parents
        )
        for path in files:
            digest = _sha1_bytes(path.read_bytes())
            if digest in seen:
                continue
            seen.add(digest)
            rel = path.relative_to(source).with_suffix("")
            yield {
                "id": str(rel).replace(os.sep, "/"),
                "image": Image.open(path).convert("RGB"),
                "sha1": digest,
                "frame": None,
                "source": str(path),
            }
        return

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {source}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    stride = max(1, round(source_fps / fps)) if fps > 0 and source_fps > 0 else 1
    stem = source.stem
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride == 0:
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                digest = _sha1_bytes(buf.tobytes()) if ok_enc else f"frame{frame_index}"
                if digest not in seen:
                    seen.add(digest)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    yield {
                        "id": f"{stem}_{frame_index:08d}",
                        "image": Image.fromarray(rgb),
                        "sha1": digest,
                        "frame": frame_index,
                        "source": str(source),
                    }
            frame_index += 1
    finally:
        cap.release()


def count_inputs(source: Path, out_dir: Path, fps: float) -> int:
    if source.is_dir():
        resolved_out = out_dir.resolve()
        return sum(
            1 for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            and resolved_out not in p.resolve().parents
        )
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {source}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    stride = max(1, round(source_fps / fps)) if fps > 0 and source_fps > 0 else 1
    return (total + stride - 1) // stride if total else 0


def split_for(sha1: str, train_ratio: float, seed: int) -> str:
    key = hashlib.sha1(f"{seed}:{sha1}".encode()).hexdigest()
    return "train" if int(key[:8], 16) / 0xFFFFFFFF < train_ratio else "val"


# ------------------------------------------------------------------- mask utilities


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def nms(instances: list[dict], iou_threshold: float) -> list[dict]:
    order = sorted(range(len(instances)), key=lambda i: instances[i]["score"], reverse=True)
    kept: list[dict] = []
    for i in order:
        if all(mask_iou(instances[i]["mask"], k["mask"]) <= iou_threshold for k in kept):
            kept.append(instances[i])
    return kept


def mask_to_polygon(mask: np.ndarray, width: int, height: int, c: dict) -> tuple[np.ndarray, float] | None:
    """Return the largest valid outer contour (pixel coords) and its area fraction."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        frac = area / max(1, width * height)
        if not (c["min_area_frac"] <= frac <= c["max_area_frac"]):
            continue
        poly = cv2.approxPolyDP(
            contour, c["polygon_epsilon"] * cv2.arcLength(contour, True), True
        ).reshape(-1, 2)
        if len(poly) < 3:
            continue
        if best is None or area > best[1]:
            best = (poly, area)
    return (best[0], best[1] / max(1, width * height)) if best is not None else None


def yolo_lines(instances: list[dict], width: int, height: int, c: dict):
    """Return (segment_lines, box_lines, scored_instances)."""
    seg_lines: list[str] = []
    box_lines: list[str] = []
    scored: list[dict] = []
    for inst in instances:
        result = mask_to_polygon(inst["mask"], width, height, c)
        if result is None:
            continue
        poly, area_frac = result
        xs = np.clip(poly[:, 0], 0, width - 1).astype(float)
        ys = np.clip(poly[:, 1], 0, height - 1).astype(float)
        seg_lines.append(
            "0 " + " ".join(f"{x / width:.6f} {y / height:.6f}" for x, y in zip(xs, ys))
        )
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        box_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        scored.append({
            "class": 0,
            "score": round(float(inst["score"]), 6),
            "area_frac": round(float(area_frac), 6),
            "prompt": inst["prompt"],
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in zip(xs, ys)],
        })
    return seg_lines, box_lines, scored


def save_preview(image: Image.Image, instances: list[dict], path: Path) -> None:
    overlay = image.convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    # Dark fills so detections read clearly on bright sacks/backgrounds.
    dark_colors = [
        (110, 0, 0),      # dark red
        (0, 60, 120),     # dark blue
        (0, 90, 45),      # dark green
        (120, 60, 0),     # dark amber/brown
        (75, 0, 100),     # dark purple
        (110, 0, 80),     # dark magenta
    ]
    for i, inst in enumerate(instances):
        color = dark_colors[i % len(dark_colors)]
        mask_img = Image.fromarray((inst["mask"].astype(np.uint8) * 255), mode="L")
        layer = Image.new("RGBA", image.size, color + (0,))
        layer.putalpha(mask_img.point(lambda v: int(v * 0.62)))
        overlay = Image.alpha_composite(overlay, layer)
        draw = ImageDraw.Draw(overlay, "RGBA")
        ys, xs = np.nonzero(inst["mask"])
        if len(xs):
            draw.text((int(xs.min()), max(0, int(ys.min()) - 12)),
                      f"{inst['score']:.2f}", fill=(255, 255, 255, 255))
    overlay.convert("RGB").save(path, quality=90)


# --------------------------------------------------------------------------- model


def load_model(args: argparse.Namespace, cfg: dict):
    model_id = cfg.get("model_id", "unsloth/sam3.1")
    image_size = int(args.image_size or cfg.get("image_size", 1008))
    try:
        sam_config = Sam3Config.from_pretrained(model_id)
        sam_config.image_size = image_size
        model = Sam3Model.from_pretrained(model_id, config=sam_config)
        processor = Sam3Processor.from_pretrained(
            model_id, size={"height": image_size, "width": image_size}
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            "Hugging Face token is valid, but this account is not authorized for "
            "facebook/sam3.\nOpen https://huggingface.co/facebook/sam3 while logged in "
            "as the token owner and click 'Agree and access repository' (or request "
            "access and wait for approval). Then retry."
        ) from exc
    except Exception as exc:  # offline cache / download problems
        raise RuntimeError(
            f"could not load {model_id}: {exc}\n"
            "Accept the model terms at https://huggingface.co/facebook/sam3 "
            "and run `hf auth login` first."
        ) from exc

    dtype = torch.float32 if args.device == "cpu" else getattr(torch, args.dtype)
    model = model.to(device=args.device, dtype=dtype).eval()
    return model, processor


def predict_batch(model, processor, images, prompts, negatives, args, c, neg_iou):
    """Run SAM 3 for positive + hard-negative prompts; return kept masks and rejections."""
    device = model.device
    img_inputs = processor(images=images, return_tensors="pt").to(device)
    original_sizes = img_inputs["original_sizes"].tolist()

    # Vision encoder is the expensive part; compute it once and reuse it for every prompt.
    with torch.inference_mode():
        if hasattr(model, "get_vision_features"):
            vision_embeds = model.get_vision_features(pixel_values=img_inputs.pixel_values)
        else:  # older transformers fallback
            vision_embeds = model.vision_encoder(img_inputs.pixel_values)

    def run_prompts(phrase_list: list[str], kind: str) -> list[list[dict]]:
        found: list[list[dict]] = [[] for _ in images]
        for prompt in phrase_list:
            text_inputs = processor(text=prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(
                    vision_embeds=vision_embeds,
                    input_ids=text_inputs["input_ids"],
                    attention_mask=text_inputs["attention_mask"],
                )
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=args.confidence,
                mask_threshold=args.mask_threshold,
                target_sizes=original_sizes,
            )
            for idx, result in enumerate(results):
                masks = result["masks"].detach().cpu().numpy().astype(np.uint8)
                scores = result["scores"].detach().cpu().tolist()
                for mask, score in zip(masks, scores):
                    found[idx].append({
                        "mask": mask,
                        "score": score,
                        "prompt": prompt,
                        "kind": kind,
                    })
        return found

    positive = run_prompts(prompts, "positive")
    kept = [nms(items, args.iou) if items else [] for items in positive]

    rejected: list[list[dict]] = [[] for _ in images]
    if negatives:
        negative_items = run_prompts(negatives, "negative")
        for idx, instances in enumerate(kept):
            neg_masks = [
                item for item in negative_items[idx]
                if args.min_area <= float(item["mask"].sum()) / max(
                    1, item["mask"].shape[0] * item["mask"].shape[1]
                ) <= args.max_area
            ]
            surviving = []
            for inst in instances:
                overlaps = [
                    (mask_iou(inst["mask"], neg["mask"]), neg["prompt"])
                    for neg in neg_masks
                ]
                best_iou, best_prompt = max(overlaps, default=(0.0, ""))
                if best_iou > neg_iou:
                    rejected[idx].append({
                        "prompt": inst["prompt"],
                        "score": round(float(inst["score"]), 6),
                        "negative_prompt": best_prompt,
                        "overlap_iou": round(float(best_iou), 6),
                    })
                else:
                    surviving.append(inst)
            kept[idx] = surviving

    return kept, original_sizes, rejected


# ----------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="video file or folder of images")
    p.add_argument("--out", type=Path, default=Path("data_prep/dataset"), help="output dataset folder")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config")
    p.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE,
                   help="prompt.md spec (default: data_prep/prompt.md)")
    p.add_argument("--prompt", action="append", default=None, help="positive text prompt (repeatable)")
    p.add_argument("--no-hard-negatives", action="store_true", help="skip the negative prompt pass")
    p.add_argument("--hard-negative-iou", type=float, default=None,
                   help="reject positive masks overlapping negatives above this IoU")
    p.add_argument("--confidence", type=float, default=None, help="instance score threshold (default from spec/config)")
    p.add_argument("--mask-threshold", type=float, default=None, help="mask binarization threshold")
    p.add_argument("--device", default=None, choices=["cpu", "cuda"])
    p.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    p.add_argument("--image-size", type=int, default=None, help="1008 native; 560 for CPU smoke tests")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--fps", type=float, default=None, help="video sampling rate; 0 = every frame")
    p.add_argument("--min-area", type=float, default=None, help="min mask area as fraction of image")
    p.add_argument("--max-area", type=float, default=None, help="max mask area as fraction of image")
    p.add_argument("--iou", type=float, default=None, help="mask NMS IoU threshold")
    p.add_argument("--split", type=float, default=None, help="train ratio (default 0.8)")
    p.add_argument("--seed", type=int, default=None, help="split seed (default 42)")
    p.add_argument("--save-masks", action="store_true", help="write raw .npz masks")
    p.add_argument("--preview", action="store_true", help="write overlay JPEG previews")
    p.add_argument("--limit", type=int, default=None, help="process at most N images")
    p.add_argument("--dry-run", action="store_true", help="validate input/config without loading the model")
    p.add_argument("--overwrite", action="store_true", help="re-label images that already have labels")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.exists():
        print(f"error: input does not exist: {args.input}", file=sys.stderr)
        return 2
    if not args.input.is_dir() and args.input.suffix.lower() not in VIDEO_EXTENSIONS:
        print("error: input must be a video file or a folder of images", file=sys.stderr)
        return 2
    if not args.config.exists():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    spec = load_prompt_spec(args.prompt_file)
    c = class_cfg(cfg)
    args.device = args.device or cfg.get("device", "cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("warning: CUDA requested but unavailable; falling back to CPU", file=sys.stderr)
        args.device = "cpu"
    args.dtype = args.dtype or cfg.get("dtype", "bfloat16")
    args.image_size = args.image_size or cfg.get("image_size", 1008)
    args.batch_size = args.batch_size or cfg.get("batch_size", 2)
    args.fps = args.fps if args.fps is not None else (cfg.get("input") or {}).get("fps", 1.0)
    args.confidence = args.confidence if args.confidence is not None else float(
        spec.get("threshold", c.get("threshold", 0.5))
    )
    args.mask_threshold = args.mask_threshold if args.mask_threshold is not None else float(
        spec.get("mask_threshold", c.get("mask_threshold", 0.5))
    )
    args.min_area = args.min_area if args.min_area is not None else float(
        spec.get("min_area_frac", c.get("min_area_frac", 0.0005))
    )
    args.max_area = args.max_area if args.max_area is not None else float(
        spec.get("max_area_frac", c.get("max_area_frac", 0.25))
    )
    args.iou = args.iou if args.iou is not None else float(
        spec.get("nms_iou", c.get("nms_iou", 0.65))
    )
    args.hard_negative_iou = args.hard_negative_iou if args.hard_negative_iou is not None else float(
        spec.get("hard_negative_iou", 0.30)
    )
    split_cfg = cfg.get("split") or {}
    args.split = args.split if args.split is not None else float(split_cfg.get("train_ratio", 0.8))
    args.seed = args.seed if args.seed is not None else int(split_cfg.get("seed", 42))

    # prompt.md is the source of truth; config/CLI are fallbacks/overrides.
    prompts = args.prompt or spec_list(spec, "positive_prompts") or list(
        c.get("prompts", ["bag", "white sack"])
    )
    negatives = [] if args.no_hard_negatives else spec_list(spec, "negative_prompts")
    class_name = str(spec.get("class_name", c.get("name", "bag")))
    c = dict(c)
    c.update(min_area_frac=args.min_area, max_area_frac=args.max_area,
             polygon_epsilon=float(spec.get("polygon_epsilon", c.get("polygon_epsilon", 0.002))))

    if args.dry_run:
        total = count_inputs(args.input, args.out, args.fps)
        if args.limit:
            total = min(total, args.limit)
        print(f"dry run: {total} images would be processed from {args.input}")
        print(f"positive: {prompts} | negatives: {negatives} (IoU > {args.hard_negative_iou})")
        print(f"device: {args.device} | image size: {args.image_size} | spec: {args.prompt_file}")
        return 0

    out = args.out.resolve()
    splits = ("train", "val")
    for split in splits:
        for sub in ("images", "labels", "labels_box"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        if args.save_masks:
            (out / "masks" / split).mkdir(parents=True, exist_ok=True)
    if args.preview:
        (out / "previews").mkdir(parents=True, exist_ok=True)

    (out / "data_seg.yaml").write_text(
        f"path: .\ntrain: images/train\nval: images/val\nnames:\n  0: {class_name}\n", encoding="utf-8"
    )
    (out / "data.yaml").write_text(
        f"path: .\ntrain: images/train\nval: images/val\nnames:\n  0: {class_name}\n", encoding="utf-8"
    )
    (out / "run_config.json").write_text(json.dumps({
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": cfg.get("model_id", "unsloth/sam3.1"),
        "prompt_file": str(args.prompt_file),
        "class_name": class_name,
        "positive_prompts": prompts,
        "negative_prompts": negatives,
        "hard_negative_iou": args.hard_negative_iou,
        "device": args.device,
        "dtype": args.dtype if args.device != "cpu" else "float32",
        "image_size": args.image_size,
        "threshold": args.confidence,
        "mask_threshold": args.mask_threshold,
        "min_area_frac": args.min_area,
        "max_area_frac": args.max_area,
        "nms_iou": args.iou,
        "fps": args.fps,
        "train_ratio": args.split,
        "seed": args.seed,
        "source": str(args.input.resolve()),
    }, indent=2), encoding="utf-8")

    # Fail fast with actionable instructions: facebook/sam3 is gated.
    try:
        from huggingface_hub import get_token
        token_present = bool(get_token())
    except ImportError:
        token_present = bool(os.environ.get("HF_TOKEN"))
    gated_model = cfg.get("model_id", "unsloth/sam3.1") in {"facebook/sam3", "facebook/sam3.1"}
    if gated_model and not token_present:
        raise SystemExit(
            "No Hugging Face token found. facebook/sam3 is a gated model.\n"
            "1. Open https://huggingface.co/facebook/sam3 while logged in to Hugging Face\n"
            "   and click 'Agree and access repository'.\n"
            "2. Create a read token at https://huggingface.co/settings/tokens.\n"
            "3. Run `hf auth login` and paste it, or set `export HF_TOKEN=hf_...`.\n"
            "4. Verify with `hf auth whoami`, then rerun this command.\n"
            "   Token cache: ~/.cache/huggingface/token"
        )

    print(f"Loading SAM 3 ({cfg.get('model_id', 'unsloth/sam3.1')}) on {args.device}...", flush=True)
    model, processor = load_model(args, cfg)
    print(f"Inference ready. prompts={prompts}", flush=True)

    metadata: dict = {}
    processed = skipped = instances_total = 0
    started = time.time()
    item_iter = iter_inputs(args.input, out, args.fps)
    if args.limit:
        item_iter = itertools.islice(item_iter, args.limit)

    while True:
        batch = list(itertools.islice(item_iter, max(1, args.batch_size)))
        if not batch:
            break
        todo = []
        for item in batch:
            split = split_for(item["sha1"], args.split, args.seed)
            label_path = out / "labels" / split / f"{item['id']}.txt"
            image_path = out / "images" / split / f"{item['id']}.jpg"
            if label_path.exists() and image_path.exists() and not args.overwrite:
                skipped += 1
                continue
            todo.append((item, split))

        if not todo:
            continue

        collected, original_sizes, rejected = predict_batch(
            model, processor, [item["image"] for item, _ in todo],
            prompts, negatives, args, c, args.hard_negative_iou,
        )
        for (item, split), (insts, size, rej) in zip(
            todo, zip(collected, original_sizes, rejected)
        ):
            width, height = int(size[1]), int(size[0])
            seg_lines, box_lines, scored = yolo_lines(insts, width, height, c)
            image_path = out / "images" / split / f"{item['id']}.jpg"
            seg_path = out / "labels" / split / f"{item['id']}.txt"
            box_path = out / "labels_box" / split / f"{item['id']}.txt"
            for path in (image_path, seg_path, box_path):
                path.parent.mkdir(parents=True, exist_ok=True)
            item["image"].save(image_path, quality=95)
            seg_path.write_text(
                "\n".join(seg_lines) + ("\n" if seg_lines else ""), encoding="utf-8"
            )
            box_path.write_text(
                "\n".join(box_lines) + ("\n" if box_lines else ""), encoding="utf-8"
            )
            if args.save_masks and insts:
                mask_path = out / "masks" / split / f"{item['id']}.npz"
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    mask_path,
                    masks=np.stack([i["mask"] for i in insts]),
                    scores=np.array([i["score"] for i in insts]),
                )
            if args.preview:
                preview_name = item["id"].replace("/", "__") + ".jpg"
                save_preview(item["image"], insts, out / "previews" / preview_name)
            metadata[item["id"]] = {
                "split": split,
                "sha1": item["sha1"],
                "frame": item["frame"],
                "source": item["source"],
                "instances": scored,
                "rejected_by_negative": rej,
            }
            processed += 1
            instances_total += len(seg_lines)
            if processed % 25 == 0:
                print(f"Labeled {processed} images; {instances_total} bag instances", flush=True)

    (out / "labels_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    elapsed = time.time() - started
    print(
        f"Done. {processed} images labeled, {skipped} skipped, "
        f"{instances_total} bag instances in {elapsed:.1f}s.\n"
        f"Dataset: {out}\nSeg YAML: {out / 'data_seg.yaml'}\nBox YAML: {out / 'data.yaml'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
