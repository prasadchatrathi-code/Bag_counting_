"""Standalone Colab-friendly YOLO bag counter with line-gated zone events.

Example (in Colab after installing ultralytics):
  !python /content/colab_yolo_count.py \
    --source "/content/drive/MyDrive/Paramesu Bags Loading video.mp4" \
    --weights "/content/drive/MyDrive/best.pt" \
    --out "/content/drive/MyDrive/bags_yolo_colab" --conf 0.30 --device 0

An event is counted only after one tracked bag has settled in one zone, crossed
the finite count-line segment, and settled in the other zone. The default zones
and line are the project's bag-counting scene coordinates. Override them with
normalized JSON coordinate arrays using --truck, --dock, and --line.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# Project scene defaults, normalized to 0..1. The line matches the recent run.
TRUCK_DEFAULT = [[0.42, 0.0], [0.60, 0.0], [0.64, 0.64], [0.33, 0.64]]
DOCK_DEFAULT = [[0.28, 0.72], [0.78, 0.72], [0.78, 1.0], [0.28, 1.0]]
LINE_DEFAULT = [[0.8025, 0.68], [0.3025, 0.68]]


def zone_at(point: tuple[float, float], truck: np.ndarray, dock: np.ndarray) -> str:
    if cv2.pointPolygonTest(truck, point, False) >= 0:
        return "truck"
    if cv2.pointPolygonTest(dock, point, False) >= 0:
        return "dock"
    return "transit"


def crossed_segment(old: tuple[float, float], new: tuple[float, float],
                    a: np.ndarray, b: np.ndarray) -> bool:
    """True when the movement crosses the finite line segment a..b."""
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 1e-9:
        return False
    d0 = float(v[0] * (old[1] - a[1]) - v[1] * (old[0] - a[0]))
    d1 = float(v[0] * (new[1] - a[1]) - v[1] * (new[0] - a[0]))
    if d0 == 0 or d1 == 0 or d0 * d1 >= 0:
        return False
    fraction = d0 / (d0 - d1)
    intersection = np.asarray(old, dtype=np.float32) + fraction * (
        np.asarray(new, dtype=np.float32) - np.asarray(old, dtype=np.float32)
    )
    along = float(np.dot(intersection - a, v) / (length * length))
    return 0.0 <= along <= 1.0


def points_arg(value: str, expected: int) -> np.ndarray:
    try:
        data = json.loads(value)
        points = np.asarray(data, dtype=np.float32)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected JSON array of {expected} [x,y] points") from exc
    if points.shape != (expected, 2) or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise argparse.ArgumentTypeError(f"expected {expected} normalized [x,y] points in 0..1")
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO bag counting on line-gated zone transitions")
    ap.add_argument("--source", required=True, help="video path (Colab /content or mounted Drive path)")
    ap.add_argument("--weights", required=True, help="Ultralytics YOLO11 .pt or .onnx file")
    ap.add_argument("--out", default="/content/bags_yolo", help="output folder")
    ap.add_argument("--class-name", default="bag", help="YOLO class name to count")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="Colab GPU 0, or cpu")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=0, help="absolute end time in seconds; 0 means video end")
    ap.add_argument("--max-frames", type=int, default=0, help="optional frame cap; 0 means no cap")
    ap.add_argument("--dwell", type=int, default=3,
                    help="consecutive observed frames required to settle in a zone")
    ap.add_argument("--crossing-max-frames", type=int, default=90,
                    help="maximum frames from line crossing to destination-zone settle")
    ap.add_argument("--truck", type=lambda s: points_arg(s, 4), default=np.asarray(TRUCK_DEFAULT, np.float32),
                    help="truck polygon JSON: four normalized [x,y] points")
    ap.add_argument("--dock", type=lambda s: points_arg(s, 4), default=np.asarray(DOCK_DEFAULT, np.float32),
                    help="dock polygon JSON: four normalized [x,y] points")
    ap.add_argument("--line", type=lambda s: points_arg(s, 2), default=np.asarray(LINE_DEFAULT, np.float32),
                    help="count line JSON: two normalized [x,y] endpoints")
    args = ap.parse_args()

    source, weights, out = Path(args.source), Path(args.weights), Path(args.out)
    if not source.is_file():
        ap.error(f"video not found: {source}")
    if not weights.is_file():
        ap.error(f"YOLO weights not found: {weights}")
    if not 0 <= args.conf <= 1 or args.dwell < 1 or args.crossing_max_frames < 1:
        ap.error("conf must be 0..1; dwell and crossing-max-frames must be positive")
    if args.start < 0 or args.end < 0 or (args.end and args.end <= args.start):
        ap.error("times must be non-negative and end must be after start")

    model = YOLO(str(weights))
    names = model.names
    name_map = {str(v).lower(): int(k) for k, v in names.items()} if isinstance(names, dict) \
        else {str(v).lower(): i for i, v in enumerate(names)}
    if args.class_name.lower() not in name_map:
        ap.error(f"class {args.class_name!r} not found; model classes: {names}")
    bag_class = name_map[args.class_name.lower()]

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        ap.error(f"cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first_frame = int(round(args.start * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    end_frame = int(round(args.end * fps)) if args.end else total_frames
    truck = args.truck.astype(np.float32)
    dock = args.dock.astype(np.float32)
    line = args.line.astype(np.float32)
    line_px = np.round(line * [width, height]).astype(int)
    truck_px = np.round(truck * [width, height]).astype(int)
    dock_px = np.round(dock * [width, height]).astype(int)

    out.mkdir(parents=True, exist_ok=True)
    csv_path, video_path = out / "events.csv", out / "annotated.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        ap.error(f"cannot create annotated video: {video_path}")

    # Per-track state; IDs are supplied by Ultralytics ByteTrack.
    states: dict[int, dict] = {}
    events: list[dict] = []
    frame_idx = first_frame
    processed = 0
    with csv_path.open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=["event", "track_id", "frame", "time_s", "direction", "x", "y"])
        csv_writer.writeheader()
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (end_frame and frame_idx >= end_frame) or (args.max_frames and processed >= args.max_frames):
                    break
                result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                                     imgsz=args.imgsz, device=args.device, classes=[bag_class],
                                     verbose=False)[0]
                annotated = frame.copy()
                cv2.polylines(annotated, [truck_px], True, (255, 160, 0), 2)
                cv2.polylines(annotated, [dock_px], True, (0, 200, 255), 2)
                cv2.line(annotated, tuple(line_px[0]), tuple(line_px[1]), (0, 255, 255), 3)
                ids = result.boxes.id if result.boxes is not None else None
                if result.boxes is not None and ids is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = ids.int().cpu().tolist()
                    for box, tid in zip(boxes, track_ids):
                        x1, y1, x2, y2 = box
                        point = ((x1 + x2) * 0.5 / width, (y1 + y2) * 0.5 / height)
                        current_zone = zone_at(point, truck, dock)
                        st = states.setdefault(tid, {
                            "last_point": None, "crossing": None,
                            "stable_zone": None, "pending_zone": None, "pending_n": 0,
                        })
                        if st["last_point"] is not None and crossed_segment(st["last_point"], point, line[0], line[1]):
                            previous_side = np.cross(line[1] - line[0], np.asarray(st["last_point"]) - line[0])
                            new_side = np.cross(line[1] - line[0], np.asarray(point) - line[0])
                            direction = "loaded" if (previous_side > 0) == (new_side > 0) else "unloaded"
                            # Resolve direction from actual zones when possible.
                            if st["stable_zone"] == "dock":
                                direction = "loaded"
                            elif st["stable_zone"] == "truck":
                                direction = "unloaded"
                            st["crossing"] = (frame_idx, direction)
                        st["last_point"] = point

                        if current_zone == "transit":
                            st["pending_zone"], st["pending_n"] = None, 0
                        elif current_zone == st["pending_zone"]:
                            st["pending_n"] += 1
                        else:
                            st["pending_zone"], st["pending_n"] = current_zone, 1

                        if st["pending_n"] >= args.dwell:
                            destination = st["pending_zone"]
                            origin = st["stable_zone"]
                            if origin in ("dock", "truck") and destination in ("dock", "truck") and origin != destination:
                                crossing = st["crossing"]
                                expected = "loaded" if origin == "dock" else "unloaded"
                                if crossing and crossing[1] == expected and frame_idx - crossing[0] <= args.crossing_max_frames:
                                    row = {"event": len(events) + 1, "track_id": tid,
                                           "frame": frame_idx, "time_s": round(frame_idx / fps, 2),
                                           "direction": expected, "x": round(point[0], 4), "y": round(point[1], 4)}
                                    events.append(row)
                                    csv_writer.writerow(row)
                                    f.flush()
                                    st["crossing"] = None
                            st["stable_zone"] = destination

                        color = (0, 255, 0)
                        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(annotated, f"bag {tid}", (int(x1), max(20, int(y1) - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                loaded = sum(e["direction"] == "loaded" for e in events)
                unloaded = sum(e["direction"] == "unloaded" for e in events)
                cv2.rectangle(annotated, (0, 0), (500, 32), (0, 0, 0), -1)
                cv2.putText(annotated, f"loaded={loaded} unloaded={unloaded} on_truck={loaded-unloaded}",
                            (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                writer.write(annotated)
                frame_idx += 1
                processed += 1
        finally:
            cap.release()
            writer.release()

    summary = {"video": str(source), "weights": str(weights), "frames": processed,
               "start_s": args.start, "loaded": sum(e["direction"] == "loaded" for e in events),
               "unloaded": sum(e["direction"] == "unloaded" for e in events),
               "on_truck": sum(e["direction"] == "loaded" for e in events) -
                           sum(e["direction"] == "unloaded" for e in events),
               "events": len(events), "events_csv": str(csv_path), "annotated_video": str(video_path),
               "counting_rule": "count only after tracked line crossing and settled zone transition"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
