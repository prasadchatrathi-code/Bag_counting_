"""Interactively select truck/dock zones and the count line from a video frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def normalize_points(points: list[tuple[int, int]], width: int, height: int) -> list[list[float]]:
    if width <= 0 or height <= 0:
        raise ValueError("frame width and height must be positive")
    return [[round(x / width, 6), round(y / height, 6)] for x, y in points]


def display_dimensions(
    frame_width: int,
    frame_height: int,
    screen_width: int,
    screen_height: int,
) -> tuple[int, int]:
    if min(frame_width, frame_height, screen_width, screen_height) <= 0:
        raise ValueError("frame and display dimensions must be positive")
    available_width = max(1, screen_width - 20)
    available_height = max(1, screen_height - 80)
    scale = min(available_width / frame_width, available_height / frame_height)
    return max(1, round(frame_width * scale)), max(1, round(frame_height * scale))


def map_display_point(
    x: int,
    y: int,
    source_width: int,
    source_height: int,
    display_width: int,
    display_height: int,
) -> tuple[int, int]:
    source_x = round(x * source_width / display_width)
    source_y = round(y * source_height / display_height)
    return (
        min(source_width - 1, max(0, source_x)),
        min(source_height - 1, max(0, source_y)),
    )


def get_screen_dimensions() -> tuple[int, int]:
    import tkinter

    root = tkinter.Tk()
    try:
        root.withdraw()
        root.update_idletasks()
        return root.winfo_screenwidth(), root.winfo_screenheight()
    finally:
        root.destroy()


def make_zones_config(
    truck: list[tuple[int, int]],
    dock: list[tuple[int, int]],
    line: list[tuple[int, int]],
    width: int,
    height: int,
) -> dict[str, dict[str, list[list[float]]]]:
    if len(truck) < 3 or len(dock) < 3:
        raise ValueError("truck and dock zones each need at least three points")
    if len(line) != 2 or line[0] == line[1]:
        raise ValueError("count line needs two distinct endpoints")
    return {
        "zones": {
            "truck": normalize_points(truck, width, height),
            "dock": normalize_points(dock, width, height),
            "cross_line": normalize_points(line, width, height),
        }
    }


def select_points(
    frame: np.ndarray,
    title: str,
    min_points: int,
    max_points: int | None = None,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    window = "Counting coordinates"
    frame_height, frame_width = frame.shape[:2]
    screen_width, screen_height = get_screen_dimensions()
    display_width, display_height = display_dimensions(
        frame_width, frame_height, screen_width, screen_height
    )
    scale_x = display_width / frame_width
    scale_y = display_height / frame_height
    interpolation = cv2.INTER_AREA if scale_x < 1 or scale_y < 1 else cv2.INTER_CUBIC
    display_frame = cv2.resize(frame, (display_width, display_height), interpolation=interpolation)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, display_width, display_height)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and (max_points is None or len(points) < max_points):
            points.append(map_display_point(
                x, y, frame_width, frame_height, display_width, display_height
            ))

    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            preview = display_frame.copy()
            if len(points) > 1:
                display_points = [
                    (round(x * scale_x), round(y * scale_y)) for x, y in points
                ]
                cv2.polylines(
                    preview,
                    [np.asarray(display_points, dtype=np.int32)],
                    isClosed=min_points > 2 and len(points) >= min_points,
                    color=(0, 255, 0),
                    thickness=2,
                )
            for index, point in enumerate(points, start=1):
                display_point = (round(point[0] * scale_x), round(point[1] * scale_y))
                cv2.circle(preview, display_point, 5, (0, 0, 255), -1)
                cv2.putText(preview, str(index),
                            (display_point[0] + 7, display_point[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            instructions = (
                f"{title}: click points; Enter=finish, R=reset, "
                "Backspace=undo, Esc=cancel"
            )
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 32), (0, 0, 0), -1)
            cv2.putText(preview, instructions, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1)
            cv2.imshow(window, preview)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                raise RuntimeError("coordinate selection cancelled")
            if key in (ord("r"), ord("R")):
                points.clear()
            elif key in (8, 127):
                if points:
                    points.pop()
            elif key in (10, 13, 32) and len(points) >= min_points:
                return points
    finally:
        cv2.destroyWindow(window)


def select_video_zones(source: str, frame_index: int = 0) -> dict[str, dict[str, list[list[float]]]]:
    if frame_index < 0:
        raise ValueError("frame index must be non-negative")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video source: {source}")
    try:
        if frame_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {frame_index} from {source}")
    finally:
        capture.release()

    truck = select_points(frame, "Truck polygon", min_points=3)
    dock = select_points(frame, "Dock polygon", min_points=3)
    line = select_points(frame, "Count line (two endpoints)", min_points=2, max_points=2)
    return make_zones_config(truck, dock, line, frame.shape[1], frame.shape[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select truck/dock polygons and a count line for a counting config"
    )
    parser.add_argument("--source", required=True, help="video file to select coordinates from")
    parser.add_argument("--out", type=Path, required=True, help="output JSON config path")
    parser.add_argument("--frame", type=int, default=0, help="video frame to display (default: 0)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output config")
    args = parser.parse_args()
    if args.frame < 0:
        parser.error("--frame must be non-negative")
    if args.out.exists() and not args.force:
        parser.error(f"{args.out} already exists; choose another path or pass --force")

    config = select_video_zones(args.source, args.frame)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved normalized zones and count line to {args.out}")
    print(json.dumps(config["zones"], indent=2))


if __name__ == "__main__":
    main()
