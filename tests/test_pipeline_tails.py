from collections import deque
from pathlib import Path

import cv2
import numpy as np

from bagcount.config import Config
from bagcount.pipeline import Pipeline


class FakeDetections:
    def __init__(self, xyxy: np.ndarray, class_id: np.ndarray):
        self.xyxy = xyxy
        self.class_id = class_id

    def __len__(self) -> int:
        return len(self.xyxy)


class MovingBagModel:
    """One bag moving from the dock into the truck at 0.01/frame."""

    class_names = {0: "bag"}

    def __init__(self) -> None:
        self.frame = 0

    def predict(self, image: np.ndarray, **kwargs) -> FakeDetections:
        y = 0.90 - 0.01 * self.frame
        self.frame += 1
        cx, cy = 50.0, y * 100.0
        return FakeDetections(
            np.array([[cx - 10, cy - 10, cx + 10, cy + 10]], dtype=float),
            np.array([0], dtype=int),
        )


def make_video(path: Path, frames: int = 70, size: tuple[int, int] = (100, 100)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    assert writer.isOpened()
    try:
        for _ in range(frames):
            writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    finally:
        writer.release()


def test_moving_bag_still_counts_end_to_end(tmp_path: Path) -> None:
    video = tmp_path / "in.mp4"
    make_video(video)
    out = tmp_path / "out"
    p = Pipeline(Config(), out, save_video=True, model=MovingBagModel())

    summary = p.run(str(video))

    assert (summary.loaded, summary.unloaded, summary.on_truck) == (1, 0, 1)
    with (out / "events.csv").open() as f:
        header = f.readline().strip()
    assert header == ("idx,track_id,frame,time_s,clock,direction,x,y,"
                      "loaded,unloaded,on_truck")
    assert (out / "annotated.mp4").exists()


def test_draw_tails_renders_recent_track_path(tmp_path: Path) -> None:
    p = Pipeline(Config(), tmp_path / "out", model=MovingBagModel())
    frame = np.zeros((100, 100, 3), np.uint8)
    p._tails = {1: deque([(10, 80), (20, 70), (30, 60), (40, 50)], maxlen=10)}

    p._draw_tails(frame)

    # Track 1 uses palette[1] = (0, 255, 255) in BGR.
    assert np.any(np.all(frame == np.array([0, 255, 255]), axis=-1))
    assert frame.sum() > 0
