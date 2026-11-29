import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bagcount.pipeline import Pipeline


class FakeModel:
    backend = "test"

    def predict(self, image_rgb, threshold, imgsz):
        return SimpleNamespace(
            xyxy=np.array([[2, 3, 12, 14], [1, 1, 5, 5]], dtype=float),
            class_id=np.array([0, 1]),
        )


def test_run_images_saves_annotated_bag_detections_and_summary(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    cv2.imwrite(str(source / "one.jpg"), np.zeros((20, 20, 3), dtype=np.uint8))
    (source / "notes.txt").write_text("ignored")
    output = tmp_path / "out"

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.out = output
    pipeline.cfg = SimpleNamespace(detector=SimpleNamespace(
        conf=0.7, resolution=640, weights="model.onnx", device="cpu", bag_class="bag"
    ))
    pipeline.model = FakeModel()
    pipeline.bag_cls = 0
    pipeline.onnx = True

    report = pipeline.run_images(source)

    with (output / "detections.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["image"] == "one.jpg"
    assert rows[0]["class_name"] == "bag"
    assert rows[0]["x1"] == "2.0"
    assert (output / "annotated" / "one.jpg").is_file()
    assert report["images"] == {"processed": 1, "with_bags": 1}
    assert report["bag_boxes_total"] == 1
    assert json.loads((output / "summary.json").read_text()) == report


def test_run_images_rejects_directory_without_images(tmp_path):
    source = tmp_path / "empty"
    source.mkdir()
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.out = tmp_path / "out"

    with pytest.raises(RuntimeError, match="no supported images"):
        pipeline.run_images(source)
