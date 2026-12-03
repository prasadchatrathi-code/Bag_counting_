"""Ultralytics YOLO segmentation adapter for :mod:`bagcount.pipeline`."""
from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO


class SegDetections:
    """Box detections plus full-resolution binary masks for one frame."""

    def __init__(self, xyxy: np.ndarray, class_id: np.ndarray,
                 masks: list[np.ndarray] | None = None):
        self.xyxy = xyxy
        self.class_id = class_id
        self.masks = masks or []

    def __len__(self) -> int:
        return len(self.xyxy)


class YoloSegDetector:
    """Run a YOLO segmentation checkpoint and return mask-tight boxes."""

    def __init__(self, weights: str, device: str, imgsz: int = 640):
        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz
        self.backend = "ultralytics-yolo-segmentation"
        self.class_names = self.model.names

    def predict(self, image_rgb: np.ndarray, threshold: float, **kwargs) -> SegDetections:
        result = self.model.predict(
            source=cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
            conf=threshold,
            imgsz=kwargs.get("imgsz", self.imgsz),
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return SegDetections(np.empty((0, 4), dtype=float), np.empty((0,), dtype=int))
        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        if result.masks is None:
            raise RuntimeError(
                "the selected checkpoint returned boxes but no masks; "
                "pass a YOLO segmentation (.pt) checkpoint"
            )

        # Ultralytics' mask data is in the original frame dimensions. Derive
        # tight boxes from nonzero mask pixels so tracking uses the segmented
        # object extent instead of the model's rectangular proposal.
        masks = result.masks.data.cpu().numpy()
        frame_h, frame_w = image_rgb.shape[:2]
        converted: list[np.ndarray] = []
        tight_boxes: list[tuple[float, float, float, float]] = []
        for mask, fallback in zip(masks, xyxy):
            if mask.shape != (frame_h, frame_w):
                mask = cv2.resize(mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
            binary = mask > 0.5
            ys, xs = np.nonzero(binary)
            if len(xs):
                tight_boxes.append((float(xs.min()), float(ys.min()),
                                    float(xs.max() + 1), float(ys.max() + 1)))
            else:
                tight_boxes.append(tuple(float(value) for value in fallback))
            converted.append(binary)
        return SegDetections(np.asarray(tight_boxes, dtype=float), classes, converted)
