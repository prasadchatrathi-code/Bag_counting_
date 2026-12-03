"""RF-DETR segmentation adapter for :mod:`bagcount.pipeline`.

Checkpoints saved by Roboflow's ``rfdetr`` trainer (``checkpoint_best_total.pth``,
``checkpoint_best_ema.pth``, ...) are loaded with
:class:`rfdetr.RFDETRInference`. Predictions are converted to the same
interface as :class:`seg.detector.YoloSegDetector`: mask-tight boxes, class ids,
and full-resolution binary masks, so the shared IoU tracker and
``TransitionCounter`` work unchanged. Detection-only checkpoints are also
accepted; their boxes are used directly and the mask list is empty.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from inference.yolo_seg_detector import SegDetections


def is_rfdetr_weights(path: str | Path) -> bool:
    """True for RF-DETR checkpoints and ONNX artifacts exported by RF-DETR.

    RF-DETR ONNX exports embed an ``rfdetr_inference`` metadata entry. Ultralytics
    also accepts ``.onnx`` files, so auto-detection must inspect that metadata
    instead of assuming every ONNX file is a YOLO model.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".pth", ".ckpt"}:
        return True
    if suffix != ".onnx":
        return False
    try:
        import onnx
        model = onnx.load(str(p), load_external_data=False)
    except Exception:
        return False
    return any(prop.key == "rfdetr_inference" for prop in model.metadata_props)


class RfDetrSegDetector:
    """Run an RF-DETR checkpoint and return mask-tight boxes when available."""

    def __init__(self, weights: str, device: str | None = None,
                 resolution: int | None = None):
        try:
            from rfdetr import RFDETRInference
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError(
                "RF-DETR inference requires the rfdetr package; "
                "run `uv sync` (or `uv pip install 'rfdetr>=1.12,<2'`)"
            ) from exc
        kwargs = {"device": device} if device else {}
        self.model = RFDETRInference(weights, **kwargs)
        names = self.model.class_names
        if isinstance(names, dict):
            self.class_names = {int(key): str(value) for key, value in names.items()}
        else:
            self.class_names = {index: str(name) for index, name in enumerate(names)}
        self.backend = "rfdetr-segmentation"
        self.device = device
        self.resolution = resolution

    def predict(self, image_rgb: np.ndarray, threshold: float, **kwargs) -> SegDetections:
        detections = self.model.predict(image_rgb, threshold=float(threshold))
        if len(detections) == 0:
            return SegDetections(
                np.empty((0, 4), dtype=float),
                np.empty((0,), dtype=int),
            )

        xyxy = np.asarray(detections.xyxy, dtype=float)
        classes = np.asarray(detections.class_id, dtype=int)
        raw_masks = getattr(detections, "mask", None)
        if raw_masks is None:
            # Detection checkpoint: the boxes are all the counting pipeline
            # needs, so use their extents directly.
            return SegDetections(xyxy, classes)

        frame_h, frame_w = image_rgb.shape[:2]
        converted: list[np.ndarray] = []
        tight_boxes: list[tuple[float, float, float, float]] = []
        for mask, fallback in zip(raw_masks, xyxy):
            binary = np.asarray(mask)
            if binary.shape != (frame_h, frame_w):
                binary = cv2.resize(
                    binary.astype(np.uint8), (frame_w, frame_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            binary = binary > 0.5
            ys, xs = np.nonzero(binary)
            if len(xs):
                tight_boxes.append((float(xs.min()), float(ys.min()),
                                    float(xs.max() + 1), float(ys.max() + 1)))
            else:
                tight_boxes.append(tuple(float(value) for value in fallback))
            converted.append(binary)
        return SegDetections(np.asarray(tight_boxes, dtype=float), classes, converted)
