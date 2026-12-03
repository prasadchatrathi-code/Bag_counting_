"""Scene configuration: zones, model settings, and run options.

Coordinates are normalised (0..1) so the same config works for any frame size.
Zones are polygons; a bag whose anchor point is inside TRUCK or DOCK is "in"
that zone, anything else is in transit. Counting happens on zone transitions,
which gives natural hysteresis (a bag hovering near the tailgate edge does not
flip-flop).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

Point = tuple[float, float]

# Eyeballed from the "MDP Loading Point top view" camera. Truck bed is the
# trapezoid running up the middle of the frame; dock is the yellow tarp area
# below the tailgate.
DEFAULT_TRUCK: list[Point] = [(0.42, 0.0), (0.60, 0.0), (0.64, 0.64), (0.33, 0.64)]
DEFAULT_DOCK: list[Point] = [(0.28, 0.72), (0.78, 0.72), (0.78, 1.0), (0.28, 1.0)]


@dataclass
class Zones:
    truck: list[Point] = field(default_factory=lambda: list(DEFAULT_TRUCK))
    dock: list[Point] = field(default_factory=lambda: list(DEFAULT_DOCK))
    # Optional explicit count line; otherwise the counter derives one from the
    # nearest truck and dock edges.
    cross_line: tuple[Point, Point] | None = None

    def __post_init__(self) -> None:
        if self.cross_line is None:
            return
        if len(self.cross_line) != 2:
            raise ValueError("cross_line must contain exactly two points")
        points = tuple(tuple(float(v) for v in point) for point in self.cross_line)
        if any(len(point) != 2 for point in points):
            raise ValueError("cross_line points must each have two coordinates")
        if any(not 0.0 <= v <= 1.0 for point in points for v in point):
            raise ValueError("cross_line coordinates must be normalised to 0..1")
        if points[0] == points[1]:
            raise ValueError("cross_line endpoints must differ")
        self.cross_line = points  # type: ignore[assignment]


@dataclass
class DetectorConfig:
    # Ultralytics YOLO11 .pt checkpoint or exported ONNX artifact (.onnx).
    weights: str = "exports/yolo11n/best.onnx"
    # "yolo", "onnx", or "auto" (infer from the --weights path).
    backend: str = "auto"
    # YOLO11 model variant used for training.
    variant: str = "nano"
    bag_class: str = "bag"
    person_class: str = "person"
    # YOLO11 confidence threshold.
    conf: float = 0.25
    # IoU gate for the lightweight tracker.
    iou: float = 0.5
    # Square YOLO11 inference/export resolution.
    resolution: int = 640
    device: str = "cpu"
    # Frames a missing detection keeps its track alive.
    tracker_max_age: int = 30
    tracker_max_center_dist: float = 1.0
    # Length of the motion trail drawn behind each live track in annotated.mp4.
    tail_frames: int = 30
    # Legacy keys, kept so older JSON configs still load; ignored now.
    prompts: list[str] = field(default_factory=lambda: ["person", "white sack"])
    imgsz: int = 0
    tracker: str = ""


@dataclass
class CounterConfig:
    # Kept for older config files; line gating is mandatory.
    require_line_crossing: bool = True
    cross_line_tolerance: float = 0.01
    cross_max_frames: int = 90
    # Minimum number of frames a track must be observed in its origin zone
    # before a transition is trusted. Filters one-frame flickers.
    min_origin_frames: int = 2
    # A local id that has already counted is treated as a fresh object if it
    # reappears after any detection gap (a new bag can inherit a revived id).
    # An id that has not counted yet keeps its state across short gaps so a
    # crossing that is in progress is not dropped; a gap longer than this many
    # missed frames also resets it.
    revive_gap_frames: int = 8
    # A count is emitted only after the track has been observed in the
    # destination zone for this many consecutive frames following the line
    # crossing. Stops a bag that merely straddles the line from counting.
    confirm_frames: int = 5
    # Minimum normalised distance the anchor must travel from the point where
    # it crossed the line to the confirming frame. A stationary bag whose box
    # jitters across the line never travels this far, so it never counts.
    min_cross_travel: float = 0.02
    # Frames a track may be unseen before it is forgotten.
    max_lost_frames: int = 24
    # Bounds how long a lost track's state is retained (memory only; ids are
    # never stitched to one another).
    history_seconds: float = 3.0

    def __post_init__(self) -> None:
        if not self.require_line_crossing:
            raise ValueError("count-line gating is mandatory; require_line_crossing cannot be false")
        if self.confirm_frames < 1:
            raise ValueError("confirm_frames must be at least 1")
        if self.min_cross_travel < 0:
            raise ValueError("min_cross_travel must be non-negative")
        if self.revive_gap_frames < 0:
            raise ValueError("revive_gap_frames must be non-negative")


log = logging.getLogger("bagcount.config")


def _known_kwargs(cls, raw: dict, section: str) -> dict:
    """Drop legacy/unknown JSON keys so old configs still load.

    Older configs carried counter keys for ID stitching and handover rules that
    no longer exist. Ignoring them with a warning keeps those files usable
    without silently changing the new local-id counting behaviour.
    """
    allowed = {f.name for f in fields(cls)}
    ignored = sorted(set(raw) - allowed)
    if ignored:
        log.warning("ignoring legacy/unknown %s config keys: %s", section, ", ".join(ignored))
    return {key: value for key, value in raw.items() if key in allowed}


@dataclass
class Config:
    zones: Zones = field(default_factory=Zones)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text())
        z = raw.get("zones", {})
        return cls(
            zones=Zones(
                truck=[tuple(p) for p in z.get("truck", DEFAULT_TRUCK)],
                dock=[tuple(p) for p in z.get("dock", DEFAULT_DOCK)],
                cross_line=z.get("cross_line"),
            ),
            detector=DetectorConfig(**_known_kwargs(DetectorConfig, raw.get("detector", {}), "detector")),
            counter=CounterConfig(**_known_kwargs(CounterConfig, raw.get("counter", {}), "counter")),
        )

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))
