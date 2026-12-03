"""Line-gated zone-transition counter.

Pure logic, no video or model dependencies, so it is unit-testable with
synthetic tracks. Feed it the tracked bag positions for each frame; it emits
an Event only when **one local tracker id** does all of the following:

1. physically crosses the configured finite count segment,
2. enters the destination zone (truck for `loaded`, dock for `unloaded`),
3. stays in that destination zone for `confirm_frames` consecutive frames
   (default 5), and
4. moves at least `min_cross_travel` away from the point where it crossed.

Counting is strictly per local tracker id. There is no global-ID stitching
across ID changes: a new tracker id always starts with fresh line/zone state, so
it can never inherit an earlier bag's crossing and fabricate a count. An id that
has already counted and then reappears after a detection gap is also reset, so
a new bag that inherits a revived tracker id can still be counted.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import cv2

from .config import CounterConfig, Point, Zones


def _dist(a: Point, b: Point) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from point p to segment ab."""
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    return (min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
            and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9)


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Whether motion a→b crosses the finite count segment c→d."""
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)
    if ((o1 > 0 > o2 or o2 > 0 > o1)
            and (o3 > 0 > o4 or o4 > 0 > o3)):
        return True
    return ((abs(o1) <= 1e-9 and _on_segment(a, b, c))
            or (abs(o2) <= 1e-9 and _on_segment(a, b, d))
            or (abs(o3) <= 1e-9 and _on_segment(c, d, a))
            or (abs(o4) <= 1e-9 and _on_segment(c, d, b)))


def _nearest_edge(poly: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polygon edge closest to `point`, used to derive the count line."""
    edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
    return min(edges, key=lambda e: _seg_dist(point, e[0], e[1]))


log = logging.getLogger("bagcount.counter")


class Zone(str, Enum):
    TRUCK = "truck"
    DOCK = "dock"
    TRANSIT = "transit"


class Direction(str, Enum):
    LOADED = "loaded"
    UNLOADED = "unloaded"


@dataclass
class Event:
    track_id: int
    frame_idx: int
    direction: Direction
    origin_frame: int  # last frame seen in the origin zone
    xy: Point  # anchor position (normalised) at the moment of the event


@dataclass
class TrackState:
    track_id: int
    zone: Zone = Zone.TRANSIT  # last *settled* zone
    settled_frames: int = 0  # consecutive frames observed in `zone`
    pending: Zone | None = None  # zone we are tentatively in
    pending_frames: int = 0
    last_seen: int = 0
    last_zone_frame: int = 0
    xy: Point = (0.0, 0.0)
    last_z: Zone = Zone.TRANSIT  # zone of the most recent observation
    born_xy: Point = (0.0, 0.0)
    born_frame: int = 0
    born_zone: Zone = Zone.TRANSIT
    # Line-crossing state. `line_side` uses the classifier's raw sign (+/-1);
    # `crossed_direction` latches the most recent finite-segment crossing.
    line_side: int | None = None
    line_previous_xy: Point | None = None
    crossed_direction: Direction | None = None
    crossed_frame: int = -1
    crossed_from_xy: Point | None = None
    crossed_origin_frame: int = -1
    crossed_origin_ok: bool = False
    # Consecutive frames observed in the crossing's destination zone.
    confirm_frames: int = 0
    # Direction of the last settled zone change; lets a line drawn inside a
    # zone be validated against the real zone transition.
    zone_change_direction: Direction | None = None
    # Directions already counted for this local tracker id (a bag may load and
    # later unload with the same id, but never counts the same direction twice).
    emitted: set[Direction] = field(default_factory=set)


class ZoneClassifier:
    def __init__(self, zones: Zones, cross_line_tolerance: float = 0.01):
        self._truck = np.array(zones.truck, dtype=np.float32)
        self._dock = np.array(zones.dock, dtype=np.float32)
        self.tolerance = float(cross_line_tolerance)
        # The tailgate is the truck edge nearest the dock's centre.
        dc = self._dock.mean(axis=0)
        tc = self._truck.mean(axis=0)
        self._tailgate = _nearest_edge(self._truck, dc)

        if zones.cross_line is not None:
            self.cross_line: tuple[Point, Point] = (
                (float(zones.cross_line[0][0]), float(zones.cross_line[0][1])),
                (float(zones.cross_line[1][0]), float(zones.cross_line[1][1])),
            )
            self.line_source = "config"
            truck_ref = tc
        else:
            self.cross_line = self._derive_cross_line(tc)
            self.line_source = "derived"
            truck_ref = _mid(*self._tailgate)

        self._la = np.array(self.cross_line[0], dtype=np.float32)
        self._lb = np.array(self.cross_line[1], dtype=np.float32)
        self._lv = self._lb - self._la
        self._line_len = float(np.linalg.norm(self._lv)) or 1.0
        # Raw side sign of the truck reference point. Everything on this side
        # is truck-side; the opposite sign is dock-side.
        self.truck_side = self._raw_side(truck_ref) or self._raw_side(tc) or 1

    def _derive_cross_line(self, truck_centre: np.ndarray) -> tuple[Point, Point]:
        """Build a line halfway between the truck tailgate and the near dock
        edge, parallel to them and wide enough to cover the whole transition."""
        near_dock = _nearest_edge(self._dock, truck_centre)
        tail_mid, dock_mid = _mid(*self._tailgate), _mid(*near_dock)
        direction = self._tailgate[1] - self._tailgate[0]
        if float(np.linalg.norm(direction)) < 1e-9:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        unit = direction / float(np.linalg.norm(direction))
        dock_direction = near_dock[1] - near_dock[0]
        if float(np.dot(unit, dock_direction)) < 0:
            near_dock = (near_dock[1], near_dock[0])
        centre = _mid(tail_mid, dock_mid)
        offsets = [float(np.dot(p - tail_mid, unit)) for p in (*self._tailgate, *near_dock)]
        a = centre + unit * min(offsets)
        b = centre + unit * max(offsets)
        return ((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))

    def _cross(self, xy: Point) -> float:
        p = np.array(xy, dtype=np.float32)
        return float(self._lv[0] * (p[1] - self._la[1]) - self._lv[1] * (p[0] - self._la[0]))

    def _raw_side(self, xy: Point | np.ndarray) -> int:
        p = np.asarray(xy, dtype=np.float32)
        cross = float(self._lv[0] * (p[1] - self._la[1]) - self._lv[1] * (p[0] - self._la[0]))
        return 1 if cross > 0 else -1 if cross < 0 else 0

    def line_distance(self, xy: Point) -> float:
        return abs(self._cross(xy)) / self._line_len

    def line_side(self, xy: Point) -> int:
        """+1 / -1 in raw cross-product terms, 0 when within tolerance.
        Use `truck_side` to convert this to a zone name."""
        if self.line_distance(xy) <= self.tolerance:
            return 0
        return self._raw_side(xy)

    def classify(self, xy: Point) -> Zone:
        if cv2.pointPolygonTest(self._truck, xy, False) >= 0:
            return Zone.TRUCK
        if cv2.pointPolygonTest(self._dock, xy, False) >= 0:
            return Zone.DOCK
        return Zone.TRANSIT

    def tailgate_distance(self, xy: Point) -> float:
        """Distance from a point to the tailgate edge of the truck polygon."""
        return _seg_dist(np.array(xy, dtype=np.float32), *self._tailgate)

    def nearest(self, xy: Point) -> Zone:
        """For a point in transit: which zone it is closer to."""
        dt = -cv2.pointPolygonTest(self._truck, xy, True)
        dd = -cv2.pointPolygonTest(self._dock, xy, True)
        return Zone.TRUCK if dt <= dd else Zone.DOCK


class TransitionCounter:
    def __init__(self, zones: Zones, cfg: CounterConfig | None = None, fps: float = 30.0):
        self.cfg = cfg or CounterConfig()
        self.zc = ZoneClassifier(zones, self.cfg.cross_line_tolerance)
        # Prune lost track history after this many frames. There is no
        # cross-id stitching any more, so this only bounds memory.
        self.history_gap = max(int(self.cfg.max_lost_frames), round(self.cfg.history_seconds * fps))
        self.tracks: dict[int, TrackState] = {}
        self.events: list[Event] = []

    @property
    def loaded(self) -> int:
        return sum(e.direction is Direction.LOADED for e in self.events)

    @property
    def unloaded(self) -> int:
        return sum(e.direction is Direction.UNLOADED for e in self.events)

    @property
    def on_truck(self) -> int:
        return self.loaded - self.unloaded

    # -- count-line helpers -------------------------------------------------
    def _side_for(self, direction: Direction) -> int:
        """Raw line sign expected after a given crossing."""
        return self.zc.truck_side if direction is Direction.LOADED else -self.zc.truck_side

    def _direction_for_side(self, side: int) -> Direction:
        return Direction.LOADED if side == self.zc.truck_side else Direction.UNLOADED

    @staticmethod
    def _destination(direction: Direction) -> Zone:
        return Zone.TRUCK if direction is Direction.LOADED else Zone.DOCK

    @staticmethod
    def _origin(direction: Direction) -> Zone:
        return Zone.DOCK if direction is Direction.LOADED else Zone.TRUCK

    def _init_line_state(self, st: TrackState, xy: Point) -> None:
        """Seed a new track's observed line side; birth is never a crossing."""
        side = self.zc.line_side(xy)
        if side == 0:
            st.line_previous_xy = xy
            return
        st.line_side = side
        st.line_previous_xy = xy

    def _fresh_state(self, track_id: int, xy: Point, zone: Zone,
                     frame_idx: int) -> TrackState:
        """Build a clean state for a new object (or a revived local id)."""
        st = TrackState(
            track_id=track_id, zone=zone,
            settled_frames=1 if zone is not Zone.TRANSIT else 0,
            last_seen=frame_idx, last_zone_frame=frame_idx,
            xy=xy, last_z=zone, born_xy=xy, born_frame=frame_idx,
            born_zone=zone,
        )
        self._init_line_state(st, xy)
        return st

    def _reset_crossing(self, st: TrackState) -> None:
        st.crossed_direction = None
        st.crossed_frame = -1
        st.crossed_from_xy = None
        st.crossed_origin_frame = -1
        st.crossed_origin_ok = False
        st.confirm_frames = 0

    def _observe_line(self, st: TrackState, xy: Point, frame_idx: int) -> None:
        """Update the side/crossing latch from a real observation. Points on
        the line keep the previous side, so jitter cannot flip the direction."""
        side = self.zc.line_side(xy)
        if side == 0:
            return
        if st.line_side is None:
            self._init_line_state(st, xy)
            return
        if side == st.line_side:
            st.line_previous_xy = xy
            return
        previous_xy = st.line_previous_xy
        st.line_side = side
        st.line_previous_xy = xy
        self._reset_crossing(st)
        if previous_xy is None or not _segments_intersect(
                previous_xy, xy, self.zc.cross_line[0], self.zc.cross_line[1]):
            log.debug("f%d track %d crossed line extension outside count segment", frame_idx, st.track_id)
            return
        direction = self._direction_for_side(side)
        destination = self._destination(direction)
        # A crossing is trusted when it leaves the origin zone (or the transit
        # band between the zones). If the line is drawn *inside* the
        # destination zone, require the matching zone change instead; otherwise
        # a box already deep in the truck could count by jittering the line.
        # Observation of the crossing itself already rules out a one-frame
        # flicker, so origin dwell is no longer a hard requirement here.
        origin_ok = (
            st.zone_change_direction is direction
            if st.zone is destination
            else True
        )
        st.crossed_direction = direction
        st.crossed_frame = frame_idx
        st.crossed_from_xy = previous_xy
        st.crossed_origin_frame = st.last_zone_frame
        st.crossed_origin_ok = origin_ok
        log.debug("f%d track %d crossed count line -> %s (origin_ok=%s)",
                  frame_idx, st.track_id, direction.value, origin_ok)

    def _try_emit(self, st: TrackState, z: Zone, frame_idx: int,
                  out: list[Event]) -> None:
        """Emit only after the crossing, a destination-zone entry, and
        `confirm_frames` consecutive observations there."""
        direction = st.crossed_direction
        if direction is None:
            return
        destination = self._destination(direction)
        if z is not destination:
            st.confirm_frames = 0
            return
        if frame_idx - st.crossed_frame > self.cfg.cross_max_frames:
            log.debug("f%d BLOCK %s track %d (stale crossing at f%d)",
                      frame_idx, direction.value, st.track_id, st.crossed_frame)
            self._reset_crossing(st)
            return
        if not st.crossed_origin_ok:
            log.debug("f%d BLOCK %s track %d (no trusted origin)",
                      frame_idx, direction.value, st.track_id)
            return
        if st.line_side is not None and st.line_side != self._side_for(direction):
            st.confirm_frames = 0
            return
        st.confirm_frames += 1
        if st.confirm_frames < self.cfg.confirm_frames:
            return
        if st.crossed_from_xy is not None and _dist(st.crossed_from_xy, st.xy) < self.cfg.min_cross_travel:
            log.debug("f%d BLOCK %s track %d (moved %.3f < %.3f from crossing)",
                      frame_idx, direction.value, st.track_id,
                      _dist(st.crossed_from_xy, st.xy), self.cfg.min_cross_travel)
            return
        if direction in st.emitted:
            return
        self._emit(Event(st.track_id, frame_idx, direction, st.crossed_origin_frame, st.xy), st, out)

    def _emit(self, ev: Event, st: TrackState, out: list[Event]) -> None:
        st.emitted.add(ev.direction)
        log.debug("f%d EVENT %s track %d", ev.frame_idx, ev.direction.value, ev.track_id)
        out.append(ev)

    def update(self, frame_idx: int, observations: dict[int, Point],
               boxes: dict[int, tuple[float, float, float, float]] | None = None) -> list[Event]:
        """observations: track_id -> normalised anchor (x, y) seen this frame.

        `boxes` is accepted for call-site compatibility but is unused: counting
        is strictly per local tracker id, with no duplicate/carrier/global-id
        reconciliation.
        """
        del boxes
        new_events: list[Event] = []
        for tid, xy in observations.items():
            z = self.zc.classify(xy)
            st = self.tracks.get(tid)
            if st is None:
                # A new local id starts fresh. Its birth seeds the line side,
                # so the first sighting can never look like a crossing.
                st = self._fresh_state(tid, xy, z, frame_idx)
                self.tracks[tid] = st
                continue

            missed = frame_idx - st.last_seen - 1
            # The tracker can revive an id after a detection gap. If that id
            # already counted, a new bag may have inherited it, so reset the
            # local state instead of letting the old zone/emitted history block
            # a legitimate second count. An id still in the middle of a
            # crossing keeps its state across a short gap.
            if missed > 0 and (st.emitted or missed > self.cfg.revive_gap_frames):
                log.debug("f%d track %d revived after %d missed frames; resetting local state",
                          frame_idx, tid, missed)
                st = self._fresh_state(tid, xy, z, frame_idx)
                self.tracks[tid] = st
                continue

            st.last_seen = frame_idx
            st.xy = xy
            st.last_z = z
            self._observe_line(st, xy, frame_idx)

            if z is Zone.TRANSIT:
                st.pending = None
                st.pending_frames = 0
            elif z is st.zone:
                st.pending = None
                st.pending_frames = 0
                st.settled_frames += 1
                st.last_zone_frame = frame_idx
            else:
                if st.pending is z:
                    st.pending_frames += 1
                else:
                    st.pending, st.pending_frames = z, 1
                if st.pending_frames >= self.cfg.min_origin_frames:
                    prev = st.zone
                    st.zone = z
                    st.settled_frames = st.pending_frames
                    st.pending = None
                    st.pending_frames = 0
                    st.last_zone_frame = frame_idx
                    if prev is Zone.DOCK and z is Zone.TRUCK:
                        st.zone_change_direction = Direction.LOADED
                    elif prev is Zone.TRUCK and z is Zone.DOCK:
                        st.zone_change_direction = Direction.UNLOADED
                    else:
                        st.zone_change_direction = None

            self._try_emit(st, z, frame_idx, new_events)

        # Bound memory: drop tracks only after the history window. No state is
        # shared between ids, so pruning cannot break a future count.
        stale = [t for t, s in self.tracks.items() if frame_idx - s.last_seen > self.history_gap]
        for t in stale:
            self.tracks.pop(t)
        self.events.extend(new_events)
        return new_events
