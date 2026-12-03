# Counting logic — local IDs, line crossing, destination confirmation

This is the reference for how bag counting works. It covers the count line,
the tracker, the confirmation gate, why a stationary bag no longer counts, and
the tracking tail added to the annotated output.

---

## 1. Pipeline today

```text
video frame
  → YOLO11 / ONNX / YOLO-seg / RF-DETR detections (class "bag")
  → predictive IoU tracker (one local id per bag, 30-frame hold)
  → zone classifier (truck / dock / transit polygons)
  → COUNT LINE gate (finite segment, dock side ↔ truck side)
  → destination-zone confirmation (5 consecutive frames)
  → motion guard (minimum travel from the crossing point)
  → events.csv + thumbnails + summary.json + annotated.mp4 with tracking tails
```

### The counting rule

Counting is strictly per **local tracker id**. There is no global-ID stitching,
root identity, fragment adoption, duplicate-box merging, handover inference, or
lost-in-transit inference. An `Event` is emitted only when the same local id:

1. physically crosses the finite count segment,
2. enters the destination zone (`truck` for `loaded`, `dock` for `unloaded`),
3. is observed in that destination zone for `confirm_frames` consecutive
   frames (default **5**), and
4. has moved at least `min_cross_travel` (default `0.02`) from the point where
   it crossed the line.

A local id that has already counted and then reappears after a detection gap is
treated as a fresh object. The tracker can revive an id for a new bag; without
this reset, the old `emitted` history would block the new bag's legitimate
crossing. An id still in the middle of a crossing keeps its state across a very
short gap, so a single detection flicker does not drop the count.

| Crossing | Event |
|---|---|
| dock side → truck side | `loaded` (+1) |
| truck side → dock side | `unloaded` (+1) |
| no crossing (hover, flicker, stationary bag) | no event |
| crossing but no destination-zone entry | no event |
| crossing + fewer than 5 destination frames | no event |
| crossing + destination frames but no real travel | no event |

`on_truck = loaded - unloaded`.

A single local id may count once in each direction (loaded, then unloaded) but
never the same direction twice.

### Why the old false counts happened

Two mechanisms could fabricate an event without a bag moving into the other
zone:

- **Global-ID stitching.** A new tracker id appearing near a recently lost one
  inherited its zone and line-side state. A new id born deep in the dock could
  therefore look like it had crossed the line and emit a false `unloaded`
  (observed in `run_002`: loaded `track_id=25`, unloaded `track_id=40`, both
  `global_id=9`).
- **Box-centre jitter.** A stationary bag's detection box can grow/shrink and
  move its centre slightly. Near the line this could latch a crossing even
  though the bag never left the bay.

The new counter fixes both. Every new local id starts with fresh line/zone
state, so it cannot inherit a crossing. The destination confirmation and
minimum-travel checks reject line jitter and bags that never leave the bay.

---

## 2. The count line

### Where it comes from

- Default: derived halfway between the truck tailgate edge and the nearest dock
  edge, parallel to those edges and wide enough to cover the transition band.
  For the bundled camera geometry this is approximately
  `(0.30, 0.68) → (0.80, 0.68)` in normalised coordinates.
- Explicit: set `zones.cross_line` in a JSON config, or pass
  `--line X1,Y1,X2,Y2` on the CLI (normalised 0..1 coordinates).
- The live API accepts the same override as `line: "x1,y1,x2,y2"`.

The line is stored in `summary.json` under `counting_line`, together with the
confirmation settings:

```json
"counting_line": {
  "enabled": true,
  "a": [0.3025, 0.68],
  "b": [0.8025, 0.68],
  "source": "derived",
  "truck_side_sign": -1,
  "tolerance": 0.01,
  "max_frames": 90,
  "confirm_frames": 5,
  "min_cross_travel": 0.02
}
```

It is drawn as a yellow **COUNT LINE** on every annotated frame and on every
event thumbnail, so the gate used for counting is visible for audit.

### Antiflicker and custom lines

- Points within `cross_line_tolerance = 0.01` (normalised) of the line keep
  their previous side; a bag sitting on the line cannot flip the direction
  every frame.
- `cross_max_frames = 90` bounds how old a crossing latch may be. A bag carried
  a long way after crossing still counts; a stale latch from a return trip does
  not.
- A line may be drawn inside a zone. The crossing still starts the
  confirmation window, and the event waits for `confirm_frames` destination
  frames after the actual crossing.
- A track's first observed position only seeds its side; birth is never a
  crossing.

---

## 3. Tracker continuity

`src/bagcount/tracker.py` is a small predictive IoU tracker:

- `DetectorConfig.tracker_max_age` is **30 frames** (about 1 s at 30 fps).
- A confirmed position keeps a smoothed centre velocity.
- Missing tracks stay pending for up to `max_age` frames and are matched by
  predicted-box IoU **or** a centre-distance gate
  (`tracker_max_center_dist = 1.0` box diagonal).
- When detection resumes, the original ID is reused.
- Pending predictions are **not** returned to the counter. Only real
  detections become observations, so a bag cannot appear to cross the line
  because of a tracker guess.

Override with `--tracker-max-age N`, `detector.tracker_max_age` in JSON, or the
live API's `tracker_max_age` field. The counter keeps lost state only to bound
memory (`history_seconds = 3.0`); ids are never stitched to one another.

---

## 4. Tracking tail

`annotated.mp4` (and every event thumbnail) draws a colour-coded tail behind
each live track. The tail is the recent path of that track's box centre, so you
can verify that a counted bag actually moved across the line and into the other
zone.

- Length: `detector.tail_frames` (CLI `--tail-frames`, default `30`).
- Colour: stable per local id, cycled from a small palette.
- A trail is reset across a detection gap or a revived id appearing elsewhere,
  so no false motion is drawn.

---

## 5. Config knobs

```json
{
  "zones": {
    "cross_line": [[0.28, 0.68], [0.78, 0.68]]
  },
  "detector": {
    "tracker_max_age": 30,
    "tracker_max_center_dist": 1.0,
    "tail_frames": 30
  },
  "counter": {
    "require_line_crossing": true,
    "cross_line_tolerance": 0.01,
    "cross_max_frames": 90,
    "min_origin_frames": 2,
    "confirm_frames": 5,
    "min_cross_travel": 0.02,
    "max_lost_frames": 24,
    "history_seconds": 3.0
  }
}
```

Legacy counter keys from the old stitching/handover implementation
(`stitch_*`, `dedup_frames`, `allow_handover_unload`, `revive_gap_frames`,
`infer_lost_in_transit`, ...) are ignored with a warning when an old JSON
config is loaded.

| Symptom | Knob to adjust |
|---|---|
| Counts fire before the bag reaches the expected spot | move `cross_line` toward the truck |
| Bag crosses but is not counted | move `cross_line` toward the dock, or raise `cross_max_frames` |
| Line jitter causes flip-flops | raise `cross_line_tolerance` |
| A slow bag is missed | lower `min_cross_travel` or `confirm_frames` |
| A bag hovering at the line still counts | raise `min_cross_travel` or `confirm_frames` |
| ID changes after a 30-frame dropout | raise `tracker_max_age` / `tracker_max_center_dist` |
| Tail too short/long | change `detector.tail_frames` |

---

## 6. Verification

```
.venv/bin/python -m pytest -q
104 passed
```

Regression coverage:

- dock→truck counts once as `loaded`; truck→dock counts once as `unloaded`;
- a stationary bag in the bay or on the truck never counts;
- a crossing without destination-zone entry does not count;
- fewer than `confirm_frames` destination frames do not count;
- a crossing with less than `min_cross_travel` movement does not count;
- a new local id after a load cannot inherit history and emit a false unload
  (`run_002` regression);
- a new id born on the truck side after a lost dock track is not counted;
- a line inside a zone waits for confirmation after the real crossing;
- crossing the infinite line extension beyond an endpoint does not count;
- an end-to-end moving bag still produces one `loaded` event;
- the tracking-tail renderer draws the recent path.

In `out/.../debug.log` look for:

```text
f… track T crossed count line -> loaded (origin_ok=True)
f… EVENT loaded track T
f… BLOCK loaded track T (no trusted origin)
f… BLOCK loaded track T (moved 0.01 < 0.02 from crossing)
```

---

## 7. Known limitations

- Zone polygons and the default line are camera-specific. Reframing requires a
  new `--line` / `zones.cross_line`.
- A windowed run starts with fresh tracker/counter state. A bag already across
  the line at `--start` has no observed crossing and is not counted.
- Because counting is per local id, a detector dropout that changes the id can
  split one physical bag into two fragments. The second fragment starts fresh
  and normally cannot count without its own crossing; that trades a possible
  undercount for the elimination of false counts.
- The predictive matcher has no appearance model. Two nearly identical bags
  crossing each other during a long dropout can still be swapped, but each
  local id must independently satisfy the crossing + confirmation gate.
