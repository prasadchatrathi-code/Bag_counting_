import pytest

from bagcount.config import CounterConfig, Zones
from bagcount.counter import Direction, TransitionCounter


def walk(counter, tid, ys, x=0.5, start=0):
    evs = []
    for i, y in enumerate(ys):
        evs += counter.update(start + i, {tid: (x, y)})
    return evs


# Dock -> transit -> truck, then four more truck frames after the crossing.
LOADED = [0.90, 0.85, 0.80, 0.70, 0.66, 0.62, 0.58, 0.54, 0.50, 0.46, 0.42]
# Truck -> transit -> dock, then four more dock frames after the crossing.
UNLOADED = [0.30, 0.40, 0.50, 0.60, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90]


def test_dock_to_truck_counts_as_loaded():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 1, LOADED)
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert evs[0].track_id == 1
    assert (c.loaded, c.unloaded, c.on_truck) == (1, 0, 1)


def test_truck_to_dock_counts_as_unloaded():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 7, UNLOADED)
    assert [e.direction for e in evs] == [Direction.UNLOADED]
    assert (c.loaded, c.unloaded, c.on_truck) == (0, 1, -1)


def test_hover_at_boundary_counts_once():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    ys = [0.90, 0.85, 0.80, 0.70, 0.66, 0.67, 0.66, 0.62, 0.58, 0.54, 0.50, 0.46]
    evs = walk(c, 2, ys)
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert c.loaded == 1


def test_single_frame_flicker_is_ignored():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 3, [0.9, 0.85, 0.5, 0.85, 0.9])
    assert evs == [] and c.loaded == 0 and c.unloaded == 0


def test_track_that_starts_in_truck_and_stays_is_not_counted():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 4, [0.3, 0.3, 0.35, 0.4])
    assert evs == []


def test_stationary_bag_in_bay_never_counts():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    # A bag sitting in the dock, with normal detection jitter, for 60 frames.
    ys = [0.80, 0.82, 0.79, 0.81, 0.78, 0.80] * 10
    evs = walk(c, 5, ys)
    assert evs == [] and c.loaded == 0 and c.unloaded == 0


def test_stationary_bag_on_truck_never_counts():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    ys = [0.50, 0.52, 0.49, 0.51, 0.48, 0.50] * 10
    evs = walk(c, 6, ys)
    assert evs == [] and c.loaded == 0 and c.unloaded == 0


def test_outside_both_polygons_is_transit():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 5, [0.9, 0.8, 0.5, 0.3], x=0.1)
    assert evs == []


def test_round_trip_nets_to_zero():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    ys = LOADED + [0.50, 0.58, 0.63, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90]
    walk(c, 6, ys)
    assert (c.loaded, c.unloaded, c.on_truck) == (1, 1, 0)


def test_count_requires_five_confirmed_frames_in_destination():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2, confirm_frames=5))
    # Crossing at 0.70 -> 0.66, then only four truck frames (0.62..0.50).
    evs = walk(c, 1, [0.90, 0.85, 0.80, 0.70, 0.66, 0.62, 0.58, 0.54, 0.50])
    assert evs == [] and c.loaded == 0
    # The fifth confirmed frame emits the event.
    evs = walk(c, 1, [0.46], start=9)
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert evs[0].frame_idx == 9


def test_crossing_without_destination_zone_entry_does_not_count():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    # Crosses to the truck side of the line but stays in transit, then returns.
    evs = walk(c, 1, [0.90, 0.85, 0.80, 0.70, 0.66, 0.67, 0.68, 0.70, 0.75, 0.80])
    assert evs == [] and c.loaded == 0 and c.unloaded == 0


def test_stationary_travel_guard_blocks_a_tiny_crossing():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2, min_cross_travel=0.30))
    evs = walk(c, 1, LOADED)
    assert evs == [] and c.loaded == 0


def test_line_inside_destination_zone_waits_for_confirmation_after_crossing():
    zones = Zones(cross_line=((0.0, 0.5), (1.0, 0.5)))
    c = TransitionCounter(zones, CounterConfig(min_origin_frames=2, confirm_frames=5))
    ys = [0.90, 0.85, 0.80, 0.75, 0.70, 0.66, 0.62, 0.60, 0.55, 0.48, 0.46, 0.44, 0.42, 0.40]
    evs = walk(c, 1, ys)
    # The actual line crossing is at 0.55 -> 0.48 (frame 9); five destination
    # frames later (frame 13) the count is confirmed.
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert evs[0].frame_idx == 13


def test_same_count_line_gates_loading_and_unloading():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    loaded = walk(c, 1, LOADED, start=0)
    unloaded = walk(c, 2, UNLOADED, start=20)
    assert [e.direction for e in loaded] == [Direction.LOADED]
    assert [e.direction for e in unloaded] == [Direction.UNLOADED]
    assert (c.loaded, c.unloaded, c.on_truck) == (1, 1, 0)


def test_new_local_id_never_inherits_a_loaded_bags_history():
    """run_002 regression: a new dock-side id appearing after a load must not
    inherit the loaded bag's line side and emit a false unload. Counting is
    strictly per local tracker id."""
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    walk(c, 25, LOADED)
    assert c.loaded == 1
    evs = walk(c, 40, [0.858] * 20, x=0.486, start=len(LOADED))
    assert evs == [] and c.unloaded == 0
    assert c.tracks[40].line_side is not None  # seeded on birth, not inherited


def test_new_id_born_on_truck_after_lost_dock_track_is_not_counted():
    """Without global-ID stitching, a fresh id that appears on the truck side
    has no observed crossing and cannot be counted."""
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    walk(c, 1, [0.90, 0.85, 0.80])
    evs = walk(c, 9, [0.62, 0.58, 0.54, 0.50, 0.46, 0.42], start=10)
    assert evs == [] and c.loaded == 0


def test_same_track_direction_counts_only_once():
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 1, LOADED)
    evs += walk(c, 1, [0.40, 0.35, 0.30, 0.25, 0.20], start=len(LOADED))
    assert c.loaded == 1 and [e.direction for e in evs] == [Direction.LOADED]


def test_crossing_extension_outside_finite_line_does_not_count():
    zones = Zones(cross_line=((0.4, 0.5), (0.6, 0.5)))
    c = TransitionCounter(zones, CounterConfig(min_origin_frames=2))
    evs = walk(c, 1, [0.9, 0.85, 0.8, 0.6, 0.4], x=0.2)
    assert evs == [] and c.loaded == 0


def test_line_counting_cannot_be_disabled():
    with pytest.raises(ValueError, match="line gating is mandatory"):
        CounterConfig(min_origin_frames=2, require_line_crossing=False)


def test_confirm_frames_must_be_positive():
    with pytest.raises(ValueError, match="confirm_frames"):
        CounterConfig(confirm_frames=0)


def test_min_cross_travel_must_be_non_negative():
    with pytest.raises(ValueError, match="min_cross_travel"):
        CounterConfig(min_cross_travel=-0.1)


def test_revive_gap_frames_must_be_non_negative():
    with pytest.raises(ValueError, match="revive_gap_frames"):
        CounterConfig(revive_gap_frames=-1)


def test_track_first_seen_between_zones_can_still_count():
    """A bag first detected in the transit band (for example while being
    lifted) has no settled origin zone, but an observed crossing plus the
    destination confirmation is still a real load."""
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    evs = walk(c, 1, [0.70, 0.67, 0.65, 0.62, 0.58, 0.54, 0.50, 0.46, 0.42])
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert evs[0].track_id == 1


def test_revived_id_after_a_gap_can_count_again():
    """run_005 observation: an id that already counted was revived a few
    seconds later for a new bag. The new bag crossed the line and entered the
    truck, but the old emitted history blocked it. A gap must reset the id."""
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2))
    assert [e.direction for e in walk(c, 3, LOADED)] == [Direction.LOADED]
    assert c.loaded == 1

    evs = walk(c, 3, LOADED, start=len(LOADED) + 20)
    assert [e.direction for e in evs] == [Direction.LOADED]
    assert c.loaded == 2


def test_short_gap_preserves_pending_crossing_for_unemitted_track():
    """A detection flicker during the confirmation window must not drop a
    crossing that has not been emitted yet."""
    c = TransitionCounter(Zones(), CounterConfig(min_origin_frames=2, confirm_frames=5))
    evs = walk(c, 1, [0.90, 0.85, 0.80, 0.70, 0.66, 0.62, 0.58, 0.54])
    assert evs == []

    evs = walk(c, 1, [0.50, 0.46], start=10)
    assert [e.direction for e in evs] == [Direction.LOADED]


def test_line_inside_truck_jitter_without_zone_change_does_not_count():
    zones = Zones(cross_line=((0.0, 0.5), (1.0, 0.5)))
    c = TransitionCounter(zones, CounterConfig(min_origin_frames=2))
    evs = walk(c, 1, [0.55, 0.45, 0.44, 0.43, 0.42, 0.41, 0.40, 0.39, 0.38])
    assert evs == []
