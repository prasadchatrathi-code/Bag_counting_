import json

import pytest

from bagcount.config import Config


def test_defaults_have_thirty_frame_tracker_and_line_gating():
    cfg = Config()
    assert cfg.detector.tracker_max_age == 30
    assert cfg.counter.require_line_crossing is True


def test_config_loads_explicit_count_line(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({
        "zones": {"cross_line": [[0.1, 0.66], [0.9, 0.66]]},
        "detector": {"tracker_max_age": 30},
        "counter": {"require_line_crossing": True, "cross_line_tolerance": 0.02},
    }))
    cfg = Config.load(path)
    assert cfg.zones.cross_line == ((0.1, 0.66), (0.9, 0.66))
    assert cfg.detector.tracker_max_age == 30
    assert cfg.counter.cross_line_tolerance == 0.02


def test_config_loads_new_confirmation_knobs_and_ignores_legacy_keys(tmp_path):
    path = tmp_path / "counting.json"
    path.write_text(json.dumps({
        "counter": {
            "confirm_frames": 7,
            "min_cross_travel": 0.04,
            "stitch_radius": 0.08,   # removed global-id stitching key
            "dedup_frames": 80,      # removed root-dedup key
        },
    }))
    cfg = Config.load(path)
    assert cfg.counter.confirm_frames == 7
    assert cfg.counter.min_cross_travel == 0.04


def test_config_rejects_invalid_count_line(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"zones": {"cross_line": [[0.1, 0.6]]}}))
    with pytest.raises(ValueError, match="two points"):
        Config.load(path)


def test_config_rejects_disabled_count_line(tmp_path):
    path = tmp_path / "zone-only.json"
    path.write_text(json.dumps({"counter": {"require_line_crossing": False}}))
    with pytest.raises(ValueError, match="line gating is mandatory"):
        Config.load(path)
