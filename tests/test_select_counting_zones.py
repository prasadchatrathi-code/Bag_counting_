import json

import numpy as np
import pytest

from bagcount.config import Config
from scripts.utils import select_counting_zones
from scripts.utils.select_counting_zones import (
    display_dimensions,
    make_zones_config,
    map_display_point,
    normalize_points,
)


def test_make_zones_config_normalizes_selected_coordinates(tmp_path):
    raw = make_zones_config(
        truck=[(100, 50), (300, 50), (320, 250)],
        dock=[(80, 300), (350, 300), (350, 450)],
        line=[(90, 280), (340, 280)],
        width=400,
        height=500,
    )

    assert raw["zones"]["truck"][0] == [0.25, 0.1]
    assert raw["zones"]["cross_line"] == [[0.225, 0.56], [0.85, 0.56]]
    config_path = tmp_path / "zones.json"
    config_path.write_text(json.dumps(raw))
    config = Config.load(config_path)
    assert config.zones.cross_line == ((0.225, 0.56), (0.85, 0.56))


def test_make_zones_config_rejects_invalid_selections():
    with pytest.raises(ValueError, match="at least three"):
        make_zones_config([(1, 1), (2, 2)], [(1, 1), (2, 2), (3, 3)],
                          [(0, 0), (1, 1)], 10, 10)
    with pytest.raises(ValueError, match="two distinct"):
        make_zones_config([(1, 1), (2, 2), (3, 3)], [(1, 1), (2, 2), (3, 3)],
                          [(2, 2), (2, 2)], 10, 10)


def test_normalize_points_requires_nonzero_frame_dimensions():
    with pytest.raises(ValueError, match="positive"):
        normalize_points([(1, 1)], 0, 10)


def test_display_dimensions_fit_screen_preserving_frame_aspect():
    width, height = display_dimensions(3840, 2160, 1920, 1080)

    assert width <= 1900
    assert height <= 1000
    assert width / height == pytest.approx(16 / 9, abs=0.002)


def test_display_click_maps_back_to_original_frame_coordinates():
    assert map_display_point(480, 270, 1920, 1080, 960, 540) == (960, 540)
    assert map_display_point(959, 539, 1920, 1080, 960, 540) == (1918, 1078)


def test_select_points_draws_polygon_with_opencv_api(monkeypatch):
    callbacks = {}
    monkeypatch.setattr(select_counting_zones, "get_screen_dimensions", lambda: (100, 100))
    monkeypatch.setattr(select_counting_zones.cv2, "namedWindow", lambda *_args: None)
    monkeypatch.setattr(select_counting_zones.cv2, "resizeWindow", lambda *_args: None)
    monkeypatch.setattr(select_counting_zones.cv2, "setMouseCallback",
                        lambda _window, callback: callbacks.setdefault("mouse", callback))
    monkeypatch.setattr(select_counting_zones.cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(select_counting_zones.cv2, "destroyWindow", lambda *_args: None)

    def finish_selection(_delay):
        for x, y in ((2, 2), (10, 2), (10, 10)):
            callbacks["mouse"](select_counting_zones.cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        return 13

    monkeypatch.setattr(select_counting_zones.cv2, "waitKey", finish_selection)
    points = select_counting_zones.select_points(np.zeros((20, 20, 3), dtype=np.uint8),
                                                  "Truck", min_points=3)

    assert points == [(2, 2), (10, 2), (10, 10)]


def test_select_video_zones_uses_first_frame_and_releases_video(monkeypatch):
    class FakeCapture:
        released = False

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((100, 200, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    capture = FakeCapture()
    monkeypatch.setattr(select_counting_zones.cv2, "VideoCapture", lambda _source: capture)
    chosen = iter([
        [(20, 10), (80, 10), (80, 50)],
        [(40, 60), (160, 60), (160, 90)],
        [(40, 55), (160, 55)],
    ])
    monkeypatch.setattr(
        select_counting_zones, "select_points", lambda *_args, **_kwargs: next(chosen)
    )

    result = select_counting_zones.select_video_zones("video.mp4")

    assert result["zones"]["truck"][0] == [0.1, 0.1]
    assert result["zones"]["cross_line"] == [[0.2, 0.55], [0.8, 0.55]]
    assert capture.released
