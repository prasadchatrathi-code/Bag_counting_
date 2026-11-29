import json
import sys
from types import SimpleNamespace

from bagcount import cli


def test_count_option_applies_and_saves_manual_zones(tmp_path, monkeypatch):
    output = tmp_path / "run"
    selected = {
        "zones": {
            "truck": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5]],
            "dock": [[0.2, 0.6], [0.8, 0.6], [0.8, 0.9]],
            "cross_line": [[0.2, 0.55], [0.8, 0.55]],
        }
    }
    pipeline_instances = []

    class FakePipeline:
        def __init__(self, cfg, out, **_kwargs):
            self.cfg = cfg
            self.out = out
            self.stop = False
            pipeline_instances.append(self)

        def run(self, _source, **_kwargs):
            return SimpleNamespace(
                start_s=0, duration_s=0, frames=1, loaded=0, unloaded=0,
                on_truck=0, events_csv=str(self.out / "events.csv"),
            )

    monkeypatch.setattr(cli, "select_video_zones", lambda _source: selected)
    monkeypatch.setattr(cli, "Pipeline", FakePipeline)
    monkeypatch.setattr(sys, "argv", [
        "count", "video.mp4", "--out", str(output), "--select-coordinates"
    ])

    cli.main()

    assert pipeline_instances[0].cfg.zones.cross_line == ((0.2, 0.55), (0.8, 0.55))
    assert json.loads((output / "selected_zones.json").read_text()) == selected
