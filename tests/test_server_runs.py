import json

from bagcount import server


def test_nested_output_runs_are_discovered(tmp_path, monkeypatch) -> None:
    run = tmp_path / "bags_custom" / "run_1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "source": "clips/mid_1300.mp4",
        "frames": 10,
        "fps": 8,
        "loaded": 1,
        "unloaded": 0,
        "on_truck": 1,
        "wall_start": None,
    }))
    (run / "events.csv").write_text(
        "idx,track_id,frame,time_s,clock,direction,inferred,x,y,loaded,unloaded,on_truck\n"
    )
    monkeypatch.setattr(server, "OUT", tmp_path)

    runs = server.list_runs()

    assert [item["name"] for item in runs] == ["bags_custom/run_1"]
    assert server.get_run("bags_custom/run_1")["name"] == "bags_custom/run_1"
