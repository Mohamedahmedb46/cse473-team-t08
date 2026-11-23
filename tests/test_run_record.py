import json

import pytest

from src.utils.run_record import RunRecord, load_run_records


def test_new_record_has_required_fields(tmp_path):
    rec = RunRecord.open("r1", study="vae_settings", config={"latent": 32}, seed=0,
                         runs_dir=tmp_path)
    data = json.loads((tmp_path / "r1.json").read_text())
    for key in ("member", "commit", "config", "seed", "gpu", "training_time_s",
                "peak_gpu_memory_mb", "metrics", "status", "study"):
        assert key in data
    assert data["config"] == {"latent": 32}
    assert data["status"] == "running"
    assert rec.path == tmp_path / "r1.json"


def test_finish_and_metrics_are_saved(tmp_path):
    rec = RunRecord.open("r1", study="s", runs_dir=tmp_path)
    with rec.session():
        rec.update_metrics({"val_acc": 0.5})
        rec.finish()
    data = json.loads((tmp_path / "r1.json").read_text())
    assert data["status"] == "completed"
    assert data["metrics"] == {"val_acc": 0.5}


def test_exception_marks_run_failed_but_keeps_record(tmp_path):
    rec = RunRecord.open("r1", study="s", runs_dir=tmp_path)
    with pytest.raises(RuntimeError):
        with rec.session():
            raise RuntimeError("out of memory")
    data = json.loads((tmp_path / "r1.json").read_text())
    assert data["status"] == "failed"
    assert "out of memory" in data["error"]


def test_resume_updates_same_file_and_adds_training_time(tmp_path):
    first = RunRecord.open("r1", study="s", config={"a": 1}, runs_dir=tmp_path)
    with first.session():
        pass
    first.data["sessions"][0]["seconds"] = 100.0
    first.data["training_time_s"] = 100.0
    first.save()

    second = RunRecord.open("r1", study="s", config={"a": 999}, runs_dir=tmp_path)
    second.data["sessions"][-1]["seconds"] = 50.0
    with second.session():
        pass
    data = json.loads((tmp_path / "r1.json").read_text())
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert len(data["sessions"]) == 2
    assert data["config"] == {"a": 1}  # original config is kept on resume
    assert data["training_time_s"] >= 100.0  # first session's time is not lost


def test_peak_memory_only_grows(tmp_path):
    rec = RunRecord.open("r1", study="s", runs_dir=tmp_path)
    rec.record_peak_memory(500.0)
    rec.record_peak_memory(300.0)
    assert rec.data["peak_gpu_memory_mb"] == 500.0


def test_bad_status_rejected(tmp_path):
    rec = RunRecord.open("r1", study="s", runs_dir=tmp_path)
    with pytest.raises(ValueError):
        rec.finish("done-ish")


def test_member_comes_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("T08_MEMBER", "Abobakr")
    rec = RunRecord.open("r1", study="s", runs_dir=tmp_path)
    assert rec.data["member"] == "Abobakr"


def test_load_run_records(tmp_path):
    RunRecord.open("a", study="s", runs_dir=tmp_path)
    RunRecord.open("b", study="s", runs_dir=tmp_path)
    assert [r["run_id"] for r in load_run_records(tmp_path)] == ["a", "b"]
