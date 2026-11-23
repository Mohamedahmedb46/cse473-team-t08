import csv

from src.reporting.tables import flatten_record, write_tables
from src.utils.run_record import RunRecord


def _make(tmp_path, run_id, study, latent, recon, status="completed"):
    rec = RunRecord.open(run_id, study=study, config={"model": {"latent": latent}},
                         seed=0, runs_dir=tmp_path / "runs")
    rec.update_metrics({"val": {"recon": recon}})
    rec.finish(status)


def test_flatten_record_uses_dotted_columns():
    row = flatten_record({"run_id": "r", "config": {"a": {"b": 1}}, "metrics": {"m": 2}})
    assert row["config.a.b"] == 1 and row["metrics.m"] == 2 and row["run_id"] == "r"


def test_write_tables_one_csv_per_study(tmp_path):
    _make(tmp_path, "a", "vae_settings", 16, 0.02)
    _make(tmp_path, "b", "vae_settings", 32, 0.01)
    _make(tmp_path, "c", "optimisers", 32, 0.5, status="failed")
    paths = write_tables(tmp_path / "runs", tmp_path / "tables")
    assert sorted(p.name for p in paths) == ["optimisers.csv", "vae_settings.csv"]
    with open(tmp_path / "tables" / "vae_settings.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert rows[1]["config.model.latent"] == "32"
    assert rows[1]["metrics.val.recon"] == "0.01"


def test_completed_only_filters_failed_runs(tmp_path):
    _make(tmp_path, "a", "s", 16, 0.02)
    _make(tmp_path, "b", "s", 32, 0.01, status="failed")
    write_tables(tmp_path / "runs", tmp_path / "tables", include_failed=False)
    with open(tmp_path / "tables" / "s.csv") as f:
        assert [r["run_id"] for r in csv.DictReader(f)] == ["a"]
