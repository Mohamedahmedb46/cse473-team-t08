import hashlib

from src.utils.hashing import read_checkpoint_rows, register_checkpoint, sha256_file


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"hello" * 100000)
    assert sha256_file(f) == hashlib.sha256(b"hello" * 100000).hexdigest()


def test_register_checkpoint_appends_and_dedups(tmp_path):
    csv_path = tmp_path / "checkpoints.csv"
    kwargs = dict(model="vae", run_id="r1", storage_url="https://x", sha256="ab" * 32)
    assert register_checkpoint(csv_path, **kwargs) is True
    assert register_checkpoint(csv_path, **kwargs) is False
    assert register_checkpoint(csv_path, **{**kwargs, "run_id": "r2"}) is True
    rows = read_checkpoint_rows(csv_path)
    assert [r["run_id"] for r in rows] == ["r1", "r2"]
    assert list(rows[0]) == ["model", "run_id", "storage_url", "sha256", "notes"]


def test_missing_csv_reads_as_empty(tmp_path):
    assert read_checkpoint_rows(tmp_path / "nope.csv") == []
