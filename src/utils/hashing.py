"""SHA-256 hashing and the results/checkpoints.csv registry.

The brief requires every model that appears in a table to be stored in cloud
storage and listed, with its SHA-256, in results/checkpoints.csv.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

CHECKPOINT_FIELDS = ["model", "run_id", "storage_url", "sha256", "notes"]


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def read_checkpoint_rows(csv_path: Path | str) -> list[dict]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def register_checkpoint(
    csv_path: Path | str,
    *,
    model: str,
    run_id: str,
    storage_url: str,
    sha256: str,
    notes: str = "",
) -> bool:
    """Append a row to checkpoints.csv. Returns False if run_id+sha256 is already listed."""
    csv_path = Path(csv_path)
    rows = read_checkpoint_rows(csv_path)
    if any(r["run_id"] == run_id and r["sha256"] == sha256 for r in rows):
        return False
    rows.append(
        {
            "model": model,
            "run_id": run_id,
            "storage_url": storage_url,
            "sha256": sha256,
            "notes": notes,
        }
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return True
