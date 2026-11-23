"""Generate CSV tables from run records (results/runs/*.json).

The brief wants every table generated from the run records, not typed by hand.
Each record carries a `study` name (e.g. "vae_settings", "optimisers"); this
writes one CSV per study with one row per run:

    run_id, status, member, seed, gpu, commit, training_time_s,
    peak_gpu_memory_mb, config.<key>..., metrics.<key>...

Study-specific aggregation (mean/std over seeds, "steps to 90 %", ...) builds
on `flatten_record` and `group_by_study`.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.run_record import load_run_records

BASE_COLUMNS = [
    "run_id",
    "status",
    "member",
    "seed",
    "gpu",
    "commit",
    "training_time_s",
    "peak_gpu_memory_mb",
]


def flatten(prefix: str, obj: Any, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = obj


def flatten_record(rec: dict[str, Any]) -> dict[str, Any]:
    row = {c: rec.get(c) for c in BASE_COLUMNS}
    flatten("config", rec.get("config", {}), row)
    flatten("metrics", rec.get("metrics", {}), row)
    return row


def group_by_study(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(rec.get("study", "unknown"), []).append(rec)
    return groups


def write_tables(
    runs_dir: Path | str = "results/runs",
    out_dir: Path | str = "results/tables",
    include_failed: bool = True,
) -> list[Path]:
    """Write results/tables/<study>.csv for every study. Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for study, recs in group_by_study(load_run_records(runs_dir)).items():
        if not include_failed:
            recs = [r for r in recs if r.get("status") == "completed"]
        rows = [flatten_record(r) for r in recs]
        if not rows:
            continue
        extra = sorted({k for row in rows for k in row} - set(BASE_COLUMNS))
        path = out_dir / f"{study}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=BASE_COLUMNS + extra)
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    return written
