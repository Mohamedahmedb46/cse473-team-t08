"""Run records: one small JSON file per training run in results/runs/.

The brief requires every run, including failed and abandoned ones, to write a
record with: the member who ran it, the commit hash, the configuration and
seed, the GPU, the training time, the peak GPU memory, and the final metrics.
A run resumed in a later session updates the SAME file and adds up its
training time. All result tables are generated from these files
(see src/reporting/tables.py).

Typical use inside a training script:

    record = RunRecord.open("vae_z32_b1_warm0_s0", study="vae_settings",
                            config=cfg, seed=0)
    with record.session():              # times this session, saves on exit,
        for step in ...:                # marks the run "failed" on exceptions
            ...
        record.update_metrics({"val_recon_mse": 0.012})
        record.finish()                 # status -> "completed"
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_RUNS_DIR = Path("results/runs")
SCHEMA_VERSION = 1


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def current_commit() -> str:
    sha = _git("rev-parse", "HEAD") or "unknown"
    dirty = bool(_git("status", "--porcelain"))
    return f"{sha}-dirty" if dirty and sha != "unknown" else sha


def current_member() -> str:
    """Who is running this. Set T08_MEMBER, otherwise falls back to git's user.name."""
    return os.environ.get("T08_MEMBER") or _git("config", "user.name") or "unknown"


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return "cpu"


def peak_gpu_memory_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except ImportError:
        pass
    return 0.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunRecord:
    def __init__(self, path: Path, data: dict[str, Any]):
        self.path = path
        self.data = data

    # ---- creation / resume -------------------------------------------------
    @classmethod
    def open(
        cls,
        run_id: str,
        *,
        study: str,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
        runs_dir: Path | str = DEFAULT_RUNS_DIR,
        notes: str = "",
    ) -> RunRecord:
        """Create the record, or load it if this run is being resumed."""
        path = Path(runs_dir) / f"{run_id}.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            data["status"] = "running"
            data["sessions"].append(cls._new_session())
            data["commit"] = current_commit()  # latest code that touched the run
            rec = cls(path, data)
        else:
            rec = cls(
                path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "study": study,
                    "status": "running",
                    "member": current_member(),
                    "commit": current_commit(),
                    "config": config or {},
                    "seed": seed,
                    "gpu": gpu_name(),
                    "training_time_s": 0.0,
                    "peak_gpu_memory_mb": 0.0,
                    "metrics": {},
                    "notes": notes,
                    "created": _now(),
                    "updated": _now(),
                    "sessions": [cls._new_session()],
                },
            )
        rec.save()
        return rec

    @staticmethod
    def _new_session() -> dict[str, Any]:
        return {"started": _now(), "gpu": gpu_name(), "commit": current_commit(), "seconds": 0.0}

    # ---- updates -----------------------------------------------------------
    def update_metrics(self, metrics: dict[str, Any]) -> None:
        self.data["metrics"].update(metrics)
        self.save()

    def add_note(self, text: str) -> None:
        self.data["notes"] = (self.data["notes"] + "\n" + text).strip()
        self.save()

    def record_peak_memory(self, megabytes: float | None = None) -> None:
        mb = peak_gpu_memory_mb() if megabytes is None else megabytes
        self.data["peak_gpu_memory_mb"] = max(self.data["peak_gpu_memory_mb"], mb)

    def finish(self, status: str = "completed") -> None:
        if status not in {"completed", "failed", "abandoned"}:
            raise ValueError(f"bad status {status!r}")
        self.data["status"] = status
        self.save()

    # ---- timing ------------------------------------------------------------
    @contextmanager
    def session(self):
        """Time this session, fold it into training_time_s, and always save.

        If the body raises, the run is marked "failed" with the error text and
        the exception propagates, so failed runs still leave a record.
        """
        start = time.monotonic()
        try:
            yield self
        except BaseException as exc:
            self.data["status"] = "failed"
            self.data["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.monotonic() - start
            self.data["sessions"][-1]["seconds"] = round(elapsed, 3)
            self.data["training_time_s"] = round(
                sum(s["seconds"] for s in self.data["sessions"]), 3
            )
            self.record_peak_memory()
            self.save()

    # ---- persistence -------------------------------------------------------
    def save(self) -> None:
        self.data["updated"] = _now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2, sort_keys=True, default=str)
        os.replace(tmp, self.path)


def load_run_records(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> list[dict[str, Any]]:
    records = []
    for p in sorted(Path(runs_dir).glob("*.json")):
        with open(p) as f:
            records.append(json.load(f))
    return records
