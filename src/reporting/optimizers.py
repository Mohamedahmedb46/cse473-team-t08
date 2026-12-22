"""Summaries of the optimiser study (Milestone 2 step 2), computed from the run records.

Nothing here is typed by hand: every number comes from results/runs/op_*.json.

    collect(runs)            one flat dict per finished run of the study
    best_per_optimizer(...)  the best learning rate of each optimiser (VAL macro-F1)
    seed_stats(...)          mean and standard deviation over the seeds of one setting
"""
from __future__ import annotations

import statistics
from typing import Any

OPTIMIZER_ORDER = ["sgd", "rmsprop", "adam", "nadam", "adamw"]
NAMES = {"sgd": "SGD + Nesterov", "rmsprop": "RMSprop", "adam": "Adam", "nadam": "NAdam",
         "adamw": "AdamW"}


def collect(records: list[dict[str, Any]], prefix: str = "op_") -> list[dict[str, Any]]:
    """Flat rows for the completed runs whose id starts with `prefix`."""
    rows = []
    for rec in records:
        if not rec["run_id"].startswith(prefix) or rec.get("status") != "completed":
            continue
        m, c = rec["metrics"], rec["config"]
        rows.append({
            "run_id": rec["run_id"],
            "trial": rec["run_id"][len(prefix):].rsplit("_p100_s", 1)[0],
            "optimizer": c["optimizer"], "lr": c["lr"], "weight_decay": c["weight_decay"],
            "seed": c["seed"],
            "val_acc": m["val_acc"], "val_macro_f1": m["val_macro_f1"],
            "best_step": m["best_step"], "steps_run": m["steps_run"],
            "steps_to_90": m.get("steps_to_90pct_val_acc"),
            "time_s": rec["training_time_s"],
            "s_per_100_steps": 100 * rec["training_time_s"] / m["steps_run"],
            "peak_mem_mb": rec["peak_gpu_memory_mb"], "gpu": rec["gpu"],
            "test_acc": m.get("test_acc"), "test_macro_f1": m.get("test_macro_f1"),
            "history": m["history"],
        })
    return rows


def grid(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    """The learning rates tried per optimiser (seed 0 runs)."""
    out: dict[str, list[float]] = {}
    for r in rows:
        if r["seed"] == 0:
            out.setdefault(r["optimizer"], []).append(r["lr"])
    return {k: sorted(set(v)) for k, v in out.items()}


def best_per_optimizer(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best seed-0 run of each optimiser by VAL macro-F1, best optimiser first.

    `at_grid_edge` is True when the best learning rate is the smallest or the largest one
    tried: the true optimum may then lie outside the three values.
    """
    lrs = grid(rows)
    best = []
    for opt in OPTIMIZER_ORDER:
        runs = [r for r in rows if r["optimizer"] == opt and r["seed"] == 0]
        if not runs:
            continue
        b = max(runs, key=lambda r: r["val_macro_f1"])
        best.append({**b, "at_grid_edge": b["lr"] in (min(lrs[opt]), max(lrs[opt]))})
    return sorted(best, key=lambda r: -r["val_macro_f1"])


def seed_stats(rows: list[dict[str, Any]], trial: str) -> dict[str, Any]:
    """Mean and sample standard deviation (n - 1) over the seeds of one setting."""
    runs = sorted((r for r in rows if r["trial"] == trial), key=lambda r: r["seed"])
    if len(runs) < 2:
        raise ValueError(f"{trial}: need at least two seeds, found {len(runs)}")
    out: dict[str, Any] = {"trial": trial, "seeds": [r["seed"] for r in runs]}
    for key in ("val_acc", "val_macro_f1", "steps_to_90", "time_s"):
        v = [r[key] for r in runs]
        out[f"{key}_mean"], out[f"{key}_std"] = statistics.mean(v), statistics.stdev(v)
    return out


def best_seed_run(rows: list[dict[str, Any]], trial: str) -> dict[str, Any]:
    """The seed run with the highest VAL macro-F1: the study's best classifier."""
    return max((r for r in rows if r["trial"] == trial), key=lambda r: r["val_macro_f1"])
