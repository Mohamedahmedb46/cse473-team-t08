#!/usr/bin/env python3
"""Tables of the optimiser study, generated from results/runs/op_*.json.

    python scripts/summarize_optimizers.py

Writes results/tables/optimizers_summary.csv (best setting of each optimiser) and
results/tables/optimizers_seeds.csv (the three seeds of the best setting + mean/std + TEST).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting.optimizers import (  # noqa: E402
    NAMES,
    best_per_optimizer,
    best_seed_run,
    collect,
    seed_stats,
)
from src.utils.run_record import load_run_records  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--out-dir", default="results/tables")
    args = p.parse_args()
    rows = collect(load_run_records(args.runs_dir))
    if len([r for r in rows if r["seed"] == 0]) != 15:
        print("warning: expected 15 seed-0 runs, found", len([r for r in rows if r["seed"] == 0]))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    best = best_per_optimizer(rows)
    cols = ["optimizer", "lr", "weight_decay", "val_acc", "val_macro_f1", "best_step",
            "steps_run", "steps_to_90", "time_s", "s_per_100_steps", "peak_mem_mb",
            "at_grid_edge", "run_id"]
    with open(out / "optimizers_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows([{**r, "optimizer": NAMES[r["optimizer"]]} for r in best])
    for r in best:
        print(f"{NAMES[r['optimizer']]:15s} lr {r['lr']:<7g} VAL acc {r['val_acc']:.4f} "
              f"F1 {r['val_macro_f1']:.4f} steps to 90% {r['steps_to_90']} "
              f"time {r['time_s']:.0f}s edge={r['at_grid_edge']}")

    top = best[0]["trial"]
    stats = seed_stats(rows, top)
    chosen = best_seed_run(rows, top)
    cols = ["run_id", "seed", "val_acc", "val_macro_f1", "steps_to_90", "time_s", "test_acc",
            "test_macro_f1"]
    with open(out / "optimizers_seeds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted((r for r in rows if r["trial"] == top), key=lambda r: r["seed"]):
            w.writerow(r)
        w.writerow({"run_id": f"mean over seeds {stats['seeds']}",
                    **{k: stats[f"{k}_mean"] for k in
                       ("val_acc", "val_macro_f1", "steps_to_90", "time_s")}})
        w.writerow({"run_id": "std (n - 1)",
                    **{k: stats[f"{k}_std"] for k in
                       ("val_acc", "val_macro_f1", "steps_to_90", "time_s")}})
    print(f"best setting {top}: VAL macro-F1 mean {stats['val_macro_f1_mean']:.4f} "
          f"+- {stats['val_macro_f1_std']:.4f}; best seed run {chosen['run_id']}, "
          f"TEST macro-F1 {chosen['test_macro_f1']}")


if __name__ == "__main__":
    main()
