#!/usr/bin/env python3
"""Draw the class-stratified 10 % labelled subset of TRAIN once, with a fixed seed.

    python scripts/make_label_subset.py --npz data/processed/images.npz

Writes splits/train_labelled_10pct_seed473.csv (columns: row, label), where
`row` indexes images.npz. COMMIT that file: Milestone 1 and Milestone 2 must
use exactly the same subset.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_subset  # noqa: E402
from src.data.splits import stratified_label_subset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=473)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    subset = load_subset(args.npz)
    train_rows = subset.rows("train")
    train_labels = subset.labels[train_rows]
    picked = stratified_label_subset(train_labels, args.fraction, args.seed)
    rows = [int(train_rows[i]) for i in picked]

    pct = round(args.fraction * 100)
    out = args.out or Path(f"splits/train_labelled_{pct}pct_seed{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "label"])
        for r in rows:
            w.writerow([r, int(subset.labels[r])])
    print(f"wrote {len(rows)} indices to {out}")


if __name__ == "__main__":
    main()
