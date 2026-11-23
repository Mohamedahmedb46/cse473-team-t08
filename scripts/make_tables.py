#!/usr/bin/env python3
"""Rebuild results/tables/<study>.csv from every record in results/runs/.

    python scripts/make_tables.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting.tables import write_tables  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--out-dir", default="results/tables")
    p.add_argument("--completed-only", action="store_true",
                   help="leave failed/abandoned runs out of the tables")
    args = p.parse_args()
    paths = write_tables(args.runs_dir, args.out_dir, include_failed=not args.completed_only)
    for path in paths:
        print(f"wrote {path}")
    if not paths:
        print("no run records found")


if __name__ == "__main__":
    main()
