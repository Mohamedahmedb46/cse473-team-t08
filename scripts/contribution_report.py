#!/usr/bin/env python3
"""Regenerate the contribution table and weekly-commit chart from git history.

    python scripts/contribution_report.py                 # whole history
    python scripts/contribution_report.py --range m1-final   # up to the tag

Writes report/contribution/contribution_table.csv and weekly_commits.png.
This is the script the brief asks you to cite in each milestone report.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting.contribution import collect, write_table, write_weekly_chart  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=".")
    p.add_argument("--range", dest="rev_range", default=None,
                   help="git revision range, e.g. m1-final or v1..v2")
    p.add_argument("--include-merges", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("report/contribution"))
    args = p.parse_args()

    members = collect(args.repo, args.rev_range, args.include_merges)
    table = args.out_dir / "contribution_table.csv"
    write_table(members, table)
    print(f"wrote {table}")
    chart = args.out_dir / "weekly_commits.png"
    if write_weekly_chart(members, chart):
        print(f"wrote {chart}")
    else:
        print("matplotlib not installed or no commits: chart skipped")


if __name__ == "__main__":
    main()
