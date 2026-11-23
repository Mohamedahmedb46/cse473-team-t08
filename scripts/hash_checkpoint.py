#!/usr/bin/env python3
"""Hash a checkpoint and list it in results/checkpoints.csv.

    python scripts/hash_checkpoint.py checkpoints/vae_z32/step_000012000.pt \
        --model vae --run-id vae_z32_b1_warm0_s0 \
        --url https://drive.google.com/file/d/<id>/view

Upload the file to cloud storage first, then register it here and commit the
updated CSV. Re-running with an unchanged file does not add a duplicate row.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.hashing import register_checkpoint, sha256_file  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--url", required=True, help="cloud-storage link to the file")
    p.add_argument("--notes", default="")
    p.add_argument("--csv", type=Path, default=Path("results/checkpoints.csv"))
    args = p.parse_args()

    digest = sha256_file(args.path)
    added = register_checkpoint(
        args.csv, model=args.model, run_id=args.run_id,
        storage_url=args.url, sha256=digest, notes=args.notes,
    )
    print(f"sha256 {digest}")
    print(f"{'added to' if added else 'already listed in'} {args.csv}")


if __name__ == "__main__":
    main()
