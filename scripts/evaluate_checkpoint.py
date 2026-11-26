#!/usr/bin/env python3
"""Evaluate a checkpoint listed in results/checkpoints.csv on VAL or TEST.

    python scripts/evaluate_checkpoint.py --run-id vae_z32_b1_warm0_s0 \
        --checkpoint checkpoints/vae_z32/step_000012000.pt \
        --npz data/processed/images.npz --split val

Steps: find the run in checkpoints.csv, verify the local file's SHA-256 matches
the listed hash, then hand it to the evaluator registered for that model type.

TEST is for final evaluation only: each final model is evaluated on TEST once
and no decision may depend on it. Use --split val while you are still choosing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_subset  # noqa: E402
from src.evaluation.registry import get_evaluator  # noqa: E402
from src.utils.hashing import read_checkpoint_rows, sha256_file  # noqa: E402

try:
    import src.evaluation.vae_evaluator  # noqa: F401  (registers the "vae" evaluator)
    # Import further model families' evaluator modules here as they're added, e.g.:
    # import src.evaluation.classifier_evaluator  # noqa: F401
except ImportError as exc:
    print(f"warning: a model family's evaluator failed to import ({exc}); "
          "its model type won't be evaluable until that dependency is installed",
          file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="local path to the weights")
    p.add_argument("--npz", type=Path, default=Path("data/processed/images.npz"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--csv", type=Path, default=Path("results/checkpoints.csv"))
    args = p.parse_args()

    rows = [r for r in read_checkpoint_rows(args.csv) if r["run_id"] == args.run_id]
    if not rows:
        sys.exit(f"run_id {args.run_id!r} is not listed in {args.csv}")

    digest = sha256_file(args.checkpoint)
    match = next((r for r in rows if r["sha256"] == digest), None)
    if match is None:
        listed = ", ".join(r["sha256"][:12] for r in rows)
        sys.exit(f"hash mismatch: file is {digest[:12]}..., listed: {listed}...")
    print(f"sha256 verified ({digest[:12]}...), model type: {match['model']}")

    if args.split == "test":
        print("NOTE: TEST is for the final evaluation only; do not use it to choose anything.")

    evaluator = get_evaluator(match["model"])
    metrics = evaluator(args.checkpoint, args.split, load_subset(args.npz))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
