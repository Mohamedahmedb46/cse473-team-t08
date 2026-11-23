#!/usr/bin/env python3
"""Build Team T08's 64x64 ImageNet subset (TRAIN/VAL/TEST) from raw ILSVRC-2012 files.

Usage:
    python src/data/build_subset.py --config configs/subset.yaml

Running this script against the raw ILSVRC-2012 files must reproduce the
team's dataset exactly (project brief, section 3: Dataset and Splits).

What it does:
  1. Reads the 10 assigned classes from configs/classes.yaml.
  2. For each class, loads up to `max_train_per_class` training images from
     raw_train_dir/<wnid>/, converts them to 64x64 RGB (see
     src/data/preprocessing.py for the resize/crop method), and splits them
     into TRAIN/VAL with a fixed seed (src/data/splits.py).
  3. Loads the 50 official ILSVRC-2012 validation images per class as TEST,
     using the devkit ground truth to find which validation images belong
     to our 10 classes (src/data/imagenet_meta.py).
  4. Writes:
       - out_dir/images.npz    -- images (uint8, N x size x size x 3),
                                   labels (int64, N), split (str, N)
       - out_dir/index.csv     -- one row per image: split,label,wnid,
                                   source_path
       - out_dir/rejected.csv  -- files that failed to load/convert, with
                                   the reason, so the dataset report
                                   (Table 1.1) can state what was rejected
                                   and why.

The output array file is meant to be small enough (<200 MB) to copy into a
Colab session and load entirely into memory, rather than reading thousands
of individual files from Drive at training time.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src.` imports

from src.data.imagenet_meta import (  # noqa: E402
    load_ilsvrc_id_to_wnid,
    load_val_ground_truth,
    load_val_wnids_from_kaggle_csv,
    val_image_name,
)
from src.data.preprocessing import load_and_preprocess  # noqa: E402
from src.data.splits import stratified_train_val_split  # noqa: E402


def load_classes(classes_file: Path) -> list[dict]:
    with open(classes_file) as f:
        data = yaml.safe_load(f)
    return data["classes"]


def find_train_files(raw_train_dir: Path, wnid: str, limit: int) -> list[Path]:
    class_dir = raw_train_dir / wnid
    if not class_dir.is_dir():
        raise FileNotFoundError(
            f"No training folder for class {wnid} at {class_dir}. "
            "Check paths.raw_train_dir in your config."
        )
    files = sorted(
        p
        for p in class_dir.iterdir()
        if p.suffix.lower() in (".jpeg", ".jpg", ".png")
    )
    return files[:limit]


def build_test_index(
    classes: list[dict],
    raw_val_dir: Path,
    val_source: str,
    ground_truth_path: Path,
    meta_path: Path | None,
    per_class_limit: int,
) -> dict[str, list[Path]]:
    """Return {wnid: [paths of its official-validation images]} for our classes."""
    our_wnids = {c["wnid"] for c in classes}
    by_class: dict[str, list[Path]] = {w: [] for w in our_wnids}

    if val_source == "kaggle":
        # {filename: wnid}, e.g. {"ILSVRC2012_val_00000001.JPEG": "n01751748", ...}
        filename_to_wnid = load_val_wnids_from_kaggle_csv(ground_truth_path)
        for filename, wnid in sorted(filename_to_wnid.items()):
            if wnid in our_wnids and len(by_class[wnid]) < per_class_limit:
                by_class[wnid].append(raw_val_dir / filename)
    elif val_source == "devkit":
        if meta_path is None:
            raise ValueError("val_source: devkit requires paths.val_meta to be set")
        ilsvrc_id_to_wnid = load_ilsvrc_id_to_wnid(meta_path)
        ground_truth = load_val_ground_truth(ground_truth_path)  # index i -> ilsvrc_id of image i+1
        for i, ilsvrc_id in enumerate(ground_truth):
            wnid = ilsvrc_id_to_wnid.get(ilsvrc_id)
            if wnid in our_wnids and len(by_class[wnid]) < per_class_limit:
                by_class[wnid].append(raw_val_dir / val_image_name(i + 1))
    else:
        raise ValueError(f"Unknown val_source {val_source!r}, expected 'kaggle' or 'devkit'")

    for wnid, paths in by_class.items():
        if len(paths) < per_class_limit:
            print(
                f"WARNING: only found {len(paths)}/{per_class_limit} "
                f"official validation images for class {wnid}",
                file=sys.stderr,
            )
    return by_class


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/subset.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    repo_root = Path(__file__).resolve().parents[2]
    classes = load_classes(repo_root / cfg["classes_file"])

    raw_train_dir = Path(cfg["paths"]["raw_train_dir"])
    raw_val_dir = Path(cfg["paths"]["raw_val_dir"])
    val_source = cfg["paths"].get("val_source", "kaggle")
    val_ground_truth = Path(cfg["paths"]["val_ground_truth"])
    val_meta = cfg["paths"].get("val_meta")
    val_meta = Path(val_meta) if val_meta else None
    out_dir = repo_root / cfg["paths"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    size = cfg["image"]["size"]
    resize_shorter_to = cfg["image"]["resize_shorter_to"]
    val_fraction = cfg["split"]["val_fraction"]
    seed = cfg["split"]["seed"]
    max_train_per_class = cfg["limits"]["max_train_per_class"]
    test_per_class = cfg["limits"]["test_per_class"]

    all_images: list[np.ndarray] = []
    all_labels: list[int] = []
    all_splits: list[str] = []
    index_rows: list[dict] = []
    rejected_rows: list[dict] = []

    print(f"Building TEST index from official ILSVRC-2012 validation set ({val_source})...")
    test_paths_by_class = build_test_index(
        classes, raw_val_dir, val_source, val_ground_truth, val_meta, test_per_class
    )

    for cls in classes:
        wnid, label, name = cls["wnid"], cls["label"], cls["name"]
        print(f"[{label}] {name} ({wnid})")

        # --- TRAIN / VAL, from the training folder ---
        train_files = find_train_files(raw_train_dir, wnid, max_train_per_class)
        split = stratified_train_val_split(len(train_files), val_fraction, seed + label)

        for split_name, idx_list in (("train", split.train_indices), ("val", split.val_indices)):
            for idx in idx_list:
                path = train_files[idx]
                result = load_and_preprocess(path, size=size, resize_shorter_to=resize_shorter_to)
                if result.array is None:
                    rejected_rows.append(
                        {"source_path": str(path), "wnid": wnid, "reason": result.rejected_reason}
                    )
                    continue
                all_images.append(result.array)
                all_labels.append(label)
                all_splits.append(split_name)
                index_rows.append(
                    {"split": split_name, "label": label, "wnid": wnid, "source_path": str(path)}
                )

        # --- TEST, from the official validation set ---
        for path in test_paths_by_class.get(wnid, []):
            result = load_and_preprocess(path, size=size, resize_shorter_to=resize_shorter_to)
            if result.array is None:
                rejected_rows.append(
                    {"source_path": str(path), "wnid": wnid, "reason": result.rejected_reason}
                )
                continue
            all_images.append(result.array)
            all_labels.append(label)
            all_splits.append("test")
            index_rows.append(
                {"split": "test", "label": label, "wnid": wnid, "source_path": str(path)}
            )

    if all_images:
        images = np.stack(all_images, axis=0)
    else:
        images = np.zeros((0, size, size, 3), dtype=np.uint8)
    labels = np.array(all_labels, dtype=np.int64)
    splits = np.array(all_splits, dtype="<U5")

    npz_path = out_dir / "images.npz"
    np.savez_compressed(npz_path, images=images, labels=labels, split=splits)

    with open(out_dir / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "wnid", "source_path"])
        writer.writeheader()
        writer.writerows(index_rows)

    with open(out_dir / "rejected.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_path", "wnid", "reason"])
        writer.writeheader()
        writer.writerows(rejected_rows)

    size_mb = npz_path.stat().st_size / (1024 * 1024)
    print(f"\nWrote {len(all_images)} images to {npz_path} ({size_mb:.1f} MB)")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name}: {sum(1 for s in all_splits if s == split_name)}")
    print(f"Rejected: {len(rejected_rows)} files (see {out_dir / 'rejected.csv'})")
    if size_mb > 200:
        print("WARNING: images.npz exceeds the 200 MB target.", file=sys.stderr)


if __name__ == "__main__":
    main()
