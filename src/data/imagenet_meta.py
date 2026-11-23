"""Helpers for reading the official ILSVRC-2012 validation ground truth.

Two sources are supported, since teams may use either:

1. The official devkit:
     - ILSVRC2012_validation_ground_truth.txt: 50,000 lines, one per
       validation image in file order (ILSVRC2012_val_00000001.JPEG ...
       _00050000.JPEG), each an integer ILSVRC2012_ID in [1, 1000].
     - meta.mat (or meta_clsloc.mat): maps each ILSVRC2012_ID to its
       WordNet ID. Parsing it pulls in scipy (imported lazily below), so
       this module also accepts a pre-extracted CSV with columns
       `ilsvrc_id,wnid` as a lighter-weight alternative -- generate it
       once with e.g.:
         python -c "
         import scipy.io, csv
         m = scipy.io.loadmat('meta.mat', squeeze_me=True)['synsets']
         with open('meta.csv', 'w', newline='') as f:
             w = csv.writer(f); w.writerow(['ilsvrc_id', 'wnid'])
             for row in m[:1000]:
                 w.writerow([int(row['ILSVRC2012_ID']), str(row['WNID'])])
         "

2. The Kaggle "ImageNet Object Localization Challenge" dataset, which ships
   `LOC_val_solution.csv` directly: one row per validation image with
   columns `ImageId,PredictionString`, where PredictionString starts with
   the WordNet ID (e.g. "n01530575 36 54 ..." for a localization box --
   only the leading wnid matters here). No devkit/meta.mat/scipy needed;
   use `load_val_wnids_from_kaggle_csv` instead of the two functions below.
"""
from __future__ import annotations

import csv
from pathlib import Path


def load_ilsvrc_id_to_wnid(meta_path: Path | str) -> dict[int, str]:
    """Load the ILSVRC2012_ID -> WordNet ID mapping.

    Accepts either a CSV with columns ilsvrc_id,wnid, or a devkit meta.mat /
    meta_clsloc.mat file (requires scipy, imported lazily).
    """
    meta_path = Path(meta_path)
    if meta_path.suffix.lower() == ".csv":
        mapping: dict[int, str] = {}
        with open(meta_path, newline="") as f:
            for row in csv.DictReader(f):
                mapping[int(row["ilsvrc_id"])] = row["wnid"]
        return mapping

    # .mat devkit file
    import scipy.io  # lazy import: only needed for this path

    data = scipy.io.loadmat(str(meta_path), squeeze_me=True)["synsets"]
    mapping = {}
    for row in data[:1000]:  # first 1000 entries are the leaf classes
        mapping[int(row["ILSVRC2012_ID"])] = str(row["WNID"])
    return mapping


def load_val_ground_truth(ground_truth_path: Path | str) -> list[int]:
    """Load ILSVRC2012_validation_ground_truth.txt as a list of ILSVRC2012_IDs.

    Index i (0-based) of the returned list corresponds to
    ILSVRC2012_val_{i+1:08d}.JPEG.
    """
    ground_truth_path = Path(ground_truth_path)
    with open(ground_truth_path) as f:
        return [int(line.strip()) for line in f if line.strip()]


def val_image_name(index_1based: int) -> str:
    """Official validation image filename for a 1-indexed image number."""
    return f"ILSVRC2012_val_{index_1based:08d}.JPEG"


def load_val_wnids_from_kaggle_csv(solution_path: Path | str) -> dict[str, str]:
    """Load Kaggle's LOC_val_solution.csv as {image_filename: wnid}.

    LOC_val_solution.csv has columns ImageId,PredictionString, where
    ImageId is the filename without extension (e.g. ILSVRC2012_val_00000001)
    and PredictionString's first whitespace-separated token is the
    WordNet ID. This is the ground truth shipped with Kaggle's "ImageNet
    Object Localization Challenge" dataset -- no devkit/meta.mat/scipy
    needed.
    """
    solution_path = Path(solution_path)
    mapping: dict[str, str] = {}
    with open(solution_path, newline="") as f:
        for row in csv.DictReader(f):
            image_id = row["ImageId"]
            wnid = row["PredictionString"].split()[0]
            mapping[f"{image_id}.JPEG"] = wnid
    return mapping
