# Team T08 — Learning ImageNet Representations with VAEs and GANs

CSE473 Computational Intelligence, Fall 2026.

## Classes
brambling, Komodo dragon, collie, Border collie, cockroach, beaker, buckle, mixing bowl, quilt, corn.

## Repo layout
- `src/` — all source code (data pipeline, VAE, classifiers, training scripts)
- `tests/` — unit tests
- `configs/` — run configuration files (YAML/JSON)
- `results/` — output tables (CSV), figures, run records (`results/runs/`), predictions log, checkpoint hashes
- `notebooks/` — exploratory/Colab notebooks
- `report/` — the milestone report PDFs

## Setup
```bash
pip install -r requirements.txt
```

## Rebuilding the dataset
Raw ImageNet files are never committed to this repo (see `.gitignore`) — you
rebuild the subset locally/in Colab/in Kaggle from your own copy of
ILSVRC-2012.

1. Accept the ImageNet terms of access and get ILSVRC-2012. Easiest: join the
   free ["ImageNet Object Localization Challenge"](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)
   on Kaggle (no approval wait) and attach it to a Kaggle notebook. It also
   works via [image-net.org](https://image-net.org/download.php) or the
   Hugging Face [`ILSVRC/imagenet-1k`](https://huggingface.co/datasets/ILSVRC/imagenet-1k)
   dataset (both require requesting/accepting access first).
2. Get the validation ground truth. With the Kaggle dataset this is already
   included as `LOC_val_solution.csv` (default `val_source: kaggle` in
   `configs/subset.yaml`). With image-net.org/the official devkit, use
   `ILSVRC2012_validation_ground_truth.txt` + `meta.mat` and set
   `val_source: devkit` instead (see `src/data/imagenet_meta.py`).
3. Edit `configs/subset.yaml`: point `paths.raw_train_dir`, `paths.raw_val_dir`,
   and `paths.val_ground_truth` (and `paths.val_meta` if using `devkit`) at
   your copies.
4. Run:
   ```bash
   python src/data/build_subset.py --config configs/subset.yaml
   ```

This reads the 10 assigned classes from `configs/classes.yaml`, converts
each image to 64×64 RGB (resize shorter side to 64, then center-crop — see
`src/data/preprocessing.py` for why), and writes to `paths.out_dir`
(default `data/processed/`, gitignored):
- `images.npz` — all images/labels/split arrays, meant to be copied into a
  Colab session and loaded fully into memory (should stay well under 200 MB).
- `index.csv` — one row per image: split, label, wnid, source path.
- `rejected.csv` — any file that failed to load/convert, with the reason.

TRAIN/VAL come from each class's training folder, split per class with a
fixed seed (10% stratified VAL, see `src/data/splits.py`); TEST is always
the 50 official ILSVRC-2012 validation images per class, identified via the
devkit ground truth (`src/data/imagenet_meta.py`).

Run the unit tests (synthetic images only, no raw ImageNet data needed):
```bash
python -m pytest tests/
```

## Reproducing a result
TODO: how to run one table's generation script end to end.
