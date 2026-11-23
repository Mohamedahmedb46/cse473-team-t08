# Team T08 — Learning ImageNet Representations with VAEs and GANs

CSE473 Computational Intelligence, Fall 2026, Ain Shams University.
Unsupervised representation learning (a convolutional VAE, later a VAE-GAN) on ten ImageNet
classes, then using it for classification and generation. Rules and deliverables are in the
project brief; how we work together is in [CONTRIBUTING.md](CONTRIBUTING.md).

## Classes
| Label | WordNet ID | Class |
|---|---|---|
| 0 | n01530575 | brambling |
| 1 | n01695060 | Komodo dragon |
| 2 | n02106030 | collie |
| 3 | n02106166 | Border collie |
| 4 | n02233338 | cockroach |
| 5 | n02815834 | beaker |
| 6 | n02910353 | buckle |
| 7 | n03775546 | mixing bowl |
| 8 | n04033995 | quilt |
| 9 | n12144580 | corn |

(Source of truth: `configs/classes.yaml`.)

## Repo layout
```
src/
  data/         subset builder, preprocessing, splits, dataset loading
  models/       VAE, VAE-GAN, classifiers (one module per family)
  training/     training loops / entry points
  evaluation/   metrics and the evaluator registry
  reporting/    tables from run records, contribution report
  utils/        seeding, run records, resumable checkpoints, SHA-256 registry
scripts/        command-line entry points (see below)
configs/        YAML settings (classes, subset build, VAE ablation)
splits/         small committed index files (which image is in which split)
results/
  runs/         one JSON record per training run (failed ones too)
  tables/       CSV tables, generated from runs/
  figures/      figures used in the reports
  predictions.md  predictions written BEFORE each main study
  checkpoints.csv model weights on Drive + their SHA-256
notebooks/      00 build subset (Kaggle), 01 Colab setup
report/         milestone report PDFs, contribution report output
tests/          unit tests (no real data needed)
```

## Setup
```bash
pip install -r requirements-dev.txt     # Colab/Kaggle already have torch; locally install it yourself
python -m pytest && ruff check .
```

## Rebuilding the dataset
Raw ImageNet is never committed. We build from the free Kaggle competition
[ImageNet Object Localization Challenge](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)
(accept its rules; Internet in a notebook requires a phone-verified Kaggle account).

1. In a Kaggle notebook, add the competition as an input and turn Internet on.
2. Open `notebooks/00_build_subset_kaggle.ipynb` (or run the same cells by hand): it clones this
   repo, then runs
   ```bash
   python src/data/build_subset.py --config configs/subset.yaml
   ```
3. Output in `/kaggle/working/processed/`: `images.npz` (about 138 MB), `index.csv`, `rejected.csv`.
   Expected: **train 11,700 / val 1,300 / test 500, 0 rejected**.
4. Copy `index.csv` to `splits/subset_index.csv` and commit it; put `images.npz` in the team Drive
   folder under `data/`.
5. Draw the fixed 10 % labelled subset once and commit it:
   `python scripts/make_label_subset.py --npz <images.npz>`

How images are processed: convert to RGB (grayscale/CMYK handled), resize the shorter side to 64
with Lanczos, center-crop to 64×64 (`src/data/preprocessing.py`). TRAIN/VAL: a stratified 10 %
per-class split of the training images with seed 473 (`src/data/splits.py`). TEST: the 50 official
ILSVRC-2012 validation images per class, labelled from the official ground truth.

## Training on Colab
Open `notebooks/01_colab_setup.ipynb` at the start of each session: it mounts Drive, clones/pulls
the repo, copies `images.npz` to the local disk and loads it into memory. Training scripts must
resume from the newest checkpoint on Drive, since free sessions can end without warning:

```python
from src.utils.run_record import RunRecord
from src.utils.checkpoint import resume_if_possible, save_checkpoint
from src.utils.seed import set_seed

set_seed(cfg["seed"])
record = RunRecord.open(run_id, study="vae_settings", config=cfg, seed=cfg["seed"])
state = resume_if_possible(ckpt_dir, model=model, optimizer=opt, scheduler=sched)
with record.session():                    # times the session; marks the run failed on errors
    ...                                   # train; save_checkpoint(...) regularly
    record.update_metrics({...}); record.finish()
```

## Reproducing a result
1. Get the data as above and put `images.npz` where the scripts expect it (`data/processed/`).
2. Every number in a table comes from a run record: `python scripts/make_tables.py` rebuilds
   `results/tables/<study>.csv` from `results/runs/*.json`.
3. To re-evaluate a model listed in `results/checkpoints.csv`:
   ```bash
   python scripts/evaluate_checkpoint.py --run-id <run_id> --checkpoint <file> --split val
   ```
   It verifies the file's SHA-256 against the listed hash first.
4. Register a new checkpoint (after uploading it to Drive):
   `python scripts/hash_checkpoint.py <file> --model vae --run-id <run_id> --url <drive link>`
5. Contribution table and weekly-commit chart for the report:
   `python scripts/contribution_report.py`

## Status
- [x] Dataset builder, splits, tests
- [x] Run records, resumable checkpoints, checkpoint hashing, table generation, contribution report
- [ ] Convolutional VAE and the six-run settings study (`configs/vae/ablation.yaml`)
- [ ] Latent-space analysis; probes, fine-tuning, baselines, label efficiency
- [ ] Milestone 1 report, then Milestone 2
