# Working in this repo

The history is part of the assessment, so a few rules are not optional.

## Git rules (from the project brief)
- **Commit from your own account** with one consistent name and email on every machine
  (laptop, Colab, Kaggle). Set it once per environment:
  `git config --global user.name "..."` and `git config --global user.email "..."`.
  If you commit from github.com, Colab or Kaggle, use your GitHub no-reply address
  (GitHub > Settings > Emails). If you still end up with several identities, add a
  `.mailmap` file so the contribution report merges them.
- Write commit messages that say what changed and why ("Add KL warm-up to VAE loss", not "update").
- Commit steadily, every week. Long silences followed by huge commits get discussed in the oral.
- **Never force-push. Never delete a branch before it is merged.**
- Merge pull requests with **Create a merge commit** only. In GitHub: Settings > General >
  untick *Allow squash merging* and *Allow rebase merging*.
- Tag the submitted commits `m1-final` and `m2-final`.

## Workflow
1. `git pull`, then branch: `git switch -c <your-name>/<short-topic>` (e.g. `sara/vae-loss`).
2. Work, commit small and often, push the branch.
3. Open a pull request (the template has the checklist) and ask a teammate to look at it.
4. Merge with a merge commit.

Direct pushes to `main` are fine for tiny things like fixing a typo in the README.

## What must never be committed
Images, `images.npz`, model weights, tokens or passwords. `.gitignore` blocks the usual
patterns, but check `git status` before `git add`. Never `git add -A` blindly on Colab/Kaggle.
Keep notebooks small: clear their outputs before committing.

## Run records, checkpoints, tables
- **Every training run** (failed and abandoned ones too) writes `results/runs/<run_id>.json`
  via `src/utils/run_record.py`. Set `T08_MEMBER` to your name before running.
  A resumed run updates the same file.
- **Checkpoints** go to Drive, then are listed with their SHA-256 in `results/checkpoints.csv`:
  `python scripts/hash_checkpoint.py <file> --model ... --run-id ... --url ...`
- **Tables are generated, not typed:** `python scripts/make_tables.py` rebuilds
  `results/tables/*.csv` from the run records.
- **Predictions first:** before each main study (VAE settings, label efficiency, the three
  advanced classifiers, the optimiser study, VAE vs VAE-GAN, generated images as training
  data) add your prediction and name to `results/predictions.md` and commit it, *then* run.

## Protocol reminders
Fit everything (normalisation, models, probes) on TRAIN; make every choice on VAL;
evaluate each final model once on TEST. Max 8 hyperparameter trials per classifier,
all at 100 % of the labels, every trial reported. Same augmentation, early-stopping rule
and step budget for every classifier.

## Code
- Run from the repo root. `python -m pytest` and `ruff check .` must pass (CI runs both).
- Put code in `src/<area>/`, a runnable entry point in `scripts/`, settings in `configs/`.
- Add a test with each new piece of logic. Tests must not need the real dataset.
- Public code you adapt needs a comment with its source. Code sharing between teams is not allowed.
