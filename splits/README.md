# splits/

Small **index files** that pin down exactly which images belong to which split. These
ARE committed (they are tiny, and the contribution report lists them separately); the
images themselves are never committed.

| File | What it is | Made by |
|---|---|---|
| `subset_index.csv` | one row per image: `split,label,wnid,source_path` for TRAIN/VAL/TEST | copy of `index.csv` written by `src/data/build_subset.py` |
| `train_labelled_10pct_seed473.csv` | the class-stratified 10 % labelled subset of TRAIN (`row,label`, `row` indexes `images.npz`) | `python scripts/make_label_subset.py --npz <images.npz>` |

The 10 % subset is drawn **once** and reused for every model and in Milestone 2. Do not
redraw it.

After running the subset builder: copy `index.csv` to `splits/subset_index.csv` and commit it.
