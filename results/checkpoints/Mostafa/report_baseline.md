# 4.4 Supervised baseline (Mostafa)

## Question

How well does the same network do with **no** autoencoder pretraining? The supervised
baseline is the fine-tuned encoder's exact network (4.3), trained the same way, but every
weight starts **random**. Comparing the two isolates the one thing that differs: the
pretrained encoder weights. This is the control that tells us whether learning from
unlabelled pictures first helps.

## Method

**Network:** identical to 4.3.
- Encoder: four convolutions (3→32→64→128→256 channels, kernel 4, stride 2, ReLU), then
  Linear(4096→256).
- Head: Linear(256→128) → ReLU → Dropout → Linear(128→10).
- 1,773,162 parameters, all trained with cross-entropy.
- No weights are loaded: the encoder and head both start from PyTorch's default random
  initialisation.

**Training rules (shared with 4.3 and the probes):**
- Same augmentation: horizontal flip and a shift of up to 4 px.
- Adam, batch 64, at most 3,000 steps.
- VAL macro-F1 checked every 100 steps; stop after 5 checks without improvement; the
  best-on-VAL weights are reported.

**Same code:**
- The baseline runs through the same training script as the fine-tuned encoder
  (`src/training/finetune.py`), with its own config, `configs/baseline/baseline.yaml`.
- That config sets `pretrained: false`, and the script refuses an autoencoder checkpoint
  for it, so the two classifiers can only differ in their starting weights.
- `tests/test_baseline.py` checks that the shared rules and the head are identical.

**Tuning:**
- 8 trials at 100 % labels, chosen by VAL macro-F1; TEST was not used.
- The head architecture (MLP, 128 hidden units) was kept fixed in every trial, so "same
  encoder + head" holds whichever trial wins.
- b1 and b2 repeat the fine-tuned encoder's t1 and t5, so they give direct like-for-like
  comparisons.

## Results

**Table 4.4a: all tuning trials** (100 % labels, seed 0, VAL; time measured on a Tesla T4).

| Trial | Change from b1 | VAL acc | VAL macro-F1 | Best step | Steps run | Time (s) |
|---|---|---|---|---|---|---|
| **b1** | **— (lr 1e-3, no dropout)** | **0.632** | **0.634** | 2700 | 3000 | 36.6 |
| b2 | dropout 0.3 | 0.631 | 0.627 | 2000 | 2500 | 29.7 |
| b3 | lr 3e-4 | 0.624 | 0.620 | 2900 | 3000 | 36.1 |
| b4 | lr 3e-4, dropout 0.3 | 0.626 | 0.625 | 2800 | 3000 | 36.5 |
| b5 | lr 3e-3, dropout 0.3 | 0.462 | 0.464 | 2600 | 3000 | 35.6 |
| b6 | dropout 0.3, weight decay 1e-4 | 0.624 | 0.623 | 2300 | 2800 | 33.4 |
| b7 | dropout 0.5 | 0.628 | 0.624 | 3000 | 3000 | 35.5 |
| b8 | dropout 0.3, weight decay 1e-3 | 0.602 | 0.598 | 3000 | 3000 | 36.1 |

Peak GPU memory was about 123 MB for every trial.

**Chosen setting: b1** (MLP 128, no dropout, lr 1e-3, no weight decay). It was reused
unchanged at 10 % labels on the shared subset `splits/train_labelled_10pct_seed473.csv`
(1,170 images, 117 per class), with seeds 0, 1 and 2.

**Table 4.4b: final numbers, compared with the fine-tuned encoder.**
The 10 % rows are mean ± sample SD over 3 seeds.

| Labels | Model | VAL acc | VAL macro-F1 | TEST acc | TEST macro-F1 |
|---|---|---|---|---|---|
| 100 % | Baseline (b1) | 0.632 | 0.634 | 0.576 | 0.576 |
| 100 % | Fine-tuned (t5) | 0.655 | 0.652 | 0.602 | 0.593 |
| 10 % | Baseline (b1) | 0.438 ± 0.013 | 0.435 ± 0.014 | 0.417 ± 0.019 | 0.410 ± 0.020 |
| 10 % | Fine-tuned (t5) | 0.452 ± 0.010 | 0.450 ± 0.009 | 0.439 ± 0.011 | 0.430 ± 0.008 |

Per seed at 10 % (VAL macro-F1 / TEST macro-F1):
- seed 0: 0.451 / 0.418
- seed 1: 0.428 / 0.388
- seed 2: 0.427 / 0.424

The best steps were 700, 900 and 1,000.

## Discussion

1. **Pretraining gives a small, consistent edge, not a clear win.**
   - The fine-tuned encoder is ahead in every comparison, by 1.5–2 points of macro-F1:
     - +1.8 VAL and +1.7 TEST at 100 %;
     - +1.5 VAL and +1.9 TEST at 10 %.
   - By the brief's rule (a gap counts only if it exceeds the larger seed SD), the
     advantage at 10 % holds on VAL (0.015 > 0.014) but not on TEST (0.019 < 0.020).
   - At 100 % there is only one seed per model, so no SD is available. A 1.7-point gap
     on 500 TEST images (one image = 0.2 points) is within what chance could produce.
2. **The edge does not grow when labels are scarce.**
   - We expected the pretrained encoder to matter most at 10 %. It didn't: the gap is
     about the same at both label levels.
   - Both models lose about 20 points of VAL macro-F1 going from 100 % to 10 %
     (baseline −19.8, fine-tuned −20.2).
   - A likely reason: the autoencoder's features are built for rebuilding pixels. The
     fine-tuned encoder had to change them a lot to classify (see 4.3, trials t2/t4). So
     its head start over random weights is modest, and with only 117 labels per class
     both networks overfit quickly.
3. **The random network is more fragile to the learning rate.**
   - lr 3e-3 collapsed to 0.464 (b5).
   - The other learning rates and regularisers (b1–b4, b6, b7) all landed within 1.5
     points, which is within single-seed noise.
   - Strong weight decay (1e-3, b8) held the network back (0.598).
4. **Dropout did not help the baseline.** b2 (0.627) scored slightly below b1 (0.634),
   whereas dropout 0.3 was the best change for the fine-tuned encoder (+2.8). The
   difference is small and from one seed, so we read it as "dropout doesn't matter much
   here", not as dropout hurting.
5. **The baseline learns more slowly.**
   - Many trials were still improving at the 3,000-step limit (best step 2,700–3,000).
   - At 10 %, the baseline peaked later than the fine-tuned encoder (700–1,000 vs.
     400–800 steps). That fits starting from nothing.
   - A longer step budget might have helped the baseline at 100 %. The limit is shared,
     so the comparison stays fair.
6. **VAL vs. TEST.**
   - TEST is about 6 points below VAL at 100 %, for the same reasons as in 4.3:
     - b1 was the best of 8 on VAL, so its VAL score carries a selection bonus;
     - TEST has only 500 images.
   - At 10 %, the baseline's TEST scores vary more between seeds (0.388–0.424) than its
     VAL scores. That larger spread is why the TEST gap does not pass the SD rule.

## Reproducibility

- **Code:**
  - `configs/baseline/baseline.yaml`
  - `src/training/finetune.py` (shared with 4.3)
  - `tests/test_baseline.py`
- **Run records:** `results/runs/bl_b{1..8}_p100_s0.json` and
  `results/runs/bl_b1_p10_s{0,1,2}.json`, collected in `results/tables/baseline.csv`.
- **Checkpoints:** best-on-VAL weights in Drive under `checkpoints/<run_id>/best.pt`, with
  hashes in `results/checkpoints.csv`.
- **Command (10 % example):**
  ```
  python -m src.training.finetune --config configs/baseline/baseline.yaml --trial b1 \
    --seed 0 --label-subset splits/train_labelled_10pct_seed473.csv \
    --npz images.npz --eval-test
  ```
- **Notes:**
  - The TEST numbers were added in a separate final pass that reloaded each run's
    `best.pt` and only evaluated (under 1 s per run); the recorded training time includes
    that pass.
  - The first TEST attempt hit a bug when resuming on a GPU (commit `ee7df5d`). It was
    fixed in `src/utils/checkpoint.py` and the records were restored (`c6140fd`) before
    the valid TEST pass (`05dadd5`). No result was affected.
