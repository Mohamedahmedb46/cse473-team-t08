# 4.3 Fine-tuned encoder (Abobakr)

## Question

Does starting from the autoencoder's encoder help a classifier when the whole network
is allowed to learn from labels? The frozen probes (4.1, 4.2) only train a head on top
of fixed features. Here the encoder is unfrozen, so the labels can reshape the features.
The supervised baseline (4.4) uses the identical network from a random start, so any gap
between the two is caused only by the pretrained weights.

## Method

**Network.**
- Encoder: Marwan's chosen autoencoder (run `large_256`, epoch 39, VAL MSE 0.01052,
  SHA-256 `a6cf18ac…18128f0`). Four convolutions (3→32→64→128→256 channels, kernel 4,
  stride 2, ReLU) take a 64×64 image to a 4×4×256 map. A linear layer then maps it to a
  256-number latent. Only the encoder weights (`encoder_conv.*`, `to_latent.*`) are
  loaded; the decoder is discarded.
- Head: Linear(256→128) → ReLU → Dropout → Linear(128→10).
- The whole network has 1,773,162 trainable parameters, and all of them are trained with
  cross-entropy.

**Training rules (shared with the supervised baseline and the probes).**
- Inputs are scaled to [0, 1].
- Augmentation: random horizontal flip and a random shift of up to 4 px (reflect padding).
- Optimiser: Adam, batch 64, at most 3,000 steps.
- VAL accuracy and macro-F1 are measured every 100 steps. Training stops after 5 checks
  in a row without a better VAL macro-F1, and the best-on-VAL weights are restored and
  reported.
- The encoder and head can have different learning rates (`encoder_lr_mult`).
- Batches and augmentation are fixed by the seed, so a run can be resumed from its
  checkpoint and gives the same result.

**Tuning.** I ran eight trials at 100 % labels, each changing one or two things from t1.
I picked the winner by VAL macro-F1; TEST was not looked at during tuning.

## Results

**Table 4.3a: all tuning trials (100 % labels, seed 0, VAL).**
Training time and peak GPU memory were measured on a Tesla T4.

| Trial | Change from t1 | VAL acc | VAL macro-F1 | Best step | Steps run | Time (s) |
|---|---|---|---|---|---|---|
| t1 | — (lr 1e-3, MLP 128, no dropout) | 0.627 | 0.624 | 2100 | 2600 | 30.0 |
| t2 | encoder lr × 0.1 | 0.546 | 0.541 | 1700 | 2200 | 25.9 |
| t3 | lr 3e-4 | 0.602 | 0.599 | 3000 | 3000 | 35.3 |
| t4 | lr 3e-4, encoder lr × 0.1 | 0.509 | 0.506 | 3000 | 3000 | 36.8 |
| **t5** | **dropout 0.3** | **0.655** | **0.652** | 2900 | 3000 | 36.3 |
| t6 | weight decay 1e-4 | 0.615 | 0.615 | 1900 | 2400 | 29.2 |
| t7 | linear head | 0.642 | 0.639 | 2000 | 2500 | 29.2 |
| t8 | hidden 256, dropout 0.3 | 0.632 | 0.630 | 2000 | 2500 | 29.9 |

Peak GPU memory was about 123 MB for every trial.

**Chosen setting: t5** (MLP head, 128 hidden units, dropout 0.3, lr 1e-3 for the whole
network). It was reused unchanged at 10 % labels.

**Table 4.3b: chosen setting, final numbers.**
The 10 % runs use the shared fixed subset `splits/train_labelled_10pct_seed473.csv`
(1,170 images, 117 per class). The 10 % rows are mean ± sample SD over seeds 0, 1 and 2.

| Labels | VAL acc | VAL macro-F1 | TEST acc | TEST macro-F1 |
|---|---|---|---|---|
| 100 % | 0.655 | 0.652 | 0.602 | 0.593 |
| 10 % | 0.452 ± 0.010 | 0.450 ± 0.009 | 0.439 ± 0.011 | 0.430 ± 0.008 |

Per seed at 10 % (VAL macro-F1 / TEST macro-F1):
- seed 0: 0.442 / 0.438
- seed 1: 0.459 / 0.421
- seed 2: 0.450 / 0.430

The best steps were 400, 600 and 800.

## Discussion

1. **The encoder has to move a lot.** This was the clearest result of tuning, and it
   went against my prediction.
   - Slowing the encoder down to protect the pretrained features made things much
     worse: t2 lost 8 points, and t4 lost 12 points against t3.
   - The autoencoder was trained to rebuild every pixel, so its latent keeps colour,
     brightness and layout. Those features help with telling classes apart, but they
     are not organised for it.
   - The pretrained weights are therefore a useful starting point, not features to be
     preserved.
2. **Regularising the head helped most.** Dropout 0.3 gave the best trial (+2.8 points
   over t1). Weight decay at 1e-4 did not help.
   - The linear head (t7) beat the un-regularised MLP (t1), but lost to the MLP with
     dropout (t5).
   - These gaps are 1–3 points from a single seed, so they should be read as tendencies,
     not firm rankings.
3. **The step budget limited the low-learning-rate trials.**
   - t3, t4 and t5 were still improving near the 3,000-step limit (best step 2,900–3,000).
   - With a longer budget, t3 might have caught up. The limit is the same for every
     classifier, so the comparison stays fair.
4. **VAL is optimistic at 100 %.** TEST macro-F1 (0.593) is 6 points below VAL (0.652).
   - t5 was chosen as the best of 8 trials on VAL, so its VAL score carries a selection
     bonus.
   - TEST has only 500 images, so one image is worth 0.2 points and the number varies
     by roughly ±2 points by chance.
   - At 10 %, where nothing was tuned, VAL and TEST agree within 1–2 points.
5. **Fewer labels cost about 20 points.** With 10 % of the labels, macro-F1 falls from
   0.652 to 0.450 on VAL (0.593 to 0.430 on TEST).
   - The runs stopped early, after 400–800 steps (about 22–44 passes over the 1,170
     images). After that, the network memorises the small labelled set and VAL stops
     improving.
   - The three seeds agree within about 1 point, so the 10 % result is stable.
6. **Comparison with the supervised baseline** (4.4: the same network from random
   weights; linear-probe comparison pending Diab's numbers).

   | Macro-F1 | Fine-tuned (t5) | Baseline (b1) | Gap | Larger SD |
   |---|---|---|---|---|
   | 100 % VAL / TEST | 0.652 / 0.593 | 0.634 / 0.576 | +1.8 / +1.7 | (one seed) |
   | 10 % VAL | 0.450 ± 0.009 | 0.435 ± 0.014 | +1.5 | 0.014 |
   | 10 % TEST | 0.430 ± 0.008 | 0.410 ± 0.020 | +1.9 | 0.020 |

   - The pretrained encoder is ahead every time, but only by 1.5–2 points.
   - At 10 % the gap passes the brief's SD rule on VAL (just) but not on TEST, so the
     advantage is small and not firmly established.
   - The gap does not grow when labels are scarce: both models lose about 20 points of
     VAL macro-F1 from 100 % to 10 % (fine-tuned −20.2, baseline −19.8).
   - This fits point 1: the reconstruction features had to be reshaped heavily, so their
     head start over random weights is modest.
   - The fine-tuned encoder did reach its best VAL score sooner at 10 % (400–800 steps vs.
     700–1,000).

## Reproducibility

- **Code:**
  - `src/models/classifier.py`
  - `src/training/finetune.py`
  - `configs/finetune/finetune.yaml`
  - tests in `tests/test_finetune.py`
- **Run records:** `results/runs/ft_t{1..8}_p100_s0.json` and
  `results/runs/ft_t5_p10_s{0,1,2}.json`, collected in `results/tables/finetune.csv`.
- **Checkpoints:** the best-on-VAL weights are in Drive, under
  `checkpoints/<run_id>/best.pt`. Their hashes are listed in `results/checkpoints.csv`.
- **Command (10 % example):**
  ```
  python -m src.training.finetune --trial t5 --seed 0 \
    --label-subset splits/train_labelled_10pct_seed473.csv \
    --npz images.npz --ae-ckpt best_autoencoder.pth --eval-test
  ```
- **Notes on the records:**
  - The TEST numbers were added in a separate final pass. That pass resumed each finished
    run from its checkpoint, reloaded `best.pt`, and only evaluated; nothing was
    retrained or chosen from TEST.
  - The Colab runtime was reset before that pass, so the 10 % records only kept the
    final evaluation session. Their stored training time (about 3 s) is therefore not
    the real training time. The 100 % times above are correct.
  - The `-dirty` commit tag in the records means result files were uncommitted while the
    runs were made; the code itself was unchanged.
