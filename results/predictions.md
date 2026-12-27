# Predictions

Before each main study, the member driving it writes their prediction here, signed with their name. A wrong prediction is fine — this is about the discipline of predicting before running.

## Format

### <Study name> — <date> — <name>
**Prediction:** ...
**Reasoning:** ...
**Result (fill in after):** ...


### VAE latent size / beta / KL warm-up ablation — 2026-11-23 — Abobakr
**Prediction:** The default run (latent size 32, beta=1, no KL warm-up) will give the
best balance of reconstruction error and active latent units among the beta=1 runs.
Raising beta (e.g. to 4) will noticeably increase the KL term's weight in the loss,
causing blurrier reconstructions and fewer active latent units (some units collapsing
to the prior) relative to beta=1, because the stronger KL penalty discourages the
encoder from using extra capacity. Lowering beta (e.g. to 0.5) will improve
reconstruction error and active-unit count but produce a latent space that matches the
standard normal prior less closely, which should show up as messier latent traversals
and interpolations. For latent size, the smaller latent size (e.g. 16) will show worse
reconstruction and fewer learnable degrees of freedom (most units saturate as active
simply because there are few of them), while the larger latent size (e.g. 64) will have
more active units and lower reconstruction error than size 32, but at diminishing
returns and higher risk of overfitting the VAL set. KL warm-up (switched on) will
increase the number of active units and improve reconstruction error, most clearly on
the higher-beta and larger-latent-size runs, because it prevents the KL term from
dominating the loss before the encoder has learned anything useful early in training —
i.e. warm-up should specifically help avoid posterior collapse, more so where collapse
risk is otherwise highest.
**Reasoning:** This follows from how the beta-VAE loss trades off reconstruction
fidelity against how closely the latent posterior matches the prior: a higher KL weight
pushes posteriors toward the prior more aggressively, which is the mechanism behind
posterior collapse (inactive units) and blurry samples; KL warm-up is a known mitigation
because it lets the model first learn informative latents under a weak KL penalty
before the penalty is ramped up to its target value.
**Result (fill in after):** TBD

### Fine-tuned encoder vs. frozen probe and supervised baseline — 2026-12-06 — Abobakr
**Prediction:**
1. At 100 % labels, the fine-tuned encoder will beat the supervised baseline (same network,
   random start) on VAL macro-F1, but only by a small margin (a few points), because 11,700
   labels are enough for the baseline to learn useful features on its own.
2. At 10 % labels, the gap over the supervised baseline will be clearly larger than at 100 %,
   larger than the seed standard deviations. The fine-tuned encoder will lose less
   performance going from 100 % to 10 % than the baseline does.
3. The fine-tuned encoder will beat the frozen linear probe at both label fractions, because
   letting the labels adjust the encoder turns reconstruction features into class features.
4. The fine-tuned encoder will reach its best VAL score in fewer steps than the baseline.
5. In tuning, a smaller encoder learning rate (trials t2/t4) will match or beat training the
   encoder at the full learning rate, and the MLP head will slightly beat the linear head (t7).

**Reasoning:** The autoencoder learned from all 11,700 TRAIN pictures without labels, so its
encoder already captures colour, shape and layout. That head start matters most when labels
are scarce, and matters less when there are enough labels to learn those features from scratch.
But reconstruction rewards keeping every pixel detail, not separating classes, so the frozen
features alone should be weaker than features the labels are allowed to adjust. A gentler
encoder learning rate should protect the pretrained features from being overwritten early.


**Result (filled in 2026-12-07):**
Final numbers (macro-F1; 10 % = mean ± sample SD over seeds 0, 1, 2):

| | Fine-tuned (t5) | Supervised baseline (b1) |
|---|---|---|
| 100 % VAL / TEST | 0.652 / 0.593 | 0.634 / 0.576 |
| 10 % VAL | 0.450 ± 0.009 | 0.435 ± 0.014 |
| 10 % TEST | 0.430 ± 0.008 | 0.410 ± 0.020 |

(Correction: an earlier version of this entry gave the 10 % TEST SD as 0.014; recomputed
from the run records it is 0.008.)

- **#1: right.** At 100 % the fine-tuned encoder beat the baseline by a small margin:
  +1.8 points on VAL and +1.7 on TEST (one seed each).
- **#2: wrong.**
  - The gap at 10 % (+1.5 VAL, +1.9 TEST) is not larger than at 100 % (+1.8 / +1.7).
  - It only just exceeds the larger seed SD on VAL (0.015 vs. 0.014) and does not on TEST
    (0.019 vs. 0.020), so by the brief's rule the advantage is not established on TEST.
  - Both lose about the same going from 100 % to 10 %: −20.2 vs. −19.8 points on VAL,
    −16.3 vs. −16.6 on TEST.
- **#3: pending.** Needs Diab's frozen linear probe numbers.
- **#4: partly right.** At 10 % the fine-tuned encoder peaked earlier (best steps 400–800,
  mean 600) than the baseline (700–1000, mean 867). At 100 % it did not: t5 peaked at
  step 2,900 and b1 at 2,700.
- **#5: wrong.**
  - A smaller encoder learning rate hurt a lot: VAL macro-F1 was 0.541 for t2 vs. 0.624
    for t1, and 0.506 for t4 vs. 0.599 for t3.
  - The reconstruction features must change substantially to become class features;
    protecting them only slowed that down.
  - The MLP head beat the linear head only with dropout: t5 scored 0.652 vs. 0.639 for
    t7, but t1 without dropout scored 0.624.


### Supervised baseline (random init) vs. fine-tuned encoder — 2026-12-07 — Mostafa
**Prediction:**
1. At 100 % labels the baseline will come within a few points of the fine-tuned encoder
   (VAL macro-F1 0.652), because 11,700 labels are enough to learn features from scratch.
2. At 10 % labels the baseline will fall clearly below the fine-tuned encoder
   (0.450 ± 0.009 VAL), by more than the larger seed SD, and will lose more going from
   100 % to 10 % than the fine-tuned encoder did (about 20 points).
3. The baseline will need more steps to reach its best VAL score than the fine-tuned
   encoder, and will benefit from dropout at least as much.

**Reasoning:** Starting from random weights, the network must learn colour, edge and shape
features from the labels alone. With many labels that is possible; with 117 per class it
overfits quickly, so the head start from the autoencoder should matter most there.

**Result (filled in 2026-12-07):**
Chosen setting: **b1** (MLP head, 128 hidden units, no dropout, lr 0.001), the highest
VAL macro-F1 of 8 trials. The 10 % rows are mean ± sample SD over seeds 0, 1, 2.

| Macro-F1 | Baseline (b1) | Fine-tuned (t5) |
|---|---|---|
| 100 % VAL / TEST | 0.634 / 0.576 | 0.652 / 0.593 |
| 10 % VAL | 0.435 ± 0.014 | 0.450 ± 0.009 |
| 10 % TEST | 0.410 ± 0.020 | 0.430 ± 0.008 |

- **#1: right.** The baseline came within 1.8 points of the fine-tuned encoder at 100 %
  (1.7 on TEST).
- **#2: mostly wrong.**
  - The baseline is below the fine-tuned encoder at 10 %, but only by 1.5 points on VAL
    (just above the larger SD, 0.014) and 1.9 on TEST (not above the larger SD, 0.020).
  - It did not lose more going from 100 % to 10 %: −19.8 points vs. −20.2 for the
    fine-tuned encoder on VAL (−16.6 vs. −16.3 on TEST).
- **#3: half right.**
  - Steps: at 10 % the baseline needed more steps to peak (700–1000 vs. 400–800); at
    100 % it did not (b1 peaked at 2,700, t5 at 2,900).
  - Dropout: wrong. Dropout 0.3 did not help the baseline (b2 0.627 vs. b1 0.634), while
    it was the best change for the fine-tuned encoder (+2.8).
- Also: lr 0.003 was unstable from a random start (b5: 0.464), and weight decay 0.001 held
  it back (b8: 0.598). The other six trials were within 1.5 points of each other, which is
  within single-seed noise.

### Milestone 2, three classifiers from scratch (residual, efficient, vision transformer) — 2026-12-20 — Abobakr
**Prediction:**
1. **Expected winner: the residual network (ResNet).** Ranking by VAL macro-F1:
   ResNet > efficient network > vision transformer.
2. The ResNet will beat both Milestone 1 classifiers (supervised baseline 0.634 and fine-tuned
   encoder 0.652 VAL macro-F1) by more than 3 points.
3. The vision transformer will finish last, below the Milestone 1 supervised baseline.
4. ResNet tuning: lr 0.001 (r1) or 0.003 (r2) will be best; lr 0.0003 (r3) will still be
   improving at 3,000 steps, so it will not stop early and will end lower. Stronger
   regularisation (r4) will change VAL macro-F1 by less than 1.5 points, because flip + shift
   augmentation and weight decay already limit overfitting within a 3,000-step budget.
5. The ResNet will have the highest training time and peak GPU memory of the three, because
   its first stage works on full 64×64 maps.

**Reasoning:** With only 11,700 training images and 3,000 steps (about 16 epochs), the
network's built-in assumptions matter most. Convolutions assume that nearby pixels belong
together and that a pattern means the same thing anywhere in the image, so they need fewer
examples to learn good features. A vision transformer has to learn those relations from the
data, which usually needs far more images. The efficient network is also convolutional but
has about three times fewer weights, which leaves less capacity. The ResNet's skip
connections and batch norm let all 18 layers train quickly from random weights, and it keeps
the full 64×64 resolution in its first stage, so it sees fine detail (e.g. collie vs. Border
collie, the classes most confused in Milestone 1).

**Result (filled in 2026-12-21: ResNet part, then claims 1, 3 and 5 with the efficient network's and the vision transformer's results):**
Selected ResNet: **r1** (lr 0.001, weight decay 0.01, no dropout), the highest VAL macro-F1 of 4 trials.
VAL accuracy 0.736, macro-F1 0.733; TEST (once) accuracy 0.716, macro-F1 0.710.

- **#1: wrong.** The efficient network (Mostafa, selected trial ef_r2) beat the ResNet on VAL
  macro-F1 by 3.2 points (0.765 vs. 0.733), so the ResNet is not the winner and the first part
  of the ranking is reversed. On TEST the two are level: 0.724 vs. 0.710, a 1.3-point gap that
  is smaller than the standard error of about 2 points for 500 TEST images, with one seed each.
  The vision transformer (Diab, trial V1) finished last, as predicted: VAL macro-F1 0.556,
  TEST 0.503. The full ranking is efficient network > ResNet > vision transformer.
  - Where my reasoning went wrong: I took 2.7× fewer weights (1,019,402 vs. 2,797,610) to mean
    too little capacity. With 11,700 images and about 16 epochs, the smaller network was not
    held back. Its best trial (lr 0.003) peaked at step 2,500 and used the whole 3,000-step
    budget, while the ResNet's best trial (lr 0.001) peaked at step 1,700 and was stopped
    early at step 2,200 on a noisy VAL curve.
- **#2: right.** +8.1 points on VAL (0.733 vs. 0.652) and +11.7 on TEST (0.710 vs. 0.593)
  over the fine-tuned encoder, the best Milestone 1 classifier.
- **#3: right.** The vision transformer finished last, with VAL macro-F1 0.556, 7.8 points below
  the Milestone 1 supervised baseline (0.634); TEST macro-F1 0.503 against the baseline's 0.576.
  It was trained with its own script (same rules, different batch order); its numbers are from
  its report draft, as its runs are not on `main` yet.
- **#4: half right.**
  - r1 (lr 0.001) was best, as predicted; r2 (lr 0.003) reached 0.716 with large swings.
  - r3 (lr 0.0003) did not keep improving: early stopping ended it at step 1,600 (best 1,100, 0.667).
  - r4 (weight decay 0.05, dropout 0.3) reached 0.615, 11.9 points lower, not within 1.5. It was
    level with r1 at step 600 but stopped at step 1,100 after five checks without improvement,
    so this reflects patience 5 on a noisy VAL curve rather than regularisation at convergence.
- **#5: wrong.** The efficient network, not the ResNet, has the highest peak GPU memory and the
  longest total training time. The ResNet is only the slowest per training step. The vision
  transformer used the least of both (358 MiB, 143 s for 3,000 steps, 4.8 s per 100 steps).
  - **Memory:** 969 MB for the ResNet vs. 1,678 MB for the efficient network (1.7×). Weights
    are not what fills memory; the layer outputs kept for the backward pass are. Every MBConv
    block widens its input 6× at 64×64 and 32×32, so my "full 64×64 maps in the first stage"
    argument applied even more strongly to the efficient network.
  - **Training time:** 247 s for the ResNet vs. 263 s for the efficient network, but only
    because the ResNet stopped early at 2,200 steps while the efficient network ran all 3,000.
    Per 100 steps the ResNet is slower: 11.2 s vs. 8.8 s.
  - **Inference:** the same, 0.317 vs. 0.316 ms per image.

### Milestone 2, efficient network from scratch (MBConv blocks) — 2026-12-21 — Mostafa
Written before any efficient-network training. The ResNet results above were already known
(r1: VAL macro-F1 0.733, TEST 0.710, 4.1 min, 969 MB, 0.317 ms per image).

**Prediction:**
1. **Accuracy.** The efficient network (`MBConvNet`, 1,019,402 weights) will finish **below the
   ResNet** on VAL macro-F1, by 2 to 7 points (between 0.66 and 0.71), but **above both
   Milestone 1 classifiers** (fine-tuned encoder 0.652, baseline 0.634).
2. **Learning rate.** The larger step, r2 (lr 0.003), will match or beat r1 (lr 0.001), and r3
   (lr 0.0003) will be the worst of r1–r3.
3. **Regularisation.** r4 (weight decay 0.05, dropout 0.3) will not beat the best of r1–r3.
4. **Memory.** Peak GPU memory will be **higher** than the ResNet's 969 MB, despite 2.7× fewer
   weights.
5. **Speed.** Training time per 100 steps and inference time per image will **not** be lower
   than the ResNet's, despite 5.7× fewer multiply-adds (99 M vs. 557 M per image).
6. **TEST.** The selected trial's TEST macro-F1 will be 1–4 points below its VAL macro-F1, as
   for the ResNet (0.733 → 0.710).

**Reasoning:**
- Both networks are convolutional, so both have the built-in assumptions that suit a small
  dataset. But the efficient network has 2.7× fewer weights and builds each block from cheap
  depthwise filters that see one channel at a time. With 11,700 images and about 16 epochs,
  I expect it to have too little capacity rather than to overfit. That is also why stronger
  regularisation (claim 3) should not help, and why a larger step that learns faster in the
  3,000-step budget should (claim 2).
- Weights are not what fills GPU memory during training: the layer outputs kept for the
  backward pass are. Every MBConv block widens its input 6× before the depthwise conv, at
  64×64 and 32×32 in the early stages. Counting the layer outputs for one batch of 64 gives
  about 1,583 MB for the efficient network and 872 MB for the ResNet (claim 4).
- Depthwise convolutions do very little arithmetic per byte they read from memory, so a GPU
  runs them far below its peak speed. Fewer multiply-adds therefore do not mean less time on
  a T4 (claim 5).
- This disagrees with claim 5 of the team prediction above (ResNet highest in memory and
  time). The numbers will decide.

**Result (filled in 2026-12-21):**
Selected efficient network: **r2** (lr 0.003, weight decay 0.01, no dropout), the highest VAL
macro-F1 of 4 trials. All runs: 1,019,402 weights, Tesla T4.

| Trial | lr / weight decay / dropout | VAL macro-F1 | best_step / steps_run | Time |
|---|---|---|---|---|
| r2 (selected) | 0.003 / 0.01 / 0 | 0.765 | 2,500 / 3,000 | 263 s |
| r4 | 0.003 / 0.05 / 0.3 | 0.760 | 2,500 / 3,000 | 254 s |
| r1 | 0.001 / 0.01 / 0 | 0.721 | 2,800 / 3,000 | 254 s |
| r3 | 0.0003 / 0.01 / 0 | 0.683 | 2,300 / 2,800 | 246 s |

r2: VAL accuracy 0.766, macro-F1 0.765; TEST (once) accuracy 0.724, macro-F1 0.724.
Peak GPU memory 1,678 MB; 0.316 ms per image.

- **#1: wrong.** The efficient network finished **above** the ResNet on VAL macro-F1, by
  3.2 points (0.765 vs. 0.733), not 2–7 points below. It is above both Milestone 1
  classifiers, as predicted (+11.3 points over the fine-tuned encoder's 0.652). On TEST it
  leads the ResNet by only 1.3 points (0.724 vs. 0.710). With 500 TEST images the standard
  error of accuracy is about 2 points, and each network ran with one seed, so the two are level
  on TEST.
- **#2: right.** r2 (lr 0.003) beat r1 (0.721), and r3 (0.683) was the worst of r1–r3. r1 and
  r2 were still improving when the 3,000-step budget ended them.
- **#3: right, but only just.** r4 reached 0.760, 0.5 points below r2. VAL macro-F1 moved by
  up to 3 points between consecutive checks, so this is effectively a tie: the extra
  regularisation neither helped nor clearly hurt.
- **#4: right.** Peak GPU memory was 1,678 MB, 1.7× the ResNet's 969 MB, despite 2.7× fewer
  weights. The layer-output count (1.8×) was a good guide.
- **#5: wrong for training time, tied for inference.** Training took 8.5–8.8 s per 100 steps,
  against 11.2 s for the ResNet (about 22 % faster); 5.7× fewer multiply-adds outweighed the
  GPU's inefficiency on depthwise convolutions. Inference was the same (0.316 vs. 0.317 ms per
  image).
- **#6: wrong, narrowly.** TEST macro-F1 was 4.1 points below VAL (0.724 vs. 0.765), just
  outside the predicted 1–4. r2 was selected at a high point of a noisy VAL curve, so its VAL
  score is optimistic.

### Milestone 2, five optimisers on the efficient network (SGD+Nesterov, RMSprop, Adam, NAdam, AdamW) — 2026-12-21 — Mostafa
Written before any optimiser run. The only result known is step 1: AdamW with lr 0.003 gave
VAL macro-F1 0.765 in 263 s (ef_r2, seed 0).

**Prediction** (15 runs: three learning rates per optimiser, seed 0, then the best run with two
more seeds):
1. **Best optimiser.** The best of the 15 runs by VAL macro-F1 belongs to **Adam, NAdam or
   AdamW**, not to SGD+Nesterov or RMSprop.
2. **Adam family.** At lr 0.003, the VAL macro-F1 of Adam, NAdam and AdamW lie within **2
   points** of each other.
3. **Learning rate, Adam family.** For each of the three, lr 0.01 is the **worst** of its three
   learning rates.
4. **Learning rate, RMSprop.** RMSprop's best learning rate is 1e-4 or 3e-4, and its lr 1e-3
   run is not its best.
5. **SGD.** The best SGD+Nesterov run is **1 to 6 points below** the best Adam-family run on VAL
   macro-F1, and SGD needs **more steps than any other optimiser** to reach 90 % of its own best
   VAL accuracy (each optimiser at its best learning rate).
6. **Time.** Training time per 100 steps is within 10 % across the five optimisers (the
   network, not the update rule, sets the cost of a step).
7. **Seeds.** The standard deviation of VAL macro-F1 over the three seeds of the best setting
   is between 0.5 and 2 points.
8. **TEST.** The TEST macro-F1 of the best seed run is 1 to 5 points below its VAL macro-F1.

**Reasoning:**
- Adam, NAdam and AdamW all divide each step by a running estimate of the gradient size, so
  their step is about lr whatever the gradient scale; with the same lr and almost no decay
  (0.01 x 0.003 = 3e-5 per step) they should behave almost alike (claim 2). Step 1 already
  showed that the efficient network likes large steps (0.003 beat 0.001), so 0.01 is the
  value most likely to overshoot (claim 3).
- RMSprop has no bias correction and no momentum: its running average of squared gradients
  starts at 0, so its first steps are about 10 times too large. That is why its grid is 10 times
  smaller, and why I expect its largest value to be the least stable (claim 4).
- SGD with momentum 0.9 and a constant lr has one step size for every weight. The weights of an
  efficient network (depthwise filters, 1x1 layers, batch norm) have very different gradient
  scales, so SGD should need more steps and end lower inside 3,000 steps (claim 5). Batch norm
  makes it work at all, so I do not expect it to fail, only to trail.
- Every optimiser does one forward and backward pass per step; the update itself is a tiny
  part of it (claim 6).
- Step 1 showed VAL macro-F1 moving by up to 3 points between checks and a drop of 4.1 points
  from VAL to TEST for the selected run, so seeds should differ by about a point (claim 7) and
  TEST should be lower than VAL because the best run is picked at a high point (claim 8).

**Result (filled in 2026-12-22):**
All 15 runs and the two extra seeds ran on a Tesla T4, 1,019,402 weights, code of commit
f27d9af (the prediction was merged at 16:03 UTC, the first run started at 16:52 UTC).
Best of the 15 by VAL macro-F1: **Adam, lr 0.003**, VAL accuracy 0.764, macro-F1 0.763
(0.7629). Over seeds 0, 1, 2: macro-F1 0.763, 0.746, 0.758, mean 0.756 ± 0.009 (sample std).
The best seed run (seed 0) on TEST, once: accuracy 0.744, macro-F1 0.743.

| Optimiser (best lr) | VAL macro-F1 | Steps to 90 % | Time |
|---|---|---|---|
| Adam (0.003) | 0.763 | 2,000 | 249 s |
| RMSprop (0.001) | 0.762 | 1,500 | 248 s |
| NAdam (0.01) | 0.762 | 1,300 | 250 s |
| SGD + Nesterov (0.1) | 0.755 | 1,300 | 248 s |
| AdamW (0.003) | 0.741 | 1,200 | 241 s |

- **#1: right.** The best run is Adam. But the top four optimisers are within 0.8 points
  of each other (0.763, 0.762, 0.762, 0.755), less than the noise described under #2.
- **#2: wrong, narrowly.** At lr 0.003 Adam, NAdam and AdamW scored 0.763, 0.752 and 0.741, a
  spread of 2.2 points (predicted under 2). AdamW at lr 0.003 with seed 0 is the same
  configuration as step 1's ef_r2, which scored 0.765. The same configuration and seed gave
  0.741 this time: the two runs differ from the first check (step 100) on, so the GPU runs
  are not repeatable bit for bit (cuDNN kernels were not set to deterministic). That 2.4-point
  difference is larger than the seed-to-seed std (0.9) and than most gaps between optimisers.
- **#3: wrong.** lr 0.01 was the worst of its three only for AdamW (0.641, stopped early at
  step 1,800). For Adam it was second (0.762), and for NAdam it was the best of its three
  (0.762).
- **#4: wrong.** RMSprop's best lr was 0.001, the largest of its grid (0.626, 0.697, 0.762).
  I made the grid small because of RMSprop's large first steps, and the optimum lies at or
  beyond the edge. Likewise the best lr of SGD (0.1) and NAdam (0.01) is the largest value
  tried, so their true optima may be higher than any value tested.
- **#5: wrong, both parts.** The best SGD run was only 0.8 points below the best Adam run
  (predicted 1–6). SGD needed 1,300 steps to reach 90 % of its best accuracy; Adam needed
  the most (2,000), then RMSprop (1,500). VAL accuracy moves by several points between
  checks, so these step counts are rough (resolution 100 steps).
- **#6: right.** 8.0–8.4 s per 100 steps for all 15 runs (a 5 % spread); the network sets the
  cost of a step, not the update rule.
- **#7: right.** The standard deviation over the three seeds is 0.88 points (n − 1).
- **#8: right.** TEST macro-F1 0.743 is 1.9 points below VAL 0.763.
- **Score: 4 of 8.** What I got wrong in the reasoning: I expected real differences between
  optimisers (claims 2, 3, 5), but the run-to-run noise is as large as those differences. And
  three of the five best learning rates lie at the edge of their three-value grid.

### Usefulness of generated images at 10 % of the labels (Milestone 2, step 5) — 2026-12-27 — Abobakr
**What was already known:** this is a rerun. Ziad ran step 5 on 2026-12-22 with the first 117 images
of each class instead of the team's fixed 10 % list, and with a separate training loop. I had seen those
results before writing this: VAL macro-F1 0.526 ± 0.024 at ratio 0 and 0.470 ± 0.005 at ratio 1; TEST
macro-F1 0.491 ± 0.013 and 0.438 ± 0.030. So this predicts whether the result holds under the team
rules; it is not a blind prediction. It was written before any of the six new runs.

**Setup:** efficient network, Adam lr 0.003, the shared trainer, seeds 0, 1, 2. Ratio 0: the 1,170 images
of `splits/train_labelled_10pct_seed473.csv`. Ratio 1: the same images + 1,170 generated ones, from
diagonal class Gaussians fitted on those 1,170 images only and decoded by the Milestone 1 autoencoder.

**Prediction:**
1. **Generated images will hurt.** Mean VAL macro-F1 at ratio 1 will be 2 to 8 points below ratio 0, and
   the gap will be larger than the larger of the two standard deviations.
2. **TEST will point the same way:** mean TEST macro-F1 will be lower at ratio 1.
3. **Level at ratio 0:** mean VAL macro-F1 will be between 0.50 and 0.58, far below the 0.756 of the same
   network and optimiser setting at 100 % of the labels.

**Reasoning:**
- The generated images are blurry, and the best classifier recognises the requested class in only
  18 % of them (chance is 10 %). At ratio 1 about half of every batch is such images, so many
  labels teach the network little or something wrong.
- They add little new information: the class Gaussians are fitted on the same 1,170 images the
  classifier already sees, and 117 codes per class give a rough estimate in 256 dimensions.
- The step budget is the same, so at ratio 1 the network sees each real image about half as often.
- Changing the 10 % list and the training loop should move the level by a few points, but not
  the direction.

**Result (filled in 2026-12-28):**
Six runs on a Tesla T4 with the shared trainer (`us_ratio<0|1>_p10_s<0|1|2>`), mean ± sample std
over three seeds, in %:

| | Ratio 0 (real only) | Ratio 1 (real + generated) | Gap |
|---|---|---|---|
| VAL accuracy | 55.33 ± 1.35 | 53.13 ± 2.04 | −2.21 |
| VAL macro-F1 | 55.02 ± 1.39 | 53.19 ± 1.96 | −1.83 |
| TEST accuracy | 53.40 ± 0.60 | 51.13 ± 1.30 | −2.27 |
| TEST macro-F1 | 52.84 ± 0.78 | 51.04 ± 0.94 | −1.80 |

- **#1: wrong, narrowly.** Ratio 1 was lower, as predicted, but by 1.8 points on VAL macro-F1, not
  2 to 8. That is smaller than the larger standard deviation (1.96), so by our rule it is a tie.
- **#2: right.** Mean TEST macro-F1 was 1.8 points lower at ratio 1, more than the larger standard
  deviation (0.94).
- **#3: right.** VAL macro-F1 at ratio 0 was 0.550, inside 0.50–0.58.
- **Score: 2 of 3.** Generated images did not help. Ratio 1 was lower for all three seeds on both VAL
  and TEST macro-F1, so a small harm is likely, but with three seeds VAL macro-F1 does not show it
  clearly.
- **Compared with the first version of step 5** (gaps of −5.6 on VAL and −5.3 on TEST macro-F1): the
  direction is the same, but the harm is about a third as large. I expected the change of 10 % list
  and training loop to move the level, not the gap. The two versions differ in both, so the runs do
  not show which one caused it.
