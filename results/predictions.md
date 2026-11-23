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
