#!/usr/bin/env python3
"""Figures of the optimiser study, generated from results/runs/.

    python scripts/make_optimizer_figures.py

results/figures/optimizers_lr_and_curves.png   report figure: VAL accuracy against learning rate,
                                               and the best setting of each optimiser
results/figures/optimizers_seeds_and_repeat.png  the three seeds of the best setting, and the
                                               same AdamW setting run twice (step 1 and step 2)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting.optimizers import (  # noqa: E402
    NAMES,
    OPTIMIZER_ORDER,
    best_per_optimizer,
    collect,
)
from src.utils.run_record import load_run_records  # noqa: E402

COLORS = {"sgd": "#3b6fb6", "rmsprop": "#7e57a8", "adam": "#2a9d6e", "nadam": "#c98f1a",
          "adamw": "#d9622b"}


def fig_lr_and_curves(rows, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for opt in OPTIMIZER_ORDER:
        r = sorted((x for x in rows if x["optimizer"] == opt and x["seed"] == 0),
                   key=lambda x: x["lr"])
        ax[0].plot([x["lr"] for x in r], [x["val_acc"] for x in r], "o-", color=COLORS[opt],
                   label=NAMES[opt])
    ax[0].set(xscale="log", xlabel="learning rate", ylabel="best VAL accuracy",
              title="VAL accuracy against learning rate (seed 0)")
    for b in best_per_optimizer(rows):
        h = b["history"]
        steps, acc = [x["step"] for x in h], [x["val_acc"] for x in h]
        ax[1].plot(steps, acc, color=COLORS[b["optimizer"]], lw=1.4,
                   label=f"{NAMES[b['optimizer']]} lr {b['lr']:g}: "
                         f"{b['steps_to_90']} steps to 90 %")
        s90 = b["steps_to_90"]
        if s90:
            ax[1].plot([s90], [acc[steps.index(s90)]], "o", color=COLORS[b["optimizer"]])
            ax[1].axvline(s90, color=COLORS[b["optimizer"]], ls=":", alpha=0.6)
    ax[1].set(xlabel="training step", ylabel="VAL accuracy",
              title="Best setting of each optimiser (dot: 90 % of its best accuracy)")
    for a in ax:
        a.legend(fontsize=8, loc="lower right" if a is ax[1] else "best")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_seeds_and_repeat(rows, records, out):
    top = best_per_optimizer(rows)[0]["trial"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for r in sorted((x for x in rows if x["trial"] == top), key=lambda x: x["seed"]):
        h = r["history"]
        line, = ax[0].plot([x["step"] for x in h], [x["val_macro_f1"] for x in h],
                           label=f"seed {r['seed']}: best {r['val_macro_f1']:.3f} "
                                 f"at step {r['best_step']}")
        ax[0].plot([r["best_step"]], [r["val_macro_f1"]], "o", color=line.get_color())
    ax[0].set(xlabel="training step", ylabel="VAL macro-F1",
              title=f"Three seeds of the best setting ({top})")
    by_id = {x["run_id"]: x for x in records}
    pair = [("ef_r2_p100_s0", "step 1 run ef_r2"), ("op_adamw_lr3e-3_p100_s0", "step 2 run")]
    if all(p in by_id for p, _ in pair):
        for run_id, label in pair:
            m = by_id[run_id]["metrics"]
            h = m["history"]
            ax[1].plot([x["step"] for x in h], [x["val_macro_f1"] for x in h],
                       label=f"{label}: best {m['val_macro_f1']:.3f}")
        ax[1].set(xlabel="training step",
                  title="Same configuration, same seed, run twice (AdamW, lr 0.003)")
    for a in ax:
        a.legend(fontsize=8, loc="lower right")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    records = load_run_records("results/runs")
    rows = collect(records)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig_lr_and_curves(rows, "results/figures/optimizers_lr_and_curves.png")
    fig_seeds_and_repeat(rows, records, "results/figures/optimizers_seeds_and_repeat.png")
    print("wrote results/figures/optimizers_lr_and_curves.png and optimizers_seeds_and_repeat.png")


if __name__ == "__main__":
    main()
