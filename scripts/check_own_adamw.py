#!/usr/bin/env python3
"""Slide 19: our own AdamW (src/optim/adamw.py) against torch.optim.AdamW, step by step.

Two copies of the same small network start from the same weights and see the same batches.
One is updated by the library, the other by our rule. After every step the weights are compared.
Writes results/tables/adamw_own_vs_library.csv and results/figures/adamw_own_vs_library.png.
No GPU needed.

    python scripts/check_own_adamw.py
"""
from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.optim.adamw import MyAdamW  # noqa: E402

STEPS, LR, WD = 60, 0.01, 0.1  # a large decay so that the decoupled-decay line is visible


def run(steps: int = STEPS, seed: int = 0):
    """Returns (tracked weight, max |difference| over ALL weights) per step, both optimisers."""
    torch.manual_seed(seed)
    lib_net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    own_net = copy.deepcopy(lib_net)
    lib = torch.optim.AdamW(lib_net.parameters(), lr=LR, weight_decay=WD)
    own = MyAdamW(own_net.parameters(), lr=LR, weight_decay=WD)
    x, y = torch.randn(64, 8), torch.randint(0, 3, (64,))
    rows = []
    for t in range(1, steps + 1):
        idx = torch.randint(0, 64, (16,))  # same mini-batch for both copies
        for net, opt in ((lib_net, lib), (own_net, own)):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
        diff = max((a - b).abs().max().item()
                   for a, b in zip(lib_net.parameters(), own_net.parameters(), strict=True))
        rows.append({"step": t, "library": lib_net[0].weight[0, 0].item(),
                     "own": own_net[0].weight[0, 0].item(), "max_abs_difference": diff})
    return rows


def main() -> None:
    rows = run()
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    with open("results/tables/adamw_own_vs_library.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["step"] in (1, 2, 3, 10, 30, 60):
            print(f"step {r['step']:3d}  library {r['library']:+.6f}  own {r['own']:+.6f}  "
                  f"max |difference| over all weights {r['max_abs_difference']:.1e}")
    print("largest difference in 60 steps:", f"{max(r['max_abs_difference'] for r in rows):.1e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(steps, [r["library"] for r in rows], "-", lw=4, color="#1f3a5f",
               label="torch.optim.AdamW")
    ax[0].plot(steps, [r["own"] for r in rows], "--", lw=2, color="#d9622b", label="own AdamW")
    ax[0].set(ylabel="one weight", title="Own AdamW vs. library AdamW (lr 0.01, weight decay 0.1)")
    ax[0].legend()
    ax[1].plot(steps, [r["max_abs_difference"] for r in rows], color="#2a8a5a")
    ax[1].set(xlabel="step", ylabel="max |difference|\nover all weights")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/figures/adamw_own_vs_library.png", dpi=150)


if __name__ == "__main__":
    main()
