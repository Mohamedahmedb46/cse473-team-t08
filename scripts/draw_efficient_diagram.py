#!/usr/bin/env python3
"""Draw the block diagram of the efficient network (report figure 1, efficient-network part).

    python scripts/draw_efficient_diagram.py   # -> results/figures/efficient_block_diagram.png

Top: the whole network, stage by stage, with output shape and weights per stage (read from the
model itself, so the numbers always match src/models/efficient.py). Bottom: one MBConv block,
as on lecture slide 10.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.efficient import STAGES, MBConvNet  # noqa: E402
from src.models.resnet import count_params  # noqa: E402

GREEN, GREEN_EDGE = "#e3f1ea", "#2f7d57"
ORANGE, ORANGE_EDGE = "#fbe3d4", "#c4551a"
GREY, GREY_EDGE = "#eef0f3", "#5b6573"
INK = "#1c2430"


def box(ax, x, y, w, h, text, face=GREEN, edge=GREEN_EDGE, size=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=face, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            weight=weight, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=INK, style="-|>", ls="-", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                 color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    model = MBConvNet()
    total = count_params(model)
    stem_w = count_params(model.stem)
    stage_w = [count_params(s) for s in model.stages]
    head_w = count_params(model.fc)

    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.text(0.2, 7.9, f"Efficient network (MBConvNet): 15 MBConv blocks, {total:,} weights",
            fontsize=14, weight="bold", color=INK, va="top")
    ax.text(0.2, 7.45, "MobileNetV2 layout adapted to 64\u00d764 images: stride-1 stem, "
            "3 halvings (64 \u2192 8); random initialisation",
            fontsize=10, color=GREY_EDGE, va="top")

    # ---- top row: the whole network ------------------------------------------------------
    size = {1: 64, 2: 32, 3: 16, 4: 8, 5: 8, 6: 8}
    parts = [("input", "64\u00d764\u00d73", "", None)]
    parts.append(("stem", "3\u00d73 conv, s1\nBN, ReLU6", "64\u00d764\u00d732", stem_w))
    for i, ((t, c, n, s), w) in enumerate(zip(STAGES, stage_w, strict=True), start=1):
        sz = size[i]
        parts.append((f"stage {i}", f"{n} MBConv\nt={t}, s={s}", f"{sz}\u00d7{sz}\u00d7{c}", w))
    parts.append(("head", "avg pool\ndropout\nFC 160\u219210", "10 logits", head_w))

    x, y, h, gap = 0.2, 4.95, 1.55, 0.22
    widths = [1.05] + [1.32] * 8
    for k, ((name, body, shape, w), bw) in enumerate(zip(parts, widths, strict=True)):
        face, edge = (GREY, GREY_EDGE) if name in ("input", "head") else (GREEN, GREEN_EDGE)
        if name == "head":
            face, edge = ORANGE, ORANGE_EDGE
        box(ax, x, y, bw, h, body, face, edge, size=9)
        ax.text(x + bw / 2, y + h + 0.13, name, ha="center", fontsize=9.5, weight="bold",
                color=INK)
        if shape:
            ax.text(x + bw / 2, y - 0.25, shape, ha="center", fontsize=8.8, color=INK,
                    family="monospace")
        if w is not None:
            ax.text(x + bw / 2, y - 0.55, f"{w:,} w", ha="center", fontsize=8.3,
                    color=GREY_EDGE)
        if k < len(parts) - 1:
            arrow(ax, x + bw + 0.02, y + h / 2, x + bw + gap - 0.02, y + h / 2)
        x += bw + gap
    ax.text(0.2, 3.9, "t = expansion factor, s = stride of the first block in the stage "
            "(stride 2 halves the size). 9 of 15 blocks add a skip connection: those with "
            "stride 1 and equal input/output channels.\nw = weights incl. batch norm "
            "(the block below counts conv weights only, as slide 10).",
            fontsize=9, color=GREY_EDGE, va="top")

    # ---- bottom row: one MBConv block (slide 10 example, 24 -> 144 -> 24) ----------------
    ax.text(0.2, 3.05, "One MBConv block (example: stage 2, second block, 32\u00d732\u00d724)",
            fontsize=11.5, weight="bold", color=INK)
    by, bh = 0.75, 1.35
    steps = [
        ("input", "32\u00d732\u00d724", GREY, GREY_EDGE, 1.35),
        ("1\u00d71 conv expand\n24 \u2192 144\nBN, ReLU6", "3,456 w", GREEN, GREEN_EDGE, 2.0),
        ("3\u00d73 depthwise\n144 ch, groups=144\nBN, ReLU6", "1,296 w", GREEN, GREEN_EDGE, 2.2),
        ("1\u00d71 conv project\n144 \u2192 24\nBN, no activation", "3,456 w",
         ORANGE, ORANGE_EDGE, 2.2),
    ]
    bx, bgap = 0.2, 0.45
    centers = []
    for k, (body, note, face, edge, bw) in enumerate(steps):
        box(ax, bx, by, bw, bh, body, face, edge, size=9.2)
        ax.text(bx + bw / 2, by - 0.28, note, ha="center", fontsize=8.8, color=GREY_EDGE)
        centers.append(bx + bw / 2)
        if k < len(steps) - 1:
            arrow(ax, bx + bw + 0.02, by + bh / 2, bx + bw + bgap - 0.02, by + bh / 2)
        bx += bw + bgap
    # adder and output
    px = bx + 0.1
    ax.add_patch(plt.Circle((px, by + bh / 2), 0.2, fc="white", ec=INK, lw=1.3))
    ax.text(px, by + bh / 2, "+", ha="center", va="center", fontsize=14, color=INK)
    arrow(ax, bx - bgap + 0.02, by + bh / 2, px - 0.21, by + bh / 2)
    box(ax, px + 0.55, by, 1.35, bh, "output\n32\u00d732\u00d724", GREY, GREY_EDGE, size=9.2)
    arrow(ax, px + 0.21, by + bh / 2, px + 0.53, by + bh / 2)
    # skip connection
    sy = by + bh + 0.3
    ax.plot([centers[0], centers[0]], [by + bh, sy], color=ORANGE_EDGE, lw=1.4, ls="--")
    ax.plot([centers[0], px], [sy, sy], color=ORANGE_EDGE, lw=1.4, ls="--")
    arrow(ax, px, sy, px, by + bh / 2 + 0.21, color=ORANGE_EDGE, ls="--", lw=1.4)
    ax.text((centers[0] + px) / 2, sy + 0.1, "skip: input added back (same shape)",
            ha="center", fontsize=9, color=ORANGE_EDGE)
    ax.text(px + 2.2, by + bh / 2 + 0.25, "block: 8,208 conv weights\n"
            "one normal 3\u00d73 conv on 144 ch:\n186,624 weights",
            fontsize=9, color=INK, va="center")

    out = Path("results/figures/efficient_block_diagram.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
