"""TEST confusion matrix for the best non-reference classifier (Milestone 1, Figure 5).

Loads a saved best.pt, checks its SHA-256 against results/checkpoints.csv, predicts the
500 TEST images once and writes:
  results/figures/confusion_<run_id>.png      the matrix with class names
  results/tables/confusion_<run_id>.csv       the raw counts
  results/figures/confused_pair_<run_id>.png  example TEST images of the most confused pair
It only REPORTS on TEST; nothing here is used to choose a model.

  python scripts/confusion_matrix.py --run-id ft_t5_p100_s0 \
      --ckpt CKPT_DIR/ft_t5_p100_s0/best.pt --npz images.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_subset  # noqa: E402
from src.models.classifier import EncoderClassifier  # noqa: E402
from src.training.finetune import to_batch  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def registered_sha(run_id: str) -> str | None:
    with open(ROOT / "results" / "checkpoints.csv") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                return row["sha256"]
    return None


def class_names() -> list[str]:
    with open(ROOT / "configs" / "classes.yaml") as f:
        classes = sorted(yaml.safe_load(f)["classes"], key=lambda c: c["label"])
    return [c["name"] for c in classes]


def most_confused_pairs(cm: np.ndarray, top: int = 3):
    """Unordered pairs ranked by mix-ups in both directions: (a, b, a_as_b, b_as_a)."""
    n = len(cm)
    pairs = [(a, b, int(cm[a, b]), int(cm[b, a])) for a in range(n) for b in range(a + 1, n)]
    pairs.sort(key=lambda p: (-(p[2] + p[3]), p[0], p[1]))
    return pairs[:top]


def plot_matrix(cm, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(names)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=int(cm.sum(axis=1).max()))
    ax.set_xticks(range(n), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(n), labels=names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="TEST images")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pair_examples(images, y, pred, a, b, names, path, per_row=6):
    """Row 1: a called b. Row 2: b called a. Row 3: a correct. Row 4: b correct."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        (f"{names[a]} → predicted {names[b]}", np.flatnonzero((y == a) & (pred == b))),
        (f"{names[b]} → predicted {names[a]}", np.flatnonzero((y == b) & (pred == a))),
        (f"{names[a]}, correct", np.flatnonzero((y == a) & (pred == a))),
        (f"{names[b]}, correct", np.flatnonzero((y == b) & (pred == b))),
    ]
    fig, axes = plt.subplots(len(groups), per_row, figsize=(per_row * 1.6, len(groups) * 1.9))
    for r, (label, idx) in enumerate(groups):
        for c in range(per_row):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idx):
                ax.imshow(images[idx[c]])
        axes[r, 0].set_title(f"{label} ({len(idx)})", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True,
                   help="e.g. ft_t5_p100_s0 (must be in results/checkpoints.csv)")
    p.add_argument("--ckpt", type=Path, required=True, help="path to that run's best.pt")
    p.add_argument("--npz", type=Path, required=True)
    args = p.parse_args()

    expected = registered_sha(args.run_id)
    actual = sha256_of(args.ckpt)
    if expected is None:
        sys.exit(f"{args.run_id} is not in results/checkpoints.csv")
    if actual != expected:
        sys.exit(f"SHA-256 mismatch for {args.ckpt}: {actual} != registered {expected}")
    print(f"checkpoint verified: {args.run_id} sha256 {actual[:12]}…")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["config"]
    model = EncoderClassifier(ckpt["latent_dim"], head=cfg["head"], hidden=cfg["hidden"],
                              dropout=cfg["dropout"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    x, y = load_subset(args.npz).get("test")
    with torch.no_grad():
        pred = np.concatenate([model(to_batch(x[i:i + 250], torch.device("cpu"))).argmax(1).numpy()
                               for i in range(0, len(x), 250)])
    names = class_names()
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    acc, f1 = float((pred == y).mean()), float(f1_score(y, pred, average="macro"))
    print(f"TEST images {len(y)}  accuracy {acc:.3f}  macro-F1 {f1:.3f}")

    fig_dir, tab_dir = ROOT / "results" / "figures", ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    with open(tab_dir / f"confusion_{args.run_id}.csv", "w") as f:
        f.write("true \\ predicted," + ",".join(names) + "\n")
        for name, row in zip(names, cm, strict=True):
            f.write(name + "," + ",".join(str(int(v)) for v in row) + "\n")
    plot_matrix(cm, names, fig_dir / f"confusion_{args.run_id}.png",
                f"TEST confusion matrix, {args.run_id} (acc {acc:.3f}, macro-F1 {f1:.3f})")

    recall = np.diag(cm) / cm.sum(axis=1)
    print("\nper-class TEST recall (out of 50):")
    for k in np.argsort(recall):
        print(f"  {names[k]:<14} {int(cm[k, k]):>2}/50  {recall[k]:.2f}")
    pairs = most_confused_pairs(cm)
    print("\nmost confused pairs (both directions):")
    for a, b, ab, ba in pairs:
        print(f"  {names[a]} <-> {names[b]}: {ab + ba}  "
              f"({names[a]}→{names[b]} {ab}, {names[b]}→{names[a]} {ba})")
    a, b = pairs[0][0], pairs[0][1]
    plot_pair_examples(x, y, pred, a, b, names, fig_dir / f"confused_pair_{args.run_id}.png")
    print(f"\nwrote results/figures/confusion_{args.run_id}.png, "
          f"results/figures/confused_pair_{args.run_id}.png, "
          f"results/tables/confusion_{args.run_id}.csv")


if __name__ == "__main__":
    main()
