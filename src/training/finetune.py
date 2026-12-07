"""Fine-tune the autoencoder's encoder + a head with cross-entropy (classifier #2).

    # one hyperparameter trial at 100 % labels
    python -m src.training.finetune --trial t1 --npz /content/images.npz \
        --ae-ckpt <Drive>/checkpoints/Marwan/best_autoencoder.pth --ckpt-root <Drive>/checkpoints

    # the chosen trial at 10 % labels, one seed (run it for seeds 0, 1, 2)
    python -m src.training.finetune --trial t2 --seed 1 \
        --label-subset splits/train_labelled_10pct_seed473.csv \
        --npz ... --ae-ckpt ... --ckpt-root ...

The supervised baseline (classifier #4) runs through this same script with
--config configs/baseline/baseline.yaml: that config sets `pretrained: false`, so the encoder
starts from random weights and every other rule (steps, augmentation, early stopping) is shared.

    python -m src.training.finetune --config configs/baseline/baseline.yaml --trial b1 \
        --npz /content/images.npz --ckpt-root <Drive>/checkpoints

Rules baked in: counts STEPS not epochs (max_steps); early stopping on VAL macro-F1; the
chosen checkpoint is the best VAL one; TEST is only touched with --eval-test, which you run
ONCE for the final chosen configuration, never to pick anything.
Re-running the same command resumes the run from its last checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.augment import augment_batch  # noqa: E402
from src.data.dataset import load_subset  # noqa: E402
from src.models.classifier import EncoderClassifier, load_ae_encoder_weights  # noqa: E402
from src.utils.checkpoint import resume_if_possible, save_checkpoint  # noqa: E402
from src.utils.run_record import RunRecord  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

STUDY = "finetune"


def resolve_trial_config(cfg: dict, trial: str) -> dict:
    out = copy.deepcopy(cfg["base"])
    names = [t["name"] for t in cfg["trials"]]
    if trial not in names:
        raise ValueError(f"unknown trial {trial!r}, expected one of {names}")
    out.update(next(t for t in cfg["trials"] if t["name"] == trial)["change"])
    return out


def run_id_for(trial: str, label_percent: int, seed: int, prefix: str = "ft") -> str:
    return f"{prefix}_{trial}_p{label_percent}_s{seed}"


def to_batch(images_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1] (the range the AE was trained on)."""
    x = torch.from_numpy(images_uint8).to(device=device, dtype=torch.float32) / 255.0
    return x.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def evaluate(model: nn.Module, images: np.ndarray, labels: np.ndarray, device: torch.device,
             batch_size: int = 256) -> dict:
    model.eval()
    preds, loss_sum = [], 0.0
    for i in range(0, len(images), batch_size):
        x = to_batch(images[i:i + batch_size], device)
        y = torch.from_numpy(labels[i:i + batch_size]).to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        preds.append(logits.argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return {
        "acc": float((pred == labels).mean()),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "loss": loss_sum / len(labels),
    }


def _batch_indices(n: int, batch_size: int, seed: int, step: int) -> np.ndarray:
    """Deterministic batch for a given step: epochs are seeded permutations, so a resumed
    run sees exactly the batches an uninterrupted run would have."""
    per_epoch = max(1, n // batch_size)
    epoch, within = divmod(step, per_epoch)
    order = np.random.default_rng([seed, epoch]).permutation(n)
    return order[within * batch_size:(within + 1) * batch_size]


def train(cfg: dict, run_id: str, train_x, train_y, val_x, val_y, ckpt_dir: Path,
          runs_dir: Path = Path("results/runs"), ae_ckpt: Path | None = None,
          device: torch.device | None = None, test_xy=None, latent_dim: int = 256,
          label_percent: int = 100, study: str = STUDY) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    model = EncoderClassifier(latent_dim, cfg["head"], cfg["hidden"], cfg["dropout"]).to(device)
    if ae_ckpt is not None:
        load_ae_encoder_weights(model, ae_ckpt, map_location=device)
    enc_lr = cfg["lr"] * cfg["encoder_lr_mult"]
    optimizer = torch.optim.Adam(
        [{"params": model.encoder.parameters(), "lr": enc_lr},
         {"params": model.head.parameters(), "lr": cfg["lr"]}],
        weight_decay=cfg["weight_decay"])

    record = RunRecord.open(run_id, study=study, seed=cfg["seed"], runs_dir=runs_dir,
                            config={**cfg, "label_percent": label_percent,
                                    "n_train_labels": int(len(train_x)),
                                    "pretrained_encoder": ae_ckpt is not None})
    resume_dir = ckpt_dir / "resume"
    state = resume_if_possible(resume_dir, model=model, optimizer=optimizer, map_location=device)
    step = state["step"] if state else 0
    extra = state["extra"] if state else {}
    best_f1 = extra.get("best_f1", -1.0)
    best_step = extra.get("best_step", 0)
    bad = extra.get("bad", 0)
    history = extra.get("history", [])
    stopped = extra.get("stopped", False)
    best_path = ckpt_dir / "best.pt"

    bs, max_steps = cfg["batch_size"], cfg["max_steps"]
    with record.session():
        while step < max_steps and not stopped:
            idx = _batch_indices(len(train_x), bs, cfg["seed"], step)
            x = to_batch(train_x[idx], device)
            y = torch.from_numpy(train_y[idx]).to(device)
            if cfg["augment"]:
                x = augment_batch(x, torch.Generator().manual_seed(cfg["seed"] * 1_000_003 + step))
            model.train()
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

            if step % cfg["eval_every"] == 0 or step == max_steps:
                val = evaluate(model, val_x, val_y, device)
                history.append({"step": step, "train_loss": float(loss.item()), **{
                    f"val_{k}": v for k, v in val.items()}})
                if val["macro_f1"] > best_f1:
                    best_f1, best_step, bad = val["macro_f1"], step, 0
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "latent_dim": latent_dim,
                                "config": cfg, "step": step, "val_macro_f1": best_f1}, best_path)
                else:
                    bad += 1
                stopped = bad >= cfg["patience"]
                save_checkpoint(resume_dir, model=model, optimizer=optimizer, epoch=0, step=step,
                                extra={"best_f1": best_f1, "best_step": best_step, "bad": bad,
                                       "history": history, "stopped": stopped})
                record.record_peak_memory()

        # Report the best-on-VAL weights, not the last ones.
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        val = evaluate(model, val_x, val_y, device)
        metrics = {
            "val_acc": val["acc"], "val_macro_f1": val["macro_f1"], "val_loss": val["loss"],
            "best_step": best_step, "steps_run": step, "stopped_early": bool(stopped),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "history": history,
        }
        if test_xy is not None:  # final reporting only -- never used to choose anything
            test = evaluate(model, test_xy[0], test_xy[1], device)
            metrics.update({"test_acc": test["acc"], "test_macro_f1": test["macro_f1"]})
        record.update_metrics(metrics)
        record.finish()
    return record.data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/finetune/finetune.yaml"))
    p.add_argument("--trial", required=True)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--ae-ckpt", type=Path, default=None,
                   help="Marwan's best_autoencoder.pth (required when the config has "
                        "pretrained: true; must be omitted for the random-init baseline)")
    p.add_argument("--ckpt-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--label-subset", type=Path, default=None,
                   help="splits/train_labelled_10pct_seed473.csv for the 10 %% runs; "
                        "omit for 100 %%")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--eval-test", action="store_true",
                   help="also report TEST (final chosen configuration only, once)")
    args = p.parse_args()

    with open(args.config) as f:
        raw = yaml.safe_load(f)
    cfg = resolve_trial_config(raw, args.trial)
    study = raw.get("study", STUDY)
    prefix = raw.get("run_prefix", "ft")
    pretrained = raw.get("pretrained", True)
    if pretrained and args.ae_ckpt is None:
        p.error(f"{args.config} has pretrained: true, so --ae-ckpt is required")
    if not pretrained and args.ae_ckpt is not None:
        p.error(f"{args.config} has pretrained: false (random init); do not pass --ae-ckpt")
    if args.seed is not None:
        cfg["seed"] = args.seed

    subset = load_subset(args.npz)
    train_x, train_y = subset.get("train")
    percent = 100
    if args.label_subset is not None:
        with open(args.label_subset) as f:
            rows = np.array([int(r["row"]) for r in csv.DictReader(f)])
        train_x, train_y = subset.images[rows], subset.labels[rows]
        percent = 10
    val_x, val_y = subset.get("val")
    test_xy = subset.get("test") if args.eval_test else None

    run_id = run_id_for(args.trial, percent, cfg["seed"], prefix)
    print(f"run_id={run_id} n_train_labels={len(train_x)} config={cfg}")
    data = train(cfg, run_id, train_x, train_y, val_x, val_y, args.ckpt_root / run_id,
                 args.runs_dir, args.ae_ckpt, test_xy=test_xy, label_percent=percent,
                 study=study)
    m = data["metrics"]
    print(f"status={data['status']} val_acc={m['val_acc']:.4f} "
          f"val_macro_f1={m['val_macro_f1']:.4f} "
          f"best_step={m['best_step']} steps_run={m['steps_run']}")


if __name__ == "__main__":
    main()
