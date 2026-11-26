"""Train one VAE ablation run (src/models/vae.py) to a fixed step budget,
checkpointing to survive a Colab disconnect, and record the Table 1.2 metrics.

    python -m src.training.train_vae --config configs/vae/ablation.yaml \
        --variant base --npz data/processed/images.npz --ckpt-root checkpoints

Run all six: loop --variant over base, z16, z64, beta0.5, beta4, warmup.
Run id is vae_<variant>_s<seed>; resuming just means running the same command
again (it picks up the newest checkpoint for that run id automatically).
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import load_subset  # noqa: E402
from src.models.vae import ConvVAE, active_latent_units, kl_warmup_beta, vae_loss  # noqa: E402
from src.utils.checkpoint import resume_if_possible, save_checkpoint  # noqa: E402
from src.utils.run_record import RunRecord  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

STUDY = "vae_settings"


def resolve_variant_config(ablation_cfg: dict, variant_name: str) -> dict:
    """base config + one variant's change, or the base itself for 'base'."""
    cfg = copy.deepcopy(ablation_cfg["base"])
    if variant_name != "base":
        variant = next((v for v in ablation_cfg["variants"] if v["name"] == variant_name), None)
        if variant is None:
            names = ["base"] + [v["name"] for v in ablation_cfg["variants"]]
            raise ValueError(f"unknown variant {variant_name!r}, expected one of {names}")
        cfg.update(variant["change"])
    return cfg


def run_id_for(variant_name: str, seed: int) -> str:
    return f"vae_{variant_name}_s{seed}"


def _to_tensor_batch(images_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float32 in [0, 1] on `device`."""
    x = torch.from_numpy(images_uint8).to(device=device, dtype=torch.float32) / 255.0
    return x.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def evaluate_on_val(model: ConvVAE, val_images: np.ndarray, device: torch.device,
                    batch_size: int = 256) -> dict:
    """Required per-run VAL metrics (Table 1.2), computed with beta=1 for the
    negative-ELBO/active-units parts regardless of the run's training beta.
    """
    model.eval()
    recon_sum, kl_sum, elbo_sum, n = 0.0, 0.0, 0.0, 0
    all_mu = []
    for i in range(0, len(val_images), batch_size):
        x = _to_tensor_batch(val_images[i:i + batch_size], device)
        out = model(x)
        terms = vae_loss(x, out, beta=1.0)
        b = x.shape[0]
        recon_sum += terms["recon"].item() * b
        kl_sum += terms["kl"].item() * b
        elbo_sum += terms["elbo_beta1"].item() * b
        n += b
        all_mu.append(out.mu.cpu())
    mu_all = torch.cat(all_mu, dim=0)
    units = active_latent_units(mu_all)
    return {
        "val_recon_mean": recon_sum / n,
        "val_kl_mean": kl_sum / n,
        "val_neg_elbo_beta1": elbo_sum / n,
        "val_active_units": units["active_units"],
        "val_latent_size": units["latent_size"],
    }


def train(
    cfg: dict,
    run_id: str,
    npz_path: Path,
    ckpt_root: Path,
    runs_dir: Path = Path("results/runs"),
    device: torch.device | None = None,
    checkpoint_every_steps: int = 500,
) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])

    subset = load_subset(npz_path)
    train_images, _ = subset.get("train")
    val_images, _ = subset.get("val")

    model = ConvVAE(latent_size=cfg["latent_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    ckpt_dir = ckpt_root / run_id
    record = RunRecord.open(run_id, study=STUDY, config=cfg, seed=cfg["seed"], runs_dir=runs_dir)

    state = resume_if_possible(ckpt_dir, model=model, optimizer=optimizer)
    start_epoch = state["epoch"] if state else 0
    step = state["step"] if state else 0

    n_train = len(train_images)
    batch_size = cfg["batch_size"]
    steps_per_epoch = max(1, n_train // batch_size)

    with record.session():
        rng = np.random.default_rng(cfg["seed"])
        for epoch in range(start_epoch, cfg["epochs"]):
            model.train()
            order = rng.permutation(n_train)
            for b in range(steps_per_epoch):
                idx = order[b * batch_size:(b + 1) * batch_size]
                if len(idx) == 0:
                    continue
                x = _to_tensor_batch(train_images[idx], device)
                warmup_steps = cfg["warmup_steps"] if cfg["kl_warmup"] else 0
                beta = kl_warmup_beta(step, cfg["beta"], warmup_steps)

                out = model(x)
                terms = vae_loss(x, out, beta=beta)
                optimizer.zero_grad()
                terms["loss"].backward()
                optimizer.step()
                step += 1

                if step % checkpoint_every_steps == 0:
                    save_checkpoint(ckpt_dir, model=model, optimizer=optimizer,
                                    epoch=epoch, step=step)
                    record.record_peak_memory()

            save_checkpoint(ckpt_dir, model=model, optimizer=optimizer, epoch=epoch + 1, step=step)
            record.add_note(f"epoch {epoch + 1}/{cfg['epochs']} done at step {step}")

        metrics = evaluate_on_val(model, val_images, device)
        record.update_metrics(metrics)
        record.finish()

    return record.data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/vae/ablation.yaml"))
    p.add_argument("--variant", required=True, help="'base' or one of the variants' names")
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--ckpt-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    args = p.parse_args()

    with open(args.config) as f:
        ablation_cfg = yaml.safe_load(f)
    cfg = resolve_variant_config(ablation_cfg, args.variant)
    run_id = run_id_for(args.variant, cfg["seed"])

    print(f"run_id={run_id} config={cfg}")
    t0 = time.time()
    data = train(cfg, run_id, args.npz, args.ckpt_root, args.runs_dir)
    print(f"finished in {time.time() - t0:.1f}s, status={data['status']}")
    print({k: v for k, v in data["metrics"].items()})


if __name__ == "__main__":
    main()
