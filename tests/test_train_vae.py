import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.vae import ConvVAE  # noqa: E402
from src.training.train_vae import (  # noqa: E402
    evaluate_on_val,
    resolve_variant_config,
    run_id_for,
    train,
)

ABLATION_CFG = {
    "base": {
        "latent_size": 8,
        "beta": 1.0,
        "kl_warmup": False,
        "warmup_steps": 5,
        "epochs": 1,
        "batch_size": 4,
        "lr": 1e-3,
        "seed": 0,
    },
    "variants": [
        {"name": "z16", "change": {"latent_size": 16}},
        {"name": "beta4", "change": {"beta": 4.0}},
    ],
}


def test_resolve_variant_config_base_is_unchanged():
    cfg = resolve_variant_config(ABLATION_CFG, "base")
    assert cfg == ABLATION_CFG["base"]


def test_resolve_variant_config_applies_one_change():
    cfg = resolve_variant_config(ABLATION_CFG, "z16")
    assert cfg["latent_size"] == 16
    assert cfg["beta"] == 1.0  # everything else stays the base value


def test_resolve_variant_config_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown variant"):
        resolve_variant_config(ABLATION_CFG, "nope")


def test_run_id_format():
    assert run_id_for("base", 0) == "vae_base_s0"
    assert run_id_for("beta4", 3) == "vae_beta4_s3"


def _fake_npz(path, n_train=40, n_val=16):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (n_train + n_val, 64, 64, 3), dtype=np.uint8)
    split = np.array(["train"] * n_train + ["val"] * n_val)
    labels = rng.integers(0, 10, n_train + n_val).astype(np.int64)
    np.savez_compressed(path, images=images, labels=labels, split=split)


def test_evaluate_on_val_returns_required_metrics():
    model = ConvVAE(latent_size=8)
    images = (np.random.default_rng(0).integers(0, 256, (20, 64, 64, 3))).astype(np.uint8)
    metrics = evaluate_on_val(model, images, torch.device("cpu"))
    for key in ("val_recon_mean", "val_kl_mean", "val_neg_elbo_beta1",
                "val_active_units", "val_latent_size"):
        assert key in metrics
    assert metrics["val_latent_size"] == 8
    assert 0 <= metrics["val_active_units"] <= 8


def test_train_runs_end_to_end_and_writes_run_record(tmp_path):
    npz_path = tmp_path / "images.npz"
    _fake_npz(npz_path)
    cfg = resolve_variant_config(ABLATION_CFG, "base")

    data = train(
        cfg, "vae_base_s0", npz_path,
        ckpt_root=tmp_path / "checkpoints",
        runs_dir=tmp_path / "runs",
        device=torch.device("cpu"),
        checkpoint_every_steps=1000,  # small run: rely on the end-of-epoch save
    )
    assert data["status"] == "completed"
    assert "val_recon_mean" in data["metrics"]
    assert (tmp_path / "runs" / "vae_base_s0.json").exists()
    assert list((tmp_path / "checkpoints" / "vae_base_s0").glob("step_*.pt"))


def test_train_resumes_from_checkpoint(tmp_path):
    npz_path = tmp_path / "images.npz"
    _fake_npz(npz_path)
    cfg = resolve_variant_config(ABLATION_CFG, "base")
    cfg["epochs"] = 1

    train(cfg, "vae_base_s0", npz_path, tmp_path / "ckpt", tmp_path / "runs",
         device=torch.device("cpu"))
    cfg2 = dict(cfg, epochs=2)  # ask for one more epoch
    data = train(cfg2, "vae_base_s0", npz_path, tmp_path / "ckpt", tmp_path / "runs",
                device=torch.device("cpu"))
    assert data["status"] == "completed"
    assert len(data["sessions"]) == 2  # two separate training() calls -> two sessions
