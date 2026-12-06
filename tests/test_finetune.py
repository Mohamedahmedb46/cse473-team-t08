import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.data.augment import augment_batch  # noqa: E402
from src.models.classifier import EncoderClassifier, load_ae_encoder_weights  # noqa: E402
from src.training.finetune import (  # noqa: E402
    _batch_indices,
    resolve_trial_config,
    run_id_for,
    train,
)

CFG = {
    "base": {"head": "mlp", "hidden": 16, "dropout": 0.0, "lr": 1e-3, "encoder_lr_mult": 1.0,
             "weight_decay": 0.0, "batch_size": 8, "max_steps": 6, "eval_every": 2,
             "patience": 5, "augment": True, "seed": 0},
    "trials": [{"name": "t1", "change": {}}, {"name": "t2", "change": {"lr": 0.1}}],
}


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            (np.arange(n) % 10).astype(np.int64))


def _fake_ae_ckpt(path, latent=256):
    # keys exactly as Marwan's Autoencoder: encoder_conv.*, to_latent.*, plus decoder keys
    enc = EncoderClassifier(latent).encoder.state_dict()
    state = dict(enc)
    state["from_latent.weight"] = torch.zeros(4096, latent)
    torch.save({"latent_dim": latent, "model_state_dict": state}, path)
    return enc


def test_trial_config_and_run_id():
    assert resolve_trial_config(CFG, "t2")["lr"] == 0.1
    assert resolve_trial_config(CFG, "t1")["lr"] == 1e-3
    with pytest.raises(ValueError, match="unknown trial"):
        resolve_trial_config(CFG, "nope")
    assert run_id_for("t3", 10, 2) == "ft_t3_p10_s2"


def test_forward_shape_and_heads():
    x = torch.rand(3, 3, 64, 64)
    assert EncoderClassifier(256, "mlp")(x).shape == (3, 10)
    assert EncoderClassifier(256, "linear")(x).shape == (3, 10)
    with pytest.raises(ValueError):
        EncoderClassifier(256, "bad")


def test_load_ae_encoder_weights_copies_encoder_only(tmp_path):
    enc = _fake_ae_ckpt(tmp_path / "ae.pth")
    model = EncoderClassifier(256)
    n = load_ae_encoder_weights(model, tmp_path / "ae.pth")
    assert n == len(enc)
    for k, v in enc.items():
        assert torch.equal(model.encoder.state_dict()[k], v)


def test_load_rejects_wrong_latent(tmp_path):
    _fake_ae_ckpt(tmp_path / "ae.pth", latent=64)
    with pytest.raises(ValueError, match="latent_dim"):
        load_ae_encoder_weights(EncoderClassifier(256), tmp_path / "ae.pth")


def test_batches_are_deterministic_per_step():
    a = _batch_indices(100, 8, seed=0, step=5)
    assert np.array_equal(a, _batch_indices(100, 8, seed=0, step=5))
    assert not np.array_equal(a, _batch_indices(100, 8, seed=1, step=5))


def test_augment_keeps_shape_and_range_and_is_reproducible():
    x = torch.rand(4, 3, 64, 64)
    a = augment_batch(x, torch.Generator().manual_seed(1))
    b = augment_batch(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and torch.equal(a, b)
    assert a.min() >= 0 and a.max() <= 1


def test_train_end_to_end_and_resume(tmp_path):
    tx, ty = _data(40)
    vx, vy = _data(20, seed=1)
    ae = tmp_path / "ae.pth"
    _fake_ae_ckpt(ae)
    cfg = dict(CFG["base"])
    data = train(cfg, "ft_t1_p100_s0", tx, ty, vx, vy, tmp_path / "ck", tmp_path / "runs",
                 ae, device=torch.device("cpu"), test_xy=(vx, vy))
    assert data["status"] == "completed"
    m = data["metrics"]
    assert m["steps_run"] == 6 and 0 <= m["val_acc"] <= 1 and "test_macro_f1" in m
    assert (tmp_path / "ck" / "best.pt").exists()
    # same command again resumes, finds the budget already used, and finishes cleanly
    data2 = train(cfg, "ft_t1_p100_s0", tx, ty, vx, vy, tmp_path / "ck", tmp_path / "runs",
                  ae, device=torch.device("cpu"))
    assert data2["status"] == "completed" and len(data2["sessions"]) == 2


def test_early_stopping_stops_before_budget(tmp_path):
    tx, ty = _data(40)
    vx, vy = _data(20, seed=1)
    cfg = dict(CFG["base"], max_steps=200, eval_every=1, patience=2, lr=0.0)  # lr 0: never improves
    data = train(cfg, "r", tx, ty, vx, vy, tmp_path / "ck", tmp_path / "runs",
                 None, device=torch.device("cpu"))
    assert data["metrics"]["stopped_early"] and data["metrics"]["steps_run"] < 200
