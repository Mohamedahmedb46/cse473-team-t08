import subprocess
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.training.finetune import resolve_trial_config, run_id_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline" / "baseline.yaml"
FINETUNE = ROOT / "configs" / "finetune" / "finetune.yaml"
SHARED = ["batch_size", "max_steps", "eval_every", "patience", "augment"]


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def test_baseline_config_is_random_init_with_own_study():
    cfg = _load(BASELINE)
    assert cfg["study"] == "baseline"
    assert cfg["run_prefix"] == "bl"
    assert cfg["pretrained"] is False
    assert len(cfg["trials"]) <= 8


def test_baseline_shares_rules_and_head_with_finetune():
    bl, ft = _load(BASELINE), _load(FINETUNE)
    for key in SHARED:
        assert bl["base"][key] == ft["base"][key], key
    # same encoder + head in every baseline trial
    for t in bl["trials"]:
        c = resolve_trial_config(bl, t["name"])
        assert (c["head"], c["hidden"]) == ("mlp", 128), t["name"]


def test_finetune_config_defaults_unchanged():
    ft = _load(FINETUNE)
    assert ft.get("pretrained", True) is True
    assert ft.get("run_prefix", "ft") == "ft"
    assert run_id_for("t5", 10, 2) == "ft_t5_p10_s2"
    assert run_id_for("b2", 10, 2, "bl") == "bl_b2_p10_s2"


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "src.training.finetune", *args],
                          cwd=ROOT, capture_output=True, text=True)


def test_cli_refuses_ae_ckpt_for_random_init(tmp_path):
    r = _cli("--config", str(BASELINE), "--trial", "b1", "--npz", str(tmp_path / "x.npz"),
             "--ae-ckpt", str(tmp_path / "ae.pth"))
    assert r.returncode != 0 and "pretrained: false" in r.stderr


def test_cli_requires_ae_ckpt_for_finetune(tmp_path):
    r = _cli("--config", str(FINETUNE), "--trial", "t1", "--npz", str(tmp_path / "x.npz"))
    assert r.returncode != 0 and "--ae-ckpt is required" in r.stderr


def test_random_init_train_records_baseline_study(tmp_path):
    import numpy as np

    from src.training.finetune import train

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (24, 64, 64, 3), dtype=np.uint8)
    y = (np.arange(24) % 10).astype(np.int64)
    cfg = {"head": "mlp", "hidden": 16, "dropout": 0.3, "lr": 1e-3, "encoder_lr_mult": 1.0,
           "weight_decay": 0.0, "batch_size": 8, "max_steps": 4, "eval_every": 2,
           "patience": 5, "augment": True, "seed": 0}
    data = train(cfg, "bl_b2_p100_s0", x, y, x, y, tmp_path / "ck", tmp_path / "runs",
                 ae_ckpt=None, device=torch.device("cpu"), study="baseline")
    assert data["study"] == "baseline"
    assert data["config"]["pretrained_encoder"] is False
    assert (tmp_path / "runs" / "bl_b2_p100_s0.json").exists()
