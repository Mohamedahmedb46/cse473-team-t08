import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.training.classifiers import (  # noqa: E402
    build_model,
    evaluate_test_once,
    make_optimizer,
    train,
)
from src.training.finetune import resolve_trial_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESNET = ROOT / "configs" / "classifiers" / "resnet.yaml"
SHARED = {"optimizer": "adamw", "batch_size": 64, "max_steps": 3000, "eval_every": 100,
          "patience": 5, "augment": True, "seed": 0}

TINY = {"width": 4, "dropout": 0.0, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01,
        "batch_size": 8, "max_steps": 4, "eval_every": 2, "patience": 5, "augment": True,
        "seed": 0}


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            (np.arange(n) % 10).astype(np.int64))


def test_resnet_config_follows_team_protocol():
    with open(RESNET) as f:
        raw = yaml.safe_load(f)
    assert raw["study"] == "classifiers" and raw["model"] == "resnet"
    assert len(raw["trials"]) <= 4
    for t in raw["trials"]:
        cfg = resolve_trial_config(raw, t["name"])
        for k, v in SHARED.items():
            assert cfg[k] == v, (t["name"], k)
        # trials may only change learning rate and regularisation
        assert set(t["change"]) <= {"lr", "weight_decay", "dropout"}, t["name"]


def test_optimizer_is_adamw_with_config_values():
    opt = make_optimizer(build_model("resnet", TINY), TINY)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == 1e-3 and opt.param_groups[0]["weight_decay"] == 0.01
    with pytest.raises(ValueError):  # step 2 added sgd/rmsprop/adam/nadam; others still refused
        make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": "lion"})


def test_train_writes_full_record_then_test_only_once(tmp_path):
    tx, ty = _data(32)
    vx, vy = _data(20, 1)
    runs, ckpt = tmp_path / "runs", tmp_path / "ck" / "rn_x"
    data = train(TINY, "resnet", "rn_x", tx, ty, vx, vy, ckpt, runs,
                 device=torch.device("cpu"))
    m = data["metrics"]
    assert data["status"] == "completed"
    for key in ["val_acc", "val_macro_f1", "n_params", "best_ckpt_sha256", "history",
                "inference_ms_per_image", "best_step"]:
        assert key in m, key
    assert "test_macro_f1" not in m  # training never touches TEST
    assert len(m["history"]) == 2 and (ckpt / "best.pt").exists()

    t_before = data["training_time_s"]
    sx, sy = _data(10, 2)
    out = evaluate_test_once("resnet", "rn_x", sx, sy, ckpt, runs, device=torch.device("cpu"))
    assert "test_macro_f1" in out["metrics"]
    assert out["training_time_s"] == t_before  # TEST pass not counted as training
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_test_once("resnet", "rn_x", sx, sy, ckpt, runs, device=torch.device("cpu"))
    saved = json.loads((runs / "rn_x.json").read_text())
    assert saved["status"] == "completed"


def test_test_refuses_a_changed_checkpoint(tmp_path):
    tx, ty = _data(16)
    runs, ckpt = tmp_path / "runs", tmp_path / "ck"
    train({**TINY, "max_steps": 2}, "resnet", "rn_y", tx, ty, tx, ty, ckpt, runs,
          device=torch.device("cpu"))
    (ckpt / "best.pt").write_bytes(b"not the trained weights")
    with pytest.raises(RuntimeError, match="does not match"):
        evaluate_test_once("resnet", "rn_y", tx, ty, ckpt, runs, device=torch.device("cpu"))


def test_rerunning_a_finished_run_resumes_instead_of_retraining(tmp_path):
    tx, ty = _data(16)
    runs, ckpt = tmp_path / "runs", tmp_path / "ck"
    first = train(TINY, "resnet", "rn_z", tx, ty, tx, ty, ckpt, runs, device=torch.device("cpu"))
    again = train(TINY, "resnet", "rn_z", tx, ty, tx, ty, ckpt, runs, device=torch.device("cpu"))
    assert again["metrics"]["history"] == first["metrics"]["history"]
    assert again["metrics"]["best_ckpt_sha256"] == first["metrics"]["best_ckpt_sha256"]
