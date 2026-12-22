"""Milestone 2 step 2: the five optimisers, the study config, steps-to-90 %, own AdamW."""
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.optim.adamw import MyAdamW  # noqa: E402
from src.training.classifiers import (  # noqa: E402
    DEFAULT_WEIGHT_DECAY,
    OPTIMIZERS,
    build_model,
    make_optimizer,
    steps_to_fraction,
    train,
)
from src.training.finetune import resolve_trial_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "optimizers" / "efficient.yaml"
EFFICIENT = ROOT / "configs" / "classifiers" / "efficient.yaml"
SHARED = {"dropout": 0.0, "batch_size": 64, "max_steps": 3000, "eval_every": 100,
          "patience": 5, "augment": True, "seed": 0}
LRS = {"sgd": [0.01, 0.03, 0.1], "rmsprop": [1e-4, 3e-4, 1e-3],
       "adam": [1e-3, 3e-3, 1e-2], "nadam": [1e-3, 3e-3, 1e-2], "adamw": [1e-3, 3e-3, 1e-2]}
TINY = {"width": 4, "dropout": 0.0, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01,
        "batch_size": 8, "max_steps": 4, "eval_every": 2, "patience": 5, "augment": True,
        "seed": 0}


def _raw():
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def test_five_optimisers_are_the_right_torch_classes_with_library_defaults():
    expected = {"sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop, "adam": torch.optim.Adam,
                "nadam": torch.optim.NAdam, "adamw": torch.optim.AdamW}
    assert set(OPTIMIZERS) == set(expected)
    for name, cls in expected.items():
        opt = make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": name, "lr": 0.02})
        g = opt.param_groups[0]
        assert type(opt) is cls and g["lr"] == 0.02, name
    sgd = make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": "sgd"})
    assert sgd.param_groups[0]["momentum"] == 0.9 and sgd.param_groups[0]["nesterov"] is True
    for name in ("adam", "nadam", "adamw"):
        g = make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": name}).param_groups[0]
        assert g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8, name
    rms_opt = make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": "rmsprop"})
    rms = rms_opt.param_groups[0]
    assert rms["alpha"] == 0.99 and rms["momentum"] == 0 and rms["eps"] == 1e-8


def test_default_weight_decay_is_the_library_default():
    base = {k: v for k, v in TINY.items() if k != "weight_decay"}
    for name, wd in DEFAULT_WEIGHT_DECAY.items():
        opt = make_optimizer(build_model("resnet", TINY), {**base, "optimizer": name})
        assert opt.param_groups[0]["weight_decay"] == wd, name
    assert DEFAULT_WEIGHT_DECAY["adamw"] == 0.01  # unchanged since step 1


def test_adamw_is_still_the_default_and_unknown_names_raise():
    cfg = {k: v for k, v in TINY.items() if k != "optimizer"}
    assert isinstance(make_optimizer(build_model("resnet", TINY), cfg), torch.optim.AdamW)
    with pytest.raises(ValueError, match="unknown optimizer"):
        make_optimizer(build_model("resnet", TINY), {**TINY, "optimizer": "lion"})


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_every_optimiser_changes_the_weights(name):
    torch.manual_seed(0)
    net = build_model("efficient", TINY)
    before = [p.detach().clone() for p in net.parameters()]
    opt = make_optimizer(net, {**TINY, "optimizer": name, "lr": 0.01})
    out = net(torch.rand(4, 3, 64, 64))
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 2, 3]))
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))


def test_config_is_five_optimisers_times_three_learning_rates():
    raw = _raw()
    assert raw["study"] == "optimizers" and raw["model"] == "efficient"
    assert raw["run_prefix"] == "op"
    assert len(raw["trials"]) == 15
    seen = {name: [] for name in LRS}
    for t in raw["trials"]:
        cfg = resolve_trial_config(raw, t["name"])
        for k, v in SHARED.items():
            assert cfg[k] == v, (t["name"], k)
        # only the optimiser, its lr and its weight decay may change
        assert set(t["change"]) == {"optimizer", "lr", "weight_decay"}, t["name"]
        assert cfg["weight_decay"] == DEFAULT_WEIGHT_DECAY[cfg["optimizer"]], t["name"]
        seen[cfg["optimizer"]].append(cfg["lr"])
    assert {k: sorted(v) for k, v in seen.items()} == LRS


def test_learning_rates_are_evenly_spaced_on_a_log_scale():
    for name, lrs in LRS.items():
        ratios = [lrs[1] / lrs[0], lrs[2] / lrs[1]]
        assert all(2.5 < r < 4.0 for r in ratios), (name, ratios)


def test_trial_names_are_unique_and_match_their_settings():
    names = [t["name"] for t in _raw()["trials"]]
    assert len(set(names)) == 15
    for t in _raw()["trials"]:
        m = re.fullmatch(r"(\w+)_lr(.+)", t["name"])
        assert m and m.group(1) == t["change"]["optimizer"], t["name"]
        assert math.isclose(float(m.group(2)), t["change"]["lr"]), t["name"]


def test_study_uses_the_settings_of_the_selected_efficient_trial():
    """Same network settings as ef_r2; the AdamW lr 3e-3 run is the step-1 setting again."""
    with open(EFFICIENT) as f:
        eff = yaml.safe_load(f)
    r2 = resolve_trial_config(eff, "r2")
    again = resolve_trial_config(_raw(), "adamw_lr3e-3")
    for k in ("optimizer", "lr", "weight_decay", "dropout", "batch_size", "max_steps",
              "eval_every", "patience", "augment", "seed"):
        assert again[k] == r2[k], k


def test_steps_to_90_percent_of_the_best_accuracy():
    hist = [{"step": s, "val_acc": a}
            for s, a in [(100, 0.30), (200, 0.50), (300, 0.62), (400, 0.70), (500, 0.69)]]
    assert steps_to_fraction(hist, 0.70) == 400       # 0.9 * 0.70 = 0.63: first reached at 400
    assert steps_to_fraction(hist, 0.60) == 300       # 0.9 * 0.60 = 0.54: first at 300 (0.62)
    assert steps_to_fraction(hist, 0.30) == 100       # already there at the first check
    assert steps_to_fraction(hist, 0.99) is None      # never reached
    assert steps_to_fraction([], 0.5) is None


def test_train_records_steps_to_90_percent(tmp_path):
    rng = np.random.default_rng(0)
    tx = rng.integers(0, 256, (32, 64, 64, 3), dtype=np.uint8)
    ty = (np.arange(32) % 10).astype(np.int64)
    cfg = {**TINY, "optimizer": "sgd", "lr": 0.01, "weight_decay": 0.0}
    data = train(cfg, "resnet", "op_x", tx, ty, tx[:20], ty[:20], tmp_path / "ck",
                 tmp_path / "runs", device=torch.device("cpu"), study="optimizers")
    m = data["metrics"]
    assert data["study"] == "optimizers" and data["config"]["optimizer"] == "sgd"
    assert m["steps_to_90pct_val_acc"] in (2, 4)  # reached at one of the two checks


def _paired_nets(seed=0):
    torch.manual_seed(seed)
    a = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    b = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    b.load_state_dict(a.state_dict())
    return a, b


def _train_pair(opt_a, net_a, opt_b, net_b, steps=60):
    x, y = torch.randn(64, 8), torch.randint(0, 3, (64,))
    worst = 0.0
    for _ in range(steps):
        idx = torch.randint(0, 64, (16,))
        for net, opt in ((net_a, opt_a), (net_b, opt_b)):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
        pairs = zip(net_a.parameters(), net_b.parameters(), strict=True)
        worst = max(worst, max((p - q).abs().max().item() for p, q in pairs))
    return worst


def test_own_adamw_matches_the_library_step_by_step():
    lib_net, own_net = _paired_nets()
    lib = torch.optim.AdamW(lib_net.parameters(), lr=0.01, weight_decay=0.1)
    own = MyAdamW(own_net.parameters(), lr=0.01, weight_decay=0.1)
    assert _train_pair(lib, lib_net, own, own_net) < 1e-5  # float32 rounding only


def test_own_adamw_matches_in_float64_to_machine_precision():
    lib_net, own_net = _paired_nets(1)
    lib_net.double()
    own_net.double()
    lib = torch.optim.AdamW(lib_net.parameters(), lr=0.01, weight_decay=0.1)
    own = MyAdamW(own_net.parameters(), lr=0.01, weight_decay=0.1)
    x, y = torch.randn(64, 8, dtype=torch.double), torch.randint(0, 3, (64,))
    for _ in range(60):
        for net, opt in ((lib_net, lib), (own_net, own)):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x), y).backward()
            opt.step()
    assert max((p - q).abs().max().item()
               for p, q in zip(lib_net.parameters(), own_net.parameters(), strict=True)) < 1e-12


def test_own_adamw_decay_is_decoupled_not_adams_l2():
    """With weight decay the decoupled rule and Adam's L2 term give different weights."""
    own_net, adam_net = _paired_nets(2)
    own = MyAdamW(own_net.parameters(), lr=0.01, weight_decay=0.1)
    adam = torch.optim.Adam(adam_net.parameters(), lr=0.01, weight_decay=0.1)
    assert _train_pair(own, own_net, adam, adam_net) > 1e-3
    # and without decay the two are the same rule
    own_net, adam_net = _paired_nets(2)
    own = MyAdamW(own_net.parameters(), lr=0.01, weight_decay=0.0)
    adam = torch.optim.Adam(adam_net.parameters(), lr=0.01)
    assert _train_pair(own, own_net, adam, adam_net) < 1e-5
