import re
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from torch import nn  # noqa: E402

from src.models.efficient import MBConv, MBConvNet  # noqa: E402
from src.models.resnet import ResNet, count_params  # noqa: E402
from src.training.finetune import resolve_trial_config  # noqa: E402


def _blocks(model):
    return [m for m in model.modules() if isinstance(m, MBConv)]


def test_output_is_one_score_per_class():
    model = MBConvNet().eval()
    assert model(torch.rand(4, 3, 64, 64)).shape == (4, 10)


def test_feature_map_sizes_after_each_stage():
    model = MBConvNet().eval()
    x = model.stem(torch.rand(1, 3, 64, 64))
    assert x.shape == (1, 32, 64, 64)  # stride-1 stem keeps the full 64x64
    expected = [(16, 64), (24, 32), (32, 16), (64, 8), (96, 8), (160, 8)]  # (channels, size)
    for stage, (c, s) in zip(model.stages, expected, strict=True):
        x = stage(x)
        assert x.shape == (1, c, s, s)


def test_parameter_count_is_about_a_million():
    n = count_params(MBConvNet())
    assert n == 1_019_402
    assert n < count_params(ResNet()) / 2.5  # clearly fewer weights than the ResNet (2.8 M)


def test_fifteen_blocks_and_skip_only_when_shapes_match():
    blocks = _blocks(MBConvNet())
    assert len(blocks) == 15
    assert sum(b.use_skip for b in blocks) == 9
    assert MBConv(24, 24, 6, 1).use_skip
    assert not MBConv(24, 24, 6, 2).use_skip   # size halves
    assert not MBConv(24, 32, 6, 1).use_skip   # channels change
    assert not MBConv(32, 16, 1, 1).use_skip   # stage 1 block


def test_skip_adds_the_input_back():
    # With the project BN scaled to zero the block's branch is 0, so the output must be x.
    block = MBConv(8, 8, 6, 1).eval()
    nn.init.zeros_(block.block[-1].weight)
    x = torch.rand(2, 8, 16, 16)
    assert torch.allclose(block(x), x)


def test_projection_is_linear_and_other_convs_use_relu6():
    for b in _blocks(MBConvNet()):
        layers = list(b.block)
        assert isinstance(layers[-2], nn.Conv2d) and layers[-2].kernel_size == (1, 1)
        assert isinstance(layers[-1], nn.BatchNorm2d)  # the block ends with BN, no activation
        acts = [m for m in layers if not isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        assert all(isinstance(a, nn.ReLU6) for a in acts)
        assert len(acts) == (2 if len(layers) == 8 else 1)  # expand + depthwise, or depthwise


def test_depthwise_convs_have_one_filter_per_channel():
    convs3 = [m for b in _blocks(MBConvNet()) for m in b.modules()
              if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)]
    assert len(convs3) == 15
    for c in convs3:
        assert c.groups == c.in_channels == c.out_channels


def test_slide_10_block_has_8208_conv_weights():
    block = MBConv(24, 24, 6, 1)  # 24 -> 144 -> 24, 32x32x24 in and out
    conv_weights = sum(m.weight.numel() for m in block.modules() if isinstance(m, nn.Conv2d))
    assert conv_weights == 3456 + 1296 + 3456 == 8208
    x = torch.rand(1, 24, 32, 32)
    assert block.eval()(x).shape == x.shape


def test_dropout_setting_and_one_training_step():
    model = MBConvNet(dropout=0.3)
    assert model.dropout.p == 0.3
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.rand(8, 3, 64, 64), torch.arange(8) % 10
    before = model.fc.weight.detach().clone()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(before, model.fc.weight)


# --- Step 2: training setup (shared trainer + configs/classifiers/efficient.yaml) ---

ROOT = Path(__file__).resolve().parents[1]
EFFICIENT = ROOT / "configs" / "classifiers" / "efficient.yaml"
RESNET = ROOT / "configs" / "classifiers" / "resnet.yaml"
SHARED = {"optimizer": "adamw", "batch_size": 64, "max_steps": 3000, "eval_every": 100,
          "patience": 5, "augment": True, "seed": 0}
R4_LINE = "{name: r4, change: {weight_decay: 0.05, dropout: 0.3}}"  # notebook 05 cell 9 edits it


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def test_efficient_config_follows_team_protocol():
    raw = _load(EFFICIENT)
    assert raw["study"] == "classifiers" and raw["model"] == "efficient"
    assert raw["run_prefix"] == "ef"
    assert [t["name"] for t in raw["trials"]] == ["r1", "r2", "r3", "r4"]  # at most 4 trials
    for t in raw["trials"]:
        cfg = resolve_trial_config(raw, t["name"])
        for k, v in SHARED.items():
            assert cfg[k] == v, (t["name"], k)
        # trials may only change learning rate and regularisation
        assert set(t["change"]) <= {"lr", "weight_decay", "dropout"}, t["name"]


def test_efficient_tuned_like_the_resnet():
    # Same base settings and same trial pattern as the ResNet, so the comparison is fair.
    ef, rn = _load(EFFICIENT), _load(RESNET)
    for k in ["lr", "weight_decay", "dropout", *SHARED]:
        assert ef["base"][k] == rn["base"][k], k
    for a, b in zip(ef["trials"][:3], rn["trials"][:3], strict=True):
        assert a == b
    # r4 is either still the line notebook 05 replaces, or already has the lr cell 9 wrote in
    text = EFFICIENT.read_text()
    edited = re.search(r"\{name: r4, change: \{lr: [0-9.e-]+, weight_decay: 0\.05, "
                       r"dropout: 0\.3\}\}", text)
    assert R4_LINE in text or edited, "r4 line changed in an unexpected way"


def test_efficient_is_registered_in_shared_trainer():
    from src.evaluation.registry import get_evaluator
    from src.training.classifiers import MODELS, build_model

    assert "efficient" in MODELS
    model = build_model("efficient", resolve_trial_config(_load(EFFICIENT), "r4"))
    assert isinstance(model, MBConvNet) and model.dropout.p == 0.3
    assert count_params(model) == 1_019_402
    get_evaluator("efficient")  # scripts/evaluate_checkpoint.py can re-evaluate it


def test_shared_trainer_runs_efficient_then_test_only_once(tmp_path):
    from src.training.classifiers import evaluate_test_once, train

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
    y = (np.arange(16) % 10).astype(np.int64)
    cfg = {**resolve_trial_config(_load(EFFICIENT), "r1"),
           "batch_size": 8, "max_steps": 2, "eval_every": 1}
    runs, ckpt = tmp_path / "runs", tmp_path / "ck"
    data = train(cfg, "efficient", "ef_x", x, y, x, y, ckpt, runs, device=torch.device("cpu"))
    m = data["metrics"]
    assert data["status"] == "completed" and m["n_params"] == 1_019_402
    assert "test_macro_f1" not in m and (ckpt / "best.pt").exists()
    out = evaluate_test_once("efficient", "ef_x", x, y, ckpt, runs, device=torch.device("cpu"))
    assert "test_macro_f1" in out["metrics"]
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_test_once("efficient", "ef_x", x, y, ckpt, runs, device=torch.device("cpu"))
