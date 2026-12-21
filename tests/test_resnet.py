import pytest

torch = pytest.importorskip("torch")

from src.models.resnet import BasicBlock, ResNet, count_params  # noqa: E402


def test_output_is_one_score_per_class():
    model = ResNet().eval()
    assert model(torch.rand(4, 3, 64, 64)).shape == (4, 10)


def test_feature_map_sizes_match_slide_7():
    model = ResNet().eval()
    x = model.stem(torch.rand(1, 3, 64, 64))
    assert x.shape == (1, 32, 64, 64)
    expected = [(32, 64), (64, 32), (128, 16), (256, 8)]  # (channels, size) after each stage
    for stage, (c, s) in zip(model.stages, expected, strict=True):
        x = stage(x)
        assert x.shape == (1, c, s, s)


def test_about_2_8_million_parameters_and_18_weighted_layers():
    model = ResNet()
    n = count_params(model)
    assert 2.7e6 < n < 2.9e6, n
    # 18 weighted layers as in ResNet-18: stem + 16 block convs + fc (1x1 shortcuts not counted)
    convs3 = [m for m in model.modules()
              if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3)]
    fcs = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    assert len(convs3) + len(fcs) == 18


def test_block_uses_identity_skip_only_when_shape_is_unchanged():
    assert isinstance(BasicBlock(32, 32, 1).shortcut, torch.nn.Identity)
    assert not isinstance(BasicBlock(32, 64, 2).shortcut, torch.nn.Identity)


def test_skip_connection_passes_input_when_residual_branch_is_zero():
    # Slide 6 "an easy default": if F(x) = 0, the block outputs ReLU(x).
    block = BasicBlock(8, 8, 1).eval()
    torch.nn.init.zeros_(block.bn2.weight)  # makes F(x) = 0
    x = torch.rand(2, 8, 16, 16)
    assert torch.allclose(block(x), torch.relu(x))
