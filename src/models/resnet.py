"""Classifier #5 (Milestone 2): a small residual network (ResNet-18 layout) for 64x64 images.

Layout (lecture slide 7, "A small residual network, layer by layer"):

    input 64x64x3
    stem     3x3 conv, 3 -> 32, stride 1, BN, ReLU            64x64x32
    stage 1  2 basic blocks, 32 channels                       64x64x32
    stage 2  2 basic blocks, 64 channels,  first one stride 2  32x32x64
    stage 3  2 basic blocks, 128 channels, first one stride 2  16x16x128
    stage 4  2 basic blocks, 256 channels, first one stride 2   8x8x256
    head     global average pool -> (dropout) -> linear 256 -> 10

Weighted layers: 1 (stem) + 16 (4 stages x 2 blocks x 2 convs) + 1 (linear) = 18, as in
ResNet-18. About 2.8 M parameters with width=32.

Why it differs from the ImageNet ResNet-18: that one starts with a 7x7 stride-2 conv and a
max-pool, which shrink a 224x224 image by 4 at once. On a 64x64 image that would leave only
16x16 maps before the first block and throw away detail, so (as the slide does) the stem is
a single 3x3 stride-1 conv and all downsampling happens inside the stages.

All weights start random (no pretrained weights), as the brief requires.
"""
from __future__ import annotations

import torch
from torch import nn

NUM_CLASSES = 10


class BasicBlock(nn.Module):
    """Two 3x3 conv + BN layers, with the input added back before the last ReLU.

    output = ReLU( F(x) + shortcut(x) ),  F(x) = BN(conv(ReLU(BN(conv(x)))))

    shortcut(x) is x itself when the shape is unchanged. When the block halves the size
    (stride 2) and/or changes the channel count, x is passed through a 1x1 conv with the same
    stride + BN so that it can be added to F(x) (slide 6, item 2).
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        # bias=False: the BN right after each conv has its own shift, so a conv bias is redundant.
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet(nn.Module):
    """Small ResNet for 64x64 RGB images.

    width   channels of the stem and stage 1; doubled in every later stage (32 -> 256).
    blocks  basic blocks per stage; (2, 2, 2, 2) is the ResNet-18 layout.
    dropout dropout before the final linear layer (a regularisation knob for tuning).
    """

    def __init__(self, width: int = 32, blocks: tuple[int, ...] = (2, 2, 2, 2),
                 dropout: float = 0.0, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        stages, in_ch = [], width
        for i, n in enumerate(blocks):
            out_ch = width * 2 ** i
            stride = 1 if i == 0 else 2  # stage 1 keeps 64x64; later stages halve the size
            layers = [BasicBlock(in_ch, out_ch, stride)]
            layers += [BasicBlock(out_ch, out_ch, 1) for _ in range(n - 1)]
            stages.append(nn.Sequential(*layers))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        # He (Kaiming) init suits ReLU networks: it keeps the signal's size roughly constant
        # from layer to layer at the start of training. BN starts as the identity (scale 1,
        # shift 0). This is PyTorch's torchvision ResNet recipe, written out explicitly.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stages(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
