"""Classifier #6 (Milestone 2): a small efficient network (MobileNetV2 layout) for 64x64 images.

Built from MBConv blocks (lecture slides 8-10). Layout, t = expansion factor, n = blocks,
s = stride of the first block of the stage:

    input 64x64x3
    stem     3x3 conv, 3 -> 32, stride 1, BN, ReLU6             64x64x32       928 weights
    stage 1  t=1, 16 ch,  n=1, s=1                               64x64x16       896
    stage 2  t=6, 24 ch,  n=2, s=2                               32x32x24    13,968
    stage 3  t=6, 32 ch,  n=3, s=2                               16x16x32    39,696
    stage 4  t=6, 64 ch,  n=4, s=2                                8x8x64    183,872
    stage 5  t=6, 96 ch,  n=3, s=1                                8x8x96    303,168
    stage 6  t=6, 160 ch, n=2, s=1                                8x8x160   475,264
    head     global average pool -> (dropout) -> linear 160 -> 10            1,610
                                                                  total   1,019,402

15 MBConv blocks; 9 of them have a skip connection (stride 1 and same channel count).
About 1.0 M parameters, 2.7x fewer than the ResNet (2.8 M), and about 99 M multiply-adds per
image against the ResNet's 557 M.

How it is adapted from MobileNetV2 (which was designed for 224x224 ImageNet images):
- The stem is a 3x3 conv with stride 1, not 2. MobileNetV2 shrinks its input 32x (224 -> 7);
  on a 64x64 image that would leave 2x2 maps. Here only stages 2-4 halve the size, so the last
  maps are 8x8, the same as the ResNet's (same reasoning as its stride-1 stem).
- The stage settings (t, channels, n) are MobileNetV2's, except that the 160-channel stage has
  2 blocks instead of 3, and the 320-channel stage and the 1x1 conv to 1,280 channels are left
  out. Those were sized for 1,000 classes and would add about 0.9 M weights for 10 classes.

All weights start random (no pretrained weights), as the brief requires. Input: images in
[0, 1], not normalised (same as the ResNet). Output: 10 raw scores (logits), no softmax.
"""
from __future__ import annotations

import torch
from torch import nn

NUM_CLASSES = 10

# (expansion t, output channels, number of blocks n, stride of the first block s)
STAGES: tuple[tuple[int, int, int, int], ...] = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 2, 1),
)


class MBConv(nn.Module):
    """Inverted residual block (slide 10): expand 1x1 -> depthwise 3x3 -> project 1x1.

    1. expand:    1x1 conv, in -> t*in channels, BN, ReLU6   (left out when t = 1)
    2. depthwise: 3x3 conv with groups = channels (one filter per channel), stride s, BN, ReLU6
    3. project:   1x1 conv, t*in -> out channels, BN, NO activation (linear bottleneck)
    4. skip:      the input is added to the output, only when stride = 1 and in = out,
                  i.e. when the two have the same shape.

    The project step has no ReLU because its output is narrow: setting negative values to zero
    in so few channels would throw away information that later layers cannot recover.
    """

    def __init__(self, in_ch: int, out_ch: int, expand: int, stride: int):
        super().__init__()
        hidden = in_ch * expand
        layers: list[nn.Module] = []
        if expand != 1:
            # bias=False: the BN right after each conv has its own shift.
            layers += [nn.Conv2d(in_ch, hidden, 1, bias=False), nn.BatchNorm2d(hidden),
                       nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),  # depthwise
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_ch, 1, bias=False),  # project (pointwise)
            nn.BatchNorm2d(out_ch),                    # linear: no activation after it
        ]
        self.block = nn.Sequential(*layers)
        self.use_skip = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_skip else out


class MBConvNet(nn.Module):
    """Small MobileNetV2-style network for 64x64 RGB images.

    stages   (t, channels, n, s) per stage; the default is the layout in the module docstring.
    stem     channels of the 3x3 stride-1 stem conv.
    dropout  dropout before the final linear layer (a regularisation knob for tuning).
    """

    def __init__(self, stages: tuple[tuple[int, int, int, int], ...] = STAGES, stem: int = 32,
                 dropout: float = 0.0, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem, 3, 1, 1, bias=False), nn.BatchNorm2d(stem), nn.ReLU6(inplace=True))
        blocks, in_ch = [], stem
        for t, c, n, s in stages:
            stage = [MBConv(in_ch, c, t, s)] + [MBConv(c, c, t, 1) for _ in range(n - 1)]
            blocks.append(nn.Sequential(*stage))
            in_ch = c
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        # He (Kaiming) init for the convs, BN starting as the identity: the same recipe as
        # src/models/resnet.py (and torchvision's MobileNetV2), so the two start alike.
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
